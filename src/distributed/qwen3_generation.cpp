#include "distributed/qwen3_limits.h"
#include "distributed/qwen3_generation.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace weaveinfer {
namespace distributed {
namespace {
/** 检查采样参数；不修改进程组或随机数状态。 */
void ValidateSampling(const Qwen3GenerationOptions &options) {
    if (!std::isfinite(options.temperature) || options.temperature < 0 ||
        !std::isfinite(options.topP) || options.topP <= 0 || options.topP > 1) {
        throw std::runtime_error("invalid Qwen3 sampling parameters");
    }
}
}

uint32_t SampleQwen3(const std::vector<float> &logits,
    const Qwen3GenerationOptions &options, double uniform) {
    ValidateSampling(options);
    if (logits.empty() || logits.size() > std::numeric_limits<uint32_t>::max() ||
        !std::isfinite(uniform) || uniform < 0 || uniform >= 1) {
        throw std::runtime_error("invalid Qwen3 sampling input");
    }
    for (float value : logits) {
        if (!std::isfinite(value)) {
            throw std::runtime_error("nonfinite Qwen3 logits");
        }
    }
    if (options.temperature == 0) {
        return uint32_t(std::max_element(logits.begin(), logits.end()) - logits.begin());
    }

    std::vector<uint32_t> order(logits.size());
    std::iota(order.begin(), order.end(), uint32_t{0});
    auto compare = [&](uint32_t a, uint32_t b) {
        return logits[a] == logits[b] ? a < b : logits[a] > logits[b];
    };
    size_t count = options.topK ? std::min<size_t>(options.topK, order.size()) : order.size();
    std::partial_sort(order.begin(), order.begin() + count, order.end(), compare);
    order.resize(count);

    // 先减最大值再除温度，避免极低温度使正数溢出；负无穷的 exp 合法地变成零。
    std::vector<double> weights(count);
    double total = 0;
    for (size_t i = 0; i < count; ++i) {
        weights[i] = std::exp((double(logits[order[i]]) - logits[order[0]]) / options.temperature);
        total += weights[i];
    }
    if (options.topP < 1) {
        double cumulative = 0;
        size_t kept = 0;
        do {
            cumulative += weights[kept++];
        } while (kept < count && cumulative < options.topP * total);
        count = kept;
        total = cumulative;
    }

    double target = uniform * total, cumulative = 0;
    uint32_t lastPositive = order[0];
    for (size_t i = 0; i < count; ++i) {
        if (weights[i] > 0) {
            lastPositive = order[i];
        }
        cumulative += weights[i];
        if (target < cumulative) {
            return order[i];
        }
    }
    return lastPositive; // 浮点累加舍入的尾部保护，不能选到零概率 token。
}

GenerationBackend Qwen3GenerationAdapter::Bind() & {
    GenerationBackend backend;
    backend.ranks = group.Workers().size();
    backend.fusedPrefill = true;
    backend.submit = [this](const ExecutorCommand &cmd, const GenerationInput &input) {
        return Submit(cmd, input);
    };
    backend.validate = [this](const std::vector<uint32_t> &prompt, const GenerationOptions &options, uint32_t) {
        ValidateSampling(options);
        if (prompt.empty() || prompt.size() > kQwen3MaxPromptTokens || !options.maxNewTokens ||
            uint64_t(prompt.size()) + options.maxNewTokens - 1 > kQwen3MaxContextTokens)
            throw std::runtime_error("invalid Qwen3 generation length (prompt 1..2048, capacity <=2048)");

        if (checkActive) {
            for (const auto &state : States()) {
                if (state.active) throw std::runtime_error("Qwen3 generation requires no active request");
            }
            checkActive = false;
        }
    };
    backend.sample = SampleQwen3;
    return backend;
}

void Qwen3GenerationAdapter::Invalidate() {
    states.clear();
    checkActive = true;
}

const std::vector<Qwen3RequestInfo> &Qwen3GenerationAdapter::States() {
    if (group.State() != ProcessGroupState::Ready)
        throw std::runtime_error("Qwen3 worker group unavailable: " + group.LastError());
    if (states.empty()) states = group.Qwen3Requests();
    return states;
}

std::optional<ExecutorReply> Qwen3GenerationAdapter::Submit(const ExecutorCommand &cmd, const GenerationInput &input) {
    ExecutorReply reply;
    switch (cmd.op) {
        case ExecutorOp::LoadModel:
            if (cmd.gpuMemoryUtilization != kDefaultGpuMemoryUtilization)
                throw std::invalid_argument("legacy protocol cannot set GPU memory utilization");
            if (maxTensorBytes) group.LoadQwen3(cmd.modelDir, maxTensorBytes);
            else group.LoadQwen3(cmd.modelDir);
            states.clear();
            checkActive = false;
            break;
        case ExecutorOp::ExecuteBatch:
            if (cmd.release) throw std::logic_error("legacy protocol cannot release a preempted allocation");
            if (cmd.phase == Phase::Prefill) {
                if (cmd.start || cmd.count != cmd.prompt.size() || cmd.step != 1 || input.previous)
                    throw std::logic_error("invalid Qwen3 initial batch");
                states.clear();
                reply.logits = group.BeginQwen3Request(cmd.prompt, cmd.capacity, 0, 300000,
                                                      input.cancelFd, input.cancelled);
                if (reply.logits.empty()) return std::nullopt;
            } else {
                if (!input.previous || cmd.count != 1 || cmd.step < 2 || !cmd.prompt.empty())
                    throw std::logic_error("invalid Qwen3 decode batch");
                reply.logits = group.DecodeQwen3(*input.previous);
            }
            // 原协议按 Rank 校验并拼接完整词表后才返回。首批进度包含已恢复的前缀。
            reply.vocab = uint32_t(reply.logits.size());
            reply.computed = cmd.start + cmd.count;
            break;
        case ExecutorOp::EndRequest:
            states = group.EndQwen3RequestWithState();
            break;
        case ExecutorOp::ClearCache:
            group.ClearQwen3PrefixCache();
            states.clear();
            break;
        case ExecutorOp::UnloadModel:
            group.UnloadQwen3();
            Invalidate();
            break;
        default:
            throw std::logic_error("unsupported Qwen3 generation command");
    }
    return reply;
}

Qwen3GenerationResult GenerateQwen3(ProcessGroup &group, const std::vector<uint32_t> &prompt,
    const Qwen3GenerationOptions &options,
    const std::function<void(uint32_t, const std::vector<float>&)> &observer,
    const std::function<bool()> &cancelled, int cancelFd) {
    Qwen3GenerationAdapter adapter(group);
    ProcessGeneration session(adapter.Bind());
    try {
        return session.Generate(prompt, options, "", false, observer, cancelled, cancelFd);
    } catch (const GenerationCancelled &) {
        throw Qwen3GenerationCancelled();
    }
}

} // namespace distributed
} // namespace weaveinfer

#include "distributed/qwen3_limits.h"
#include "distributed/qwen3_generation.h"

#include <algorithm>
#include <stdexcept>

namespace weaveinfer {
namespace distributed {

uint32_t SampleQwen3(const std::vector<float> &logits,
    const Qwen3GenerationOptions &options, double uniform) {
    return SampleCpuReference(logits, options, uniform);
}

GenerationBackend Qwen3GenerationAdapter::Bind() & {
    GenerationBackend backend;
    backend.ranks = group.Workers().size();
    backend.fusedPrefill = true;
    backend.submit = [this](const ExecutorCommand &cmd, const GenerationInput &input) {
        return Submit(cmd, input);
    };
    backend.validate = [this](const std::vector<uint32_t> &prompt, const GenerationOptions &options, uint32_t) {
        if (!ValidSamplingParameters(options)) throw std::runtime_error("invalid Qwen3 sampling parameters");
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
    backend.sample = SampleCpuReference;
    return backend;
}

void Qwen3GenerationAdapter::Invalidate() {
    deviceSteps = 0;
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
        case ExecutorOp::LoadModel: {
            if (cmd.gpuMemoryUtilization != kDefaultGpuMemoryUtilization)
                throw std::invalid_argument("legacy protocol cannot set GPU memory utilization");
            auto loaded = maxTensorBytes ? group.LoadQwen3(cmd.modelDir, maxTensorBytes) : group.LoadQwen3(cmd.modelDir);
            // 兼容协议的本卡能力已逐项核对，所有卡的集合一致，交集保留根卡顺序。
            if (!loaded.empty() && !loaded.front().enabled.empty()) {
                reply.enabled = loaded.front().enabled;
                for (auto &local : loaded) reply.rankFeatures.push_back(std::move(local.enabled));
            }
            deviceSampling = std::find(reply.enabled.begin(), reply.enabled.end(), "gpu_sampling") != reply.enabled.end();
            requestIdentity = std::find(reply.enabled.begin(), reply.enabled.end(), "request_identity") != reply.enabled.end();
            states.clear();
            checkActive = false;
            break;
        }
        case ExecutorOp::ExecuteBatch:
            if (cmd.release) throw std::logic_error("legacy protocol cannot release a preempted allocation");
            if (cmd.phase == Phase::Prefill) deviceSteps = 0;
            if (deviceSampling) {
                if (input.previous) throw std::logic_error("unexpected host token for device sampling");
                if (cmd.phase == Phase::Prefill) states.clear();
                auto sampled = group.SampleCompatPlan(cmd, input.sampling, input.cancelFd, input.cancelled);
                if (sampled) ++deviceSteps;
                return sampled;
            }
            if (requestIdentity) {
                if (cmd.phase == Phase::Prefill) states.clear();
                reply.logits = group.ExecuteQwen3Plan(cmd, input.previous, input.cancelFd, input.cancelled);
                if (reply.logits.empty()) return std::nullopt;
            } else if (cmd.phase == Phase::Prefill) {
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
            states = requestIdentity ? group.EndQwen3RequestWithState(cmd) : group.EndQwen3RequestWithState();
            break;
        case ExecutorOp::ClearCache:
            group.ClearQwen3PrefixCache();
            states.clear();
            break;
        case ExecutorOp::UnloadModel:
            group.UnloadQwen3();
            deviceSampling = false;
            requestIdentity = false;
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

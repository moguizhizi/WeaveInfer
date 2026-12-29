#include "distributed/process_sampling.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace weaveinfer::distributed {

RequestSamplingStream::RequestSamplingStream(uint32_t seed, uint32_t accepted, uint32_t ordinal)
    : engine((uint64_t(ordinal) << 32) | seed), next(uint64_t(accepted) + 1) {
    engine.discard(accepted);
}

double RequestSamplingStream::Draw(uint64_t step) {
    if (step != next || step == UINT64_MAX) throw std::logic_error("unexpected sampling step");
    const auto bits = engine() >> 11;
    ++next;
    return double(bits) * (1.0 / 9007199254740992.0);
}

bool ValidSamplingParameters(const GenerationOptions &options) {
    return options.Sampling().Valid();
}

uint32_t SampleCpuReference(const std::vector<float> &logits, const GenerationOptions &options, double uniform,
                            const RepeatHistory &history) {
    return SampleCpuRow(logits, options.Sampling(), uniform, history);
}

uint32_t SampleCpuRow(const std::vector<float> &raw, const SamplingParameters &options, double uniform,
                      const RepeatHistory &history) {
    if (!options.Valid()) throw std::runtime_error("invalid sampling parameters");
    if (raw.empty() || raw.size() > std::numeric_limits<uint32_t>::max() || history.count > RepeatHistory::window ||
        !std::isfinite(uniform) || uniform < 0 || uniform >= 1) {
        throw std::runtime_error("invalid sampling input");
    }

    // 保留未修改的词表供诊断使用。对同一 ID 逐次乘除，避免合并为幂运算改变舍入。
    std::vector<float> adjusted;
    if (options.Penalizes() && history.count) {
        adjusted = raw;
        const float penalty = float(options.repeatPenalty);
        for (uint32_t i = 0; i < history.count; ++i) {
            auto &score = adjusted.at(history.ids[i]);
            score = score < 0 ? score * penalty : score / penalty;
        }
    }
    const auto &logits = adjusted.empty() ? raw : adjusted;
    for (float value : logits) {
        if (!std::isfinite(value)) {
            throw std::runtime_error("nonfinite logits");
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

} // namespace weaveinfer::distributed

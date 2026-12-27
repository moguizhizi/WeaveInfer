#pragma once

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace weaveinfer::distributed {

/** 协调器按调用入口确定使用场景，常驻的离线会话仍按离线推理选档。 */
enum class ScheduleMode { Offline, Online };

/** 单卡启动评估的第一组候选上限。仅供资源核算，实际并发和调度预算需另行验证。 */
struct ScheduleCandidate {
    uint32_t maxBatch;         ///< 当前候选允许的并发请求数，未扣除其他资源约束。
    uint32_t maxBatchedTokens; ///< 当前候选共享的每轮计算位置数，不等于单请求分块大小。
};

/**
 * 在显存预留之前按单卡选择调度参数，调用方逐卡评估，不能合计各卡显存。
 * @param name Worker 从 CUDA 取得的设备名，型号按不区分大小写的完整单词匹配。
 * @param total 当前设备总显存字节数，不使用实时空闲量或引擎预算。
 * @param mode 在线服务或离线生成。
 * @return 自动参数的初值。缺少型号或容量时拒绝规划。
 */
inline ScheduleCandidate InitialSchedule(const std::string &name, uint64_t total, ScheduleMode mode) {
    if (!total || name.empty() || name.find('\0') != std::string::npos)
        throw std::invalid_argument("missing GPU name or memory for startup schedule");
    constexpr uint64_t gib = uint64_t{1} << 30;
    if (total >= 160 * gib) return {1024, 16384};

    // 按 CUDA 型号边界识别 A100-SXM4 和 GB10，避免把 A1000 或 GB100 归入例外。
    std::string part;
    bool exception = false;
    for (unsigned char ch : name) {
        if (ch >= 'a' && ch <= 'z') ch -= 'a' - 'A';
        if ((ch >= 'A' && ch <= 'Z') || (ch >= '0' && ch <= '9')) {
            part += char(ch);
        } else {
            if (part == "A100" || part == "GB10") exception = true;
            part.clear();
        }
    }
    const bool online = mode == ScheduleMode::Online;
    if (total >= 70 * gib && !exception && part != "A100" && part != "GB10")
        return {1024, online ? 8192u : 16384u};
    return {256, online ? 2048u : 8192u};
}

/**
 * 将原生进程入口的单个参数解析为自动值或正整数，拒绝小数和溢出。
 * @param key 对外参数名，错误中保留以便定位。
 * @param text 原始配置文本。
 * @return -1 表示按设备选档，否则为指定上限。
 */
inline int32_t ParseScheduleLimit(const std::string &key, const std::string &text) {
    if (text == "-1") return -1;
    const auto error = key + " must be -1 or a positive int32";
    uint32_t value = 0;
    for (char c : text) {
        if (c < '0' || c > '9' || value > (2147483647u - (c - '0')) / 10)
            throw std::invalid_argument(error);
        value = value * 10 + (c - '0');
    }
    if (!value) throw std::invalid_argument(error);
    return static_cast<int32_t>(value);
}

/**
 * 把显式上限合入硬件初值。一个请求执行最小 Prefill 块时，其他请求各留一步 Decode。
 * @param initial 当前副本硬件与场景给出的候选值。
 * @param batch 显式并发请求数，-1 为自动。
 * @param tokens 显式每轮 Token 预算，-1 为自动。
 * @param minChunk 各类请求最小合法 Prefill 块长的最大值，单位为 Token。
 * @return 满足预算下限的候选组合，仍需核对执行能力和显存。显式冲突时报告所需预算。
 */
inline ScheduleCandidate ApplyScheduleLimits(ScheduleCandidate initial, int32_t batch,
                                             int32_t tokens, uint32_t minChunk) {
    if (!minChunk || !initial.maxBatch || !initial.maxBatchedTokens ||
        (batch != -1 && batch <= 0) || (tokens != -1 && tokens <= 0))
        throw std::invalid_argument("invalid schedule limits or minimum Prefill chunk");

    auto slots = batch == -1 ? initial.maxBatch : uint32_t(batch);
    auto budget = tokens == -1 ? initial.maxBatchedTokens : uint32_t(tokens);
    if (batch == -1) {
        // 当预算容不下一个分块时按一个请求计算最低需求，避免无符号减法回绕。
        slots = budget < minChunk ? 1u : std::min(slots, budget - minChunk + 1);
    }
    const uint64_t required = uint64_t(slots) - 1 + minChunk;
    if (required > 2147483647u || (tokens != -1 && budget < required))
        throw std::invalid_argument("--max_batch=" + std::to_string(slots) +
            " with minimum Prefill chunk " + std::to_string(minChunk) +
            " requires --max_batched_tokens >= " + std::to_string(required) +
            (required > 2147483647u ? " (exceeds int32, reduce --max_batch or minimum chunk)" : ""));
    if (tokens == -1) budget = std::max(budget, uint32_t(required));
    return {slots, budget};
}

} // namespace weaveinfer::distributed

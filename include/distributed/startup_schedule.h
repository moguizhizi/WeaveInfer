#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace weaveinfer::distributed {

/** 已确认的容量不足。区分加载前的固定状态缺口和设备同步、采样成功后的预热不足。 */
class WarmupCapacityError final : public std::runtime_error {
public:
    const bool slotsOnly; ///< 仅固定状态容量不足时为真，调整分块大小无法增加可用槽位。
    const bool contextOnly; ///< 单请求完整历史无法驻留，调整每轮 Token 数和并发均无效。
    explicit WarmupCapacityError(const std::string &reason, bool slots = false, bool context = false)
        : std::runtime_error(reason), slotsOnly(slots), contextOnly(context) {}
};

/** 已加载执行器上报的必要步长。协调器仅可据此重新核算自动参数，显式约束不变。 */
class PrefillBudgetError final : public std::runtime_error {
public:
    const uint64_t minimum; ///< 覆盖本副本输入起点及尾块约束的长度下限，单位 Token。
    explicit PrefillBudgetError(uint64_t length)
        : std::runtime_error("insufficient Prefill budget for minimum chunk " + std::to_string(length)),
          minimum(length) {}
};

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

/** 单个副本启动时的硬件评估结果。各卡实测可用容量仍由加载和预热确认。 */
struct ReplicaSchedule {
    ScheduleCandidate common; ///< 同一副本各卡候选值的交集，尚未合入显式上限。
    uint64_t minimumBytes;    ///< 最小单卡总显存字节数，仅用于回执，不能据此推断其他卡的型号。
};

/**
 * 独立计算当前副本的公共初值。按设备型号逐卡选档，最小显存的卡未必给出最小档位。
 * @param workers 本次启动确认的完整 Worker 快照，按组内 Rank 排序。
 * @param mode 当前调用场景，所有卡一致。
 * @return 本副本的候选上限和最小总量，缺卡、乱序或硬件信息无效时中止启动。
 */
template<class Worker>
ReplicaSchedule InitialReplicaSchedule(const std::vector<Worker> &workers, ScheduleMode mode) {
    if (workers.empty()) throw std::invalid_argument("empty startup worker group");
    ReplicaSchedule result{};
    for (std::size_t rank = 0; rank < workers.size(); ++rank) {
        const auto &gpu = workers[rank];
        if (gpu.rank != static_cast<int>(rank)) throw std::invalid_argument("unexpected startup rank");
        const auto local = InitialSchedule(gpu.deviceName, gpu.deviceTotal, mode);
        if (!rank) {
            result = {local, gpu.deviceTotal};
            continue;
        }
        result.minimumBytes = std::min(result.minimumBytes, gpu.deviceTotal);
        result.common.maxBatch = std::min(result.common.maxBatch, local.maxBatch);
        result.common.maxBatchedTokens = std::min(result.common.maxBatchedTokens, local.maxBatchedTokens);
    }
    return result;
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

/**
 * 按本次可提供的并发数和工作区容量收缩自动上限，保留显式值。
 * @param candidate 已应用用户配置和最小分块要求的候选值。
 * @param capacity 当前执行路径能提供的请求槽和每轮位置数，可落在硬件档位之间。
 * @param batch 用户的并发上限，-1 为自动。
 * @param tokens 用户的每轮预算，-1 为自动。
 * @param minChunk 本副本的最小合法 Prefill 块长。
 * @return 按实际容量重算预算下限后的组合，无可行值时拒绝启动。
 */
inline ScheduleCandidate FitSchedule(ScheduleCandidate candidate, ScheduleCandidate capacity,
                                     int32_t batch, int32_t tokens, uint32_t minChunk) {
    const auto budget = std::min(candidate.maxBatchedTokens, capacity.maxBatchedTokens);
    if (!minChunk || budget < minChunk || (tokens != -1 && budget != uint32_t(tokens)))
        throw std::invalid_argument("insufficient workspace for --max_batched_tokens or minimum Prefill chunk");
    const auto slots = std::min({candidate.maxBatch, capacity.maxBatch, budget - minChunk + 1});
    if (!slots || (batch != -1 && slots != uint32_t(batch)))
        throw std::invalid_argument("insufficient request slots or Token budget for --max_batch");
    return {slots, budget};
}

/**
 * 为单个推理副本选择首个可用组合。多卡先取共同候选，每次只重试已确认的容量不足。
 * @param candidate 合入显式值后的硬件候选。
 * @param batch 用户指定的并发数或 -1，显式设置不允许缩小。
 * @param tokens 用户指定的每轮上限或 -1，显式值不参与降档。
 * @param chunk 单请求实际可用的最大分块，已限制在服务上下文内。
 * @param load 按选定预算和块长加载并实测整套资源。正常返回后立即停止选择。
 * @param restart 仅在下一候选可用时重建 Worker。回收或启动失败时终止选择。
 * @param slotLimit 当前入口的物理槽位上限。独立命令只服务一个请求。
 * @return 已经通过加载和预热的组合，容量耗尽时保留最后一次错误。
 */
template<class Load, class Restart>
ScheduleCandidate SelectSingleSchedule(ScheduleCandidate candidate, int32_t batch, int32_t tokens,
                                       uint32_t chunk, Load load, Restart restart, uint32_t slotLimit = 1) {
    if (!chunk) throw std::invalid_argument("zero startup Prefill limit");
    uint32_t minimum = 1;
    auto plan = FitSchedule(candidate, {slotLimit, candidate.maxBatchedTokens}, batch, tokens, minimum);
    for (;;) {
        const auto limit = std::min(chunk, plan.maxBatchedTokens);
        try {
            load(plan, limit);
            return plan;
        } catch (const PrefillBudgetError &error) {
            // 执行器第一次完成加载后才知道真实下限。只接收更严格且能被单块覆盖的要求。
            if (error.minimum <= minimum || error.minimum > chunk) throw;
            minimum = uint32_t(error.minimum);
            plan = ApplyScheduleLimits(plan, batch, tokens, minimum);
            restart();
        } catch (const WarmupCapacityError &error) {
            if (error.contextOnly) throw;
            const auto floor = plan.maxBatch - 1 + minimum;
            if (!error.slotsOnly && tokens == -1 && limit > floor) {
                // 以实际预热长度折半，不能越过其他请求各一步 Decode 加最小 Prefill 的下限。
                plan.maxBatchedTokens = std::max(floor, limit / 2);
            } else if (batch == -1 && plan.maxBatch > 1) {
                plan.maxBatch /= 2;
            } else {
                throw WarmupCapacityError(std::string(error.what()) +
                    "; no smaller automatic schedule, reduce explicit limits or free GPU memory", error.slotsOnly);
            }
            restart();
        }
    }
}

} // namespace weaveinfer::distributed

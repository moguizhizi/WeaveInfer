#pragma once

#include <algorithm>
#include <cstdint>
#include <numeric>
#include <stdexcept>

namespace weaveinfer::distributed {

/**
 * 单类文本请求的 Prefill 能力。执行器在加载时声明，协调器在本次加载期持有各卡交集。
 * 长度均为实际输入位置数。最终块按实际长度执行，不向模型插入填充位置。
 */
struct PrefillLimits {
    uint32_t minimum{1};      ///< 非尾块至少计算的 Token 数，默认允许逐个推进。
    uint32_t alignment{1};    ///< 非尾块结束位置相对输入起点的对齐粒度，1 表示无需对齐。
    uint32_t tailMinimum{1};  ///< 最后一块的独立长度下限，不受中间块最小长度和对齐约束。

    /** 非零限制才有合法的前进步长，非法加载回执必须在调度前拒绝。 */
    bool Valid() const { return minimum && alignment && tailMinimum; }

    /**
     * 合并常规 TP 各卡的约束。对齐取最小公倍数，超过表示范围时拒绝加载。
     * @param other 另一张参与卡的有效能力。
     */
    void Intersect(const PrefillLimits &other) {
        if (!Valid() || !other.Valid()) throw std::runtime_error("invalid Prefill limits");
        const auto joint = uint64_t(alignment / std::gcd(alignment, other.alignment)) * other.alignment;
        if (joint > UINT32_MAX) throw std::runtime_error("incompatible Prefill alignment");
        minimum = std::max(minimum, other.minimum);
        alignment = uint32_t(joint);
        tailMinimum = std::max(tailMinimum, other.tailMinimum);
    }

    /**
     * 计算能覆盖任意合法起点的最小启动预算 L。起点为零、上次对齐点或恢复页边界。
     * 在这些起点中，首次可对齐距离的最坏值为向上取整到公约数后的最小块长加
     * alignment - 公约数。若再切一块无法留下合法尾块，必须一次处理剩余输入。
     * @param pageTokens 可恢复前缀的页长，关闭恢复时传零。
     * @return 最坏情况下的最小合法长度。用宽整数保留超出配置范围的结果。
     */
    uint64_t StartupMinimum(uint32_t pageTokens) const {
        if (!Valid()) throw std::runtime_error("invalid Prefill limits");
        const auto stride = std::gcd(alignment, pageTokens);
        return uint64_t((minimum - 1) / stride) * stride + alignment + tailMinimum - 1;
    }

    /**
     * 计算下一步最小需求。对齐后的中间块若挤占了必要尾块，当前必须一次算完。
     * @param start 本代已完成或预排的起点。
     * @param end 本代需要 Prefill 的总长度，抢占重算时包含已接收的输出。
     * @return 至少需要的 Token 数；已完成 Prefill 的普通 Decode 固定为一步。
     */
    uint32_t Next(uint32_t start, uint32_t end) const {
        if (start >= end) return 1;
        const auto left = end - start;
        if (left < tailMinimum) throw std::logic_error("invalid Prefill tail");
        const auto first = (uint64_t(start) + minimum + alignment - 1) / alignment * alignment;
        return first + tailMinimum <= end ? uint32_t(first - start) : left;
    }

    /**
     * 在实际预算内优先完成尾块，否则选取不截断合法尾块的最远对齐点。
     * @param start 本次 Prefill 的起点。
     * @param end 输入结束位置，不包含下一步 Decode。
     * @param allowance 已合并本轮余量、单块上限和可写 KV 容量的预算。
     * @return 可提交的实际块长。零表示本轮不能安排该请求。
     */
    uint32_t Largest(uint32_t start, uint32_t end, uint32_t allowance) const {
        if (end <= start || end - start < tailMinimum) return 0;
        if (end - start <= allowance) return end - start;
        const auto boundary = std::min(start + allowance, end - tailMinimum);
        const auto aligned = boundary - boundary % alignment;
        return aligned > start && aligned - start >= minimum ? aligned - start : 0;
    }
};

} // namespace weaveinfer::distributed

#pragma once
#include <cstdint>

namespace weaveinfer::distributed {

/** 本卡已完成回执的候选保留期（毫秒）。启用重试时操作总时限必须严格小于此值。 */
inline constexpr int kReleaseHistoryMs = 60000;

/**
 * 进程组内一次只读查询或归还的有界重试配置。启动后固定，两个操作分别配置。
 * 间隔和次数同时为零时保持原协议。总时限沿用本组操作超时，不能靠重发延长。
 */
struct ControlRetryPolicy {
    uint32_t intervalMs{}; ///< 首发到第一次重试及后续相邻重试的间隔，毫秒。
    uint32_t retries{};    ///< 每张未确认卡最多补发的次数，不含首发。

    /**
     * 核对最后一次补发也有时间返回，且整个窗口比本卡回执保留期短。
     * @param timeoutMs 从首次发送开始计时的总时限，单位毫秒。
     * @return 未启用或参数合法时为真，零间隔、超限或无效组合为假。
     */
    bool Valid(int timeoutMs) const {
        if (!intervalMs && !retries) return timeoutMs > 0;
        return intervalMs && retries && timeoutMs > 0 && timeoutMs < kReleaseHistoryMs &&
               uint64_t(intervalMs) * retries < uint64_t(timeoutMs);
    }
};

} // namespace weaveinfer::distributed

#pragma once

#include <cstdint>
#include <stdexcept>

namespace weaveinfer::distributed {

/**
 * 完整历史常驻的页池上限。协调器与 Worker 只在加载确认后采用，不随分配、归还和临时预留改变。
 * 同一组页池规格一致且均已确认时，保存各池共同可用的上限，不汇总不同层的页数。
 */
struct ResidentKVLimit {
    uint64_t pages{};      ///< 单个必需页池扣除固定保留后的页数，零表示未确认。
    uint32_t pageTokens{}; ///< 每页可容纳的 Token 数，零表示当前路径不按完整历史检查。

    /** 计算完整输入最低驻留页数，避免向上取整时加法溢出。 */
    uint64_t Required(uint64_t tokens) const {
        if (!pageTokens) throw std::logic_error("missing KV page size");
        return tokens / pageTokens + (tokens % pageTokens != 0);
    }

    /**
     * 对一个请求单独取整计算新增物理页数。已恢复或从其他层回载的完整页均包含在起点内。
     * @param start 本次追加前的逻辑长度，非对齐时尾页必须由该请求独占。
     * @param count 本轮实际追加的 Token 数，允许预算试算为零。
     * @return 同布局下每个必需池的新增页数，不含本次追加前已领取的页。
     */
    uint64_t Additional(uint32_t start, uint32_t count) const {
        return Required(uint64_t(start) + count) - Required(start);
    }

    /**
     * 校验已领取的请求页表与计算进度，阻止把残缺页表或共享尾页用作追加起点。
     * @param start 本请求已持有 KV 的 Token 数量。
     * @param held 请求逻辑页数，包含与其他请求共享的页。
     * @param readOnly 只读前缀页数，必须全是完整页。
     * @return 可以根据本请求的进度安全核算增量时返回 true。
     */
    bool Matches(uint32_t start, uint64_t held, uint64_t readOnly) const {
        return pageTokens && held == Required(start) && readOnly <= start / pageTokens;
    }
};

} // namespace weaveinfer::distributed

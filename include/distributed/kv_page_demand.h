#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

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

/**
 * 一张卡上同页长的两个全注意力池。只保存初始化后可供请求使用的物理页数。
 * 加载期间扣完固定保留页再发布，正常分配、抢占或回收不改变这份上限。
 */
struct KVLayerPages {
    uint32_t layer{};       ///< 模型逻辑层号，按升序上报，不含没有 KV 的层。
    uint64_t keys{};        ///< 本层 K 池最大可用页数，不含计算图的占用。
    uint64_t values{};      ///< 本层 V 池最大可用页数，不能与 K 池相互抵扣。
};
using KVPoolReport = std::vector<KVLayerPages>;

/**
 * 校验同页长的本卡逐池证据，明细不齐或最小值和兼容字段不符时拒绝使用。
 * @param report 一卡一次加载提交的全部必需池，逻辑层号不可重复。
 * @param common 已扣除固定保留的本卡共同页数。
 * @return 各池都有证据且最小值正确时为真。具体层集合由模型加载校验独立检查。
 */
inline bool ValidKVPoolReport(const KVPoolReport &report, uint64_t common) {
    if (!common || report.empty()) return false;
    uint64_t smallest = UINT64_MAX;
    for (std::size_t i = 0; i < report.size(); ++i) {
        const auto &pair = report[i];
        if (i && report[i - 1].layer >= pair.layer) return false;
        smallest = std::min({smallest, pair.keys, pair.values});
    }
    return smallest == common;
}

} // namespace weaveinfer::distributed

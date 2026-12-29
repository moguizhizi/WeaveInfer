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
 * 单卡单层 K、V 池扣除固定预留后的物理上限。随本次加载发布，正常分配和归还不改变。
 * 显式页长按池记录，不能跨池借页。旧格式两个页长都为零，沿用执行路径的逻辑页长。
 */
struct KVLayerPages {
    uint32_t layer{};           ///< 模型逻辑层号，按升序上报，不含没有 KV 的层。
    uint64_t keys{};            ///< 本层 K 池可用于请求的物理页数。
    uint64_t values{};          ///< 本层 V 池可用于请求的物理页数。
    uint32_t keyPageTokens{};   ///< 每个 K 页覆盖的输入位置数，显式格式必须为正。
    uint32_t valuePageTokens{}; ///< 每个 V 页覆盖的输入位置数，显式格式必须为正。

    /**
     * 用完整历史长度检查两个已验证的显式页长物理池，分别向上取整。
     * @param tokens 本请求需要同时驻留的完整历史长度。
     * @return 两个池都足够时为真。
     */
    bool Fits(uint64_t tokens) const {
        const ResidentKVLimit k{keys, keyPageTokens};
        const ResidentKVLimit v{values, valuePageTokens};
        return k.Required(tokens) <= keys && v.Required(tokens) <= values;
    }
};
using KVPoolReport = std::vector<KVLayerPages>;

/**
 * 校验逐池上限和请求调度使用的逻辑页单位。动态预算仍以完整逻辑页为单位，只有每个逻辑页
 * 都能映射为整数个物理页且最小物理上限恰好落在逻辑页边界时，才可无损复用该预算。
 * 按商和余数比较，避免物理页数乘页长溢出。不可表达的布局在加载时拒绝，不向下截断容量。
 * @param report 单卡全部必需池，层号严格递增。同一份报告统一使用显式或隐式页长。
 * @param common 扣除固定预留后的本卡共同逻辑页数。
 * @param logical 每个逻辑页覆盖的输入位置数，现行进程协议为 128。
 * @return 所有物理池覆盖共同上限且至少一个池精确达到上限时为真。
 */
inline bool ValidKVPoolReport(const KVPoolReport &report, uint64_t common, uint32_t logical = 128) {
    if (!common || !logical || report.empty()) return false;
    const bool sized = report.front().keyPageTokens != 0;
    bool exact = false;
    const auto check = [&](uint64_t pages, uint32_t width) {
        if (sized != bool(width)) return false;
        if (!width) width = logical;
        if (logical % width) return false;
        const auto ratio = logical / width;
        const auto groups = pages / ratio;
        if (groups == common && pages % ratio == 0) exact = true;
        return groups >= common;
    };
    for (std::size_t i = 0; i < report.size(); ++i) {
        const auto &pair = report[i];
        if ((i && report[i - 1].layer >= pair.layer) || !check(pair.keys, pair.keyPageTokens) ||
            !check(pair.values, pair.valuePageTokens)) return false;
    }
    return exact;
}

} // namespace weaveinfer::distributed

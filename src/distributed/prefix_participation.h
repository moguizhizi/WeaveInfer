#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace weaveinfer::distributed {

/**
 * 本卡 Worker 的前缀协商记录。仅执行线程读写，空候选缓冲区随模型加载，
 * 申请私有描述符失败时不再申请内存。只参与原有位置求交，不重试集合通信。
 */
class PrefixParticipation {
    std::vector<uint8_t> empty; ///< 按模型的逻辑页上限预留，每个位置一字节，未启用多卡前缀时为空。
    bool pending = false;       ///< 有恢复上限的多卡初始化开始时置位，提交求交前清除，通信异常禁止重入。

public:
    explicit PrefixParticipation(size_t positions = 0) : empty(positions) {}

    /** 每次初始化只安排一次必要的协商，单卡或不恢复前缀时不提交。 */
    void Begin(bool restore) {
        if (pending) throw std::logic_error("unfinished prefix participation");
        pending = restore && !empty.empty();
    }

    /**
     * 为正常恢复或拒绝路径提交本次位置求交。调用后不能再次补发。
     * @param flags 可写的主机候选数组，每个完整页边界对应一个 0/1 标记。
     * @param count 与加载时约定的宽度相同，不受本卡命中数量影响。
     * @param intersect 原地同步求交回调，通信失败抛出异常。
     */
    template<class Intersect>
    void Submit(uint8_t *flags, size_t count, Intersect intersect) {
        if (!pending || !flags || count != empty.size())
            throw std::logic_error("unexpected prefix participation");
        pending = false;
        intersect(flags, count);
    }

    /**
     * 本卡尚未进入求交就明确拒绝时，其他卡必须得到空交集，不能领取任何快照。
     * @param intersect 与正常路径共用的同步回调，异常留给进程组隔离。
     */
    template<class Intersect>
    void Reject(Intersect intersect) {
        std::fill(empty.begin(), empty.end(), uint8_t{0});
        Submit(empty.data(), empty.size(), intersect);
        if (std::any_of(empty.begin(), empty.end(), [](uint8_t bit) { return bit != 0; }))
            throw std::runtime_error("nonempty rejected prefix");
    }

    /** 成功交付初始化结果前检查没有遗漏应有的协商。 */
    void Confirm() const {
        if (pending) throw std::runtime_error("missing prefix participation");
    }
};

} // namespace weaveinfer::distributed

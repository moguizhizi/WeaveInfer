#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace weaveinfer::distributed {

/**
 * 单次请求准入的本卡前缀候选，借用索引中的只读条目，领取或再次修改索引后失效。
 * 每个完整页边界单独表示，不能根据更长的命中推断较短位置也有可恢复的快照。
 * @tparam Entry 本卡快照条目。物理页号和模型状态始终留在本卡。
 * @tparam Pages 同一 TP 组启动时约定的最大逻辑页数，不能因本卡命中或可用页数而改变。
 */
template<class Entry, size_t Pages>
class PrefixPositions {
    static_assert(Pages > 0);
    std::array<const Entry *, Pages> entries{}; ///< 下标 i 对应前 i+1 页，空指针表示本卡不可恢复。

public:
    /**
     * 登记一个已通过本卡完整性和预算检查的候选。
     * @param pages 从起点算起的完整页数，不能为零或重复。
     * @param entry 当前输入在该位置的唯一有效条目。
     */
    void Add(size_t pages, const Entry &entry) {
        if (!pages || pages > Pages || entries[pages - 1])
            throw std::logic_error("invalid local prefix position");
        entries[pages - 1] = &entry;
    }

    /**
     * 选择最长共同前缀。即使本卡全未命中也必须参加同一次协商。
     * @param intersect 对每个位置的 0/1 标志原地取组内最小值，单卡时保持原值。
     * @return 最长共同位置的本卡条目，无共同位置时返回空。通信失败必须抛出异常。
     */
    template<class Intersect>
    const Entry *Select(Intersect intersect) const {
        std::array<uint8_t, Pages> flags{};
        for (size_t i = 0; i < Pages; ++i) flags[i] = entries[i] != nullptr;
        intersect(flags);

        const Entry *best = nullptr;
        for (size_t i = 0; i < Pages; ++i) {
            if (!flags[i]) continue;
            if (flags[i] != 1 || !entries[i]) throw std::runtime_error("invalid common prefix position");
            best = entries[i];
        }
        return best;
    }
};

} // namespace weaveinfer::distributed

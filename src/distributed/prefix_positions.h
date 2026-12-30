#pragma once

#include <array>
#include <vector>
#include <type_traits>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <utility>

namespace weaveinfer::distributed {

/**
 * 单次请求准入的本卡前缀候选，借用索引中的只读条目，领取或再次修改索引后失效。
 * 每个完整页边界单独表示，不能根据更长的命中推断较短位置也有可恢复的快照。
 * @tparam Entry 本卡快照条目。物理页号和模型状态始终留在本卡。
 * @tparam Pages 同一 TP 组启动时约定的最大逻辑页数，不能因本卡命中或可用页数而改变。
 */
template<class Entry, size_t Pages>
class PrefixPositions {
    std::vector<const Entry *> entries; ///< 下标 i 对应前 i+1 页，空指针表示本卡不可恢复。

public:
    /** 运行时采用本次加载共同确认的页数；固定规格调用方沿用模板参数。 */
    explicit PrefixPositions(size_t count = Pages) : entries(count) {
        if (!count || (Pages && count != Pages)) throw std::invalid_argument("invalid prefix positions");
    }

    /**
     * 登记一个已通过本卡完整性和预算检查的候选。
     * @param pages 从起点算起的完整页数，不能为零或重复。
     * @param entry 当前输入在该位置的唯一有效条目。
     */
    void Add(size_t pages, const Entry &entry) {
        if (!pages || pages > entries.size() || entries[pages - 1])
            throw std::logic_error("invalid local prefix position");
        entries[pages - 1] = &entry;
    }

    /** 该位置已有完整显存候选时，无需为它单独读入主机或磁盘状态。 */
    bool Has(size_t pages) const {
        return pages && pages <= entries.size() && entries[pages - 1];
    }

    /** 单卡按完整页位置借用本地候选。多卡仍须通过 SelectIncluding 协商共同位置。 */
    const Entry *At(size_t pages) const {
        return Has(pages) ? entries[pages - 1] : nullptr;
    }

    /**
     * 选择最长共同前缀。即使本卡全未命中也必须参加同一次协商。
     * @param intersect 对每个位置的 0/1 标志原地取组内最小值，单卡时保持原值。
     * @return 最长共同位置的本卡条目，无共同位置时返回空。通信失败必须抛出异常。
     */
    template<class Intersect>
    const Entry *Select(Intersect intersect) const {
        return SelectIncluding([](size_t) { return false; }, intersect).second;
    }

    /**
     * 把本卡已核实的回载位置和显存快照合并，在同一次组内协商中选最长共同位置。
     * @param reload 按完整页数判断缺失的显存快照能否通过本卡其他存储恢复。
     * @param intersect 组内按位取交集，禁止增加本卡不能领取的位置。
     * @return 共同页数和本卡显存快照。零页表示无命中，非零页且指针为空时才回载。
     */
    template<class Reload, class Intersect>
    std::pair<size_t, const Entry *> SelectIncluding(Reload reload, Intersect intersect) const {
        std::conditional_t<Pages == 0, std::vector<uint8_t>, std::array<uint8_t, Pages>> local{};
        if constexpr (!Pages) local.resize(entries.size());
        for (size_t i = 0; i < entries.size(); ++i) local[i] = entries[i] || reload(i + 1);
        auto flags = local;
        intersect(flags);
        if (flags.size() != local.size()) throw std::runtime_error("changed prefix position count");

        size_t best = 0;
        for (size_t i = 0; i < entries.size(); ++i) {
            if (!flags[i]) continue;
            if (flags[i] != 1 || !local[i]) throw std::runtime_error("invalid common prefix position");
            best = i + 1;
        }
        return {best, best ? entries[best - 1] : nullptr};
    }
};

} // namespace weaveinfer::distributed

#pragma once

#include <algorithm>
#include <cstdint>
#include <optional>
#include <stdexcept>

namespace weaveinfer::distributed {

/**
 * 普通 TP 组中单个 Rank 的词表行映射。加载时建立，供输入查表和输出投影共同使用。
 * 只保存区间，不持有文件或设备指针。对齐仅扩展本卡尾部，不移动其他卡的有效区间。
 */
struct VocabularyShard {
    uint32_t total{};  ///< 全局有效 Token 数，合法 ID 属于 [0, total)。
    uint32_t begin{};  ///< 本卡第一行对应的全局 ID，从零开始。
    uint32_t count{};  ///< 本卡有效行数，不能把后面的填充行用于输入或采样。
    uint32_t rows{};   ///< 本卡矩阵实际行数，紧凑加载时等于 count。

    /**
     * 按连续行均分词表，多出的行依次归较小编号的 Rank。
     * @param total 全局词表大小，至少保证每卡一行。
     * @param rank 副本内的 TP 编号。
     * @param world 副本内 TP 卡数。
     * @param rows 本卡实际存储行数，零表示紧凑布局。
     * @return 经过边界检查的区间，空分片、非法编号或存储不足时抛出异常。
     */
    static VocabularyShard Plan(uint32_t total, uint32_t rank, uint32_t world, uint32_t rows = 0) {
        if (!world || rank >= world || total < world)
            throw std::invalid_argument("invalid TP vocabulary partition");
        const uint32_t base = total / world, extra = total % world;
        const uint32_t count = base + uint32_t(rank < extra);
        if (rows && rows < count) throw std::invalid_argument("insufficient vocabulary storage");
        return {total, base * rank + std::min(rank, extra), count, rows ? rows : count};
    }

    /** 检查有效行和物理行的边界，不对尚未校验的起点和长度直接求和。 */
    bool Valid() const {
        return count && begin < total && count <= total - begin && rows >= count;
    }

    /**
     * @param token 全局 Token ID，越界时抛出异常。
     * @return 属于其他卡时返回空值，属于本卡时返回紧凑的本地行号。
     */
    std::optional<uint32_t> LocalRow(uint32_t token) const {
        if (!Valid() || token >= total) throw std::out_of_range("invalid vocabulary token");
        if (token < begin || token - begin >= count) return std::nullopt;
        return token - begin;
    }

    /**
     * @param row 本卡输出投影的局部行号。
     * @return 对应的全局 Token ID，填充行和越界行一律抛出异常。
     */
    uint32_t GlobalId(uint32_t row) const {
        if (!Valid() || row >= count) throw std::out_of_range("invalid vocabulary row");
        return begin + row;
    }
};
} // namespace weaveinfer::distributed

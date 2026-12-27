#pragma once

#include <cstdint>
#include <stdexcept>
#include <string>

namespace weaveinfer::distributed {

/**
 * 计算本卡同规格缓存的物理容量。任一维度为空或超出字节计数范围时拒绝加载。
 * @param bytes 每份数据的字节数。
 * @param count 份数，例如每池页数或等规格池数。
 * @return 这些数据共同占用的字节数。
 */
inline uint64_t CacheBytes(uint64_t bytes, uint64_t count) {
    if (!bytes || !count || bytes > UINT64_MAX / count)
        throw std::overflow_error("invalid startup cache dimensions");
    return bytes * count;
}

/**
 * 完整历史驻留时单卡一组同布局 KV 页池的最低容量。由执行器按本卡分片生成，
 * 仅用于加载和预热前后的核对，不更改任何请求的页表或引用计数。
 */
struct FullHistoryKV {
    uint64_t pages;       ///< 一个最长请求在每个池中需要的页数，末页不足一页也计入。
    uint64_t pageBytes;   ///< 单池一页所需字节数，已计入本卡头数和实际精度。
    uint64_t totalBytes;  ///< 所有同规格池的最低物理字节数，不按并发槽数倍增。

    /**
     * 按最大服务上下文推导每池下限。
     * @param positions 一个请求需要同时保留的逻辑位置上限。
     * @param pageLength 每页容纳的位置数。
     * @param positionBytes 本卡单个池一个位置的字节数。
     * @param pools 每层的 K 和 V 分开计数，不含其他卡或不同规格的池。
     * @return 最低驻留量。缺失参数或溢出会抛出异常。
     */
    static FullHistoryKV Plan(uint64_t positions, uint64_t pageLength, uint64_t positionBytes, uint64_t pools) {
        if (!positions || !pageLength) throw std::invalid_argument("invalid KV context or page length");
        const auto count = 1 + (positions - 1) / pageLength;
        const auto bytes = CacheBytes(positionBytes, pageLength);
        return {count, bytes, CacheBytes(CacheBytes(bytes, count), pools)};
    }

    /**
     * 单独核对每个池，不允许用其他池的余量弥补不足。
     * @param name 用于定位失败的层号及 K 或 V。
     * @param capacity 物理页数。
     * @param unavailable 固定不可用于请求的页数。
     * @param allocated 本池的真实分配字节数。
     */
    void CheckPool(const std::string &name, uint64_t capacity, uint64_t unavailable, uint64_t allocated) const {
        if (!pages || !pageBytes || unavailable > capacity || capacity - unavailable < pages ||
            capacity > allocated / pageBytes)
            throw std::runtime_error("insufficient KV pool " + name + " required_pages=" + std::to_string(pages) +
                                     " capacity=" + std::to_string(capacity) + " unavailable=" +
                                     std::to_string(unavailable) + " bytes=" + std::to_string(allocated));
    }
};

} // namespace weaveinfer::distributed

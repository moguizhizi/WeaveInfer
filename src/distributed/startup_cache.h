#pragma once

#include "distributed/model_executor.h"
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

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
 * 本卡候选并发下两类独立状态池的字节下限。用于校验加载前的预算和预热后的实际缺口。
 * 已经分配的池计入常驻量，尚未分配的部分单独从托管额度中留出。
 */
struct StatePoolPlan {
    uint64_t convolution{}; ///< 全部请求槽位的卷积历史及该池临时空间。
    uint64_t recurrent{};   ///< 全部请求槽位的递归矩阵及该池临时空间。

    /**
     * 按候选并发上限计算状态容量，每池的临时空间只计一次。
     * @param model 执行器已核对的本卡槽数、单请求需求和执行模式的临时峰值。
     * @return 各池容量下限。零槽位或容量溢出时拒绝该配置。
     */
    static StatePoolPlan Plan(const ModelInfo &model) {
        const auto slots = model.capacity.slots;
        if (!slots) throw std::invalid_argument("missing model state slots");
        auto bytes = [slots](const StatePoolDemand &demand) {
            if (demand.snapshots > UINT64_MAX - demand.temporary ||
                demand.perSlot > (UINT64_MAX - demand.temporary - demand.snapshots) / slots)
                throw std::overflow_error("state pool capacity overflow");
            return demand.perSlot * slots + demand.temporary + demand.snapshots;
        };
        return {bytes(model.convolution), bytes(model.recurrent)};
    }

    /**
     * 计算尚需留出的状态字节数，各池只抵扣自身已有的存储。
     * @param allocated 同一时刻各专用池的实际字节数，加载前传空记录。
     * @return 两池缺口之和，溢出时拒绝加载。
     */
    uint64_t Additional(const CacheStorage &allocated) const {
        const auto conv = convolution > allocated.convolution ? convolution - allocated.convolution : 0;
        const auto state = recurrent > allocated.recurrent ? recurrent - allocated.recurrent : 0;
        if (conv > UINT64_MAX - state) throw std::overflow_error("combined state capacity overflow");
        return conv + state;
    }
};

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
     * 将本卡 KV 总预算向下取整到所有层、所有 K/V 池都能增加一页的边界。
     * @param available 本卡全部同规格池共用的字节上限，包含已经分配的 KV。
     * @param pageLength 每页位置数，页池总位置数必须可由底层有符号整数表示。
     * @return 各池共同的物理页数。最低保障不足或布局不可表示时拒绝启动。
     */
    uint64_t PagesWithin(uint64_t available, uint32_t pageLength) const {
        if (!pages || !pageBytes || !totalBytes || totalBytes % pages ||
            (totalBytes / pages) % pageBytes || !pageLength)
            throw std::invalid_argument("invalid KV pool geometry");
        if (available < totalBytes)
            throw std::runtime_error("startup KV minimum not met: kv_bytes=" + std::to_string(totalBytes) +
                                     " available_bytes=" + std::to_string(available));
        const auto count = available / (totalBytes / pages);
        if (count > INT32_MAX / pageLength)
            throw std::overflow_error("KV pool position range exceeds int32");
        return count;
    }

    /**
     * 单独核对每个池，不允许用其他池的余量弥补不足。
     * @param name 用于定位失败的层号及 K 或 V。
     * @param capacity 物理页数。
     * @param unavailable 仍包含在 capacity 中的固定不可用页数。建池时已排除的页填零。
     * @param allocated 本池的真实分配字节数。
     * @return 扣除固定保留后的请求容量，动态占用和增长预留不参与计算。
     */
    uint64_t CheckPool(const std::string &name, uint64_t capacity, uint64_t unavailable, uint64_t allocated) const {
        if (!pages || !pageBytes || unavailable > capacity || capacity - unavailable < pages ||
            capacity > allocated / pageBytes)
            throw std::runtime_error("insufficient KV pool " + name + " required_pages=" + std::to_string(pages) +
                                     " capacity=" + std::to_string(capacity) + " unavailable=" +
                                     std::to_string(unavailable) + " bytes=" + std::to_string(allocated));
        return capacity - unavailable;
    }
};

/**
 * 一张卡一次建池期间的完整历史 KV 容量核对。仅适用于所有必需池页长、页大小和需求相同的路径。
 * 本对象持有本次布局副本，按模型规划的逻辑层号依次核实 K、V，不接管物理页或运行期引用。
 * 调整页池大小后重新构造，禁止沿用上一次记录。
 */
class StartupKVPools {
    FullHistoryKV minimum;         ///< 本卡每池最低页数、页字节数和所有必需池的总字节下限。
    std::vector<uint32_t> layers;  ///< 由模型配置给出的严格递增的逻辑层号，允许跳过不持有 KV 的层。
    std::size_t checked{};         ///< 已确认的物理池数，偶数时期待 K，奇数时期待同层 V。
    uint64_t available{};          ///< 已核实池的可用页数最小值，收齐前不可用于请求准入。

public:
    /**
     * 核实层数与预算覆盖的物理池数，避免同一层缺一池时由其他层多报补齐。
     * @param plan 本卡的静态下限，不包含当前空闲量。
     * @param expected 每个持有一对 K/V 的模型层各记录一次。
     */
    StartupKVPools(FullHistoryKV plan, const std::vector<uint32_t> &expected)
        : minimum(plan), layers(expected) {
        if (layers.empty() || layers.size() > SIZE_MAX / 2 ||
            CacheBytes(CacheBytes(plan.pages, plan.pageBytes), 2 * layers.size()) != plan.totalBytes)
            throw std::invalid_argument("invalid startup KV pool count");
        for (std::size_t i = 1; i < layers.size(); ++i)
            if (layers[i] <= layers[i - 1]) throw std::invalid_argument("invalid startup KV layer order");
    }

    /**
     * 在本池存储和引用归属已核实后登记一次。错误时不推进到下一个池。
     * @param layer 本次实际检查的模型层号。
     * @param key 为真表示 K，为假表示 V。
     * @param capacity 本池已初始化页数。
     * @param unavailable 仍计入已初始化页数的固定保留页。
     * @param allocated 本池物理存储字节数。
     * @return 当前池的可用上限，供逐池诊断。
     */
    uint64_t Record(uint32_t layer, bool key, uint64_t capacity, uint64_t unavailable, uint64_t allocated) {
        const auto name = "layer=" + std::to_string(layer) + (key ? " part=K" : " part=V");
        if (checked / 2 >= layers.size() || layer != layers[checked / 2] || key != (checked % 2 == 0))
            throw std::runtime_error("unexpected startup KV pool " + name);
        const auto usable = minimum.CheckPool(name, capacity, unavailable, allocated);
        available = checked ? std::min(available, usable) : usable;
        ++checked;
        return usable;
    }

    /** 只在所有层的 K、V 都确认后给出本卡的共同上限。 */
    uint64_t Capacity() const {
        if (checked != 2 * layers.size()) throw std::runtime_error("incomplete startup KV pools");
        return available;
    }
};

} // namespace weaveinfer::distributed

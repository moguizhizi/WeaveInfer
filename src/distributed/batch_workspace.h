#pragma once

#include <algorithm>
#include <cstddef>
#include <memory>
#include <stdexcept>
#include <vector>

namespace weaveinfer::distributed {

/**
 * 单个模型执行器的有界临时工作区，由本卡提交线程独占申请和清理。
 * 同一批次共享一份租约，提交者持有至设备写入完成，消费者持有至最后一次读取完成。
 * 只按本卡实际需要扩展。其他线程可持有租约，但不得自行重新申请或改变区域容量。
 */
template<class T>
class BatchWorkspace {
    /** 一个不可重叠的存储区域。分开记录底层存储和本次借用，旧弱引用不能锁定新批次。 */
    struct Region {
        size_t units;                ///< 本区域最大容量，以执行器选定的固定单位计数。
        std::shared_ptr<T> storage;  ///< 持有独立分配，空闲时允许原地复用或回收。
        std::weak_ptr<T> users;      ///< 每次领取均重新建立引用组，最后一份使用权解除后过期。

        /** @return 新一批独占使用权。租约可随设备输出视图共享，当前区域必须空闲。 */
        std::shared_ptr<T> Borrow() {
            auto keep = std::make_shared<std::shared_ptr<T>>(storage);
            std::shared_ptr<T> lease(keep, storage.get());
            users = lease;
            return lease;
        }
    };

    size_t limit;                ///< 本次加载核准的容量上限，包含空闲区域。
    std::vector<Region> regions; ///< 每次只淘汰没有未完成访问的区域，卸载时统一清理。

public:
    explicit BatchWorkspace(size_t units) : limit(units) {}
    BatchWorkspace(const BatchWorkspace &) = delete;
    BatchWorkspace &operator=(const BatchWorkspace &) = delete;

    /** @return 当前仍有前向提交或输出消费者占用本卡工作区。 */
    bool Busy() const {
        return std::any_of(regions.begin(), regions.end(), [](const Region &r) { return !r.users.expired(); });
    }

    /**
     * 在工作区所属线程只读检查全部物理区域，包括已经归还的租约对应的区域。
     * 每个区域只访问一次。调用方不得保存借用地址或在访问中调整工作区。
     * @param inspect 按实际对象检查存储并返回是否有效；不得修改对象或创建租约。
     * @return 全部有效或工作区尚未分配时为真。遇到第一处异常记录立即返回假。
     */
    template<class Inspect>
    bool InspectStorage(Inspect inspect) const {
        for (const auto &region : regions)
            if (!inspect(static_cast<const T &>(*region.storage))) return false;
        return true;
    }

    /**
     * 申请一块独立工作区，优先复用满足容量的最小空闲区域。
     * @param units 本次需要的单位数，必须大于零。
     * @param create 创建独立存储的工厂。只有没有合适的空闲区域且预算足够时才调用。
     * @return 超过预算时返回空指针。工厂异常向上抛出，其他在用区域保持有效。
     */
    template<class Factory>
    std::shared_ptr<T> Acquire(size_t units, Factory create) {
        if (!units || units > limit) return {};

        Region *best = nullptr;
        size_t available = limit, unallocated = limit;
        for (auto &r : regions) {
            unallocated -= r.units;
            if (!r.users.expired()) available -= r.units;
            else if (r.units >= units && (!best || r.units < best->units)) best = &r;
        }
        if (best) return best->Borrow();
        if (units > available) return {};

        if (units > unallocated) {
            regions.erase(std::remove_if(regions.begin(), regions.end(), [](const Region &r) {
                return r.users.expired();
            }), regions.end());
        }
        auto allocation = create(units);
        if (!allocation) throw std::runtime_error("empty batch workspace");
        regions.push_back({units, std::move(allocation), {}});
        return regions.back().Borrow();
    }
};

} // namespace weaveinfer::distributed

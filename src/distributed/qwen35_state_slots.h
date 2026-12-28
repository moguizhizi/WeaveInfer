#pragma once

#include "distributed/model_executor.h"
#include "fastllm.h"

#include <cstddef>
#include <memory>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>

namespace weaveinfer::distributed::qwen35 {

/**
 * Qwen3.5 稠密执行器的本卡状态池。每个活动请求独占同号的卷积历史和递归状态槽。
 * 两类状态在同一次前向读写，始终成对领取和归还。全注意力层只借用公共页池的页。
 * 只在本卡执行线程上操作。实例先销毁请求再销毁池，不跨卡共享槽号或空闲表。
 */
class DenseStateSlots {
public:
    /** 归还时保留本卡槽号及逐层描述符的容器容量，销毁上一代的所有张量和页引用。 */
    struct Slot {
        size_t index{};   ///< 池内可复用的零基编号，不用作上下文标识，也不参与跨卡匹配。
        RequestKey key;   ///< 当前占用者的内部请求标识与资源代次，归还时清空。
        ContextRef handle{}; ///< 本次领取对应的上下文，前缀重试时即使代次相同也要更换。
        std::vector<std::pair<Data, Data>> layers; ///< 按模型层序持有 FP16 窗口与矩阵或 K、V 页描述符。
    };

private:
    size_t capacity; ///< 加载阶段按本卡两类状态的单槽字节预算确定的最大请求数。
    std::vector<std::unique_ptr<Slot>> idle; ///< 只持有空闲槽。借出时所有权随请求移动，不保留设备地址。

    /** 仅在设备访问已结束或尚未提交计算时随请求销毁执行。隔离期间禁止提前归还。 */
    struct Recycle {
        DenseStateSlots *pool{}; ///< 非空租约借用的本卡状态池，回收时无需扩展空闲表。

        /** 先解除公共页引用并归还本代设备存储，再允许新请求领取这个槽。 */
        void operator()(Slot *slot) const {
            for (auto &[first, second] : slot->layers) {
                ReleasePagedCacheReferences(first, false);
                ReleasePagedCacheReferences(second, false);
            }
            slot->layers.clear();
            slot->key = {};
            slot->handle = 0;
            pool->idle.emplace_back(slot);
        }
    };

public:
    using Lease = std::unique_ptr<Slot, Recycle>;

    /** 加载时只建立有界空闲表。逐层描述符和设备缓冲区分别在首次领取和实际恢复或计算时分配。 */
    explicit DenseStateSlots(size_t count) : capacity(count) {
        if (!count) throw std::invalid_argument("empty Qwen3.5 state pool");
        idle.reserve(count);
        for (size_t i = count; i; --i) {
            auto slot = std::make_unique<Slot>();
            slot->index = i - 1;
            idle.push_back(std::move(slot));
        }
    }

    DenseStateSlots(const DenseStateSlots &) = delete;
    DenseStateSlots &operator=(const DenseStateSlots &) = delete;

    /** @return 已领取的槽数，包含尚未提交前向的请求。 */
    size_t Used() const { return capacity - idle.size(); }

    /**
     * 为一次请求初始化领取本卡状态槽，沿用逐层专用描述符和公共 KV 页的申请方式。
     * @param key 本次请求身份和代次，调用者已排除重复请求。
     * @param handle 执行器为本次领取新建的非零上下文标识。
     * @param layers 模型层数。线性层窗口为 [1,C,4]，递归矩阵为 [1,H,K,V]。
     * @return 池已满时返回空租约。初始化失败时已创建的描述符随租约撤销。
     */
    Lease Acquire(const RequestKey &key, ContextRef handle, size_t layers) {
        if (idle.empty()) return {};
        Lease slot(idle.back().release(), Recycle{this});
        idle.pop_back();
        slot->key = key;
        slot->handle = handle;
        slot->layers.reserve(layers);
        for (size_t i = 0; i < layers; ++i) {
            auto &kv = slot->layers.emplace_back(std::piecewise_construct,
                std::forward_as_tuple(DataType::FLOAT16), std::forward_as_tuple(DataType::FLOAT16));
            kv.first.SetKVCache();
            kv.second.SetKVCache();
        }
        return slot;
    }

    /** 核对本卡池、请求代次和本次上下文，避免旧代或前缀重试前的引用命中复用槽。 */
    bool Owns(const Lease &slot, const RequestKey &key, ContextRef handle) const {
        return slot && slot.get_deleter().pool == this && slot->index < capacity &&
               slot->key == key && handle && slot->handle == handle;
    }
};

} // namespace weaveinfer::distributed::qwen35

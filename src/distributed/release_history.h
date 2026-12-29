#pragma once

#include "distributed/control_retry.h"
#include "distributed/model_executor.h"

#include <chrono>
#include <condition_variable>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <thread>

namespace weaveinfer::distributed {

/**
 * 每个 Worker 的一个模型实例独立保留已核实的归还回执。
 * 后台线程只处理主机元数据，不接触请求、GPU、页池、隔离标志或其他卡。
 */
class ReleaseHistory {
    using Clock = std::chrono::steady_clock;
    using Key = std::pair<RequestId, uint64_t>;

public:
    /** 已完成的一次归还。所有字段均为值副本，读取期间由借用对象保证有效。 */
    struct Receipt {
        ReleaseInfo info;                       ///< 包含原代次、已归还的使用权和解除的引用。
        std::optional<ReleasePoint> preempt;    ///< 抢占时已核对的进度，普通收尾为空。
        Clock::time_point confirmed;            ///< 本卡完成归属核验的单调时刻，重放不续期。
    };

private:
    /** 在本实例索引锁下维护在途读者，回执本身写入后不可修改。 */
    struct Entry {
        Receipt receipt;        ///< 原始确认，不能用后续请求的空闲页数覆盖。
        size_t readers{};       ///< 从查到记录起到调用方复制完毕为止的借用数。
        bool expired{};         ///< 定时器已处理本条，到期后由最后一个读者摘除。
    };

    /** 只共享主机索引。卸载或销毁实例后，未结束的借用仍能安全归还。 */
    struct Index {
        std::mutex mutex;                                   ///< 仅保护索引、借用计数和定时队列。
        std::map<Key, std::shared_ptr<Entry>> entries;       ///< UUID 和代次共同标识本卡一次分配。
        std::deque<std::pair<Clock::time_point, Key>> due;   ///< 由同一锁内的单调时间和固定保留期保证有序。
        std::condition_variable changed;                     ///< 从空队列唤醒、卸载或退出时通知。
        bool stopping{};                                     ///< 析构时设定，立即打断长时间休眠。
    };

public:
    /** 只读借用。在途重试可以跨越保留期，卸载前的旧借用不能删除重载后的同键回执。 */
    class Lease {
        friend class ReleaseHistory;
        std::shared_ptr<Index> index;  ///< 仅保持同步对象和主机索引可访问。
        std::shared_ptr<Entry> entry;  ///< 命中时持有至完成回执复制，未命中或移出后为空。

        /** 仅由 Find 在持锁时构造。 */
        Lease(std::shared_ptr<Index> owner, std::shared_ptr<Entry> value)
            : index(std::move(owner)), entry(std::move(value)) {
            ++entry->readers;
        }

    public:
        Lease() = default;
        Lease(Lease &&) noexcept = default;
        Lease(const Lease &) = delete;
        Lease &operator=(const Lease &) = delete;

        ~Lease() {
            if (!entry) return;
            std::lock_guard<std::mutex> lock(index->mutex);
            if (--entry->readers || !entry->expired) return;
            const auto &key = entry->receipt.info.key;
            auto it = index->entries.find({key.uuid, key.generation});
            if (it != index->entries.end() && it->second == entry) index->entries.erase(it);
        }

        explicit operator bool() const { return bool(entry); }
        const Receipt *operator->() const { return &entry->receipt; }
    };

private:
    const std::chrono::milliseconds retention;        ///< 生产实例与重试窗口校验共用同一保留期。
    std::shared_ptr<Index> index = std::make_shared<Index>(); ///< 本卡独立索引，跨卸载时清空。
    std::thread cleaner;                              ///< 空闲时休眠，析构时唤醒并回收。

    /**
     * 只在到期或收到通知时检查最早记录。每次摘一条即放锁，借用中的记录不阻塞后续记录。
     * @param state 本卡独占的回执索引，线程退出前保持有效。
     */
    static void Retire(Index &state) {
        for (;;) {
            std::shared_ptr<Entry> retired;
            std::unique_lock<std::mutex> lock(state.mutex);
            state.changed.wait(lock, [&] { return state.stopping || !state.due.empty(); });
            if (state.stopping) return;
            const auto deadline = state.due.front().first;
            if (deadline > Clock::now()) {
                state.changed.wait_until(lock, deadline);
                continue;
            }

            auto it = state.entries.find(state.due.front().second);
            state.due.pop_front();
            if (it == state.entries.end()) continue;
            it->second->expired = true;
            if (!it->second->readers) {
                retired = std::move(it->second);
                state.entries.erase(it);
            }
        }
    }

public:
    /** 生产调用使用默认值，主机契约测试可缩短保留期。 */
    explicit ReleaseHistory(std::chrono::milliseconds duration = std::chrono::milliseconds(kReleaseHistoryMs))
        : retention(duration), cleaner([state = index] { Retire(*state); }) {}

    ~ReleaseHistory() {
        {
            std::lock_guard<std::mutex> lock(index->mutex);
            index->stopping = true;
        }
        index->changed.notify_one();
        cleaner.join();
        // 线程已退出，仍存活的借用保留自己的回执，及时解除对其余元数据的引用。
        std::lock_guard<std::mutex> lock(index->mutex);
        index->entries.clear();
        index->due.clear();
    }

    /**
     * 仅在完成本卡资源核验后登记。失败时调用方必须隔离，不能再次归还。
     * @param info 实际确认的独占权和共享引用，不含设备指针。
     * @param preempt 抢占时的原始进度边界，正常结束为空。
     * @return 首次登记为真，身份无效、没有使用权、分配失败或已有同代确认时为假。
     */
    bool Remember(const ReleaseInfo &info, std::optional<ReleasePoint> preempt = std::nullopt) {
        try {
            if (info.key.uuid == RequestId{} || !info.key.generation || !info.DistinctResources()) return false;
            auto entry = std::make_shared<Entry>();
            entry->receipt = {info, preempt, {}};
            Key key{info.key.uuid, info.key.generation};

            std::unique_lock<std::mutex> lock(index->mutex);
            auto inserted = index->entries.emplace(key, entry);
            if (!inserted.second) return false;
            entry->receipt.confirmed = Clock::now();
            const bool wake = index->due.empty();
            try {
                index->due.emplace_back(entry->receipt.confirmed + retention, key);
            } catch (...) {
                index->entries.erase(inserted.first);
                throw;
            }
            lock.unlock();
            if (wake) index->changed.notify_one();
            return true;
        } catch (const std::bad_alloc &) {
            return false;
        }
    }

    /** 仅按完整身份借用。记录缺失时仍须核对活动请求和本卡归属。 */
    Lease Find(const RequestKey &key) const {
        std::lock_guard<std::mutex> lock(index->mutex);
        auto it = index->entries.find({key.uuid, key.generation});
        if (it == index->entries.end()) return {};
        return Lease(index, it->second);
    }

    /**
     * 只读核实本模型的普通归还记录。请求查无记录、抢占释放和模型卸载都不能证明普通归还成功。
     * @param query 明确指定本卡本次分配的 UUID 和非零代次，不接受存储统计。
     * @return 返回已核实的回执副本和本代零占用。缺失或冲突时返回资源未知，不刷新保留期。
     */
    Result<StateSnapshot> QueryRelease(const StateQuery &query) const {
        if (query.scope != QueryScope::Release || query.cacheStorage || !query.uuid ||
            *query.uuid == RequestId{} || !query.generation || !*query.generation)
            return ExecutorError{ExecutorCode::INVALID_ARGUMENT, ErrorScope::Operation, "invalid release query"};

        const RequestKey key{*query.uuid, *query.generation};
        const auto record = Find(key);
        if (!record || record->preempt || record->info.returned.empty())
            return ExecutorError{ExecutorCode::RESOURCE_UNKNOWN, ErrorScope::Worker, "no confirmed release", key};

        StateSnapshot snapshot{};
        snapshot.loaded = true;
        snapshot.usage = ResourceUsage{};
        snapshot.released = record->info;
        return snapshot;
    }

    /** 重新准入前检查是否已有同一 UUID 的同代或更高代次确认。 */
    bool AlreadyReleased(const RequestKey &key) const {
        std::lock_guard<std::mutex> lock(index->mutex);
        auto it = index->entries.lower_bound({key.uuid, key.generation});
        return it != index->entries.end() && it->first.first == key.uuid;
    }

    /** 卸载时整体脱离旧索引。最后一份在途借用仍可安全读取原记录。 */
    void Clear() {
        decltype(index->entries) entries;
        decltype(index->due) due;
        {
            std::lock_guard<std::mutex> lock(index->mutex);
            entries.swap(index->entries);
            due.swap(index->due);
        }
        index->changed.notify_one();
    }
};

} // namespace weaveinfer::distributed

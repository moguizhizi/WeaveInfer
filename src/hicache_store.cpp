#include "hicache_store.h"

#include <chrono>
#include <cmath>
#include <cstring>
#include <cstdio>
#include <deque>
#include <limits>
#include <exception>
#include <stdexcept>
#include <unordered_map>

namespace weaveinfer {
namespace hicache {

using Clock = std::chrono::steady_clock;

namespace {
constexpr size_t maxBatchItems = 32;
constexpr uint64_t maxBatchBytes = 32ull << 20;
constexpr size_t queueCapacity = 128;
constexpr unsigned urgentLimit = 4;
}

size_t Cost::Choose(const std::vector<std::pair<size_t, uint64_t>> &options) const {
    if (options.empty()) return 0;
    if (!(bytesPerMs > 0 && tokensPerMs > 0)) return options.back().first;
    const auto &full = options.back();
    const double window = std::max(0.0, overlapMs);
    size_t answer = 0;
    double best = full.first / tokensPerMs;
    for (auto &item : options) {
        double wait = std::max(0.0, (double(pending) + item.second) / bytesPerMs - window);
        if (wait > 0 && item != full) continue;
        double cost = wait + (full.first - item.first) / tokensPerMs;
        if (cost <= best) {
            best = cost;
            answer = item.first;
        }
    }
    return answer;
}

bool Fairness::Urgent(bool urgentReady, bool normalReady) const {
    return urgentReady && (!normalReady || streak < urgentLimit);
}

void Fairness::Submitted(bool urgent) {
    streak = urgent ? std::min(urgentLimit, streak + 1) : 0;
}

Request::~Request() {
    try {
        if (auto cache = owner.lock()) cache->End(*this);
    } catch (...) {
        // 请求析构不得因更新淘汰顺序时的主机分配失败而终止进程。
    }
}

void Fence::Retire() {
    std::lock_guard<std::mutex> lock(mutex);
    if (action) {
        action();
        action = nullptr;
    }
}

bool Key::operator==(const Key &other) const {
    return hash == other.hash && position == other.position && end == other.end &&
           snapshot == other.snapshot && (ids == other.ids ||
           std::equal(ids->begin(), ids->begin() + end, other.ids->begin()));
}

std::vector<Key> Keys(const std::vector<int> &tokens, uint32_t position, size_t valid, size_t page) {
    std::vector<Key> result;
    if (!page) throw std::invalid_argument("empty HiCache page");
    valid = std::min(tokens.size(), valid) / page * page;
    if (!valid) return result;
    auto ids = std::make_shared<const std::vector<int>>(tokens.begin(), tokens.begin() + valid);
    uint64_t hash = position;
    result.reserve(valid / page);
    for (size_t i = 0; i < valid; ++i) {
        hash = hash * 1000000007ULL + uint32_t(tokens[i]);
        if ((i + 1) % page == 0) result.push_back({ids, position, i+1, hash, false});
    }
    return result;
}

/** 仅用哈希选择桶，命中仍需复核完整前缀。 */
struct KeyHash {
    size_t operator()(const Key &key) const { return key.hash ^ (key.end * 31 + key.snapshot); }
};

/** 同一模型所有卸载、回载与淘汰操作共用的状态。只有持锁线程可以变更目录。 */
struct Cache::State {
    /** 正在写入的槽位不可见。读者持有槽位时禁止淘汰。 */
    struct Entry {
        uint64_t id = 0; // 每次重新写入分配新代号。
        uint64_t creator = 0; // 本次写入的请求号。
        uint64_t used = 0; // 越小越早被访问。
        std::set<uint64_t> readers; // 已确认复用、尚未结束的请求，仅用于 ARC 分支淘汰顺序。
        bool frequent = false; // ARC 的 T2。
        bool loaded = false; // 是否已真正回载。
        std::shared_ptr<HostPool::Slot> slot; // 被引用时不可淘汰。
        std::vector<size_t> sizes; // 对应所有层分量。
        std::shared_ptr<void> layout; // 随 CPU 快照一起淘汰的模型元数据。
        std::shared_ptr<Completion> pending; // 清空后才允许命中。
    };
    /** 已排队且尚未提交的写入项，由页复用前的保护回调保证源数据存活。 */
    struct Job {
        Key key; // 逻辑页或快照身份。
        std::vector<Part> parts; // 只读源。
        uint64_t request; // 用于 ARC 新写入去重。
        std::weak_ptr<std::set<uint64_t>> active; // 延迟写回不延长请求寿命。
    };
    /** 只记录已淘汰的身份，独立控制两类历史的条目上限。 */
    struct Ghost {
        Key key; // 不含原 KV。
        uint64_t id; // 用于限制同一请求只调整一次。
    };

    /** 一次回载提交的实际区段和完成结果，只读目标的所有等待方共用同一事件。 */
    struct Read {
        std::vector<Copy> copies; // 持有者负责保留源和目标的地址有效性。
        Completion finish; // 若尚未启动则为空。
        std::mutex lock; // 只有一个等待者推进重试和计数。
        std::atomic<bool> done{false}; // 发生错误也结束该提交，其他等待方继续获得相同异常。
        bool share = false; // 只读 KV 可共享，可写状态不参与匹配。

        bool Match(const std::vector<Copy> &other) const {
            return share && copies.size() == other.size() && std::equal(copies.begin(), copies.end(),
                other.begin(), [](const Copy &a, const Copy &b) {
                    return a.gpu == b.gpu && a.host == b.host && a.device == b.device && a.bytes == b.bytes;
                });
        }

        bool Wait(bool wait) {
            std::lock_guard<std::mutex> guard(lock);
            try {
                if (!finish(wait)) return false;
                done.store(true);
                return true;
            } catch (...) {
                done.store(true);
                throw;
            }
        }

        ~Read() {
            if (finish && !done.load()) {
                try { Wait(true); } catch (...) {}
            }
        }
    };

    std::mutex readLock; // 独立于副本目录锁，允许回载推进时查询 CPU 副本。
    std::deque<std::weak_ptr<Read>> readsInFlight; // 请求持有任务，队列仅记录提交顺序。
    Config config; // 按模型固定。
    std::shared_ptr<Budget> budget; // 共用的本进程容量。
    std::mutex mutex; // 不在持锁时回调页管理器。
    HostPool::Allocator allocate; // 主机内存提供方。
    Submit submit; // 设备搬运接口。
    std::map<std::string, uint64_t> counters; // 只在开启统计时填充。
    std::unordered_map<Key,Entry,KeyHash> entries; // 含写入中和已完成对象。
    std::map<std::shared_ptr<Completion>, std::vector<Key>> flights; // 只轮询未结束批次，不扫描所有驻留项。
    std::unordered_map<Key,uint64_t,KeyHash> first; // 选择性直写首次访问。
    std::set<uint64_t> active; // 尚未结束的请求。
    std::deque<Job> normal, urgent; // 每级按就绪先后提交。
    std::deque<Ghost> b1, b2; // T1/T2 淘汰历史。
    uint64_t epoch = 0; // 清空后旧保护不得再触发写回。
    uint64_t serial = 0; // 请求、副本、访问时间采用同一递增时钟。
    size_t capacity = 0; // 以首个完整对象估算的 ARC 条目目标，实际受字节预算限制。
    double target = 0; // T1 目标容量，选择时才向下取整。
    Fairness fairness; // 跨 Forward 保留。
    Cost cost; // 目录锁保护速率和当前仍在途的真实搬运字节数。
    size_t reads = 0, samples = 0; // 成功回载区间数和有效 Prefill 次数，分别达到标定门槛后启用估时。
    Clock::time_point readBegin; // 在途字节数从零变为非零时记录首批提交起点。
    uint64_t readBytes = 0; // 本区间不同物理提交的有效字节总量，包含已完成的批次。
    bool readFailed = false; // 任一批最终失败时丢弃整个区间的速率样本，下一区间重新开始。

    void Count(const std::string &name, uint64_t value = 1) {
        if (config.metrics) counters[name] += value;
    }

    /**
     * 在目录锁内结算一次物理回载。最后一个在途批次完成时才更新速率，
     * 避免将各层并行等待的同一段时间分别用作带宽样本。
     * @param bytes 本次完成的批次字节数，共享等待者和内部重试不重复结算。
     * @param success 最终是否成功，失败也必须解除在途占用。
     */
    void FinishRead(uint64_t bytes, bool success) {
        cost.pending -= bytes;
        if (!success) readFailed = true;
        if (cost.pending || readFailed) return;

        const auto span = Clock::now() - readBegin;
        const double ms = std::chrono::duration<double, std::milli>(span).count();
        if (ms <= 0) return;
        const double rate = readBytes / ms;
        cost.bytesPerMs = reads++ ? cost.bytesPerMs * .8 + rate * .2 : rate;
        Count("reload_span_ns", std::chrono::duration_cast<std::chrono::nanoseconds>(span).count());
    }

    /** 等待或查询已提交批次。清理失败的所有目标，避免半写入对象命中。 */
    void Poll(bool wait, const std::shared_ptr<Completion> &only = {}) {
        std::exception_ptr failure;
        for (auto it = flights.begin(); it != flights.end();) {
            auto pending = it->first;
            if (only && pending != only) { ++it; continue; }
            bool valid = true;
            try {
                if (!(*pending)(wait)) { ++it; continue; }
            } catch (...) {
                valid = false;
                failure = std::current_exception();
                Count("offload_failures");
            }

            *pending = {};
            for (auto &key : it->second) {
                auto entry = entries.find(key);
                if (entry == entries.end() || entry->second.pending != pending) continue;
                if (!valid) {
                    entries.erase(entry);
                    continue;
                }
                entry->second.pending.reset();
                for (auto size : entry->second.sizes) Count("offload_bytes", size);
                Count("offload_objects");
            }
            it = flights.erase(it);
        }
        if (failure) {
            // 轮询其他请求的写入失败不能使当前查询、指标采集或 GPU 页回收失败。
            // 显式 Drain/Clear 仍需向调用方报告设备异常。
            if (wait && !only) std::rethrow_exception(failure);
            try {
                std::rethrow_exception(failure);
            } catch (const std::exception &error) {
                fprintf(stderr, "HiCache invalidated an offload batch: %s\n", error.what());
            } catch (...) {
                fprintf(stderr, "HiCache invalidated an offload batch\n");
            }
        }
    }

    /** 按 ARC 历史命中调节 T1 容量，同请求的重试不重复调节。 */
    void Adjust(const Job &job) {
        if (config.evictionPolicy != "arc") return;
        for (auto *queue : {&b1, &b2}) {
            auto it = std::find_if(queue->begin(), queue->end(), [&](const Ghost &g){ return g.key == job.key; });
            if (it == queue->end()) continue;
            auto request = job.active.lock();
            if (request && !request->insert(it->id).second) return;
            const bool recent = queue == &b1;
            double step = std::max(1.0, double(recent ? b2.size() : b1.size()) / queue->size());
            target = std::max(0.0, std::min(double(capacity), target + (recent ? step : -step)));
            std::rotate(it, it + 1, queue->end());
            return;
        }
    }

    /** 预选足够的空闲槽位，无法满足时保留原缓存。批量选择时逐项重算 T1 长度。 */
    bool MakeRoom(uint64_t bytes, std::vector<std::pair<std::vector<size_t>, std::shared_ptr<HostPool::Slot>>> &free) {
        uint64_t available = config.processBytes - budget->Used();
        if (bytes <= available) return true;
        using Iterator = decltype(entries.begin());
        std::vector<Iterator> victims;
        size_t recent = 0;
        for (auto &kv : entries) recent += !kv.second.frequent;
        const bool arc = config.evictionPolicy == "arc";
        while (available < bytes) {
            auto best = entries.end();
            const bool preferRecent = recent >= size_t(target);
            for (auto it = entries.begin(); it != entries.end(); ++it) {
                auto &e = it->second;
                if (e.pending || !e.slot.unique() || std::find(victims.begin(), victims.end(), it) != victims.end())
                    continue;
                if (best == entries.end()) {
                    best = it;
                    continue;
                }
                auto &old = best->second;
                if (arc && e.frequent != old.frequent) {
                    if (e.frequent != preferRecent) best = it;
                } else if (e.used < old.used) best = it;
            }
            if (best == entries.end()) return false;
            // 先确定最旧的分支，再选择该分支仍在使用的最长后缀，避免哈希遍历顺序改变结果。
            if (arc && !best->second.frequent &&
                (active.count(best->second.creator) || !best->second.readers.empty())) {
                const Key &prefix = best->first;
                for (auto it = entries.begin(); it != entries.end(); ++it) {
                    auto &e = it->second;
                    if (e.frequent || e.pending || !e.slot.unique() ||
                        (!active.count(e.creator) && e.readers.empty()) ||
                        std::find(victims.begin(), victims.end(), it) != victims.end()) continue;
                    const auto &key = it->first;
                    if (key.position != prefix.position || key.snapshot != prefix.snapshot ||
                        key.end <= prefix.end || key.end < best->first.end ||
                        (key.end == best->first.end && e.used >= best->second.used)) continue;
                    if (std::equal(prefix.ids->begin(), prefix.ids->begin()+prefix.end, key.ids->begin()))
                        best = it;
                }
            }
            victims.push_back(best);
            recent -= !best->second.frequent;
            for (size_t n : best->second.sizes) available += n;
        }
        for (auto victim : victims) {
            auto &e = victim->second;
            if (arc) {
                auto &history = e.frequent ? b2 : b1;
                history.push_back({victim->first, e.id});
                if (history.size() > capacity) history.pop_front();
            }
            for (auto n : e.sizes) {
                Count("evicted_bytes", n);
                if (!e.loaded) Count("unused_evicted_bytes", n);
            }
            Count("evictions");
            free.emplace_back(std::move(e.sizes), std::move(e.slot));
            entries.erase(victim);
        }
        return true;
    }

    /** 推进一批，先准备目标和完成回调，再统一提交。提交失败移除本批新项。 */
    void Dispatch() {
        if (urgent.empty() && normal.empty()) return;
        Poll(false);
        const bool priority = fairness.Urgent(!urgent.empty(), !normal.empty());
        auto &queue = priority ? urgent : normal;
        std::vector<Job> batch;
        uint64_t bytes = 0;
        while (!queue.empty() && batch.size() < maxBatchItems) {
            auto &job = queue.front();
            uint64_t size = 0;
            for (auto &part : job.parts) {
                if (!part.bytes || !part.address || part.bytes > config.processBytes - size) {
                    size = 0;
                    break;
                }
                size += part.bytes;
            }
            if (!size || entries.count(job.key)) {
                queue.pop_front();
                continue;
            }
            if (bytes && (size > config.processBytes - bytes || size > maxBatchBytes || bytes > maxBatchBytes - size)) break;
            bytes += size;
            if (!capacity) capacity = config.processBytes / size;
            batch.push_back(std::move(job));
            queue.pop_front();
        }
        if (batch.empty()) return;
        for (auto it = batch.rbegin(); it != batch.rend(); ++it) Adjust(*it);
        std::vector<std::pair<std::vector<size_t>, std::shared_ptr<HostPool::Slot>>> free;
        if (!MakeRoom(bytes, free)) {
            Poll(true);
            if (!MakeRoom(bytes, free)) {
                Count("skipped_no_space", batch.size());
                return;
            }
        }

        // 同形状槽位在池内直接复用。不同形状的淘汰项须先归还预算。
        std::vector<std::shared_ptr<HostPool::Slot>> reused;
        for (auto &job : batch) {
            std::vector<size_t> shape;
            for (auto &part : job.parts) shape.push_back(part.bytes);
            auto match = std::find_if(free.begin(), free.end(), [&](const auto &item) {
                return item.second && item.first == shape;
            });
            reused.push_back(match == free.end() ? nullptr : std::move(match->second));
        }
        free.clear();

        std::vector<Copy> copies;
        auto pending = std::make_shared<Completion>();
        try {
            size_t index = 0;
            auto &keys = flights[pending];
            for (auto &job : batch) {
                Entry entry;
                entry.id = entry.used = ++serial;
                entry.creator = job.request;
                entry.pending = pending;
                for (auto &part : job.parts) entry.sizes.push_back(part.bytes);
                entry.slot = std::move(reused[index++]);
                if (!entry.slot) {
                    auto pool = HostPool::Create(budget, entry.sizes, 1, allocate);
                    if (!pool) throw std::bad_alloc();
                    entry.slot = pool->Acquire();
                }
                keys.push_back(job.key);
                for (size_t i = 0; i < job.parts.size(); ++i) {
                    auto &part = job.parts[i];
                    copies.push_back({part.address, entry.slot->Data(i), part.bytes, part.gpu});
                }
                entries.emplace(job.key, std::move(entry));
                for (auto *history : {&b1, &b2}) {
                    auto it = std::find_if(history->begin(), history->end(), [&](const Ghost &g){ return g.key == job.key; });
                    if (it != history->end()) history->erase(it);
                }
            }
            *pending = submit(copies, false, config.ioBackend);
            fairness.Submitted(priority);
            if (config.metrics) counters["peak_used_bytes"] = std::max(counters["peak_used_bytes"], budget->Used());
            Count(priority ? "urgent_batches" : "normal_batches");
        } catch (...) {
            // 先排空已提交的设备访问，再允许条目释放锁页内存。
            *pending = {};
            flights.erase(pending);
            for (auto &job : batch) entries.erase(job.key);
            Count("offload_failures");
            try { throw; } catch (const std::bad_alloc &) { return; }
        }
    }

    /** 物理复用前提升尚未提交的任务，已提交的只等原事件。 */
    void Retire(const Job &job, bool deferred, uint64_t generation) {
        std::lock_guard<std::mutex> lock(mutex);
        if (epoch != generation) return;
        auto start = Clock::now();
        auto same = [&](const Job &other) { return job.key == other.key; };
        auto it = std::find_if(normal.begin(), normal.end(), same);
        if (it != normal.end()) {
            urgent.push_back(std::move(*it));
            normal.erase(it);
        } else if (deferred && !entries.count(job.key) && !job.parts.empty()) {
            urgent.push_back(job);
        }
        while (!urgent.empty()) Dispatch();
        auto found = entries.find(job.key);
        if (found != entries.end() && found->second.pending) {
            auto pending = found->second.pending;
            Poll(true, pending);
        }
        if (config.metrics) Count("reclaim_wait_ns", std::chrono::duration_cast<std::chrono::nanoseconds>(
            Clock::now() - start).count());
    }
};

Cache::Cache(const Runtime &runtime, HostPool::Allocator alloc, Submit submit)
    : config(runtime.config), state(new State()) {
    auto &s = *state;
    s.config = config;
    s.budget = runtime.budget;
    s.allocate = std::move(alloc);
    s.submit = std::move(submit);
#if defined(USE_CUDA) && !defined(USE_ROCM) && !defined(WEAVEINFER_HICACHE_HOST_TEST)
    if (!s.allocate) s.allocate = Pinned;
    if (!s.submit) s.submit = [](const std::vector<Copy> &copies, bool reload, const std::string &backend) {
        return Transfer(copies, reload, backend);
    };
#else
    if (!s.allocate) s.allocate = [](size_t n) {
        return HostPool::Allocation(new uint8_t[n], std::default_delete<uint8_t[]>());
    };
    if (!s.submit) s.submit = [](const std::vector<Copy> &copies, bool reload, const std::string &backend) -> Completion {
        if (backend == "kernel") throw std::runtime_error("HiCache kernel requires CUDA");
        for (auto &copy : copies) {
            if (copy.gpu >= 0) throw std::runtime_error("HiCache device requires CUDA");
            std::memcpy(reload ? copy.device : copy.host, reload ? copy.host : copy.device, copy.bytes);
        }
        return [](bool){ return true; };
    };
#endif
}

Cache::~Cache() {
    try { Clear(); } catch (...) {}
}

std::shared_ptr<Request> Cache::Begin() {
    auto request = std::make_shared<Request>();
    std::lock_guard<std::mutex> lock(state->mutex);
    request->id = ++state->serial;
    request->owner = shared_from_this();
    state->active.insert(request->id);
    return request;
}

void Cache::End(Request &request) {
    auto &s = *state;
    std::lock_guard<std::mutex> lock(s.mutex);
    s.active.erase(request.id);
    if (request.reused.empty()) return;
    std::vector<std::pair<size_t, State::Entry*>> touched;
    for (auto &item : s.entries) {
        if (request.reused.count(item.second.id)) {
            item.second.readers.erase(request.id);
            touched.emplace_back(item.first.end, &item.second);
        }
    }
    std::sort(touched.rbegin(), touched.rend());
    for (auto &item : touched) {
        item.second->frequent = config.evictionPolicy == "arc";
        item.second->used = ++s.serial;
    }
}

bool Cache::Eligible(const Key &key, size_t prompt, const std::shared_ptr<Request> &request) {
    if (!config.enabled || !config.processBytes || !request ||
        (config.writeScope == "prompt" && key.end > prompt)) return false;
    if (config.writePolicy != "write_through_selective") return true;
    auto &s = *state;
    std::lock_guard<std::mutex> lock(s.mutex);
    if (s.entries.count(key)) return true;
    auto it = s.first.find(key);
    if (it != s.first.end()) return it->second != request->id;
    if (s.first.size() >= std::max<size_t>(4096, s.capacity)) s.first.erase(s.first.begin());
    s.first.emplace(key, request->id);
    return false;
}

std::shared_ptr<Fence> Cache::Save(const Key &key, std::vector<Part> parts, const std::shared_ptr<Request> &request) {
    auto &s = *state;
    std::lock_guard<std::mutex> lock(s.mutex);
    s.Poll(false);
    auto it = s.entries.find(key);
    if (it != s.entries.end() && !it->second.pending && it->second.creator != request->id) {
        request->reused.insert(it->second.id);
        if (config.evictionPolicy == "arc") it->second.readers.insert(request->id);
    }
    const bool deferred = config.writePolicy == "write_back";
    State::Job job{key, std::move(parts), request->id, request->adjusted};
    std::weak_ptr<Cache> weak = shared_from_this();
    auto fence = std::make_shared<Fence>([weak, job, deferred, epoch = s.epoch]() {
        if (auto cache = weak.lock()) cache->state->Retire(job, deferred, epoch);
    });
    if (it == s.entries.end() && !deferred &&
        std::none_of(s.normal.begin(), s.normal.end(), [&](const State::Job &old){ return old.key == key; })) {
        if (s.normal.size() >= queueCapacity - 1) s.Dispatch();
        s.normal.push_back(std::move(job));
    }
    return fence;
}

void Cache::Flush() {
    std::lock_guard<std::mutex> lock(state->mutex);
    while (!state->normal.empty() || !state->urgent.empty()) state->Dispatch();
    state->Poll(false);
}

void Cache::Drain() {
    Flush();
    std::lock_guard<std::mutex> lock(state->mutex);
    state->Poll(true);
}

Hit Cache::Lookup(const Key &key) {
    auto &s = *state;
    std::lock_guard<std::mutex> lock(s.mutex);
    s.Poll(false);
    auto it = s.entries.find(key);
    if (it == s.entries.end() || it->second.pending) return {};
    auto &entry = it->second;
    return {entry.slot, entry.sizes, entry.id, entry.layout};
}

/**
 * 磁盘回载中转与 CPU 驻留副本共享主机上限。已使用或仍在传输的槽位不允许淘汰。
 * @param sizes 一份完整页或状态的各层分量字节数，顺序与后续设备回载一致。
 * @return 临时槽位。无预算或分配失败返回空，调用方可缩短命中位置。
 */
std::shared_ptr<HostPool::Slot> Cache::Stage(const std::vector<size_t> &sizes) {
    auto &s = *state;
    if (!s.budget || sizes.empty()) return {};
    uint64_t bytes = 0;
    for (auto size : sizes) {
        if (!size || size > config.processBytes - bytes) return {};
        bytes += size;
    }

    std::lock_guard<std::mutex> lock(s.mutex);
    s.Poll(false);
    std::vector<std::pair<std::vector<size_t>, std::shared_ptr<HostPool::Slot>>> free;
    if (!s.MakeRoom(bytes, free)) return {};
    for (auto &entry : free)
        if (entry.first == sizes) return std::move(entry.second);
    free.clear();

    try {
        auto pool = HostPool::Create(s.budget, sizes, 1, s.allocate);
        return pool ? pool->Acquire() : nullptr;
    } catch (const std::bad_alloc &) {
        return {};
    }
}

void Cache::Attach(const Key &key, std::shared_ptr<void> layout) {
    if (!key.snapshot || !layout) return;
    std::lock_guard<std::mutex> lock(state->mutex);
    auto it = state->entries.find(key);
    if (it != state->entries.end() && !it->second.pending)
        it->second.layout = std::move(layout);
}

void Cache::Used(const Hit &hit, const std::shared_ptr<Request> &request) {
    auto &s = *state;
    std::lock_guard<std::mutex> lock(s.mutex);
    for (auto &entry : s.entries) {
        if (entry.second.id != hit.serial) continue;
        if (!entry.second.loaded) {
            for (auto bytes : entry.second.sizes) s.Count("unique_reused_bytes", bytes);
            entry.second.loaded = true;
        }
        if (entry.second.creator != request->id) {
            request->reused.insert(hit.serial);
            if (config.evictionPolicy == "arc") entry.second.readers.insert(request->id);
        }
        break;
    }
}

Completion Cache::Load(std::vector<Copy> copies, bool shareReadOnly, const std::function<bool()> &cancelled) {
    if (copies.empty()) throw std::invalid_argument("empty HiCache reload");
    std::vector<Completion> batches;
    size_t begin = 0;
    for (size_t i = 0; i < copies.size();) {
        uint64_t total = 0;
        begin = i;
        do {
            auto &copy = copies[i];
            if (!copy.host || !copy.device || !copy.bytes)
                throw std::invalid_argument("invalid HiCache reload component");
            if (i > begin && (copy.bytes > maxBatchBytes || total > maxBatchBytes - copy.bytes)) break;
            total += copy.bytes;
            ++i;
        } while (i < copies.size() && i - begin < maxBatchItems);
        if (cancelled && cancelled()) {
            for (auto &batch : batches) batch(true);
            return {};
        }
        if (!begin && i == copies.size()) return QueueRead(std::move(copies), shareReadOnly);
        batches.push_back(QueueRead(std::vector<Copy>(copies.begin() + begin, copies.begin() + i), shareReadOnly));
    }

    // 层内某批失败时，其他批次仍须排空；每批只重试本批尚未确认成功的区段。
    return [batches = std::move(batches)](bool wait) {
        std::exception_ptr failure;
        bool complete = true;
        for (auto &batch : batches) {
            try { if (!batch(wait)) complete = false; }
            catch (...) { failure = std::current_exception(); }
        }
        if (failure) std::rethrow_exception(failure);
        return complete;
    };
}

Completion Cache::QueueRead(std::vector<Copy> copies, bool shareReadOnly) {
    std::lock_guard<std::mutex> lock(state->readLock);
    auto &queue = state->readsInFlight;
    for (auto it = queue.begin(); it != queue.end();) {
        auto task = it->lock();
        if (!task || task->done.load()) {
            it = queue.erase(it);
            continue;
        }
        if (shareReadOnly && task->Match(copies)) {
            Count("shared_reloads");
            return [task](bool wait) { return task->Wait(wait); };
        }
        ++it;
    }
    // 调用方按依赖层从近到远入队。达到上限先等待最早的提交，避免向设备无限发射。
    if (queue.size() >= queueCapacity) {
        if (auto first = queue.front().lock()) {
            try { first->Wait(true); } catch (...) {
                // 失败由原任务的等待方处理，不把错误传播给另一请求。
            }
        }
        queue.pop_front();
    }
    auto task = std::make_shared<State::Read>();
    task->copies = copies;
    task->share = shareReadOnly;
    task->finish = StartRead(std::move(copies));
    queue.push_back(task);
    return [task](bool wait) { return task->Wait(wait); };
}

Completion Cache::StartRead(std::vector<Copy> copies) {
    auto cache = shared_from_this();
    uint64_t bytes = 0;
    for (auto &copy : copies) bytes += copy.bytes;
    {
        std::lock_guard<std::mutex> lock(state->mutex);
        if (!state->cost.pending) {
            state->readBegin = Clock::now();
            state->readBytes = 0;
            state->readFailed = false;
        }
        state->readBytes += bytes;
        state->cost.pending += bytes;
    }

    try {
        Completion pending;
        bool retried = false;
        try {
            pending = state->submit(copies, true, config.ioBackend);
        } catch (...) {
            retried = true;
            Count("reload_retries");
            pending = state->submit(copies, true, config.ioBackend);
        }

        return [cache, pending = std::move(pending), copies = std::move(copies), bytes, retried,
                finished = false, failure = std::exception_ptr{}](bool wait) mutable {
            if (failure) std::rethrow_exception(failure);
            if (finished) return true;
            auto &s = *cache->state;
            try {
                try {
                    if (!pending(wait)) return false;
                } catch (...) {
                    if (retried) throw;
                    retried = true;
                    pending = {};
                    cache->Count("reload_retries");
                    pending = s.submit(copies, true, cache->config.ioBackend);
                    if (!pending(wait)) return false;
                }
            } catch (...) {
                pending = {};
                failure = std::current_exception();
                finished = true;
                std::lock_guard<std::mutex> lock(s.mutex);
                s.FinishRead(bytes, false);
                s.Count("reload_failures");
                throw;
            }

            finished = true;
            std::lock_guard<std::mutex> lock(s.mutex);
            s.FinishRead(bytes, true);
            s.Count("reload_bytes", bytes);
            s.Count("reload_batches");
            return true;
        };
    } catch (...) {
        // 提交或构造完成回调失败，后续没有等待者接管在途计数。
        std::lock_guard<std::mutex> lock(state->mutex);
        state->FinishRead(bytes, false);
        state->Count("reload_failures");
        throw;
    }
}

uint64_t Cache::Generation() {
    std::lock_guard<std::mutex> lock(state->mutex);
    return state->epoch;
}

void Cache::Clear() {
    auto &s = *state;
    std::lock_guard<std::mutex> lock(s.mutex);
    ++s.epoch;
    s.normal.clear();
    s.urgent.clear();
    std::exception_ptr failure;
    try { s.Poll(true); } catch (...) { failure = std::current_exception(); }
    s.entries.clear();
    s.first.clear();
    s.b1.clear();
    s.b2.clear();
    s.capacity = 0;
    s.target = 0;
    s.fairness = {};
    if (failure) std::rethrow_exception(failure);
}

void Cache::Observe(size_t tokens, double ms) {
    if (tokens <= 1 || !(ms > 0) || !std::isfinite(ms)) return;
    const double rate = tokens / ms;
    if (!std::isfinite(rate)) return;
    std::lock_guard<std::mutex> lock(state->mutex);
    auto &cost = state->cost;
    cost.tokensPerMs = state->samples++ ? cost.tokensPerMs * .8 + rate * .2 : rate;
}

Cost Cache::Estimate() {
    std::lock_guard<std::mutex> lock(state->mutex);
    return state->samples >= 5 && state->reads >= 5 ? state->cost : Cost{};
}

void Cache::QueueDepth(size_t active, size_t waiting) {
    if (!config.metrics) return;
    std::lock_guard<std::mutex> lock(state->mutex);
    state->counters["active_requests"] = active;
    state->counters["queued_requests"] = waiting;
}

void Cache::Count(const std::string &name, uint64_t amount) {
    if (!config.metrics) return;
    std::lock_guard<std::mutex> lock(state->mutex);
    state->Count(name, amount);
}

std::map<std::string, uint64_t> Cache::Stats() {
    std::lock_guard<std::mutex> lock(state->mutex);
    if (!config.metrics) return {};
    state->Poll(false);
    auto result = state->counters;
    result["reload_samples"] = state->reads;
    result["prefill_samples"] = state->samples;
    result["capacity_bytes"] = config.processBytes;
    result["used_bytes"] = state->budget ? state->budget->Used() : 0;
    result["objects"] = state->entries.size();
    result["arc_b1"] = state->b1.size();
    result["arc_b2"] = state->b2.size();
    return result;
}

} // namespace hicache
} // namespace weaveinfer

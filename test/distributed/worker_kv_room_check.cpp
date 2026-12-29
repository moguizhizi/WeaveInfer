#include "distributed/kv_page_demand.h"
#include "distributed/worker_host_prefix.h"
#include "distributed/worker_prefix.h"
#include "distributed/worker_page_room.h"
#include "hicache_store.h"
#include <iostream>
#include <string>

namespace {
using namespace weaveinfer;
using Cache = distributed::WorkerPrefixCache<int>;

/** 从真实页池领取一组活动引用，不分配设备张量。 */
std::vector<int> Take(PagedCacheManager &pool, int count) {
    std::vector<int> pages;
    while (count-- > 0) pages.push_back(pool.GetUnusedPageIndex(true));
    return pages;
}

/** 登记一条独立路径并归还全部活动引用。 */
std::vector<int> Seed(PagedCacheManager &pool, int count, int token = 7) {
    auto ids = Take(pool, count);
    pool.Record(std::vector<int>(count, token), ids);
    pool.ReleasePageIndices(ids);
    return ids;
}

/**
 * 以实际主机目录和两个物理池验证回载分配，不发送设备传输。
 * @param mode 初始有 6 个缓存页和 2 个空闲页，按场景保护不同的驻留段或传输页。
 * @param direct 为真时验证 MoE 的页号表，其他情况验证张量描述符。
 * @return 选中长度、保留长度、回载页、最小输入长度、准入结果、各池实际淘汰数及持有页数。
 */
std::vector<size_t> ReloadRoom(const std::string &mode, bool direct = false) {
    constexpr int page = 128;
    PagedCacheManager k, v;
    std::vector<int> ids;
    for (auto *pool : {&k, &v}) {
        pool->type = PagedCacheManager::PAGED_CACHE_MANAGER_TYPE_KV_CACHE;
        pool->pageLen = page;
        pool->dims = {8, page, 1, 1};
        pool->SetMaxPages(8);
        auto local = Take(*pool, 6);
        if (!ids.empty() && ids != local) throw std::runtime_error("different seed page order");
        ids = local;
        pool->Record(std::vector<int>(6 * page, 7), local);
        pool->ReleasePageIndices(local);
    }

    auto fence = std::make_shared<hicache::Fence>([] { throw std::runtime_error("waited on protected page"); });
    size_t count = 5, kept = 2, capacity = 8;
    uint32_t minimum = 1;
    if (mode == "all") {
        count = 4;
        kept = 0;
    } else if (mode == "state" || mode == "state_short") {
        count = kept;
        if (mode == "state_short") minimum = 6 * page + 1;
    } else if (mode == "exact" || mode == "cross") {
        count = 7;
        minimum = mode == "exact" ? page : page + 1;
    } else if (mode == "short") {
        count = 8;
    } else if (mode == "two") {
        count = 6;
        minimum = page + 1;
    } else if (mode == "key_busy" || mode == "value_busy") {
        count = 4;
        (mode == "key_busy" ? k : v).transfers[ids.back()] = fence;
    } else if (mode == "free_busy") {
        for (auto *pool : {&k, &v}) pool->transfers[pool->freePages.back()] = fence;
    } else if (mode == "logical") {
        capacity = 5;
    } else if (mode == "immediate") {
        count = 4;
    } else if (mode != "partial") {
        throw std::invalid_argument("unknown host reload scenario");
    }

    hicache::Config config;
    config.enabled = true;
    config.processBytes = 64;
    auto store = std::make_shared<hicache::Cache>(hicache::Runtime(config), [](size_t bytes) {
        return std::shared_ptr<uint8_t>(new uint8_t[bytes], std::default_delete<uint8_t[]>());
    });
    distributed::WorkerHostPrefix host(store, {&k, &v}, page);
    distributed::WorkerHostPrefix::Plan plan;
    plan.resident.assign(ids.begin(), ids.begin() + kept);
    plan.snapshots.resize(count);
    plan.pages.resize(count);
    plan.snapshots.back().slot = store->Stage({1});
    for (size_t i = kept; i < count; ++i) {
        plan.pages[i].slot = store->Stage({1});
        if (!plan.pages[i].slot) throw std::runtime_error("missing host page source");
    }

    Cache index({&k, &v}, page, 4, 4);
    Data key, value;
    size_t calls = 0;
    std::vector<std::vector<int>> maps(2);
    const auto prepare = [&](size_t reload) {
        if (++calls != 1 || reload != count - kept) throw std::runtime_error("incorrect reload demand");
        for (size_t i = 0; i < kept; ++i)
            if (k.pageRefCount.at(ids[i]) != 1 || v.pageRefCount.at(ids[i]) != 1)
                throw std::runtime_error("unprotected prefix");
        return index.PrepareReload(reload, minimum, capacity);
    };
    const bool ok = direct ? host.ClaimPages(plan, count, maps, prepare)
                           : host.Claim(plan, count, {&key, &value}, prepare);
    const auto &claimed = direct ? maps.front() : key.pageIndex;
    const auto &other = direct ? maps.back() : value.pageIndex;
    if (!calls || claimed != other || claimed.size() != (ok ? count : 0) ||
        (ok && !std::equal(plan.resident.begin(), plan.resident.end(), claimed.begin())))
        throw std::runtime_error("inconsistent host reload ownership");
    const auto held = claimed.size();
    for (auto *pool : {&k, &v}) {
        std::vector<int> owners(8);
        for (int id : claimed)
            if (++owners.at(id) != 1) throw std::runtime_error("duplicate reload page");
        if (pool->pageRefCount != owners) throw std::runtime_error("wrong reload page ownership");
    }
    for (int id : claimed)
        if (k.transfers.count(id) || v.transfers.count(id)) throw std::runtime_error("claimed protected page");

    if (!ok && !direct) {
        for (auto *target : {&key, &value}) {
            if (target->isPagedKVCache || target->pagedKVCacheData || !target->pageIndex.empty() ||
                target->lastPageLen || !target->dims.empty() || !target->strides.empty() ||
                !target->expansionDims.empty() || target->cudaData)
                throw std::runtime_error("declined reload left a bound descriptor");
        }

        // 首次回载 5 页后无法追加 129 个 Token，改在驻留段末尾恢复，复用原描述符和追加预算。
        if (mode == "cross") {
            plan.snapshots.at(kept - 1).slot = store->Stage({1});
            const bool retried = host.Claim(plan, kept, {&key, &value}, [&](size_t reload) {
                return !reload && index.PrepareReload(reload, minimum, capacity);
            });
            if (!retried || !key.isPagedKVCache || !value.isPagedKVCache ||
                key.pagedKVCacheData != &k || value.pagedKVCacheData != &v ||
                key.pageIndex != plan.resident || value.pageIndex != plan.resident ||
                key.lastPageLen != page || value.lastPageLen != page)
                throw std::runtime_error("failed to retry with a shorter resident prefix");
            for (int id : plan.resident)
                if (k.pageRefCount.at(id) != 1 || v.pageRefCount.at(id) != 1)
                    throw std::runtime_error("incorrect retry reference count");
        }
    }

    if (direct) {
        k.ReleasePageIndices(maps.front());
        v.ReleasePageIndices(maps.back());
    } else {
        for (auto *target : {&key, &value}) ReleasePagedCacheReferences(*target, true);
    }
    for (auto *pool : {&k, &v}) {
        if (std::any_of(pool->pageRefCount.begin(), pool->pageRefCount.end(), [](int refs) { return refs != 0; }))
            throw std::runtime_error("leaked host reload reference");
        pool->transfers.clear();
    }
    return {count, kept, count - kept, minimum, size_t(ok), size_t(k.evictedPages), size_t(v.evictedPages), held};
}

/**
 * 对照本卡新增页数和各必需池的分配顺序，独占模式不能从另一层借页。
 * @param mode 对应独立的尾页、前缀、分层回载或物理池预检用例。
 * @return 增量或按逻辑层 K、V 排列的实际空闲页数，交由外部核对。
 */
std::vector<size_t> Demand(const std::string &mode) {
    const distributed::ResidentKVLimit limit{64, 128};
    if (mode == "tail_exact" || mode == "tail_cross" || mode == "tail_two") {
        const uint32_t count = mode == "tail_exact" ? 84 : mode == "tail_cross" ? 85 : 213;
        return {size_t(limit.Required(300)), size_t(limit.Additional(300, count))};
    }
    if (mode == "max_position")
        return {size_t(limit.Additional(UINT32_MAX, 2))};
    if (mode == "partial_shared" || mode == "missing_tail" || mode == "private_tail") {
        const bool valid = limit.Matches(300, mode == "missing_tail" ? 2 : 3, mode == "partial_shared" ? 3 : 2);
        return {size_t(valid)};
    }
    if (mode == "resident" || mode == "reload" || mode == "partial" || mode == "shorter") {
        distributed::WorkerHostPrefix::Plan plan;
        plan.resident.resize(mode == "resident" ? 32 : mode == "reload" ? 0 : mode == "partial" ? 12 : 40);
        const size_t targets = plan.ReloadPages(32);
        const size_t appended = limit.Additional(4096, 2048);
        if (!limit.Matches(4096, 32, 32)) throw std::logic_error("rejected complete shared pages");
        return {targets, appended, targets + appended, size_t(limit.Required(8192))};
    }

    PagedCacheManager k0, v0, k1, v1;
    std::vector<PagedCacheManager *> pools{&k0, &v0, &k1, &v1};
    for (auto *pool : pools) {
        pool->type = PagedCacheManager::PAGED_CACHE_MANAGER_TYPE_KV_CACHE;
        pool->pageLen = 128;
        pool->SetMaxPages(4);
        Take(*pool, 2);
    }
    const size_t needed = limit.Additional(128, 1) + limit.Additional(128, 1);
    if (mode == "short_v") {
        Take(v1, 1);
    } else if (mode == "order") {
        std::swap(k1.freePages.front(), k1.freePages.back());
    } else if (mode == "in_use") {
        v1.pageRefCount.at(v1.freePages.back()) = 1;
    } else if (mode == "transfer") {
        v1.transfers[v1.freePages.back()] = std::make_shared<hicache::Fence>([] {
            throw std::runtime_error("unexpected transfer wait");
        });
    } else if (mode != "pair") {
        throw std::invalid_argument("unknown KV demand case");
    }

    bool ready;
    try {
        ready = distributed::WorkerFreePages(pools, needed);
    } catch (const std::runtime_error &error) {
        const std::string why(error.what());
        if ((mode == "order" && why == "inconsistent worker free page order") ||
            (mode == "in_use" && why == "unsafe worker free page"))
            return {needed, 2, k0.freePages.size(), v0.freePages.size(), k1.freePages.size(), v1.freePages.size()};
        throw;
    }
    if (ready) {
        const auto ids = Take(k0, int(needed));
        for (auto *pool : {&v0, &k1, &v1})
            if (Take(*pool, int(needed)) != ids) throw std::runtime_error("unexpected KV page order");
    }
    return {needed, size_t(ready), k0.freePages.size(), v0.freePages.size(), k1.freePages.size(), v1.freePages.size()};
}

/**
 * 两个全注意力层使用独立 K、V 页表，最后一个池的空闲顺序与其他池不同。
 * @param mode 试算需求、单池缺额、传输保护或独占页归属错误。
 * @return 追加需求、预检结论、各池剩余页数、各池实际领取的页号，失败时不得有领取记录。
 */
std::vector<size_t> Independent(const std::string &mode) {
    std::vector<std::unique_ptr<PagedCacheManager>> pools;
    for (int capacity : {5, 4, 6, 4}) {
        auto &pool = *pools.emplace_back(std::make_unique<PagedCacheManager>());
        pool.type = PagedCacheManager::PAGED_CACHE_MANAGER_TYPE_KV_CACHE;
        pool.pageLen = 128;
        pool.SetMaxPages(capacity);
        Take(pool, 2);
    }
    auto &last = *pools.back();
    std::swap(last.freePages.front(), last.freePages.back());
    const distributed::ResidentKVLimit unit{4, 128};
    const auto needed = unit.Additional(mode == "tail" ? 127 : 128, 1) +
                        unit.Additional(mode == "one" || mode == "tail" ? 127 : 128, 1);
    std::string failure;
    if (mode == "short_v") Take(last, 1);
    else if (mode == "short_k") Take(*pools[2], 3);
    else if (mode == "transfer" || mode == "external" || mode == "tail") {
        auto &held = mode == "external" ? *pools.front() : last;
        held.transfers[held.freePages.front()] = std::make_shared<hicache::Fence>([] {
            throw std::runtime_error("unexpected transfer wait");
        });
    } else if (mode == "inventory") {
        last.freePagesSet.erase(last.freePages.front());
        failure = "inconsistent independent KV inventory";
    } else if (mode == "width") {
        last.pageLen = 64;
        failure = "invalid independent KV page size";
    } else if (mode == "duplicate") {
        last.freePages.front() = last.freePages.back();
        failure = "duplicate worker free page";
    } else if (mode != "pair" && mode != "one") {
        auto &page = last.freePages.front();
        if (mode == "active") last.pageRefCount.at(page) = 1;
        else if (mode == "prefix") last.triePagesSet.insert(page);
        else if (mode == "stale") {
            last.freePagesSet.erase(page);
            last.freePagesSet.insert(3);
        } else if (mode == "negative") page = -1;
        else if (mode == "outside") page = last.maxPages;
        else throw std::invalid_argument("unknown private pool scenario");
        failure = "unsafe worker free page";
    }

    std::vector<std::vector<int>> before;
    for (const auto &pool : pools) before.push_back(pool->freePages);
    size_t verdict;
    try {
        verdict = distributed::WorkerIndependentPages(pools, 128, needed);
        if (!failure.empty()) throw std::logic_error("missed corrupt page");
    } catch (const std::exception &error) {
        if (failure.empty() || failure != error.what()) throw;
        verdict = 2;
    }
    std::vector<size_t> result{size_t(needed), verdict};
    std::vector<int> ids;
    for (size_t i = 0; i < pools.size(); ++i) {
        auto &pool = *pools[i];
        if (before[i] != pool.freePages) throw std::runtime_error("changed stack during preflight");
        if (verdict == 1) {
            auto taken = Take(pool, int(needed));
            if (!std::equal(taken.begin(), taken.end(), before[i].rbegin()))
                throw std::runtime_error("unexpected independent page order");
            ids.insert(ids.end(), taken.begin(), taken.end());
        }
        result.push_back(pool.freePages.size());
    }
    result.insert(result.end(), ids.begin(), ids.end());
    return result;
}

/** 检查容量统计、试算和实际领页顺序。返回各阶段的物理页计数供外部独立比对。 */
std::vector<size_t> Observe(const std::string &mode) {
    PagedCacheManager k, v;
    const int capacity = mode == "capacity" ? 1000 : 23;
    for (auto *pool : {&k, &v}) {
        pool->type = PagedCacheManager::PAGED_CACHE_MANAGER_TYPE_KV_CACHE;
        pool->pageLen = 1;
        pool->SetMaxPages(capacity);
    }
    auto fence = std::make_shared<hicache::Fence>([] { throw std::runtime_error("retired a protected page"); });
    Cache cache({&k, &v}, 1, 4, 4);
    if (mode == "claim_pages") {
        // 原请求发布三页。另两个请求共享，先归还原请求，再清空索引并逐个解除引用。
        auto ids = Take(k, 3);
        if (Take(v, 3) != ids ||
            !cache.Publish(1, {7, 8, 9}, ids, [] { return std::make_unique<int>(3); }))
            throw std::runtime_error("cannot publish test prefix");
        std::vector<std::vector<int>> a(2), b(2);
        const auto &entry = cache.Entries().front();
        if (!cache.ClaimPages(entry, a) || !cache.ClaimPages(entry, b) || a != b || a[0] != ids || a[1] != ids)
            throw std::runtime_error("prefix maps differ");

        for (auto *pool : {&k, &v}) pool->ReleasePageIndices(ids);
        std::vector<size_t> result{cache.PageRoom(capacity).second, cache.Clear()};
        for (int remaining : {2, 1, 0}) {
            for (auto *pool : {&k, &v})
                for (int page : ids)
                    if (pool->pageRefCount.at(page) != remaining) throw std::runtime_error("wrong page reference");
            result.push_back(cache.PageRoom(capacity).second);
            if (!remaining) break;
            auto &owner = remaining == 2 ? a : b;
            k.ReleasePageIndices(owner[0]);
            v.ReleasePageIndices(owner[1]);
        }
        return result;
    }
    if (mode == "two_limits" || mode == "logical_limit") {
        // K 剩 3 空闲加 20 可回收，V 余 7 空闲但已有 16 张活动页。
        Seed(k, 20);
        Take(v, 16);
        const auto room = cache.PageRoom(mode == "logical_limit" ? 20 : 23);
        return {room.first, room.second, k.evictedPages, v.evictedPages};
    }
    if (mode == "capacity") {
        Take(k, 600);
        const auto cached = Seed(k, 200);
        for (int page = 150; page < 200; ++page) k.transfers[page] = fence;
        const auto before = k.PlanWorkerAppend(0);
        for (int i = 0; i < 30; ++i) k.transfers[cached[i]] = fence;
        const auto pending = k.PlanWorkerAppend(321);
        for (int i = 0; i < 30; ++i) k.transfers.erase(cached[i]);

        const auto plan = k.PlanWorkerAppend(180);
        k.ConfirmWorkerAppend(plan);
        const auto after = k.PlanWorkerAppend(0);
        if (Take(k, 180) != plan.order || k.transfers.size() != 50)
            throw std::runtime_error("incorrect free stack or lost protection");
        return {before.immediate, before.reclaimable, pending.immediate, pending.reclaimable,
                pending.order.size(), after.immediate, after.reclaimable, k.evictedPages};
    }
    if (mode == "ready" || mode == "mismatch" || mode == "duplicate") {
        if (mode == "mismatch") std::swap(v.freePages.back(), v.freePages.front());
        if (mode == "duplicate") k.freePages.back() = k.freePages[21];
        bool refused = false;
        try { cache.PrepareAppend(2); }
        catch (const std::runtime_error &) { refused = true; }
        if (!refused && Take(k, 2) != Take(v, 2)) throw std::runtime_error("mismatched free pages");
        return {size_t(refused), k.freePages.size(), v.freePages.size()};
    }
    if (mode == "lru") {
        auto a = Seed(k, 1, 1);
        auto b = Seed(k, 1, 2);
        k.Pick(a);
        k.ReleasePageIndices(a);
        const auto plan = k.PlanWorkerAppend(22);
        k.ConfirmWorkerAppend(plan);
        if (Take(k, 22).back() != b.front() || !k.triePagesSet.count(a.front()))
            throw std::runtime_error("newer page evicted first");
        return {plan.immediate, plan.reclaimable, k.evictedPages};
    }
    if (mode == "local") {
        std::vector<size_t> reclaimed;
        for (int free : {4, 3, 6, 2}) {
            for (auto *pool : {&k, &v}) {
                pool->SetMaxPages(capacity);
                Seed(*pool, capacity - free);
            }
            if (!cache.PrepareAppend(4) || Take(k, 4) != Take(v, 4) || k.evictedPages != v.evictedPages)
                throw std::runtime_error("local pool mismatch");
            reclaimed.push_back(k.evictedPages);
        }
        return reclaimed;
    }

    auto ids = Take(k, 20);
    if (Take(v, 20) != ids || !cache.Publish(1, std::vector<int>(20, 5), ids, [] { return std::make_unique<int>(7); }))
        throw std::runtime_error("prefix setup failed");
    for (auto *pool : {&k, &v}) pool->ReleasePageIndices(ids);
    std::vector<int> last{ids.back()};
    if (mode == "stale") {
        const auto plan = k.PlanWorkerAppend(4);
        k.Pick(last);
        bool refused = false;
        try { k.ConfirmWorkerAppend(plan); }
        catch (const std::runtime_error &) { refused = true; }
        return {size_t(refused), k.evictedPages, k.PlanWorkerAppend(0).reclaimable, size_t(k.pageRefCount.at(last[0]))};
    }
    if (mode == "room_transfer" || mode == "room_child" || mode == "room_ready") {
        if (mode == "room_transfer") {
            v.transfers[ids.back()] = fence;
            k.transfers[k.freePages.back()] = fence;
        } else if (mode == "room_child") {
            v.Pick(last);
        }
        const auto result = cache.PageRoom(capacity);
        for (auto *pool : {&k, &v}) {
            const auto snapshot = pool->WorkerPageRoom(capacity);
            const auto plan = pool->PlanWorkerAppend(0);
            if (snapshot.immediate != plan.immediate || snapshot.reclaimable != plan.reclaimable ||
                !snapshot.order.empty()) throw std::runtime_error("page room disagrees with append plan");
        }
        return {result.first, result.second, k.evictedPages, v.evictedPages};
    }
    if (mode == "protected") v.transfers[ids.back()] = fence;
    else if (mode == "shared") {
        v.Pick(last);
        v.Pick(last);
        v.ReleasePageIndices(last);
    } else if (mode == "bad_version") {
        ++v.pageTimestamp[ids.back()];
        bool refused = false;
        try { cache.PrepareAppend(4); }
        catch (const std::runtime_error &) { refused = true; }
        return {size_t(refused), k.evictedPages, v.evictedPages};
    } else if (mode != "minimal" && mode != "tail") throw std::invalid_argument("unknown case");

    const auto count = mode == "tail" ? 0 : 4;
    const bool accepted = cache.PrepareAppend(count);
    const auto available = k.PlanWorkerAppend(0);
    if (accepted && Take(k, count) != Take(v, count)) throw std::runtime_error("different K/V append order");
    return {size_t(accepted), available.immediate, available.reclaimable, k.evictedPages,
            v.evictedPages, cache.Entries().size(), v.PlanWorkerAppend(0).reclaimable};
}
} // namespace

/** 每个进程只检查一种情况。输出由启动器和预期逐项比对。 */
int main(int argc, char **argv) {
    if (argc != 2) return 2;
    try {
        const std::string name(argv[1]);
        const auto counts = name.rfind("independent_", 0) == 0 ? Independent(name.substr(12)) :
                            name.rfind("moe_reload_", 0) == 0 ? ReloadRoom(name.substr(11), true) :
                            name.rfind("reload_", 0) == 0 ? ReloadRoom(name.substr(7)) :
                            name.rfind("demand_", 0) == 0 ? Demand(name.substr(7)) : Observe(name);
        std::cout << R"({"backend":"worker/host","status":"PASS","scenario":")" << argv[1] << R"(","pages":[)";
        for (size_t i = 0; i < counts.size(); ++i) std::cout << (i ? "," : "") << counts[i];
        std::cout << "]}" << std::endl;
        return 0;
    } catch (const std::exception &error) {
        std::cerr << argv[1] << ": " << error.what() << std::endl;
        return 1;
    }
}

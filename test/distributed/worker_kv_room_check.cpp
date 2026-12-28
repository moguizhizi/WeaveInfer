#include "distributed/kv_page_demand.h"
#include "distributed/worker_host_prefix.h"
#include "distributed/worker_prefix.h"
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
        const auto counts = name.rfind("demand_", 0) == 0 ? Demand(name.substr(7)) : Observe(name);
        std::cout << R"({"backend":"worker/host","status":"PASS","scenario":")" << argv[1] << R"(","pages":[)";
        for (size_t i = 0; i < counts.size(); ++i) std::cout << (i ? "," : "") << counts[i];
        std::cout << "]}" << std::endl;
        return 0;
    } catch (const std::exception &error) {
        std::cerr << argv[1] << ": " << error.what() << std::endl;
        return 1;
    }
}

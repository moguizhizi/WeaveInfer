#pragma once

#include "fastllm.h"

#include <algorithm>
#include <cstdint>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <vector>

namespace weaveinfer::distributed {

/**
 * 在持有本池页表锁时核对即将从空闲栈取出的独占页。传输保护另按领取方式检查。
 * @param pool 本卡当前的 K 或 V 页池，调用期间禁止更换页表。
 * @param page 必须是未被请求或前缀索引持有的物理页号。
 */
inline void CheckWorkerFreePage(const PagedCacheManager &pool, int page) {
    if (page < 0 || page >= pool.maxPages || pool.pageRefCount.at(page) ||
        !pool.freePagesSet.count(page) || pool.triePagesSet.count(page) || pool.pageToTrieNode.count(page))
        throw std::runtime_error("unsafe worker free page");
}

/**
 * 预检具有独立页表的本卡各层 K、V 池。各池可以有不同容量和领页顺序。
 *
 * Worker 执行线程独占本批次，逐池查看实际要取的栈顶区间，不领取、不等待传输、
 * 不调用前缀淘汰。全部通过后调用方按原池序领取。零增量不需要访问任何新页。
 * @param pools 由本卡执行器持有的独立物理池，每层按 K、V 配对。
 * @param pageTokens 每页容纳的 Token 数。各池页长必须与本批次的计费单位一致。
 * @param count 逐请求独立取整后合计的本轮增量，每个必需池均须满足。
 * @return 任一池不足或目标页仍有在途传输时为假。页号、归属或布局异常时抛出异常。
 */
inline bool WorkerIndependentPages(const std::vector<std::unique_ptr<PagedCacheManager>> &pools,
                                   uint32_t pageTokens, uint64_t count) {
    if (!count) return true;
    if (pools.empty() || pools.size() % 2 || !pageTokens)
        throw std::logic_error("missing independent KV pools");

    std::vector<int> selected;
    for (const auto &pool : pools) {
        if (!pool || pool->pageLen <= 0 || uint32_t(pool->pageLen) != pageTokens)
            throw std::logic_error("invalid independent KV page size");
        std::lock_guard<std::mutex> guard(pool->pageIndexLocker);
        if (pool->maxPages <= 0 || pool->freePages.size() > size_t(pool->maxPages) ||
            pool->freePages.size() != pool->freePagesSet.size() ||
            pool->pageRefCount.size() != size_t(pool->maxPages))
            throw std::runtime_error("inconsistent independent KV inventory");
        if (pool->freePages.size() < count) return false;

        const auto first = pool->freePages.rbegin();
        for (size_t i = 0; i < count; ++i) {
            const auto page = first[i];
            CheckWorkerFreePage(*pool, page);
            if (pool->transfers.count(page)) return false;
        }
        if (count == 1) continue;
        selected.assign(first, first + count);
        std::sort(selected.begin(), selected.end());
        if (std::adjacent_find(selected.begin(), selected.end()) != selected.end())
            throw std::runtime_error("duplicate worker free page");
    }
    return true;
}

} // namespace weaveinfer::distributed

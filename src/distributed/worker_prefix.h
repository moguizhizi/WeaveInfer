#pragma once

#include "fastllm.h"
#include "prefix_positions.h"
#include "worker_page_room.h"
#include <algorithm>
#include <cstdint>
#include <list>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <unordered_set>
#include <utility>
#include <vector>

namespace weaveinfer::distributed {

/**
 * 预检本卡全部必需池能否按同一页号序列直接追加。只读各池的空闲栈，不领页或触发淘汰。
 * @param pools 已在本次模型加载时逐层核实的 K、V 页池，由 Worker 串行访问。
 * @param count 同规格池逐请求取整后合计的本轮新增页数。
 * @return 存在传输保护或某个池空闲不足时返回 false，前缀路径可继续试算回收。
 *         空闲页状态或领取顺序矛盾时抛出异常。
 */
inline bool WorkerFreePages(const std::vector<PagedCacheManager *> &pools, size_t count) {
    if (!count) return true;
    if (pools.empty()) throw std::logic_error("missing worker KV pools");

    std::vector<int> order;
    for (auto *pool : pools) {
        if (!pool) throw std::logic_error("missing worker KV pool");
        std::lock_guard<std::mutex> guard(pool->pageIndexLocker);
        if (pool->freePages.size() < count || !pool->transfers.empty()) return false;
        auto first = pool->freePages.rbegin();
        if (order.empty()) {
            order.assign(first, first + count);
            if (std::unordered_set<int>(order.begin(), order.end()).size() != count)
                throw std::runtime_error("duplicate worker free page");
        } else if (!std::equal(order.begin(), order.end(), first)) {
            throw std::runtime_error("inconsistent worker free page order");
        }
        for (int page : order) CheckWorkerFreePage(*pool, page);
    }
    return true;
}

/**
 * 单个 Worker、单次模型加载持有的前缀索引。串行调用，借用同页号的各层 K/V 池。
 * 物理页由已有前缀树按使用顺序淘汰，快照仅绑定页号，不占用请求引用。
 * 模型执行器负责构造、校验和复制 State。索引只持有不可变的完整快照。
 */
template<class State>
class WorkerPrefixCache {
public:
    /** 一次已完成的发布。即使请求或缓存条目被移除，已领取的请求页仍由各自的描述符持有。 */
    struct Entry {
        std::vector<int> tokens;           ///< 从位置零开始的完整输入，只含实际写入 KV 的位置。
        std::vector<int> pages;            ///< 本卡每个池中相同的物理页号，按前缀位置排列。
        uint64_t owner;                    ///< 本次加载内不重用的上下文号，用于限制单请求保留条数和定位单条快照。
        std::unique_ptr<const State> state; ///< 所有模型特有状态的只读副本，移除条目时整体销毁。
    };

private:
    std::vector<PagedCacheManager *> pools; ///< 从加载完成到卸载前借用，按层序先 K 后 V。
    size_t pageSize;                         ///< 一页的实际 Token 数，非零。
    size_t limit;                            ///< 全卡快照上限，已计入本卡状态池预算。
    size_t perRequest;                       ///< 单个上下文允许保留的最大快照数。
    std::list<Entry> records;                ///< 最近成功发布或领取的条目排在队首。

    /** 逐池重查完整 Token 与内容版本，禁止用另一份同长前缀拼接模型状态。 */
    bool Resident(const std::vector<int> &tokens, const std::vector<int> &pages) const {
        std::vector<int> found;
        for (auto *pool : pools) {
            pool->Query(tokens, found);
            if (found != pages) return false;
        }
        return true;
    }

public:
    WorkerPrefixCache(std::vector<PagedCacheManager *> layers, size_t pageTokens,
                      size_t maxRecords, size_t maxPerRequest)
        : pools(std::move(layers)), pageSize(pageTokens), limit(maxRecords), perRequest(maxPerRequest) {
        if (pools.empty() || !pageSize || !limit || !perRequest ||
            std::any_of(pools.begin(), pools.end(), [&](auto *p) {
                return !p || p->pageLen <= 0 || size_t(p->pageLen) != pageSize;
            })) throw std::invalid_argument("invalid worker prefix cache");
    }

    /**
     * 逐池分别取立即可用量和回收后总量的最小值，两项的瓶颈可以是不同池。
     * @param limit 已确认的本卡逻辑页上限，适用于所有同规格 K/V 池。
     * @return 可直接分配页数及含安全淘汰的总页数。只估算容量，实际领页仍须逐池预检。
     */
    std::pair<uint32_t, uint32_t> PageRoom(uint64_t limit) const {
        if (!limit || limit > UINT32_MAX) throw std::runtime_error("invalid worker KV page limit");
        uint64_t ready = limit, safe = limit;
        for (auto *pool : pools) {
            const auto room = pool->WorkerPageRoom(size_t(limit));
            ready = std::min<uint64_t>(ready, room.immediate);
            safe = std::min<uint64_t>(safe, room.immediate + room.reclaimable);
        }
        return {uint32_t(ready), uint32_t(safe)};
    }

    /**
     * 在本卡首次写入前检查整批新增页。只有每个 K/V 池都能满足且领页顺序一致才兑现。
     * 仅由串行执行入口调用，已领取的前缀及已分配的尾页不计入新增页。
     * @param count 每个池需要新增的物理页数，零表示本轮不增加页。
     * @return 容量不足返回 false 且不改动任何池。布局不符或状态失效时抛出异常隔离本卡。
     */
    bool PrepareAppend(size_t count) {
        if (!count) return true;

        if (WorkerFreePages(pools, count)) return true;

        std::vector<KVAppendPlan> plans;
        plans.reserve(pools.size());
        for (auto *pool : pools) {
            plans.push_back(pool->PlanWorkerAppend(count));
            if (plans.back().order.size() != count) return false;
            if (plans.back().order != plans.front().order)
                throw std::runtime_error("inconsistent worker append order");
        }

        for (size_t i = 0; i < pools.size(); ++i) pools[i]->ConfirmWorkerAppend(plans[i]);
        Prune();
        return true;
    }

    /**
     * 驻留页已加引用后，按池复核回载和恢复后第一段输入能否共同放下。
     * 回载起点与终点都是完整页边界。只为本次缺失页实施淘汰，追加页由实际前向再领取。
     * @param reload 本卡缺少的完整 KV 页数，单独恢复模型状态时为零。
     * @param minimumTokens 自恢复位置起的最小合法后续输入长度，单位 Token。
     * @param capacity 各同规格池的物理页上限，含已由固定缓冲区持有的保留页。
     * @return 任一池无法保障两段需求时不淘汰，返回 false 由调用方解除引用并缩短恢复位置。
     */
    bool PrepareReload(size_t reload, uint32_t minimumTokens, uint64_t capacity) {
        if (!minimumTokens) throw std::logic_error("missing post-restore input");
        const auto additional = 1 + (minimumTokens - 1) / pageSize;
        const auto safe = PageRoom(capacity).second;
        if (additional > safe || reload > safe - additional) return false;
        return PrepareAppend(reload);
    }

    /** 在新页分配或重登记后撤销已失效的快照，防止相同页号后续复用造成误命中。 */
    void Prune() {
        records.remove_if([&](const Entry &row) { return !Resident(row.tokens, row.pages); });
    }

    /**
     * 只在整段前向确认后发布。先淘汰同键和超额快照，再分配新副本，避免瞬时多占一个槽。
     * @param owner 发布者在本次模型加载内的上下文号。
     * @param tokens 已计算的完整 Token 序列，长度必须对齐整页。
     * @param pages 本卡各池共用的已确认页表。
     * @param save 执行器复制并检查模型状态的回调，返回前设备复制须已完成。
     * @return 只有全部索引与快照均可用才返回 true。冲突时保留仍有活动引用的旧路径。
     */
    template<class Save>
    bool Publish(uint64_t owner, const std::vector<int> &tokens, const std::vector<int> &pages, Save save) {
        if (!owner || tokens.empty() || tokens.size() % pageSize || tokens.size() / pageSize != pages.size())
            throw std::logic_error("invalid worker prefix boundary");

        // 覆盖一条仍被其他请求引用的祖先路径可能让零引用的父页无法作为叶子回收。
        std::vector<int> found;
        for (auto *pool : pools) {
            pool->Query(tokens, found);
            std::lock_guard<std::mutex> guard(pool->pageIndexLocker);
            for (size_t i = 0; i < found.size(); ++i) {
                if (found[i] != pages[i] && pool->pageRefCount.at(found[i])) return false;
            }
        }

        records.remove_if([&](const Entry &row) { return row.tokens == tokens; });
        size_t count = 0;
        records.remove_if([&](const Entry &row) { return row.owner == owner && ++count >= perRequest; });
        if (records.size() >= limit) records.pop_back();
        auto snapshot = save();
        if (!snapshot) return false;
        for (auto *pool : pools) pool->Record(tokens, pages);
        Prune();
        if (!Resident(tokens, pages)) return false;
        records.push_front({tokens, pages, owner, std::move(snapshot)});
        return true;
    }

    /**
     * 收集不超过上限的每个可恢复位置。查找不增加页引用，调用方在下一次写页前须完成领取。
     * @tparam Pages 组内相同的最大逻辑页数。
     * @param input 本次不可变输入，至少保留最后一个位置计算下一步分数。
     * @param maximum 调度允许恢复的最大位置，单位 Token。
     * @param fits 按本次可领额度筛选，不修改未选中的条目。
     * @param valid 对整份模型状态进行只读布局检查。
     * @param count 动态规格传入本次协商的逻辑页数。
     * @return 借用条目，下一次修改索引前有效。校验失败时继续尝试更短位置。
     */
    template<size_t Pages, class Fits, class Valid>
    PrefixPositions<Entry, Pages> Candidates(const std::vector<uint32_t> &input, size_t maximum,
                                              Fits fits, Valid valid, size_t count = Pages) {
        PrefixPositions<Entry, Pages> available(count);
        for (auto it = records.begin(); it != records.end();) {
            const auto size = it->tokens.size();
            if (size <= maximum && size < input.size() &&
                std::equal(it->tokens.begin(), it->tokens.end(), input.begin())) {
                if (!Resident(it->tokens, it->pages) || !valid(*it->state)) {
                    it = records.erase(it);
                    continue;
                }
                if (fits(it->pages)) available.Add(it->pages.size(), *it);
            }
            ++it;
        }
        return available;
    }

    /**
     * 领取已确认的完整页。每个池各增加一次活动引用，描述符随请求归还。
     * @param row 最近一次查询借用的本卡条目。
     * @param targets 按登记顺序提供全新的空 K/V 描述符，形状为 [本卡头数, 前缀长度, 头维度]。
     * @return 唯有页索引已失效且还未领取任何引用时返回 false。描述符错误或部分领取异常上抛。
     */
    bool Claim(const Entry &row, const std::vector<Data *> &targets) {
        auto current = std::find_if(records.begin(), records.end(), [&](const Entry &r) { return &r == &row; });
        if (current == records.end() || targets.size() != pools.size())
            throw std::logic_error("invalid worker prefix claim");
        for (size_t i = 0; i < targets.size(); ++i) {
            const auto *dst = targets[i];
            if (!dst || dst->pagedKVCacheData || !dst->pageIndex.empty() || dst->cudaData ||
                pools[i]->dims.size() != 4 || std::find(targets.begin(), targets.begin() + i, dst) != targets.begin() + i)
                throw std::logic_error("invalid worker prefix destination");
        }
        if (!Resident(row.tokens, row.pages)) return false;
        for (size_t i = 0; i < targets.size(); ++i) {
            auto &dst = *targets[i];
            auto *pool = pools[i];
            dst.dataType = pool->dataType;
            dst.UpdateUnitSize();
            dst.dataDevice = pool->dataDevice;
            dst.dataDeviceIds = pool->dataDeviceIds;
            dst.Resize({pool->dims[2], int(row.tokens.size()), pool->dims[3]});
            dst.pageLen = dst.lastPageLen = pool->pageLen;
            dst.pageIndex = row.pages;
            pool->Pick(dst.pageIndex);
            dst.pagedKVCacheData = pool;
            dst.isKVCache = dst.isPagedKVCache = true;
        }
        records.splice(records.begin(), records, current);
        return true;
    }

    /**
     * 为直接维护页号数组的执行器领取完整前缀。先分配所有主机数组，逐池领取后
     * 立即把对应页表交给请求。发生异常时调用方负责按已交接的页表清理并隔离本卡。
     * @param row 当前索引内的不可变快照。
     * @param targets 每个 K、V 池各一张空页表。调用者归还时逐池解除一次引用。
     * @return 索引已失效返回假，不改变引用。归属或布局错误抛出异常。
     */
    bool ClaimPages(const Entry &row, std::vector<std::vector<int>> &targets) {
        auto current = std::find_if(records.begin(), records.end(), [&](const Entry &r) { return &r == &row; });
        if (current == records.end() || targets.size() != pools.size() ||
            std::any_of(targets.begin(), targets.end(), [](const auto &pages) { return !pages.empty(); }))
            throw std::logic_error("invalid worker prefix page claim");
        if (!Resident(row.tokens, row.pages)) return false;

        std::vector<std::vector<int>> copies(pools.size(), row.pages);
        for (size_t i = 0; i < pools.size(); ++i) {
            pools[i]->Pick(copies[i]);
            targets[i].swap(copies[i]);
        }
        records.splice(records.begin(), records, current);
        return true;
    }

    /** 仅供本卡资源统计遍历，返回的引用不得跨操作保存。 */
    const std::list<Entry> &Entries() const { return records; }

    /**
     * 淘汰已发布的独立状态快照。KV 完整页仍由各层页池管理，不减少任何活动请求的引用。
     * @param owner 本次模型实例中发布该快照的上下文号。
     * @param tokens 从序列起点计的完整前缀长度。
     * @return 找到并移除指定快照返回 true，未找到时不改变索引。
     */
    bool EvictSnapshot(uint64_t owner, size_t tokens) {
        const auto found = std::find_if(records.begin(), records.end(), [&](const Entry &entry) {
            return entry.owner == owner && entry.tokens.size() == tokens;
        });
        if (found == records.end()) return false;
        records.erase(found);
        return true;
    }

    /** 串行清理所有前缀，保留已领取的活动引用。返回移除的快照条数。 */
    size_t Clear() {
        const auto total = records.size();
        records.clear();
        for (auto *pool : pools) pool->ClearPrefix();
        return total;
    }
};

} // namespace weaveinfer::distributed

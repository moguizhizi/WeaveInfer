#pragma once

#include "distributed/admission_queue.h"
#include "distributed/model_executor.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <set>
#include <stdexcept>
#include <vector>

namespace weaveinfer::distributed {

/** 控制线程在无法组批时为每个运行请求创建的只读快照。只在本次试算期间有效，不持有设备资源。 */
struct KVPreemptionRow {
    uint64_t order;             ///< 本副本的首次入队序号，用于回查运行集合，抢占重入后不变。
    RequestKey key;             ///< 当前分配的 UUID 和代次，不能借用旧代次的引用。
    uint64_t admission;         ///< 最近一次实际准入序号，数值越大表示越晚进入。
    RequestPriority priority;   ///< 原始优先级。FCFS 全为零，其他模式下数值越大越先抢占。
    bool recoverable;           ///< 已确认暂停边界和重算历史，且本代释放后能再次准入。
    std::vector<uint64_t> need; ///< 下一个最小合法计算在每个必需池的新增页数。池顺序与可用量一致。
};

/**
 * 在副本内按优先级和实际准入顺序试算抢占名单，不提交指令或修改请求。
 *
 * 每加入一项才把其增量加入私有余量，且必须是同一个保留请求能在所有池中执行。
 * 调用方只在所有请求都因缺页无法推进时使用。仍能调度、没有有效候选或需要抢占
 * 全部请求时均返回空名单。各池分别比较，不允许跨池或跨卡相加。
 * @param rows 全部运行请求，含不能抢占但可在补足页后执行的请求。
 * @param available 逐池已确认的可用页数副本，包含可按需安全淘汰的余量。
 * @param reclaim 返回该候选在指定池的新增可回收页数，第三个参数为已拟移除的 UUID 集合。
 *                不含其他持有者仍占用的页、不确定可回收的页和已计入的页。
 * @return 首次满足条件时的有序入队序号。缺少容量证据、身份重复或计数溢出时抛异常。
 */
template<class Reclaim>
std::vector<uint64_t> PlanKVPreemption(const std::vector<KVPreemptionRow> &rows,
                                       std::vector<uint64_t> available, Reclaim reclaim) {
    if (available.empty()) throw std::logic_error("missing KV pool capacities");
    std::set<RequestId> identities;
    std::set<uint64_t> orders, admissions;
    std::vector<const KVPreemptionRow *> candidates;
    for (const auto &row : rows) {
        if (!row.order || !row.admission || !row.key.generation || row.key.uuid == RequestId{} ||
            !identities.insert(row.key.uuid).second || !orders.insert(row.order).second ||
            !admissions.insert(row.admission).second || row.need.size() != available.size())
            throw std::logic_error("invalid KV preemption snapshot");
        if (row.recoverable) candidates.push_back(&row);
    }
    std::sort(candidates.begin(), candidates.end(), [](const auto *a, const auto *b) {
        if (a->priority < b->priority) return false;
        if (b->priority < a->priority) return true;
        return a->admission > b->admission;
    });

    std::vector<uint64_t> plan;
    std::set<RequestId> excluded;
    auto canAdvance = [&] {
        for (const auto &row : rows) {
            if (excluded.count(row.key.uuid)) continue;
            size_t pool = 0;
            while (pool < available.size() && row.need[pool] <= available[pool]) ++pool;
            if (pool == available.size()) return true;
        }
        return false;
    };
    if (canAdvance()) return {};

    std::vector<uint64_t> delta(available.size());
    while (plan.size() + 1 < rows.size()) {
        // 共享持有者变化后重新按原顺序筛选，不能把只能归还状态槽的请求当成可用页来源。
        const auto next = std::find_if(candidates.begin(), candidates.end(), [&](const auto *row) {
            if (excluded.count(row->key.uuid)) return false;
            bool useful = false;
            for (size_t pool = 0; pool < available.size(); ++pool) {
                delta[pool] = reclaim(*row, pool, excluded);
                if (!delta[pool]) continue;
                for (const auto &other : rows) {
                    if (other.order != row->order && !excluded.count(other.key.uuid) &&
                        other.need[pool] > available[pool]) {
                        useful = true;
                        break;
                    }
                }
            }
            return useful;
        });
        if (next == candidates.end()) break;
        for (size_t pool = 0; pool < available.size(); ++pool) {
            if (delta[pool] > std::numeric_limits<uint64_t>::max() - available[pool])
                throw std::overflow_error("KV preemption credit overflow");
            available[pool] += delta[pool];
        }
        excluded.insert((*next)->key.uuid);
        plan.push_back((*next)->order);
        if (canAdvance()) return plan;
    }
    return {};
}

} // namespace weaveinfer::distributed

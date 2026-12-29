#pragma once

#include "fastllm.h"
#include "hicache_store.h"
#include "worker_disk_prefix.h"

#include <algorithm>
#include <stdexcept>

namespace weaveinfer::distributed {

/**
 * 一个 Worker 在一次模型加载期间的主机副本目录。借用本卡逐层 K/V 池，独占模型的
 * HiCache 目录。执行器串行调用，传输结束前不允许覆盖源状态、复用目标页或释放 CPU 槽位。
 */
class WorkerHostPrefix {
    std::shared_ptr<hicache::Cache> cache;    ///< 与进程内其他缓存共用内存预算，按本模型单独建索引。
    std::unique_ptr<WorkerDiskPrefix> disk;   ///< 可选的私有磁盘副本，不改变 CPU 目录的所有权。
    std::vector<PagedCacheManager *> pools;   ///< 按全注意力层先 K 后 V 排列，卸载前由模型保有。
    size_t page;                             ///< 每个完整物理页的 Token 数，所有池一致。

    /** 先复用 CPU 目录，只有确实缺失时才从本模型临时文件中恢复。 */
    hicache::Hit Lookup(const hicache::Key &key) const {
        auto hit = cache->Lookup(key);
        if (!hit.slot && disk) return disk->Read(key, *cache);
        return hit;
    }

    /** 校验单个逻辑对象的全部分量，再把主机槽位映射到已独占的目标存储。 */
    static void Append(std::vector<hicache::Copy> &copies, const hicache::Hit &source,
                       const std::vector<hicache::Part> &parts) {
        if (!source.slot || parts.empty() || parts.size() != source.sizes.size())
            throw std::logic_error("incomplete worker host object");
        for (size_t i = 0; i < parts.size(); ++i) {
            const auto &part = parts[i];
            if (!part.address || !part.bytes || part.bytes != source.sizes[i])
                throw std::logic_error("worker host component layout changed");
            copies.push_back({part.address, source.slot->Data(i), part.bytes, part.gpu});
        }
    }

    /** 本卡各层共享同一个物理页号，分量按加载时确定的池顺序收集。 */
    std::vector<hicache::Part> Parts(int id) const {
        std::vector<hicache::Part> parts;
        for (auto *pool : pools) parts.push_back(hicache::PageComponent(*pool, id));
        return parts;
    }

public:
    /** 单次协商持有的只读引用。显存页号只在本卡下一次改动页池之前有效。 */
    struct Plan {
        std::vector<int> resident;            ///< 输入起点起连续命中的显存页，无需回载。
        std::vector<hicache::Hit> pages;      ///< 逻辑下标与页号位置对应，已驻留位置留空。
        std::vector<hicache::Hit> snapshots;  ///< 每个页尾完整的模型状态，未通过校验的位置留空。

        /**
         * 计算已选恢复位置还需从本卡页池申请的目标页数，按整页且只计一次。
         * @param count 多卡共同恢复的页数，可能小于本卡已驻留长度。
         * @return 本次领取引用之外需要新分配的页数，后续追加从恢复后的长度起算。
         */
        size_t ReloadPages(size_t count) const {
            return count - std::min(count, resident.size());
        }

        /** 仅统计最终选中的前缀中从磁盘恢复的完整 KV 页，快照单独记账。 */
        size_t DiskPages(size_t count) const {
            size_t reads = 0;
            for (size_t i = resident.size(); i < count; ++i)
                if (pages.at(i).slot && !pages[i].serial) ++reads;
            return reads;
        }

        /** 仅当该位置的所有 KV 和状态都已通过校验且在本轮预算内才可参与协商。 */
        bool Has(size_t count) const {
            return count && count <= snapshots.size() && snapshots[count - 1].slot;
        }
    };

    WorkerHostPrefix(std::shared_ptr<hicache::Cache> directory, std::vector<PagedCacheManager *> layers,
                     size_t pageTokens) : cache(std::move(directory)), pools(std::move(layers)), page(pageTokens) {
        if (!cache || !cache->config.enabled || cache->config.writePolicy == "write_back" ||
            !page || pools.empty() || std::any_of(pools.begin(), pools.end(), [&](auto *pool) {
                return !pool || pool->pageLen <= 0 || size_t(pool->pageLen) != page;
            })) throw std::invalid_argument("invalid worker host prefix configuration");
        if (cache->config.diskBytes)
            disk = std::make_unique<WorkerDiskPrefix>(cache->config.diskDirectory, cache->config.diskBytes);
    }

    /** 为一次上下文分配登记主机层访问，随请求结束结算实际复用。 */
    std::shared_ptr<hicache::Request> Begin() { return cache->Begin(); }

    /** 显式清理与模型卸载同步撤销主机目录，活动请求持有的设备数据不依赖这些槽位。 */
    void Clear() {
        cache->Clear();
        if (disk) disk->Clear();
    }

    /**
     * 在完整快照发布后备份已确认的页和模型状态。键包含起点及全部历史，KV 与状态分开索引。
     * @param access 本次分配的访问记录。
     * @param tokens 实际已写入的连续输入，末尾对齐完整页。
     * @param ids 所有 K/V 池共用的已确认页表。
     * @param prompt 原始输入长度，不含抢占后补算的生成位置。
     * @param state 模型按固定层序提供的私有状态分量，调用结束后可覆写。
     * @param layout 模型解释状态所需的不可变元数据，禁止持有设备指针。
     */
    void Save(const std::shared_ptr<hicache::Request> &access, const std::vector<int> &tokens,
              const std::vector<int> &ids, size_t prompt, std::vector<hicache::Part> state,
              std::shared_ptr<void> layout) {
        if (!access || !layout || state.empty() || tokens.empty() || tokens.size() % page ||
            ids.size() != tokens.size() / page) throw std::logic_error("invalid worker host snapshot");
        if (!cache->config.processBytes || (cache->config.writeScope == "prompt" && tokens.size() > prompt)) return;

        auto keys = hicache::Keys(tokens, 0, tokens.size(), page);
        auto snapshot = keys.back();
        snapshot.snapshot = true;
        const bool saveState = cache->Eligible(snapshot, prompt, access);
        for (size_t i = 0; i < keys.size(); ++i)
            if (cache->Eligible(keys[i], prompt, access)) cache->Save(keys[i], Parts(ids[i]), access);
        if (saveState) cache->Save(snapshot, std::move(state), access);

        // 本次源为可继续写入的请求。只有全部写穿操作完成后，才能让下一段前向复用它们。
        cache->Drain();
        if (saveState && !cache->Lookup(snapshot).layout) cache->Attach(snapshot, std::move(layout));
        if (disk) {
            for (const auto &key : keys) disk->Save(key, cache->Lookup(key));
            if (saveState) disk->Save(snapshot, cache->Lookup(snapshot));
        }
    }

    /**
     * 查找从起点起连续可恢复的前缀，遇到 KV 缺口立即停止，单个快照缺失不影响其他位置。
     * @param tokens 由调度器限制的最长可恢复输入。
     * @param fits 按完整页数及其中已驻留的物理页表核对预算。
     * @param resident 本卡已有同位置的完整显存快照，可省略冗余的状态读取。
     * @param valid 模型校验该位置的快照布局与分量大小。
     * @return 本次协商借用的主机副本，不分配 GPU 页。
     */
    template<class Fits, class Resident, class Valid>
    Plan Find(const std::vector<int> &tokens, Fits fits, Resident resident, Valid valid) const {
        Plan plan;
        const auto keys = hicache::Keys(tokens, 0, tokens.size(), page);
        if (keys.empty()) return plan;
        std::vector<int> found;
        std::vector<size_t> bytes;
        for (auto *pool : pools) {
            pool->Query(tokens, found);
            if (bytes.empty()) plan.resident = found;
            else if (found != plan.resident) return {};
            bytes.push_back(hicache::PageComponent(*pool, 0).bytes);
        }

        std::vector<int> existing;
        plan.pages.resize(keys.size());
        plan.snapshots.resize(keys.size());
        for (size_t i = 0; i < keys.size(); ++i) {
            if (i < plan.resident.size()) {
                existing.push_back(plan.resident[i]);
                if (!fits(i + 1, existing)) continue;
            } else {
                // 驻留段已结束，后续每多恢复一页都需要新目标页，超出预算后不再读取磁盘。
                if (!fits(i + 1, existing)) break;
                auto hit = Lookup(keys[i]);
                if (!hit.slot || hit.sizes != bytes) break;
                plan.pages[i] = std::move(hit);
            }
            if (resident(i + 1)) continue;
            auto key = keys[i];
            key.snapshot = true;
            auto state = Lookup(key);
            if (state.slot && state.layout && valid(state)) plan.snapshots[i] = std::move(state);
        }
        return plan;
    }

    /**
     * 保护驻留页后只为缺失页领新页。预检失败时解除已领取引用，允许按共同位置缩短重试。
     * @param plan 本次协商期间保持不变的本卡计划。
     * @param count 协商选中的完整页数。
     * @param targets 请求持有的全新 K/V 描述符，顺序与页池一致。
     * @param prepare 已保护驻留段后复核每个池的回载与后续最小输入需求。仅为回载补缺，返回 false 时不淘汰。
     * @return 容量不足时解除本次页池绑定并返回 false，领取中途出现不一致则抛出异常，交给 Worker 隔离。
     */
    template<class Prepare>
    bool Claim(const Plan &plan, size_t count, const std::vector<Data *> &targets, Prepare prepare) const {
        if (!plan.Has(count) || targets.size() != pools.size())
            throw std::logic_error("invalid worker host claim");
        const size_t reload = plan.ReloadPages(count);
        const size_t kept = count - reload;
        for (size_t i = 0; i < pools.size(); ++i) {
            auto *dst = targets[i];
            if (!dst || dst->pagedKVCacheData || !dst->pageIndex.empty() || dst->cudaData)
                throw std::logic_error("nonempty worker host target");
            RestorePagedCachePages(*dst, *pools[i], plan.resident, int(kept));
            dst->pageIndex.reserve(count);
        }
        if (!prepare(reload)) {
            // 即使驻留页为零，恢复也已绑定页池和形状。先按原池归还引用，再恢复空槽供缩短重试。
            for (auto *dst : targets) {
                ReleasePagedCacheReferences(*dst, true);
                dst->strides.clear();
                dst->expansionDims.clear();
                dst->isPagedKVCache = false;
                dst->pagedKVCacheData = nullptr;
            }
            return false;
        }

        for (size_t i = 0; i < pools.size(); ++i) {
            auto &dst = *targets[i];
            auto &pool = *pools[i];
            while (dst.pageIndex.size() < count) dst.pageIndex.push_back(pool.GetUnusedPageIndex(true));
            if (dst.pageIndex != targets.front()->pageIndex)
                throw std::runtime_error("inconsistent worker host page order");
            dst.Resize({pool.dims[2], int(count * page), pool.dims[3]});
            dst.lastPageLen = pool.pageLen;
        }
        return true;
    }

    /**
     * 供直接管理页号的执行器领取驻留段，并给缺失段分配同序目标页。各池仍独立持有引用。
     * @param plan 本次查找保留的主机副本和驻留页。
     * @param count 已核实快照布局的完整页数。
     * @param targets 请求各层 K、V 的空页表。异常时已领取的引用仍归调用方清理。
     * @param prepare 保护驻留页后复核回载和首块容量，拒绝时不触发淘汰。
     * @return 容量不足时撤销所有驻留引用并返回假，页表不一致时抛出异常。
     */
    template<class Prepare>
    bool ClaimPages(const Plan &plan, size_t count, std::vector<std::vector<int>> &targets, Prepare prepare) const {
        if (!plan.Has(count) || targets.size() != pools.size() ||
            std::any_of(targets.begin(), targets.end(), [](const auto &ids) { return !ids.empty(); }))
            throw std::logic_error("invalid worker host page tables");

        const auto reload = plan.ReloadPages(count);
        std::vector<int> kept(plan.resident.begin(), plan.resident.begin() + (count - reload));
        for (auto &ids : targets) ids.reserve(count);
        if (!kept.empty()) {
            for (size_t i = 0; i < pools.size(); ++i) {
                pools[i]->Pick(kept);
                targets[i].assign(kept.begin(), kept.end());
            }
        }
        if (!prepare(reload)) {
            for (size_t i = 0; i < pools.size(); ++i) {
                auto &ids = targets[i];
                while (!ids.empty()) {
                    pools[i]->ReleasePageIndex(ids.back());
                    ids.pop_back();
                }
            }
            return false;
        }

        for (size_t i = 0; i < pools.size(); ++i) {
            auto &ids = targets[i];
            while (ids.size() < count) ids.push_back(pools[i]->GetUnusedPageIndex(true));
            if (ids != targets.front()) throw std::runtime_error("inconsistent worker host page order");
        }
        return true;
    }

    /**
     * 按物理分量回载缺少的 KV 页和同一位置的模型状态，完成前不发布页表和进度。
     * @param access 本请求主机层访问记录。
     * @param plan 持有源槽位直至所有传输排空。
     * @param ids 已完成领取的本卡页表。
     * @param state 执行器提供的独立可写目标，不能指向其他请求或显存快照。
     */
    void Load(const std::shared_ptr<hicache::Request> &access, const Plan &plan, const std::vector<int> &ids,
              const std::vector<hicache::Part> &state) {
        if (!access || !plan.Has(ids.size()) ||
            !std::equal(ids.begin(), ids.begin() + std::min(ids.size(), plan.resident.size()), plan.resident.begin()))
            throw std::logic_error("invalid worker host destination");
        std::vector<hicache::Copy> copies;
        for (size_t i = plan.resident.size(); i < ids.size(); ++i)
            Append(copies, plan.pages.at(i), Parts(ids[i]));
        const auto &snapshot = plan.snapshots[ids.size() - 1];
        Append(copies, snapshot, state);
        if (!cache->Load(std::move(copies))(true))
            throw std::runtime_error("unconfirmed worker host reload");
        for (size_t i = plan.resident.size(); i < ids.size(); ++i)
            if (plan.pages[i].serial) cache->Used(plan.pages[i], access);
        if (snapshot.serial) cache->Used(snapshot, access);
    }
};

} // namespace weaveinfer::distributed

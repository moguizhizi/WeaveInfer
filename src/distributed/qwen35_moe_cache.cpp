#include "qwen35_moe_cache.h"
#include "distributed/kv_page_demand.h"
#include "fastllm.h"
#include "hicache.h"
#include "startup_cache.h"
#include "weight_transfer.h"
#include "worker_cuda.h"
#include "worker_memory.h"
#include "worker_page_room.h"
#include "worker_prefix.h"
#include "worker_host_prefix.h"
#include "distributed/executor_command.h"
#include <array>
#include <algorithm>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <string_view>
#include <new>
#include <unordered_map>

namespace weaveinfer::distributed::qwen35_moe {
namespace {
/** 本槽的访问阶段。提交后异常且未能记录事件时必须隔离，不能按普通撤销处理。 */
enum class Stage {
    Idle,       ///< 无访问，允许追加和归还。
    Reserved,   ///< 预领新页，尚未发出设备操作。
    Writing,    ///< 已开始写入，仅允许记录结束事件。
    Pending,    ///< 已发出结束事件，仍需确认完成。
    Verified,   ///< 验证前向已完成，等待采样确定实际保留范围。
    Failed      ///< 访问结束但结果无效，只允许归还。
};

/** 槽由单卡缓存对象固定持有，归还后保留事件，清除本次身份和全部页引用。 */
struct Slot {
    RequestKey key{};                    ///< 当前 UUID 及代次，空闲时清零。
    ContextRef context{};                ///< 当前上下文编号，零表示可分配。
    uint32_t capacity{};                 ///< 本代次的逻辑位置上限。
    uint32_t completed{};                ///< 全层共同完成的前缀长度。
    uint32_t count{};                    ///< 本次预领的追加长度，提交结束或撤销后清零。
    uint32_t bank{};                    ///< 仅在部分接受时切换，重新分配后从第零份开始。
    Stage stage = Stage::Idle;           ///< 保证同一请求仅有一个写入者。
    cudaStream_t stream{};               ///< 本次提交借用的流，记录事件后不再引用。
    cudaEvent_t done{};                  ///< 本槽拥有的 CUDA 完成事件。
    std::vector<std::vector<int>> pages; ///< 依次持有各全注意力层 K、V 池的独立页号。

    std::vector<int> inputs;             ///< 已确认的实际输入序列，仅启用前缀索引时维护。
    uint32_t prompt{};                    ///< 本次原始提示长度，抢占重算的输出不纳入仅保存提示的范围。
    std::shared_ptr<hicache::Request> access; ///< 分层目录的访问记录，只在本代实际占用期间持有。
    uint32_t frozen{};                   ///< 已发布或领取的完整页数，直到本代归还前只读。
    bool saved{};                        ///< 本代是否已发布首份快照，恢复命中不计作主动发布。

    ~Slot() { if (done) cudaEventDestroy(done); }
    Slot() = default;
    Slot(const Slot &) = delete;
    Slot &operator=(const Slot &) = delete;
};
} // namespace

CacheStorage Cache::Storage(const Qwen35MoeText &c, uint32_t pageTokens, uint32_t pages, uint32_t slots) {
    if (!c.positions || !slots || !pages || !pageTokens || pages > INT_MAX || pageTokens > INT_MAX ||
        c.draftLimit > Qwen35MoeText::maxDrafts ||
        !c.fullLayers || !c.linearLayers || !c.kv || !c.headDim || !c.keyDim || !c.keyHeads || !c.valueHeads ||
        !c.valueDim || !c.kernel || c.kv > INT_MAX || c.headDim > INT_MAX)
        throw std::invalid_argument("invalid MoE cache dimensions");
    const auto page = CacheBytes(CacheBytes(uint64_t(c.kv) * c.headDim, pageTokens), 2);
    const auto kv = CacheBytes(CacheBytes(CacheBytes(page, pages), 2), c.fullLayers);
    const auto keys = CacheBytes(2ull * c.keyHeads, c.keyDim);
    const auto values = CacheBytes(c.valueHeads, c.valueDim);
    if (keys > UINT64_MAX - values) throw std::overflow_error("MoE convolution width");
    const auto linear = CacheBytes(CacheBytes(c.linearLayers, slots), 2ull * (1ull + c.draftLimit));
    return {kv, CacheBytes(linear, CacheBytes(keys + values, c.kernel)),
            CacheBytes(linear, CacheBytes(values, c.keyDim))};
}

/** 所有状态都归本卡所有。单个逻辑页对应每个全注意力层中一份 K 和一份 V。 */
struct Cache::Impl {
    CudaMemoryDriver driver;                                 ///< 只用本设备的分配与归还操作。
    uint32_t requestPages;                                   ///< 初始单请求页数。扩容时保持图和前缀映射的每请求步长。
    ResidentKVLimit limit;                                   ///< 每池逻辑页预算和页长。
    uint32_t positions;                                      ///< 模型文本位置上限。
    size_t pageBytes;                                        ///< 单层单个 K 或 V 物理页的字节数。
    size_t linearLayers;                                     ///< 每槽线性状态的层数。
    size_t banks;                                          ///< 每槽一份活动状态及每个候选的可回退快照。
    size_t windowBytes;                                      ///< 单槽单层卷积窗口字节数。
    size_t matrixBytes;                                      ///< 单槽单层递归矩阵字节数。
    std::vector<std::unique_ptr<PagedCacheManager>> pools;   ///< 全注意力层各自的 K、V 公共页池。
    std::vector<Slot> slots;                                 ///< 请求槽数组，加载后不再移动。
    std::unordered_map<ContextRef, Slot *> active;            ///< 句柄对应的活动槽，归还时立即移除。
    uint8_t *states = nullptr;                               ///< 连续状态区，每槽依次存放所有窗口和矩阵。
    ContextRef next = 0;                                     ///< 最近分配的句柄，溢出时禁止复用。

    /** 由公共前缀索引独占的快照槽。删除条目只解除占用，整块存储随模型销毁。 */
    struct Snapshot {
        uint8_t *data; ///< 本加载实例内不可变的全部卷积窗口与递归状态。
        bool &inUse;   ///< 对应快照区的占用标志，构造时置位，移除条目时清除。
        Snapshot(uint8_t *address, bool &flag) : data(address), inUse(flag) { inUse = true; }
        Snapshot(const Snapshot &) = delete;
        Snapshot &operator=(const Snapshot &) = delete;
        ~Snapshot() { inUse = false; }
    };
    using Prefixes = WorkerPrefixCache<Snapshot>;
    std::array<bool, Cache::snapshotLimit> occupied{}; ///< 与本卡独立快照区一一对应。
    uint8_t *snapshots = nullptr; ///< 本卡启动时一次分配的快照区，不借用请求槽。
    uint32_t interval{};         ///< 按 Token 表示的快照间隔，加载时由本卡页长换算。
    bool explicitTokens{};       ///< 显式指定 Token 间隔时首次保存也必须对齐周期。
    std::unique_ptr<Prefixes> prefixes; ///< 本卡 GPU 前缀索引，先于页池和快照区销毁。
    std::unique_ptr<WorkerHostPrefix> host; ///< 扩池后绑定最终各层页池，模型卸载时关闭私有目录。
    std::shared_ptr<void> layout; ///< 本次加载唯一的状态布局标识，主机和临时磁盘快照共用，不含设备地址。
    bool selective{}; ///< 选择性写穿时，显存命中也需登记本次访问。

    /** 主模型每层的 FP16 卷积窗口和递归矩阵连续存放，只取当前有效的一份，不包含预测回退区。 */
    std::vector<hicache::Part> State(Slot &slot) const {
        return {{Base(slot), StateBytes(), pools.front()->dataDeviceIds.front()}};
    }

    /** 只备份已确认的完整页及同一位置的主模型状态，传输排空后才能继续改写活动槽。 */
    void Backup(Slot &slot) const {
        host->Save(slot.access, slot.inputs, slot.pages.front(), slot.prompt, State(slot), layout);
    }

    /** 每份快照只复制当前有效状态，所有层的窗口和矩阵连续存储。 */
    size_t StateBytes() const { return linearLayers * (windowBytes + matrixBytes); }

    /** 计算本卡最长活动共享前缀。已冻结整页只能按相同逻辑位置被引用。 */
    uint32_t Shared(const Slot &slot, const std::vector<int> &pages, RequestKey *source = nullptr) const {
        uint32_t longest = 0;
        for (const auto &peer : slots) {
            if (&peer == &slot || !peer.frozen) continue;
            const auto &other = peer.pages.front();
            uint32_t n = 0;
            while (n < pages.size() && n < peer.frozen && pages[n] == other[n]) ++n;
            if (n > longest) {
                longest = n;
                if (source) *source = peer.key;
            }
        }
        return longest;
    }

    Impl(const Qwen35MoeText &c, int device, uint32_t pageTokens, uint32_t pages, uint32_t count,
         const CacheStorage &storage) : driver(device), requestPages(pages), limit{pages, pageTokens}, positions(c.positions),
         pageBytes(storage.kvPool / c.fullLayers / 2 / pages), linearLayers(c.linearLayers),
         banks(1ull + c.draftLimit), windowBytes(storage.convolution / count / c.linearLayers / banks),
         matrixBytes(storage.recurrent / count / c.linearLayers / banks), slots(count) {
        driver.CheckDevice();
        Data desc(DataType::FLOAT16);
        desc.dims = {int(c.kv), 1, int(c.headDim)};
        desc.dataDevice = DataDevice::CUDA;
        desc.dataDeviceIds = {device};
        pools.reserve(2 * c.fullLayers);
        for (size_t i = 0; i < 2 * c.fullLayers; ++i) {
            std::unique_ptr<PagedCacheManager> pool(CreatePagedCacheManager(
                PagedCacheManager::PAGED_CACHE_MANAGER_TYPE_KV_CACHE, desc, int(pageTokens), int(pages)));
            if (!pool || !pool->cudaData || pool->dataDevice != DataDevice::CUDA ||
                pool->maxPages != int(pages) || pool->pageLen != int(pageTokens) ||
                pool->dataDeviceIds != desc.dataDeviceIds || pool->GetBytes() != storage.kvPool / c.fullLayers / 2 ||
                pool->dims != std::vector<int>{int(pages), int(pageTokens), int(c.kv), int(c.headDim)})
                throw std::runtime_error("invalid MoE KV allocation");
            pools.push_back(std::move(pool));
        }
        for (auto &slot : slots) {
            slot.pages.resize(pools.size());
            RequireWorkerCuda(cudaEventCreateWithFlags(&slot.done, cudaEventDisableTiming), "MoE cache event");
        }
        states = static_cast<uint8_t *>(driver.Allocate(storage.convolution + storage.recurrent));
    }

    ~Impl() {
        host.reset();
        prefixes.reset();
        if (snapshots) cudaFree(snapshots);
        if (states) cudaFree(states);
    }

    /** 每个活动句柄仅在本卡槽表中出现一次，同时匹配代次和 UUID。 */
    Slot &Find(const RequestKey &key, ContextRef context) {
        const auto it = active.find(context);
        if (it != active.end()) {
            auto &slot = *it->second;
            if (slot.context == context && slot.key == key) return slot;
        }
        throw std::invalid_argument("stale MoE cache allocation");
    }

    /** 排除迟到的操作，不能用上一轮长度、起点或身份确认当前轮次。 */
    Slot &Match(const BatchItem &item, Stage expected) {
        auto &slot = Find(item.key, item.context);
        if (slot.stage != expected || item.start != slot.completed || item.count != slot.count)
            throw std::logic_error("invalid MoE cache operation");
        return slot;
    }

    /** 释放超出保留前缀的全部引用。预留失败时允许各池未完成相同数量的领页。 */
    void Trim(Slot &slot, size_t keep) {
        for (size_t i = 0; i < pools.size(); ++i) {
            auto &map = slot.pages[i];
            while (map.size() > keep) {
                pools[i]->ReleasePageIndex(map.back());
                map.pop_back();
            }
        }
        slot.count = 0;
        slot.stage = Stage::Idle;
    }

    /** 通过固定槽地址定位本次分配的状态起点，未使用任何批内行号。 */
    uint8_t *Base(const Slot &slot) const {
        return states + ((&slot - slots.data()) * banks + slot.bank) * linearLayers * (windowBytes + matrixBytes);
    }
};

Cache::Cache(const Qwen35MoeText &config, int device, uint32_t pageTokens, uint32_t pages,
             uint32_t slots, uint64_t budget) {
    const auto storage = Storage(config, pageTokens, pages, slots);
    const auto limit = std::min<uint64_t>(budget, SIZE_MAX);
    if (storage.kvPool > limit || storage.convolution > limit - storage.kvPool ||
        storage.recurrent > limit - storage.kvPool - storage.convolution)
        throw std::length_error("MoE cache budget exhausted");
    CudaMemoryDriver(device).CheckDevice();
    checkpoint::CheckFreeMemory("Qwen3.5 MoE cache", storage.kvPool + storage.convolution + storage.recurrent);
    impl = std::make_unique<Impl>(config, device, pageTokens, pages, slots, storage);
}
Cache::~Cache() = default;

void Cache::Expand(const Qwen35MoeText &config, int device, uint32_t pages, uint64_t budget) {
    if (!impl || !impl->active.empty() || pages <= impl->limit.pages)
        throw std::logic_error("unsafe MoE pool expansion");
    impl->driver.CheckDevice();
    const auto slots = uint32_t(impl->slots.size());
    const auto page = impl->limit.pageTokens;
    const auto next = impl->next;
    const auto requestPages = impl->requestPages;
    // 图只引用固定地址的批次索引。下次提交前必须重填所有有效映射，预热槽不能跨池复用。
    impl.reset();
    Cache replacement(config, device, page, pages, slots, budget);
    impl = std::move(replacement.impl);
    impl->next = next;
    impl->requestPages = requestPages;
}

ContextRef Cache::Acquire(const RequestKey &key, uint32_t capacity, uint32_t prompt) {
    if (!key.generation || key.uuid == RequestId{} || !capacity || capacity > impl->positions ||
        impl->next == UINT64_MAX) throw std::invalid_argument("invalid MoE cache request");
    Slot *empty = nullptr;
    for (auto &slot : impl->slots) {
        if (slot.context && slot.key.uuid == key.uuid) throw std::logic_error("duplicate MoE request");
        if (!slot.context && !empty) empty = &slot;
    }
    if (!empty) throw std::length_error("no MoE state slots");
    if (impl->host && (!prompt || prompt > capacity)) throw std::invalid_argument("invalid MoE prompt length");
    auto access = impl->host ? impl->host->Begin() : nullptr;
    if (!impl->active.emplace(impl->next + 1, empty).second) throw std::logic_error("duplicate MoE handle");
    empty->key = key;
    empty->context = ++impl->next;
    empty->capacity = capacity;
    empty->prompt = prompt;
    empty->access = std::move(access);
    empty->bank = 0;
    return empty->context;
}

KVPoolReport Cache::PoolReport(const Qwen35MoeText &config) const {
    KVPoolReport report;
    report.reserve(config.fullLayers);
    for (size_t layer = 0; layer < config.layers.size(); ++layer) {
        if (!config.layers[layer].full) continue;
        const auto index = 2 * report.size();
        if (layer > UINT32_MAX || index + 1 >= impl->pools.size())
            throw std::logic_error("missing MoE KV layer");
        report.push_back({uint32_t(layer), uint64_t(impl->pools[index]->maxPages),
                          uint64_t(impl->pools[index + 1]->maxPages)});
    }

    if (2 * report.size() != impl->pools.size() || !ValidKVPoolReport(report, impl->limit.pages))
        throw std::logic_error("inconsistent MoE KV pools");
    return report;
}

uint32_t Cache::ReadyPages() const {
    auto result = uint32_t(impl->limit.pages);
    for (const auto &pool : impl->pools) result = std::min(result, uint32_t(pool->FreePageCount()));
    return result;
}

void Cache::EnablePrefixes(uint32_t tokens, uint32_t pages) {
    const uint32_t page = impl->limit.pageTokens;
    if (!impl->active.empty() || impl->prefixes || page != 128 ||
        !PrefixOptions{tokens, pages}.Valid(page))
        throw std::invalid_argument("invalid MoE prefix configuration");
    impl->interval = PrefixOptions{tokens, pages}.Interval(page);
    impl->explicitTokens = tokens != 0;
    std::vector<PagedCacheManager *> pools;
    for (const auto &pool : impl->pools) pools.push_back(pool.get());
    auto index = std::make_unique<Impl::Prefixes>(std::move(pools), page, snapshotLimit, 4);
    impl->snapshots = static_cast<uint8_t *>(impl->driver.Allocate(CacheBytes(impl->StateBytes(), snapshotLimit)));
    impl->prefixes = std::move(index);
}

void Cache::EnableHost(const hicache::Runtime &runtime) {
    if (!impl->active.empty() || !impl->prefixes || impl->host)
        throw std::logic_error("invalid MoE host prefix setup");

    std::vector<PagedCacheManager *> pools;
    for (const auto &pool : impl->pools) pools.push_back(pool.get());
    impl->layout = std::make_shared<std::array<size_t, 3>>(
        std::array<size_t, 3>{impl->linearLayers, impl->windowBytes, impl->matrixBytes});
    impl->selective = runtime.config.writePolicy == "write_through_selective";
    impl->host = std::make_unique<WorkerHostPrefix>(
        std::make_shared<hicache::Cache>(runtime), std::move(pools), impl->limit.pageTokens);
}

std::pair<uint32_t, uint32_t> Cache::PageRoom() const {
    if (!impl->prefixes) throw std::logic_error("MoE prefix cache disabled");
    return impl->prefixes->PageRoom(impl->limit.pages);
}

size_t Cache::ClearPrefixes() {
    if (impl->host) impl->host->Clear();
    return impl->prefixes ? impl->prefixes->Clear() : 0;
}

void Cache::Restore(BeginInfo &info, const RestorePlan &plan, const std::vector<uint32_t> &input,
                    cudaStream_t stream) {
    auto &slot = impl->Find(info.key, info.context);
    if (!impl->prefixes || !stream || slot.stage != Stage::Idle || slot.completed || !slot.inputs.empty() ||
        !plan.sources.empty() || !plan.tokens || plan.tokens % impl->limit.pageTokens ||
        plan.tokens >= input.size() || input.size() > slot.capacity || impl->limit.Required(slot.capacity) > impl->requestPages)
        throw std::logic_error("invalid MoE restore boundary");

    // 单卡没有跨卡协商。按加载确认的逻辑页数筛选完整快照。
    const auto candidates = impl->prefixes->Candidates<0>(input, plan.tokens,
        [&](const auto &pages) { return pages.size() - impl->Shared(slot, pages) <= plan.pageBudget; },
        [](const Impl::Snapshot &state) { return state.inUse && state.data; }, impl->requestPages);
    WorkerHostPrefix::Plan reload;
    if (impl->host) {
        reload = impl->host->Find(std::vector<int>(input.begin(), input.begin() + plan.tokens),
            [&](size_t total, const std::vector<int> &resident) {
                return total - impl->Shared(slot, resident) <= plan.pageBudget;
            }, [&](size_t n) { return candidates.Has(n); },
            [&](const hicache::Hit &state) {
                return state.layout == impl->layout && state.sizes.size() == 1 &&
                       state.sizes.front() == impl->StateBytes();
            });
    }

    // 同一位置优先使用设备快照。领取前的容量不足可以缩短重试，开始传输后的故障交给 Worker 隔离。
    for (size_t count = plan.tokens / impl->limit.pageTokens; count; --count) {
        const auto end = uint32_t(count * impl->limit.pageTokens);
        const auto *hit = candidates.At(count);
        if (hit) {
            if (!impl->prefixes->ClaimPages(*hit, slot.pages)) continue;
            RequireWorkerCuda(cudaMemcpyAsync(impl->Base(slot), hit->state->data, impl->StateBytes(),
                                             cudaMemcpyDeviceToDevice, stream), "restore MoE prefix");
            RequireWorkerCuda(cudaStreamSynchronize(stream), "confirm MoE prefix restore");
        } else {
            if (!reload.Has(count)) continue;
            if (!impl->host->ClaimPages(reload, count, slot.pages, [&](size_t missing) {
                    // MoE 文本路径在完整页边界后最小执行一步，必须保留一页用于下一个输入。
                    return impl->prefixes->PrepareReload(missing, 1, impl->limit.pages);
                })) continue;
            impl->host->Load(slot.access, reload, slot.pages.front(), impl->State(slot));
            const auto *trace = std::getenv("WEAVEINFER_GENERATION_PROGRESS_TRACE");
            if (trace && std::string_view(trace) == "1") {
                std::fprintf(stderr, "WEAVEINFER_MOE_RELOAD %zu %zu %zu %u\n", count, reload.ReloadPages(count),
                             reload.DiskPages(count), unsigned(!reload.snapshots[count - 1].serial));
            }
        }

        slot.inputs.assign(input.begin(), input.begin() + end);
        if (!hit && reload.ReloadPages(count)) {
            for (auto &pool : impl->pools) pool->Record(slot.inputs, slot.pages.front());
            impl->prefixes->Prune();
        } else if (hit && impl->selective) {
            impl->Backup(slot);
        }
        slot.completed = info.restoredTokens = end;
        slot.frozen = uint32_t(count);
        info.usage.pages = slot.frozen;
        info.sharedPages = impl->Shared(slot, slot.pages.front(), &info.sharedWith);
        break;
    }

    const auto room = PageRoom();
    info.readyPages = room.first;
    info.safePages = room.second;
}

void Cache::Publish(const BatchItem &item, const std::vector<uint32_t> &input, cudaStream_t stream,
                    const std::vector<uint32_t> &candidates) {
    auto &slot = impl->Find(item.key, item.context);
    if (!impl->prefixes || slot.stage != Stage::Idle || !stream || slot.inputs.size() != item.start ||
        slot.completed <= item.start || slot.completed - item.start > item.count || candidates.size() != item.draftCount)
        throw std::logic_error("unconfirmed MoE prefix input");

    if (item.phase == Phase::Prefill) {
        if (slot.completed > input.size() || slot.completed - item.start != item.count || item.draftCount)
            throw std::logic_error("invalid MoE prefix input");
        slot.inputs.insert(slot.inputs.end(), input.begin() + item.start, input.begin() + slot.completed);
    } else {
        if (item.count != 1ull + item.draftCount || !item.decodeId) throw std::logic_error("missing MoE decode ID");
        // 第一个位置是上轮真实输出。验证末尾的补采样尚未作为输入，不能进入 KV 前缀。
        const auto kept = slot.completed - item.start - 1;
        slot.inputs.push_back(int(*item.decodeId));
        slot.inputs.insert(slot.inputs.end(), candidates.begin(), candidates.begin() + kept);
    }

    if (slot.completed % impl->limit.pageTokens ||
        ((impl->explicitTokens || slot.saved) && slot.completed % impl->interval)) return;
    const auto &pages = slot.pages.front();
    if (impl->prefixes->Publish(slot.context, slot.inputs, pages, [&] {
            const auto first = std::find(impl->occupied.begin(), impl->occupied.end(), false);
            if (first == impl->occupied.end()) throw std::logic_error("MoE prefix slots exhausted");
            const auto bytes = impl->StateBytes();
            auto copy = std::make_unique<Impl::Snapshot>(
                impl->snapshots + size_t(first - impl->occupied.begin()) * bytes, *first);
            RequireWorkerCuda(cudaMemcpyAsync(copy->data, impl->Base(slot), bytes, cudaMemcpyDeviceToDevice, stream),
                              "copy MoE prefix state");
            RequireWorkerCuda(cudaStreamSynchronize(stream), "confirm MoE prefix publication");
            return copy;
        })) {
        slot.saved = true;
        slot.frozen = uint32_t(pages.size());
        if (impl->host) impl->Backup(slot);
    }
}

void Cache::DescribeRelease(ReleaseInfo &info, ContextRef context, const char *pool) const {
    const auto &slot = impl->Find(info.key, context);
    const auto &pages = slot.pages.front();
    if (impl->prefixes) info.sharedPages = impl->Shared(slot, pages);
    for (size_t i = 0; i < pages.size(); ++i) {
        auto &target = i < slot.frozen ? info.detached : info.returned;
        target.push_back({pool, uint64_t(pages[i])});
    }
}

void Cache::Reserve(const std::vector<BatchItem> &items) {
    if (!TryReserve(items)) throw std::length_error("no MoE KV pages");
}

uint32_t Cache::SegmentCount(const BatchItem &item) const {
    if (!impl->prefixes || item.phase != Phase::Prefill) return item.count;
    return hicache::ChunkLimit(int(item.start), int(item.count), int(impl->interval));
}

bool Cache::PrepareBatch(const std::vector<BatchItem> &items) {
    if (items.size() > impl->slots.size()) throw std::invalid_argument("too many MoE cache writers");
    uint64_t demand = 0;
    std::set<ContextRef> writers;
    for (const auto &item : items) {
        auto &slot = impl->Find(item.key, item.context);
        if (!writers.insert(item.context).second || slot.stage != Stage::Idle || !item.count ||
            item.start != slot.completed || item.count > slot.capacity - slot.completed || !item.pageMap.empty() ||
            (item.prepareDraft && impl->banks == 1) || item.draftCount >= impl->banks ||
            (item.draftCount && (!item.prepareDraft || item.count != 1ull + item.draftCount ||
                                 item.phase != Phase::Decode || !item.sampleStep)))
            throw std::logic_error("invalid MoE cache append");
        for (const auto &map : slot.pages)
            if (!impl->limit.Matches(slot.completed, map.size(), 0))
                throw std::logic_error("incomplete MoE KV map");
        demand += impl->limit.Additional(slot.completed, item.count);
    }
    if (impl->prefixes) return impl->prefixes->PrepareAppend(demand);
    return WorkerIndependentPages(impl->pools, impl->limit.pageTokens, demand);
}

/**
 * 单卡正式组批和预热均按本卡各层独立页表领取本次增量。
 * @param items 已筛除被拒绝输入的本地行。纯专家参与卡允许没有本地请求。
 * @return 确认全批可领取并完成预留时返回真。领页中途发生异常则撤销本次所有增量后上抛。
 */
bool Cache::TryReserve(const std::vector<BatchItem> &items) {
    if (!PrepareBatch(items)) return false;

    try {
        for (const auto &item : items) {
            auto &slot = impl->Find(item.key, item.context);
            slot.stage = Stage::Reserved;
            slot.count = item.count;
            const auto end = impl->limit.Required(slot.completed + item.count);
            for (size_t i = 0; i < slot.pages.size(); ++i) {
                auto &map = slot.pages[i];
                map.reserve(end);
                while (map.size() < end) map.push_back(impl->pools[i]->GetUnusedPageIndex(true));
                if (impl->prefixes && map != slot.pages.front())
                    throw std::logic_error("inconsistent MoE prefix page order");
            }
        }
    } catch (...) {
        for (const auto &item : items) {
            auto &slot = impl->Find(item.key, item.context);
            if (slot.stage == Stage::Reserved) impl->Trim(slot, impl->limit.Required(slot.completed));
        }
        throw;
    }
    return true;
}

void Cache::Rollback(const BatchItem &item) {
    auto &slot = impl->Match(item, Stage::Reserved);
    impl->Trim(slot, impl->limit.Required(slot.completed));
}

void Cache::Start(const BatchItem &item, cudaStream_t stream) {
    auto &slot = impl->Match(item, Stage::Reserved);
    if (!stream) throw std::invalid_argument("missing MoE cache stream");
    impl->driver.CheckDevice();
    slot.stage = Stage::Writing;
    slot.stream = stream;
    if (!slot.completed) {
        const auto bytes = impl->linearLayers * (impl->windowBytes + impl->matrixBytes);
        RequireWorkerCuda(cudaMemsetAsync(impl->Base(slot), 0, bytes, stream), "reset MoE state slot");
    }
}

void Cache::Record(const BatchItem &item) {
    auto &slot = impl->Match(item, Stage::Writing);
    RequireWorkerCuda(cudaEventRecord(slot.done, slot.stream), "record MoE cache writes");
    slot.stream = nullptr;
    slot.stage = Stage::Pending;
}

bool Cache::Complete(const BatchItem &item, bool success) {
    auto &slot = impl->Match(item, Stage::Pending);
    const auto result = cudaEventQuery(slot.done);
    if (result == cudaErrorNotReady) return false;
    RequireWorkerCuda(result, "confirm MoE cache writes");
    if (success && item.draftCount) {
        slot.stage = Stage::Verified;
        return true;
    }
    if (success) slot.completed += slot.count;
    slot.count = 0;
    slot.stage = success ? Stage::Idle : Stage::Failed;
    return true;
}

uint32_t Cache::Retain(const BatchItem &item, uint32_t end) {
    auto &slot = impl->Match(item, Stage::Verified);
    if (end <= item.start || end - item.start > item.count || item.count != 1ull + item.draftCount)
        throw std::logic_error("invalid MoE verification boundary");
    const auto keep = end - item.start;
    if (keep < item.count) slot.bank = uint32_t((slot.bank + keep) % impl->banks);
    slot.completed = end;
    impl->Trim(slot, impl->limit.Required(end));
    return uint32_t(slot.pages.front().size());
}

void Cache::Release(const RequestKey &key, ContextRef context) {
    auto &slot = impl->Find(key, context);
    if (slot.stage != Stage::Idle && slot.stage != Stage::Failed)
        throw std::logic_error("MoE cache still in use");
    impl->Trim(slot, 0);
    slot.completed = slot.capacity = slot.frozen = 0;
    slot.saved = false;
    slot.inputs.clear();
    slot.access.reset();
    slot.prompt = 0;
    impl->active.erase(context);
    slot.context = 0;
    slot.key = {};
}

bool Cache::RegistrationCleared(const RequestId &uuid, size_t retained) const {
    if (impl->active.size() != retained) return false;
    size_t occupied = 0;
    for (const auto &slot : impl->slots) {
        if (slot.context) {
            const auto found = impl->active.find(slot.context);
            if (slot.key.uuid == uuid || found == impl->active.end() || found->second != &slot) return false;
            ++occupied;
            continue;
        }
        if (!(slot.key == RequestKey{}) || slot.capacity || slot.completed || slot.count || slot.prompt || slot.access ||
            slot.stage != Stage::Idle || std::any_of(slot.pages.begin(), slot.pages.end(),
                [](const auto &pages) { return !pages.empty(); })) return false;
    }
    return occupied == retained;
}

Occupancy Cache::Query(const RequestKey &key, ContextRef context) const {
    const auto &slot = impl->Find(key, context);
    return {uint32_t(&slot - impl->slots.data()), slot.completed, uint32_t(slot.pages.front().size()),
            slot.stage != Stage::Idle && slot.stage != Stage::Failed};
}

std::vector<int> Cache::RetirementPages(const RequestKey &key, ContextRef context) const {
    const auto &slot = impl->Find(key, context);
    if (slot.stage != Stage::Idle && slot.stage != Stage::Failed)
        throw std::logic_error("MoE pages not safe to retire");
    return slot.pages.front();
}

KVView Cache::KV(const BatchItem &item, size_t state) const {
    const auto &slot = impl->Match(item, Stage::Writing);
    if (state >= impl->pools.size() / 2) throw std::out_of_range("invalid MoE KV layer");
    return {impl->pools[2 * state]->cudaData, impl->pools[2 * state + 1]->cudaData,
            slot.pages[2 * state], slot.pages[2 * state + 1]};
}

LinearView Cache::LinearState(const BatchItem &item, size_t state) const {
    const auto &slot = impl->Match(item, Stage::Writing);
    if (state >= impl->linearLayers) throw std::out_of_range("invalid MoE linear layer");
    auto *base = impl->Base(slot);
    return {base + state * impl->windowBytes,
            base + impl->linearLayers * impl->windowBytes + state * impl->matrixBytes};
}

BatchIndex::BatchIndex(const Cache &cache, uint32_t maxRows, bool graph)
    : cache(cache), capacity(maxRows), pageSize(cache.impl->limit.pageTokens) {
    static_assert(sizeof(Position) % alignof(Page) == 0 && sizeof(Page) % alignof(Span) == 0);
    const auto &c = *cache.impl;
    c.driver.CheckDevice();
    if (!capacity || capacity > INT_MAX) throw std::invalid_argument("invalid MoE row limit");
    const auto positions = CacheBytes(capacity, sizeof(Position));
    // 启用共享后，两个请求可各自列出相同的完整页。按每槽最大可寻址位置预留映射。
    const auto entries = (graph || c.prefixes) ? CacheBytes(c.slots.size(), c.requestPages) : c.limit.pages;
    if (entries > UINT32_MAX) throw std::overflow_error("MoE logical page count overflow");
    mapCapacity = uint32_t(entries);
    const auto maps = CacheBytes(CacheBytes(c.pools.size() / 2, mapCapacity), sizeof(Page));
    const auto spans = CacheBytes(CacheBytes(c.linearLayers, c.slots.size()), sizeof(Span));
    if (positions > SIZE_MAX || maps > SIZE_MAX - positions || spans > SIZE_MAX - positions - maps)
        throw std::overflow_error("MoE batch index overflow");
    bytes = positions + maps + spans;

    RequireWorkerCuda(cudaMallocHost(reinterpret_cast<void **>(&host), bytes), "MoE host index");
    try {
        device = static_cast<uint8_t *>(c.driver.Allocate(bytes));
    } catch (...) {
        cudaFreeHost(host);
        throw;
    }
}

BatchIndex::~BatchIndex() {
    cudaFree(device);
    cudaFreeHost(host);
}

void BatchIndex::Prepare(const std::vector<BatchItem> &items, cudaStream_t target,
                         const std::vector<uint32_t> *tokens, uint32_t graphRequests) {
    auto &c = *cache.impl;
    stream = nullptr;
    c.driver.CheckDevice();
    if (!target || items.size() > c.slots.size()) throw std::invalid_argument("invalid MoE batch index");
    if (graphRequests && (items.empty() || !tokens || graphRequests < items.size() ||
                          graphRequests > c.slots.size() || graphRequests > capacity))
        throw std::invalid_argument("invalid MoE graph request count");
    hasInput = false;
    rows = pages = samples = 0;
    requests = uint32_t(items.size());
    std::set<ContextRef> contexts;
    for (const auto &item : items) {
        const auto &slot = c.Match(item, Stage::Writing);
        const auto held = slot.pages.front().size();
        if (!contexts.insert(item.context).second || slot.stream != target || item.offset != rows ||
            item.count > capacity - rows || held > mapCapacity - pages ||
            held != c.limit.Required(item.start + item.count))
            throw std::invalid_argument("invalid MoE row or page mapping");
        if (tokens && (tokens->size() < rows + item.count ||
                       (item.phase == Phase::Decode && item.count != item.draftCount + 1) ||
                       (item.decodeToken && item.phase != Phase::Decode) || (item.sampleStep && !*item.sampleStep)))
            throw std::invalid_argument("invalid MoE token input");
        for (uint32_t j = 0; j < item.count; ++j) {
            const uint32_t sample = item.sampleStep && (item.draftCount || j + 1 == item.count) ? samples++ : UINT32_MAX;
            const uint32_t id = tokens ? (*tokens)[rows + j] : 0;
            new (host + size_t(rows + j) * sizeof(Position))
                Position{pages, item.start + j, id, sample, j ? nullptr : item.decodeToken};
        }
        rows += item.count;
        pages += uint32_t(held);
    }

    if (tokens && tokens->size() != rows) throw std::invalid_argument("extra MoE token input");
    // 真实请求靠前，补齐行完全脱离页池和请求槽。图内临时分数保留物理行号，图外只交付真实行。
    if (graphRequests > requests) {
        if (rows != requests || samples != rows ||
            std::any_of(items.begin(), items.end(), [](const BatchItem &item) {
                return item.phase != Phase::Decode || item.count != 1 || item.draftCount;
            }))
            throw std::invalid_argument("only ordinary MoE Decode can use graph padding");
        for (uint32_t i = requests; i < graphRequests; ++i)
            new (host + size_t(i) * sizeof(Position)) Position{UINT32_MAX, 0, 0, i, nullptr};
        rows = requests = samples = graphRequests;
    }

    // 图的参数保存每层页表和状态表的起始地址。实际历史页数变化不能改变这些地址。
    mapStride = graphRequests ? uint32_t(requests * c.requestPages) : pages;
    if (mapStride < pages || mapStride > mapCapacity) throw std::logic_error("invalid MoE graph page stride");
    size_t used = size_t(rows) * sizeof(Position);
    for (size_t layer = 0; layer < c.pools.size() / 2; ++layer) {
        for (const auto &item : items) {
            const auto view = cache.KV(item, layer);
            if (view.keys.size() != c.limit.Required(item.start + item.count) || view.values.size() != view.keys.size())
                throw std::logic_error("incomplete MoE layer map");
            for (size_t j = 0; j < view.keys.size(); ++j) {
                new (host + used) Page{static_cast<uint8_t *>(view.key) + view.keys[j] * c.pageBytes,
                                       static_cast<uint8_t *>(view.value) + view.values[j] * c.pageBytes};
                used += sizeof(Page);
            }
        }
        for (uint32_t i = pages; i < mapStride; ++i) {
            new (host + used) Page{};
            used += sizeof(Page);
        }
    }
    for (size_t layer = 0; layer < c.linearLayers; ++layer) {
        for (const auto &item : items) {
            const auto &slot = c.Match(item, Stage::Writing);
            new (host + used) Span{cache.LinearState(item, layer), item.offset, item.count, slot.bank,
                                   item.draftCount ? uint32_t(c.banks) : 0u,
                                   c.linearLayers * (c.windowBytes + c.matrixBytes) / 2};
            used += sizeof(Span);
        }
        for (uint32_t i = uint32_t(items.size()); i < requests; ++i) {
            new (host + used) Span{{nullptr, nullptr}, i, 0, 0, 0, 0};
            used += sizeof(Span);
        }
    }

    if (used) RequireWorkerCuda(cudaMemcpyAsync(device, host, used, cudaMemcpyHostToDevice, target), "MoE index upload");
    hasInput = tokens != nullptr;
    stream = target;
}

bool BatchIndex::Compatible(const Qwen35MoeText &cfg) const {
    const auto &c = *cache.impl;
    const auto storage = Cache::Storage(cfg, pageSize, 1, 1);
    return cfg.fullLayers == c.pools.size() / 2 && cfg.linearLayers == c.linearLayers &&
           cfg.positions == c.positions && storage.kvPool / cfg.fullLayers / 2 == c.pageBytes &&
           1ull + cfg.draftLimit == c.banks && storage.convolution / cfg.linearLayers / c.banks == c.windowBytes &&
           storage.recurrent / cfg.linearLayers / c.banks == c.matrixBytes;
}

const Page *BatchIndex::Pages(size_t layer) const {
    if (!stream || layer >= cache.impl->pools.size() / 2) throw std::out_of_range("invalid MoE batch KV layer");
    return reinterpret_cast<const Page *>(device + rows * sizeof(Position)) + layer * mapStride;
}

const Span *BatchIndex::Spans(size_t layer) const {
    const size_t full = cache.impl->pools.size() / 2;
    if (!stream || layer >= cache.impl->linearLayers) throw std::out_of_range("invalid MoE batch linear layer");
    const size_t offset = rows * sizeof(Position) + full * mapStride * sizeof(Page);
    return reinterpret_cast<const Span *>(device + offset) + layer * requests;
}

} // namespace weaveinfer::distributed::qwen35_moe

#include "compat_batch_executor.h"
#include "distributed/qwen3_limits.h"
#include "distributed/startup_schedule.h"
#include "executor_result.h"
#include "worker_collective.h"
#include "release_history.h"
#include "startup_cache.h"
#include "worker_memory.h"
#include "fastllm.h"
#include <algorithm>
#include <map>
#include <set>

namespace weaveinfer::distributed {
namespace {
using Code = ExecutorCode;
using Scope = ErrorScope;
constexpr uint32_t pageSize = 128;

/** 普通 TP 一次资源代次的本地执行进度。抢占恢复以新上下文重算已接受的历史。 */
struct Request {
    RequestKey key;       ///< 内部 UUID 与本代分配身份。
    ContextRef context;   ///< 仅在本次加载中有效的页表标识，不随批内行号变化。
    TokenBufferRef input; ///< 本代只读输入，含重算时先前已接受的输出。
    uint32_t capacity;    ///< 包含输入的最大有效位置数。
    uint64_t nextStep;    ///< 下一次需要采样的生成步，从一开始，中间块不递增。
    uint32_t computed{};  ///< 所有层都完成写入的连续位置数。
};

/** 本卡常驻权重和页池。公共采样器以共享引用借用分数矩阵，消费完毕后才能覆盖或卸载。 */
struct Runtime {
    const uint32_t positions; ///< 每请求逻辑容量，在共享池扩容前由部署配置确定。
    CudaMemoryDriver driver;              ///< 检查当前设备，分配与释放常驻分数区。
    Qwen3DeviceWeights weights;           ///< 本卡权重分片，晚于层执行器清理。
    std::unique_ptr<Qwen3LayerExecutor> layer; ///< 同一实例共用物理池、工作区及模型算子。
    ModelInfo info;                       ///< 预热并核算容量后发布的模型描述。
    CacheStorage storage{};               ///< 所有层的 K/V 数据容量，不含临时页表。
    uint32_t chunk;                       ///< 本卡预热验证过的最大输入分块。
    float *scores{};                      ///< 设备 FP32[slots,local_vocab]，仅有效采样行交给 Worker。
    std::map<RequestId, Request> active;   ///< 请求唯一索引，成功解除对应页引用后移除。
    ContextRef serial{};                  ///< 本次加载内单调递增，预热身份也不复用。
    bool isolated{};                      ///< 设备访问或回收结果不可信时置位，由进程组故障路径销毁。

    Runtime(const LoadParams &p, const Qwen3ShardLoader &loader)
        : positions(p.options.contextLimit), driver(p.parallel.device),
          weights(loader, cudaStreamPerThread, UINT64_MAX, p.options.modelStorageLimit, pageSize, positions),
          chunk(p.options.prefillLimit ? p.options.prefillLimit : positions) {}

    /** 加载失败且设备状态已确认，或正常卸载时调用。计算异常由 Worker 隔离。 */
    void Clear() {
        if (layer) {
            layer->Clear();
            layer.reset();
        }
        if (scores) driver.Release(std::exchange(scores, nullptr));
        weights.Clear();
    }

    /**
     * 用真实前向预热一个最大分块，按 Worker 剩余额度扩展本卡页池。
     * @param p 只在加载期间借用预算回调，保护采样区和下一次前向的临时峰值。
     * @param comm 当前副本通信组，所有 Rank 按相同分块执行预热。
     * @param reduce Worker 已初始化的同流归约器，层计算不重复建立通信资源。
     * @param features 模型适配器声明的能力，不含外层 Worker 负责的采样能力。
     */
    void Warmup(const LoadParams &p, ncclComm_t comm, ProcessAllReduce &reduce, const FeatureSet &features) {
        const auto &plan = weights.Plan();
        const auto slots = p.limits.slots;
        info = {p.modelType, std::string(plan.layerCount, 'F'), uint32_t(plan.vocabSize),
                uint32_t(plan.vocabBegin), uint32_t(plan.vocabCount), p.limits, features};
        for (const auto &tensor : plan.tensors)
            info.weights.insert(info.weights.end(), tensor.slices.begin(), tensor.slices.end());
        info.weightBytes = weights.DeviceBytes();
        info.residentScratch = slots * plan.vocabCount * sizeof(float);
        const uint64_t width = CacheBytes(plan.headDim, plan.kvHeadCount);
        const auto base = FullHistoryKV::Plan(positions, pageSize, CacheBytes(width, 2), CacheBytes(plan.layerCount, 2));
        if (info.weightBytes > p.options.modelStorageLimit)
            throw std::invalid_argument("invalid TP weight budget");
        const auto room = p.options.modelStorageLimit - info.weightBytes;
        if (weights.Offloaded()) throw std::invalid_argument("invalid TP resident weight budget");
        const bool history = base.totalBytes > room || width > INT32_MAX / (base.pages * pageSize);
        const bool scratch = history || info.residentScratch >= room - base.totalBytes;
        // 归约仅用于进入首轮联合预热前的容量裁决，避免有卡已经退出而其他卡仍提交集合通信。
        const auto local = !scratch ? 2u : (history || slots == 1) ? 0u : 1u;
        const auto status = p.parallel.world > 1 ? WorkerWarmupMin(comm, local) : local;
        if (!status) throw WarmupCapacityError("insufficient TP context capacity", false, true);
        if (status == 1) throw WarmupCapacityError("insufficient TP sampling rows", true);

        auto create = [&](uint64_t pages) {
            const auto bytes = CacheBytes(pages, base.totalBytes / base.pages);
            if (bytes >= room - info.residentScratch)
                throw WarmupCapacityError("no TP workspace after KV allocation");
            const size_t workspace = room - info.residentScratch - bytes;
            layer = std::make_unique<Qwen3LayerExecutor>(weights, cudaStreamPerThread, comm, reduce,
                                                         false, false, false, nullptr, int(pages), workspace);
            const auto pool = layer->KVUsage();
            if (pool.totalPages != pages || pool.freePages != pages)
                throw std::runtime_error("inconsistent TP pool capacity");
            info.capacity.pages = pages;
            storage.kvPool = bytes;
        };
        scores = static_cast<float *>(driver.Allocate(info.residentScratch));
        create(base.pages);
        WarmupMemory sample{};
        sample.weights = info.weightBytes;
        sample.kv = storage.kvPool;
        sample.vocab = info.vocabSize;
        sample.residentScratch = info.residentScratch;
        auto observe = [&] {
            const auto memory = driver.Info();
            sample.total = memory.total;
            sample.minFree = sample.samples ? std::min<uint64_t>(sample.minFree, memory.free) : memory.free;
            ++sample.samples;
        };

        layer->AddContext(++serial);
        observe();
        layer->AppendContext(serial, 0, std::vector<uint32_t>(chunk, 0), nullptr, scores, observe);
        layer->RemoveContext(serial);
        if (layer->KVUsage().freePages != base.pages) throw std::runtime_error("TP warmup retained KV");
        observe();
        p.options.recordWarmup(sample);
        const auto available = p.options.kvBudget(info.weightBytes, 0, storage.kvPool);
        if (available < storage.kvPool) throw WarmupCapacityError("insufficient TP KV capacity");
        auto maximum = std::min<uint64_t>(base.pages * slots, INT32_MAX / width / pageSize);
        if (p.options.cacheTokens) maximum = std::min<uint64_t>(maximum, ContextPages(p.options.cacheTokens));
        const auto pages = std::min(maximum, available / (base.totalBytes / base.pages));
        if (pages > base.pages) {
            layer->Clear();
            layer.reset();
            create(pages);
        }
        for (uint32_t i = 0; i < plan.layerCount; ++i)
            info.kvPools.push_back({i, pages, pages, pageSize, pageSize});
    }
};

/** 显式常驻入口的普通 TP 执行器。调度、设备采样、跨卡 Token 同步及结果槽归公共 Worker 管理。 */
class FullAttentionBatchExecutor final : public IModelExecutor {
    ncclComm_t comm;                            ///< 借用 Worker 已初始化的普通 TP 通信组。
    ProcessAllReduce &reduce;                  ///< 由本卡 Worker 持有并在模型卸载后关闭。
    std::string directory;                      ///< 与启动时分片索引绑定的目录。
    std::string modelType;                      ///< 本次注册固定的模型类型，不从请求反推。
    std::string contextPool;                    ///< 模型专属的回执命名空间，代次只在池内有效。
    FeatureSet features;                        ///< 由本次注册的适配器声明，加载时逐项核对。
    std::shared_ptr<const Qwen3ShardLoader> loader; ///< 仅读取本卡计划，不借用其他架构执行器。
    std::shared_ptr<Runtime> runtime;            ///< 加载成功后至本卡确认卸载期间有效。
    ReleaseHistory released;                    ///< 完整代次对应的历史回执，重复释放不触碰新代次。

    /** 同步前向已经结束，核对最后提交点后只解除本代页引用。重复指令返回原回执。 */
    Result<ReleaseInfo> Retire(RequestKey key, std::optional<ReleasePoint> point) {
        if (auto old = released.Find(key)) {
            if (point && !(point == old->preempt))
                return ExecutorError{Code::INVALID_STATE, Scope::Request, "conflicting TP release", key};
            return old->info;
        }
        if (!runtime || runtime->isolated)
            return ExecutorError{Code::NOT_READY, Scope::Worker, "TP unavailable", key};
        auto &r = *runtime;
        auto it = r.active.find(key.uuid);
        if (it == r.active.end())
            return ExecutorError{Code::REQUEST_NOT_FOUND, Scope::Request, "unknown TP request", key};
        const auto &req = it->second;
        if (!(req.key == key))
            return ExecutorError{Code::GENERATION_MISMATCH, Scope::Request, "stale TP release", key};
        if (point && (point->computed != req.computed || point->accepted != req.nextStep - 1))
            return ExecutorError{Code::INVALID_STATE, Scope::Request, "wrong TP release boundary", key};

        try {
            ReleaseInfo info{key, {{contextPool, req.context}}, {}};
            const auto before = r.layer->KVUsage().freePages;
            r.layer->RemoveContext(req.context);
            if (r.layer->KVUsage().freePages != before + (req.computed + pageSize - 1) / pageSize)
                throw std::logic_error("TP page release mismatch");
            r.active.erase(it);
            if (!released.Remember(info, point)) throw std::logic_error("duplicate TP receipt");
            return info;
        } catch (const std::exception &error) {
            r.isolated = true;
            return sync_worker::DeviceError(error, {Code::RESOURCE_UNKNOWN, Scope::Worker, error.what(), key});
        }
    }

    /**
     * 整批预检后按计划行序调用已有 Eager 前向。分块未到输入末尾时只追加 KV。
     * @param input 本卡已绑定结果槽的计算计划。仅单卡明确授权时隔离越界行。
     * @return 按原顺序返回进度，分数矩阵按有效采样行紧凑排列。设备错误交外层隔离。
     */
    Result<BatchSubmission> Submit(const BatchInput &input) {
        auto &r = *runtime;
        if (input.items.empty() || input.items.size() > r.info.capacity.slots || runtime.use_count() != 1)
            return ExecutorError{Code::BUSY, Scope::Batch, "invalid or busy TP batch"};

        const ResidentKVLimit limit{r.info.capacity.pages, pageSize};
        const bool isolate = input.allowInputRejection && input.items.size() > 1 && r.weights.Plan().worldSize == 1;
        std::set<ContextRef> owners;
        BatchReport report;
        LogitsView view{};
        view.stride = view.vocabCount = r.info.vocabCount;
        view.vocabBegin = r.info.vocabBegin;
        uint32_t offset = 0;
        uint64_t pages = 0;
        for (const auto &item : input.items) {
            const auto found = r.active.find(item.key.uuid);
            if (found == r.active.end())
                return ExecutorError{Code::REQUEST_NOT_FOUND, Scope::Request, "unknown TP batch request", item.key};
            const auto &req = found->second;
            if (!(req.key == item.key))
                return ExecutorError{Code::GENERATION_MISMATCH, Scope::Request, "stale TP batch request", item.key};
            const auto length = req.input->size();
            const uint64_t end = uint64_t(item.start) + item.count;
            const bool prefill = item.start < length;
            if (req.context != item.context || !owners.insert(item.context).second ||
                item.offset != offset || !item.count || item.count > UINT32_MAX - offset || item.start != req.computed ||
                item.draftCount || item.prepareDraft || !item.pageMap.empty() ||
                item.phase != (prefill ? Phase::Prefill : Phase::Decode) ||
                (prefill && (item.decodeToken || item.decodeId)) ||
                (!prefill && (item.count != 1 || !item.decodeToken || !item.decodeId || *item.decodeId >= r.info.vocabSize)) ||
                (!prefill && !item.sampleStep) || (item.sampleStep && *item.sampleStep != req.nextStep))
                return ExecutorError{Code::INVALID_STATE, Scope::Request, "invalid TP batch cursor", item.key};

            offset += item.count;
            const auto *message = prefill ? item.PrefillInputError(length, r.chunk) : nullptr;
            if (end > req.capacity || message) {
                ExecutorError error{Code::INVALID_ARGUMENT, Scope::Request,
                                    message ? message : "invalid TP input range", item.key};
                if (!isolate) return error;
                error.inputRejected = true;
                error.usage = ResourceUsage{limit.Required(req.computed), 1, 0};
                report.items.emplace_back(item.key, std::move(error));
                continue;
            }
            ItemProgress progress{};
            progress.start = item.start;
            progress.count = item.count;
            progress.allocated.pages = limit.Additional(item.start, item.count);
            pages += progress.allocated.pages;
            if (item.sampleStep) {
                progress.logitsRow = uint32_t(view.rows.size());
                view.rows.push_back({item.key, *item.sampleStep});
            }
            report.items.emplace_back(item.key, std::move(progress));
        }

        const auto free = r.layer->KVUsage().freePages;
        if (pages > free)
            return ExecutorError{Code::RESOURCE_EXHAUSTED, Scope::Batch, "insufficient TP KV pages"};
        for (size_t i = 0; i < input.items.size(); ++i) {
            const auto *progress = std::get_if<ItemProgress>(&report.items[i].second);
            if (!progress) continue;
            const auto &item = input.items[i];
            auto &req = r.active.at(item.key.uuid);
            std::vector<uint32_t> ids;
            if (item.phase == Phase::Decode) ids.push_back(*item.decodeId);
            else ids.assign(req.input->begin() + item.start, req.input->begin() + item.start + item.count);
            auto *row = progress->logitsRow ? r.scores + size_t(*progress->logitsRow) * view.stride : nullptr;
            r.layer->AppendContext(req.context, item.start, ids, item.decodeToken, row);
            req.computed += item.count;
            if (item.sampleStep) ++req.nextStep;
        }
        if (r.layer->KVUsage().freePages + pages != free)
            throw std::runtime_error("TP batch KV accounting mismatch");

        std::optional<LogitsView> output;
        if (!view.rows.empty()) {
            view.buffer.data = std::shared_ptr<const void>(runtime, r.scores);
            view.buffer.bytes = view.rows.size() * view.stride * sizeof(float);
            output = std::move(view);
        }
        return BatchSubmission{std::move(output), Completion<BatchReport>(std::move(report))};
    }

public:
    FullAttentionBatchExecutor(ncclComm_t group, ProcessAllReduce &local, BatchSource source)
        : comm(group), reduce(local), directory(std::move(source.directory)), modelType(std::move(source.type)),
          contextPool(std::move(source.pool)), features(std::move(source.features)), loader(std::move(source.loader)) {}

    /** 核对本卡分片和启动约束，只有实际预热与容量核算通过后才发布常驻实例。 */
    Result<ModelInfo> LoadModel(const LoadParams &p) override {
        const auto &plan = loader->Plan();
        const auto positions = p.options.contextLimit;
        if (runtime || !comm || p.modelDir != directory || p.modelType != modelType ||
            p.parallel.world != uint32_t(plan.worldSize) ||
            p.parallel.rank != uint32_t(plan.rank) || (plan.modelContext && plan.modelContext < positions) ||
            !plan.vocabSize || plan.vocabSize > 250000 || !plan.vocabCount || !plan.forwardUnsupportedReason.empty() ||
            !positions || positions > kMaxProcessPositions || p.limits.pages != ContextPages(positions) || !p.limits.slots || p.limits.slots > kMaxLocalRequests ||
            p.limits.bytes || p.options.precision != "float16" || p.options.pageSize != pageSize ||
            GetPageLen() != int(pageSize) || p.options.prefillLimit > positions || p.options.graph ||
            p.options.prefixCache || p.options.mtp || !p.options.recordWarmup || !p.options.kvBudget)
            return ExecutorError{Code::UNSUPPORTED, Scope::Operation, "unsupported TP batch model or configuration"};
        for (const auto &feature : p.required)
            if (std::find(features.begin(), features.end(), feature) == features.end())
                return ExecutorError{Code::UNSUPPORTED, Scope::Operation, "unsupported TP feature " + feature};

        try {
            CudaMemoryDriver(p.parallel.device).CheckDevice();
            auto next = std::make_shared<Runtime>(p, *loader);
            try {
                next->Warmup(p, comm, reduce, features);
            } catch (const WarmupCapacityError &e) {
                // 仅已同步并完成显存核对的容量错误可以重试。清理异常必须升级为加载失败。
                next->Clear();
                return ExecutorError{e.contextOnly ? Code::CONTEXT_CAPACITY :
                                     e.slotsOnly ? Code::SLOT_CAPACITY : Code::WARMUP_CAPACITY, Scope::Worker, e.what()};
            }
            auto response = next->info;
            runtime = std::move(next);
            return response;
        } catch (const std::exception &e) {
            return sync_worker::DeviceError(e, {Code::LOAD_FAILED, Scope::Worker, e.what()});
        }
    }

    /** 初始化仅创建页表。重算历史仍作输入，采样步从已接受输出之后继续。 */
    Completion<BeginInfo> BeginRequest(BeginParams p) override {
        auto reject = [&](Code code, const char *message) {
            return Completion<BeginInfo>(ExecutorError{code, Scope::Request, message, p.key});
        };
        if (!runtime || runtime->isolated) return reject(Code::NOT_READY, "TP unavailable");
        auto &r = *runtime;
        if (p.positionBegin || p.restore || p.retryPrefix || p.cancelled)
            return reject(Code::UNSUPPORTED, "unsupported TP restore mode");
        if (!p.key.generation || p.key.uuid == RequestId{} || !p.input || p.input->empty() ||
            p.input->size() > p.capacityTokens || p.capacityTokens > r.positions || p.accepted >= p.input->size() ||
            (p.accepted && p.key.generation == 1) ||
            std::any_of(p.input->begin(), p.input->end(), [&](uint32_t id) { return id >= r.info.vocabSize; }))
            return reject(Code::INVALID_ARGUMENT, "invalid TP request");
        if (const auto it = r.active.find(p.key.uuid); it != r.active.end())
            return reject(BeginConflict(it->second.key, p.key), "active TP request");
        if (released.AlreadyReleased(p.key))
            return reject(Code::GENERATION_MISMATCH, "already released TP generation");
        if (r.active.size() >= r.info.capacity.slots || r.serial == UINT64_MAX)
            return reject(Code::BUSY, "no free TP context");

        const auto id = ++r.serial;
        try {
            BeginInfo info{p.key, id, 0, {0, 1, 0}, false, contextPool};
            r.layer->AddContext(id);
            try {
                r.active.emplace(p.key.uuid, Request{p.key, id, std::move(p.input), p.capacityTokens, p.accepted + 1});
                return Completion<BeginInfo>(std::move(info));
            } catch (...) {
                r.active.erase(p.key.uuid);
                r.layer->RemoveContext(id);
                throw;
            }
        } catch (const std::bad_alloc &) {
            ExecutorError error{Code::RESOURCE_EXHAUSTED, Scope::Request, "TP context allocation failed", p.key};
            error.usage = ResourceUsage{};
            return Completion<BeginInfo>(std::move(error));
        } catch (const std::exception &e) {
            r.isolated = true;
            return Completion<BeginInfo>(ExecutorError{Code::RESOURCE_UNKNOWN, Scope::Worker, e.what(), p.key});
        }
    }

    /** 普通执行与抢占释放互斥。已开始前向后失败，禁止继续使用部分写入的本卡页。 */
    Result<BatchSubmission> ExecuteBatch(BatchInput input) override {
        if (!runtime || runtime->isolated) return ExecutorError{Code::NOT_READY, Scope::Worker, "TP unavailable"};
        if (input.localTokens || input.tokens.data || input.tokens.bytes || input.tokens.wait ||
            input.positions.data || input.positions.bytes || input.positions.wait || input.uncachedPosition ||
            input.graphRows || input.expertRows)
            return ExecutorError{Code::UNSUPPORTED, Scope::Operation, "unsupported TP batch input"};
        if (input.release) {
            if (!input.items.empty()) return ExecutorError{Code::INVALID_ARGUMENT, Scope::Batch, "mixed TP release"};
            auto receipt = Retire(input.release->key, input.release->point);
            if (auto *error = std::get_if<ExecutorError>(&receipt)) return *error;
            BatchReport report;
            report.release = std::get<ReleaseInfo>(std::move(receipt));
            return BatchSubmission{std::nullopt, Completion<BatchReport>(std::move(report))};
        }
        try {
            return Submit(input);
        } catch (const std::exception &e) {
            runtime->isolated = true;
            return sync_worker::DeviceError(e, {Code::COMPUTE_FAILED, Scope::Group, e.what()});
        }
    }

    /** 终止普通请求，禁止在结束原因尚未确定时归还。 */
    Completion<ReleaseInfo> EndRequest(EndParams p) override {
        if (p.reason == FinishReason::NONE)
            return Completion<ReleaseInfo>(ExecutorError{Code::INVALID_ARGUMENT, Scope::Request, "missing reason", p.key});
        return Completion<ReleaseInfo>(Retire(p.key, std::nullopt));
    }

    /** 只读查询。本卡物理容量与当前分配分开上报。 */
    Result<StateSnapshot> QueryState(const StateQuery &p) const override {
        StateSnapshot state{};
        if (!runtime && p.scope == QueryScope::Model && !p.cacheStorage && !p.uuid && !p.generation) return state;
        if (!runtime || runtime->isolated) return ExecutorError{Code::NOT_READY, Scope::Worker, "TP unavailable"};
        state.loaded = true;
        const auto &r = *runtime;
        if (p.scope == QueryScope::Release) return released.QueryRelease(p);
        if (p.scope == QueryScope::Request) {
            if (!p.uuid || *p.uuid == RequestId{} || p.cacheStorage || (p.generation && !*p.generation))
                return ExecutorError{Code::INVALID_ARGUMENT, Scope::Operation, "invalid TP query"};
            const auto it = r.active.find(*p.uuid);
            const RequestKey asked{*p.uuid, p.generation.value_or(0)};
            if (it == r.active.end())
                return ExecutorError{Code::REQUEST_NOT_FOUND, Scope::Operation, "unknown TP request", asked};
            const auto &req = it->second;
            if (p.generation && *p.generation != req.key.generation)
                return ExecutorError{Code::GENERATION_MISMATCH, Scope::Operation, "stale TP query", asked};
            state.request = RequestProgress{req.key, req.computed};
            state.usage = ResourceUsage{(req.computed + pageSize - 1) / pageSize, 1, 0};
        } else {
            if (p.uuid || p.generation || (p.cacheStorage && p.scope != QueryScope::Resources))
                return ExecutorError{Code::INVALID_ARGUMENT, Scope::Operation, "unexpected TP query key"};
            if (p.scope == QueryScope::Resources)
                state.usage = ResourceUsage{r.info.capacity.pages - r.layer->KVUsage().freePages, r.active.size(), 0};
            if (p.cacheStorage) state.storage = r.storage;
        }
        return state;
    }

    /** 当前常驻入口未启用前缀目录，不能用清空索引指令释放活动页。 */
    Result<ClearInfo> ClearCache(const ClearParams &) override {
        return ExecutorError{Code::UNSUPPORTED, Scope::Operation, "scheduled TP prefix cache disabled"};
    }

    /** 所有上下文和采样行解除引用后依次释放层、工作区和权重。 */
    Result<Done> UnloadModel() override {
        if (!runtime) return Done{};
        if (runtime->isolated) return ExecutorError{Code::RESOURCE_UNKNOWN, Scope::Worker, "TP isolated"};
        if (!runtime->active.empty() || runtime.use_count() != 1)
            return ExecutorError{Code::BUSY, Scope::Worker, "TP still in use"};
        try {
            runtime->Clear();
            released.Clear();
            runtime.reset();
            return Done{};
        } catch (const std::exception &e) {
            runtime->isolated = true;
            return sync_worker::DeviceError(e, {Code::RELEASE_FAILED, Scope::Worker, e.what()});
        }
    }
};
} // namespace

void RegisterFullAttentionBatch(ExecutorRegistry &registry, ncclComm_t comm, ProcessAllReduce &reduce,
                                BatchSource source) {
    const auto type = source.type;
    registry.Register(type, [comm, &reduce, source = std::move(source)] {
        return std::make_unique<FullAttentionBatchExecutor>(comm, reduce, source);
    });
}

} // namespace weaveinfer::distributed

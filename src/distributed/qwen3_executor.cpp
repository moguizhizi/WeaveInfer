#include "qwen3_executor.h"
#include "executor_result.h"
#include "distributed/context_limit.h"
#include "distributed/qwen3_generation.h"
#include "fastllm.h"
#include "release_history.h"
#include <algorithm>
#include <climits>

namespace weaveinfer::distributed {
namespace {
using Code = ExecutorCode;
using Scope = ErrorScope;

/** 普通 TP 的稠密 Qwen3 执行器。复用本卡已有算子和页池，不接触协调进程或控制连接。 */
class Qwen3Executor final : public IModelExecutor {
    /** 本次分配的本地进度。只有成功同步的前向才能推进位置和生成步。 */
    struct Request {
        BeginInfo begin;       ///< 本次身份、上下文和前缀恢复结果，取消后仅供收尾。
        uint32_t prompt;       ///< 原始输入长度，包含已恢复部分。
        uint32_t capacity;     ///< 含输入的逻辑容量上限。
        uint32_t computed{};   ///< 已恢复或计算完成的位置数。
        uint64_t nextStep{1};  ///< 下一个分数行对应的生成步，从 1 开始。
    };

    Qwen3Binding io;                              ///< 借用本卡服务和模型存储槽。
    std::string directory;                        ///< 已解析分片的目录，禁止错配加载计划。
    std::shared_ptr<const Qwen3ShardLoader> source; ///< 加载后解除对读取器的引用。
    RuntimeOptions options;                       ///< 加载后固定的页长、前缀和图选项。
    ModelInfo model;                              ///< 本 Rank 的词表及逻辑页容量。
    std::optional<Request> current;                ///< 旧 TP 协议同时只允许一条活动请求。
    ReleaseHistory released;                      ///< 各代次已完成的本卡回执，卸载时脱离本实例。
    ContextRef serial{};                          ///< 实例内递增的上下文编号，零无效。
    bool isolated{};                              ///< 设备失败后禁止复用，交由进程组隔离。

    /** 仅首次使用时创建页池。诊断和 PD 所建的本卡实例可直接沿用。 */
    Qwen3LayerExecutor &Layer() {
        if (!io.layer)
            io.layer = std::make_unique<Qwen3LayerExecutor>(*io.weights, io.stream, io.comm, io.reduce,
                                                           options.graph, options.prefixCache, false, io.cache);
        return *io.layer;
    }

    /** 按单请求已覆盖的位置统计逻辑页，不重复计算各层 K 和 V。 */
    uint64_t Pages(uint32_t tokens) const {
        return (uint64_t(tokens) + options.pageSize - 1) / options.pageSize;
    }

    /** 在任何状态修改前区分陌生请求与迟到代次。 */
    std::optional<ExecutorError> Check(const RequestKey &key) const {
        if (!io.weights || isolated) return ExecutorError{Code::NOT_READY, Scope::Worker, "model unavailable", key};
        if (!current || current->begin.key.uuid != key.uuid)
            return ExecutorError{Code::REQUEST_NOT_FOUND, Scope::Request, "unknown Qwen3 request", key};
        if (!(current->begin.key == key))
            return ExecutorError{Code::GENERATION_MISMATCH, Scope::Request, "stale Qwen3 generation", key};
        return std::nullopt;
    }

public:
    Qwen3Executor(Qwen3Binding binding, std::string path, std::shared_ptr<const Qwen3ShardLoader> loader)
        : io(binding), directory(std::move(path)), source(std::move(loader)) {}

    /** 核对本卡身份及分片，再上传 FP16 权重。权重诊断无需提前建立请求页池。 */
    Result<ModelInfo> LoadModel(const LoadParams &p) override {
        if (io.weights || io.layer || isolated || !source)
            return ExecutorError{Code::INVALID_STATE, Scope::Worker, "invalid Qwen3 load state"};
        const auto &plan = source->Plan();
        int device = -1;
        if (cudaGetDevice(&device) != cudaSuccess || device != p.parallel.device ||
            p.modelType != "qwen3" || p.modelDir != directory || plan.model != ShardModel::DenseQwen3 ||
            p.parallel.rank != uint32_t(plan.rank) || p.parallel.world != uint32_t(plan.worldSize) ||
            !plan.vocabSize || plan.vocabSize > UINT32_MAX || !plan.vocabCount ||
            plan.vocabBegin >= plan.vocabSize || plan.vocabCount > plan.vocabSize - plan.vocabBegin)
            return ExecutorError{Code::INVALID_ARGUMENT, Scope::Worker, "mismatched Qwen3 TP plan"};
        FeatureSet enabled{"text", "single_request", "host_logits", "request_identity"};
        if (p.options.graph) enabled.emplace_back("legacy_decode_graph");
        if (p.options.prefixCache) enabled.emplace_back("prefix_cache");
        if (p.options.precision != "float16" || !p.options.pageSize || p.options.pageSize != uint32_t(GetPageLen()) ||
            p.limits.slots || p.limits.bytes ||
            std::any_of(p.required.begin(), p.required.end(), [&](const auto &f) {
                return std::find(enabled.begin(), enabled.end(), f) == enabled.end();
            }))
            return ExecutorError{Code::UNSUPPORTED, Scope::Operation, "unsupported Qwen3 load options"};

        const uint64_t pages = DefaultKVPageCount(GetPageLen());
        if (p.limits.pages && p.limits.pages != pages)
            return ExecutorError{Code::UNSUPPORTED, Scope::Operation, "inconsistent Qwen3 page limit"};
        try {
            options = p.options;
            io.weights = std::make_unique<Qwen3DeviceWeights>(*source, io.stream, io.maxTensorBytes,
                                                              io.maxDeviceBytes, GetPageLen(), GetMaxTokens(),
                                                              p.options.contextLimit);
            if (options.graph && io.weights->Offloaded())
                throw std::runtime_error("CPU weight offload requires Eager execution");
            model = {p.modelType, std::string(plan.layerCount, 'F'), uint32_t(plan.vocabSize),
                     uint32_t(plan.vocabBegin), uint32_t(plan.vocabCount), {pages, 0, 0}, std::move(enabled)};
            source.reset();
            return model;
        } catch (const std::exception &e) {
            isolated = true;
            return sync_worker::DeviceError(e, {Code::LOAD_FAILED, Scope::Worker, e.what()});
        }
    }

    /** 仅建立上下文和恢复共同前缀。取消仍交付可收尾的身份，禁止据此执行首轮。 */
    Completion<BeginInfo> BeginRequest(BeginParams p) override {
        auto reject = [&](Code code, const char *why) {
            return Completion<BeginInfo>(ExecutorError{code, Scope::Request, why, p.key});
        };
        if (!io.weights || isolated) return reject(Code::NOT_READY, "model unavailable");
        if (p.accepted) return reject(Code::UNSUPPORTED, "Qwen3 compatibility path cannot replay generated history");
        if (current) return reject(BeginConflict(current->begin.key, p.key), "Qwen3 request already active");
        if (released.AlreadyReleased(p.key))
            return reject(Code::GENERATION_MISMATCH, "already released generation");
        if (!p.key.generation || p.key.uuid == RequestId{} || !p.input || p.input->empty() ||
            p.input->size() > p.capacityTokens || p.positionBegin > kMaxProcessPositions ||
            p.capacityTokens - 1 > kMaxProcessPositions - p.positionBegin)
            return reject(Code::INVALID_ARGUMENT, "invalid Qwen3 request capacity/position");
        // 在建页表和恢复前区分物理页不足、单请求上限和非法输入，避免将参数错误归为全组恢复失败。
        if (Pages(p.capacityTokens) > model.capacity.pages)
            return reject(Code::RESOURCE_EXHAUSTED, "Qwen3 request exceeds FT paged pool capacity");
        if (p.capacityTokens > io.weights->ContextLimit())
            return reject(Code::INVALID_ARGUMENT, "Qwen3 request exceeds context limit");
        if (std::any_of(p.input->begin(), p.input->end(), [&](uint32_t id) { return id >= model.vocabSize; }))
            return reject(Code::INVALID_ARGUMENT, "Qwen3 prefill token ID outside vocabulary");
        if (bool(p.restore) != options.prefixCache ||
            (p.restore && (!p.restore->sources.empty() || p.restore->tokens != p.input->size() - 1)))
            return reject(Code::UNSUPPORTED, "Qwen3 requires the local prefix lookup plan");

        BeginInfo info{p.key, ++serial, 0, {}, false, "qwen3.context"};
        try {
            info.restoredTokens = Layer().PrepareRequest(*p.input, p.capacityTokens, p.positionBegin, p.cancelled);
            info.usage.pages = Pages(info.restoredTokens);
        } catch (const Qwen3GenerationCancelled &) {
            info.cancelled = true;
        } catch (const std::exception &e) {
            isolated = true;
            return Completion<BeginInfo>(sync_worker::DeviceError(e, {Code::RESTORE_FAILED, Scope::Group, e.what(), p.key}));
        }
        current = Request{info, uint32_t(p.input->size()), p.capacityTokens, info.restoredTokens};
        return Completion<BeginInfo>(info);
    }

    /** 诊断使用独立身份和输入。普通 TP 只接受完整的未命中后缀或单步解码。 */
    Result<BatchSubmission> ExecuteBatch(BatchInput input) override {
        if (input.expertRows)
            return ExecutorError{Code::UNSUPPORTED, Scope::Batch, "unexpected expert parallel input"};
        if (isolated || !io.weights) return ExecutorError{Code::NOT_READY, Scope::Worker, "model unavailable"};
        if (input.graphRows)
            return ExecutorError{Code::UNSUPPORTED, Scope::Worker, "unavailable scheduled decode graph"};
        if (input.release || input.items.size() != 1 || input.tokens.data || input.positions.data)
            return ExecutorError{Code::UNSUPPORTED, Scope::Batch, "expected one local Qwen3 item"};
        const auto &item = input.items.front();
        const bool slot = input.deviceScoresOnly && item.phase == Phase::Decode;
        if (item.offset || !item.count || !item.pageMap.empty() || !item.sampleStep ||
            bool(item.decodeToken) != slot || item.decodeId.has_value() != slot ||
            (input.deviceScoresOnly && (input.uncachedPosition || input.localTokens)))
            return ExecutorError{Code::INVALID_ARGUMENT, Scope::Batch, "invalid Qwen3 batch layout", item.key};

        if (input.uncachedPosition) {
            if (!item.key.generation || item.key.uuid == RequestId{} || (current && current->begin.key == item.key) ||
                item.context || item.phase != Phase::Prefill || item.start || *item.sampleStep != 1 ||
                !input.localTokens || input.localTokens->size() != item.count)
                return ExecutorError{Code::INVALID_ARGUMENT, Scope::Batch, "invalid uncached Qwen3 batch", item.key};
        } else {
            if (auto error = Check(item.key)) return *error;
            const auto &req = *current;
            const bool prefill = req.computed < req.prompt;
            if (req.begin.cancelled || item.context != req.begin.context || item.start != req.computed ||
                *item.sampleStep != req.nextStep || item.phase != (prefill ? Phase::Prefill : Phase::Decode) ||
                (prefill && (item.count != req.prompt - req.computed || input.localTokens)) ||
                (!prefill && (item.count != 1 || (!slot && (!input.localTokens || input.localTokens->size() != 1)))))
                return ExecutorError{Code::INVALID_STATE, Scope::Request, "invalid Qwen3 range or step", item.key};
            if (item.count > req.capacity - req.computed)
                return ExecutorError{Code::RESOURCE_EXHAUSTED, Scope::Request, "Qwen3 request capacity exhausted", item.key};
            if (!prefill && (slot ? *item.decodeId : input.localTokens->front()) >= model.vocabSize)
                return ExecutorError{Code::INVALID_ARGUMENT, Scope::Request, "Qwen3 decode token ID outside vocabulary", item.key};
        }

        try {
            std::shared_ptr<const void> scores;
            std::vector<float> host;
            if (input.uncachedPosition)
                host = Layer().Prefill(*input.localTokens, *input.uncachedPosition, &scores);
            else if (item.phase == Phase::Prefill)
                host = Layer().ExecutePrefill(&scores, input.deviceScoresOnly);
            else
                host = Layer().Decode(slot ? *item.decodeId : input.localTokens->front(), &scores, item.decodeToken);
            if (!scores || host.size() != (input.deviceScoresOnly ? 0u : model.vocabCount))
                throw std::runtime_error("invalid Qwen3 local logits");
            DeviceBuffer buffer{std::move(scores), model.vocabCount * sizeof(float), {}};
            LogitsView view{std::move(buffer), model.vocabCount, model.vocabBegin, model.vocabCount,
                            {{item.key, *item.sampleStep}}, std::move(host)};
            ResourceUsage added{};
            if (!input.uncachedPosition) added.pages = Pages(item.start + item.count) - Pages(item.start);
            BatchReport report;
            report.items.emplace_back(item.key, ItemProgress{item.start, item.count, added, {}, 0});
            if (!input.uncachedPosition) {
                current->computed += item.count;
                ++current->nextStep;
            }
            return BatchSubmission{std::move(view), Completion<BatchReport>(std::move(report))};
        } catch (const std::exception &e) {
            isolated = true;
            auto error = sync_worker::DeviceError(e, {Code::COMPUTE_FAILED, Scope::Group, e.what(), item.key});
            return BatchSubmission{std::nullopt, Completion<BatchReport>(std::move(error))};
        }
    }

    /** 同步清理本代次并撤销请求对模型状态的引用。重复收尾返回原确认，不碰新请求。 */
    Completion<ReleaseInfo> EndRequest(EndParams p) override {
        if (p.reason == FinishReason::NONE)
            return Completion<ReleaseInfo>(ExecutorError{Code::INVALID_ARGUMENT, Scope::Request, "missing reason", p.key});
        if (auto found = released.Find(p.key)) return Completion<ReleaseInfo>(found->info);
        if (auto error = Check(p.key)) return Completion<ReleaseInfo>(*error);
        try {
            Layer().EndRequest();
        } catch (const std::exception &e) {
            isolated = true;
            return Completion<ReleaseInfo>(sync_worker::DeviceError(e, {Code::RELEASE_FAILED, Scope::Worker, e.what(), p.key}));
        }
        ReleaseInfo info{p.key, {{current->begin.contextPool, current->begin.context}}, {}};
        current.reset();
        if (!released.Remember(info)) {
            isolated = true;
            return Completion<ReleaseInfo>(ExecutorError{Code::RESOURCE_UNKNOWN, Scope::Worker,
                                                          "unconfirmed release receipt", p.key});
        }
        return Completion<ReleaseInfo>(std::move(info));
    }

    /** 返回已确认的请求进度或本卡最紧张的页池占用，不为查询建立页池。 */
    Result<StateSnapshot> QueryState(const StateQuery &p) const override {
        if (p.cacheStorage)
            return ExecutorError{Code::UNSUPPORTED, Scope::Operation, "legacy storage statistics unavailable"};
        StateSnapshot state{io.weights && !isolated, std::nullopt, std::nullopt};
        if (p.scope == QueryScope::Release) {
            if (!state.loaded) return ExecutorError{Code::NOT_READY, Scope::Worker, "model unavailable"};
            return released.QueryRelease(p);
        }
        if (p.scope == QueryScope::Request) {
            if (!p.uuid || *p.uuid == RequestId{} || (p.generation && !*p.generation))
                return ExecutorError{Code::INVALID_ARGUMENT, Scope::Operation, "invalid Qwen3 query"};
            const RequestKey asked{*p.uuid, p.generation.value_or(0)};
            if (!state.loaded) return ExecutorError{Code::NOT_READY, Scope::Worker, "model unavailable", asked};
            if (!current || current->begin.key.uuid != asked.uuid)
                return ExecutorError{Code::REQUEST_NOT_FOUND, Scope::Operation, "unknown Qwen3 request", asked};
            const auto key = current->begin.key;
            if (p.generation && !(key == asked))
                return ExecutorError{Code::GENERATION_MISMATCH, Scope::Operation, "stale Qwen3 query", asked};
            state.request = RequestProgress{key, current->computed};
            state.usage = ResourceUsage{Pages(current->computed), 0, 0};
        } else if (p.uuid || p.generation) {
            return ExecutorError{Code::INVALID_ARGUMENT, Scope::Operation, "unexpected request key"};
        } else if (p.scope == QueryScope::Resources && state.loaded) {
            try {
                const auto pool = io.layer ? io.layer->KVUsage() : Qwen3KVUsage{};
                state.usage = ResourceUsage{pool.totalPages - pool.freePages, 0, 0};
            } catch (const std::exception &e) {
                return sync_worker::DeviceError(e, {Code::RESOURCE_UNKNOWN, Scope::Worker, e.what()});
            }
        } else if (p.scope != QueryScope::Model) {
            return ExecutorError{Code::INVALID_STATE, Scope::Operation, "invalid Qwen3 query"};
        }
        return state;
    }

    /** 仅清理选中的索引。可淘汰页已经计入可用容量，不能再累加失效条目数。 */
    Result<ClearInfo> ClearCache(const ClearParams &p) override {
        if (!io.weights || isolated) return ExecutorError{Code::NOT_READY, Scope::Worker, "model unavailable"};
        if (p.kind != CacheKind::Prefix || std::holds_alternative<PrefixRange>(p.scope))
            return ExecutorError{Code::UNSUPPORTED, Scope::Operation, "unsupported Qwen3 prefix selection"};
        int layer = -1;
        if (auto target = std::get_if<LayerPrefixes>(&p.scope)) {
            if (target->layer >= io.weights->Plan().layerCount || target->layer > INT_MAX)
                return ExecutorError{Code::INVALID_ARGUMENT, Scope::Operation, "invalid paged cache layer"};
            layer = int(target->layer);
        }

        if (!io.layer && !options.prefixCache) return ClearInfo{};
        try {
            auto &local = Layer();
            const auto before = local.RequestInfo().prefix.entries;
            const auto free = local.KVUsage().freePages;
            local.ClearPrefixCache(layer);
            const auto after = local.RequestInfo().prefix.entries;
            const auto pool = local.KVUsage();
            if (after > before || pool.freePages < free) throw std::runtime_error("inconsistent Qwen3 cache clear");
            return ClearInfo{before - after, pool.freePages - free, pool.totalPages - pool.freePages};
        } catch (const std::exception &e) {
            isolated = true;
            return sync_worker::DeviceError(e, {Code::RESOURCE_UNKNOWN, Scope::Worker, e.what()});
        }
    }

    /** 活动请求必须先收尾。层执行器先解除图和缓存引用，最后释放所借权重。 */
    Result<Done> UnloadModel() override {
        if (isolated || current) return ExecutorError{Code::BUSY, Scope::Worker, "Qwen3 model still in use"};
        if (!io.weights) return ExecutorError{Code::NOT_READY, Scope::Worker, "Qwen3 model not loaded"};
        try {
            if (io.layer) {
                io.layer->Clear();
                io.layer.reset();
            }
            io.weights->Clear();
            io.weights.reset();
            released.Clear();
            return Done{};
        } catch (const std::exception &e) {
            isolated = true;
            return sync_worker::DeviceError(e, {Code::RELEASE_FAILED, Scope::Worker, e.what()});
        }
    }
};
} // namespace

void RegisterQwen3Dense(ExecutorRegistry &registry, Qwen3Binding binding, const std::string &directory,
                        std::shared_ptr<const Qwen3ShardLoader> loader) {
    if (!loader || loader->Plan().model != ShardModel::DenseQwen3)
        throw std::invalid_argument("expected dense Qwen3 TP weights");
    registry.Register("qwen3", [binding, directory, loader = std::move(loader)] {
        return std::make_unique<Qwen3Executor>(binding, directory, loader);
    });
}
} // namespace weaveinfer::distributed

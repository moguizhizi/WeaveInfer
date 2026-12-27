#include "qwen35_executor.h"
#include "model.h"
#include "qwen3_5.h"
#include "qwen35_conv_history.h"
#include "qwen35_paged_kv.h"
#include "qwen35_weights.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime_api.h>
#include <mutex>

namespace weaveinfer::distributed {
namespace {
using Code = ExecutorCode;
using Scope = ErrorScope;
using qwen35::DenseLayout;

/**
 * 单卡稠密执行器加载时确定的线性注意力状态规格，所有线性层共用。
 * 请求持有实际矩阵。设备内存由算子按 KV 或 VK 顺序读写，Data 的逻辑维度和步长不变。
 */
struct RecurrentLayout {
    int heads{};     ///< 本卡 V 头数量，每头独立更新一份矩阵。
    int keyDim{};    ///< 逻辑矩阵的行数 K。
    int valueDim{};  ///< 逻辑矩阵的列数 V。

    /**
     * 核对本卡递归状态的逻辑形状、连续步长和实际存储容量。
     * @param state 当前请求单层 FP16 活动矩阵，物理布局由转置标记决定。
     * @return 可供进程单卡前向继续读写时返回 true。
     */
    bool Valid(const Data &state) const {
        const uint64_t perHead = uint64_t(keyDim) * valueDim;
        const uint64_t elements = uint64_t(heads) * perHead;
        return heads > 0 && keyDim > 0 && valueDim > 0 && state.isLinearAttention && !state.isPagedKVCache &&
               state.dataDevice == DataDevice::CUDA && state.cudaData && state.dataType == DataType::FLOAT16 &&
               state.dims.size() == 4 && state.dims[0] == 1 && state.dims[1] == heads &&
               state.dims[2] == keyDim && state.dims[3] == valueDim && state.strides.size() == 4 &&
               state.strides[0] == elements && state.strides[1] == perHead &&
               state.strides[2] == uint64_t(valueDim) && state.strides[3] == 1 &&
               state.GetBytes() == elements * sizeof(uint16_t) && state.expansionSize == elements &&
               state.expansionBytes == elements * sizeof(uint16_t);
    }

    /**
     * 仅在诊断开启时按物理顺序保存原始 FP16 位模式，交由独立检查器还原逻辑坐标。
     * @param file 本次前向独占的记录文件，由执行器关闭，设备读取或写入失败时抛出异常。
     * @param layer 模型层号，从零开始。
     * @param event 转换边界或实际完成更新的算子类型。
     * @param state 当前层的借用矩阵，返回前结束读取，不保留设备指针。
     */
    void Write(std::FILE *file, int layer, Qwen3_5Model::RecurrentEvent event, const Data &state) const {
        if (!Valid(state))
            throw std::runtime_error("invalid Qwen3.5 recurrent layout at layer " + std::to_string(layer));

        std::vector<uint16_t> data(state.expansionSize);
        if (cudaStreamSynchronize(cudaStreamPerThread) != cudaSuccess ||
            cudaMemcpy(data.data(), state.cudaData, state.GetBytes(), cudaMemcpyDeviceToHost) != cudaSuccess)
            throw std::runtime_error("cannot read Qwen3.5 recurrent matrix at layer " + std::to_string(layer));

        const uint64_t header[] = {uint64_t(layer), uint64_t(event), uint64_t(heads), uint64_t(keyDim),
                                   uint64_t(valueDim), uint64_t(state.isLinearAttentionTransposed), state.GetBytes()};
        if (std::fwrite(header, sizeof(header), 1, file) != 1 ||
            std::fwrite(data.data(), sizeof(uint16_t), data.size(), file) != data.size())
            throw std::runtime_error("cannot write Qwen3.5 recurrent matrix at layer " + std::to_string(layer));
    }
};

/** 对照模型计划检查本卡实际保留的张量，校验通过后才能绑定注意力投影。 */
void CheckWeights(const Qwen3_5Model &model, const ModelInfo &plan, const DenseLayout &layout) {
    const auto &weights = model.weight.weight;
    const auto &root = Qwen3_5Model::language_prefix;
    const auto &c = layout.config;
    for (const auto &target : layout.targets) {
        const auto it = weights.find(target.name);
        if (it == weights.end()) throw std::runtime_error("missing loaded weight: " + target.name);
        const auto &weight = it->second;
        const auto dtype = target.fp32 ? DataType::FLOAT32 : DataType::FLOAT16;
        if (weight.dims != std::vector<int>(target.shape.begin(), target.shape.end()) ||
            weight.dataType != dtype || weight.isFake ||
            weight.dataDevice != (target.hostNorm ? DataDevice::CPU : DataDevice::CUDA) ||
            (target.hostNorm ? !weight.cpuData : (!weight.cudaData || weight.cudaDataBorrowed)))
            throw std::runtime_error("invalid loaded shape, precision or storage: " + target.name);
    }
    const auto &input = weights.at(root + "embed_tokens.weight");
    const auto &head = weights.at("lm_head.weight");
    const bool tied = layout.output != "lm_head.weight";
    if (head.dataType != input.dataType || head.isFake != tied || (head.cudaData == input.cudaData) != tied)
        throw std::runtime_error("invalid Qwen3.5 weight binding: lm_head.weight");
    const auto &embedding = input.dims;
    if (plan.layerPlanId != c.layers || model.block_cnt != int(c.layers.size()) || model.embed_dim != int(c.hidden) ||
        model.num_attention_heads != int(c.qHeads) || model.head_dim != int(c.headDim) ||
        model.max_positions != int(c.maxPositions) || model.rotary_dim != int(c.rotaryDim))
        throw std::invalid_argument("loaded Qwen3.5 model differs from text configuration");
    if (embedding.size() != 2 || embedding[0] != int(plan.vocabSize) || embedding[1] != int(c.hidden) ||
        weights.at("lm_head.weight").dims != embedding)
        throw std::invalid_argument("invalid Qwen3.5 embedding or LM head");
    for (size_t i = 0; i < plan.layerPlanId.size(); ++i) {
        const auto prefix = root + "layers." + std::to_string(i) + ".";
        if (weights.at(prefix + "mlp.down_proj.weight").dims != std::vector<int>{int(c.hidden), int(c.mlp)})
            throw std::invalid_argument("Qwen3.5 weight layout mismatch at layer " + std::to_string(i));
    }
}

/** GPU Worker 的稠密单卡实例。权重常驻，当前路径只允许一个活动请求，逐层状态由请求独占。 */
class DenseExecutor final : public IModelExecutor {
    /** 与本次分配绑定的缓存和进度。销毁时由 ResponseContext 解除分页缓存引用。 */
    struct Request {
        BeginParams params;        ///< 持有 Prompt，直到收尾完成。
        ContextRef handle{};       ///< 本实例内单调递增，不能作为全局身份。
        ResponseContext cache;     ///< 每层分别持有 KV 或卷积历史及递归状态。
        uint32_t computed{};       ///< 已完成的输入位置数。
        uint64_t nextStep{1};      ///< 下一次需要输出分数的生成步。
    };
    std::unique_ptr<basellm> owner;       ///< 由 Worker 加载、卸载的模型。
    Qwen3_5Model *model = nullptr;        ///< 借用 owner，卸载时清空。
    ModelInfo plan;                       ///< 模型实例固定的布局和容量。
    qwen35::KVLayout kvLayout;            ///< 来自本次加载配置的 TP1 全注意力页布局。
    std::string kvTraceDir;               ///< 非空时才采集第一个页边界，目录由验收进程独占。
    qwen35::ConvLayout convLayout;        ///< 本卡线性注意力的 QKV 通道、固定窗口和输入投影宽度。
    std::string convTraceDir;             ///< 仅诊断时提供的卷积记录目录，卸载后清空。
    RecurrentLayout recurrentLayout;      ///< 来自本卡模型配置，卸载后清空。
    std::string recurrentTraceDir;        ///< 加载时读取，空目录表示不采集递归矩阵。
    bool traceLayers{};                   ///< 加载时按环境开关启用本实例层序诊断，卸载时清空。
    std::unique_ptr<Request> current;     ///< 独占当前代次的缓存。
    ContextRef serial{};                  ///< 实例生命期内不复用编号。
    std::optional<ReleaseInfo> released;  ///< 最近一次成功归还的回执。
    bool isolated{};                      ///< 计算失效后不再接受新任务。

    /** 按本卡实际使用的页表统计逻辑页，K 和 V 不重复计数。 */
    ResourceUsage Usage() const {
        if (!current) return {};
        ResourceUsage usage{0, 1, 0};
        for (const auto &kv : current->cache.pastKeyValues)
            usage.pages = std::max<uint64_t>(usage.pages, kv.first.pageIndex.size());
        return usage;
    }

    /** 确认全注意力缓存能共用本轮 Decode 索引，线性层已产生两份设备状态。 */
    bool CacheReady(uint32_t end) const {
        const auto &layers = current->cache.pastKeyValues;
        if (!end || layers.size() != plan.layerPlanId.size()) return false;
        const std::vector<int> *decodePages = nullptr;
        for (size_t i = 0; i < layers.size(); ++i) {
            const auto &[key, value] = layers[i];
            if (model->IsLinearAttentionLayer(int(i))) {
                if (!convLayout.Valid(key) || !recurrentLayout.Valid(value)) return false;
                continue;
            }

            // 当前单卡前向中，所有全注意力层的融合 Decode 复用首层生成的插入页号和页表。
            if (!kvLayout.Valid(key, int(end)) || !kvLayout.Valid(value, int(end)) ||
                key.pagedKVCacheData == value.pagedKVCacheData || key.pageIndex != value.pageIndex ||
                (decodePages && key.pageIndex != *decodePages)) return false;
            decodePages = &key.pageIndex;
        }
        return decodePages != nullptr;
    }

    /** 首版独占本卡页池，结束回执必须有每层 K、V 两个池的实际归还证据。 */
    bool PagesReturned() const {
        for (size_t i = 0; i < plan.layerPlanId.size(); ++i) {
            if (model->IsLinearAttentionLayer(int(i))) continue;
            for (bool key : {true, false}) {
                auto *pool = model->GetPagedKVCacheManager(int(i), key);
                if (!pool) return false;
                std::lock_guard<std::mutex> lock(pool->pageIndexLocker);
                if (pool->pageLen != 128 || pool->maxPages < 16 || pool->FreePageCount() != pool->maxPages ||
                    pool->pageRefCount.size() != size_t(pool->maxPages) ||
                    std::any_of(pool->pageRefCount.begin(), pool->pageRefCount.end(), [](int n) { return n != 0; }))
                    return false;
            }
        }
        return true;
    }

    /** 检查请求身份，旧代次操作不得修改当前上下文。 */
    std::optional<ExecutorError> Check(const RequestKey &key) const {
        if (!current || key.uuid != current->params.key.uuid)
            return ExecutorError{Code::REQUEST_NOT_FOUND, Scope::Request, "unknown request", key};
        if (!(key == current->params.key))
            return ExecutorError{Code::GENERATION_MISMATCH, Scope::Request, "stale generation", key};
        return std::nullopt;
    }

public:
    /** 加载本卡 FP16 文本模型并预热。拒绝将未支持的配置交给其他执行路径。 */
    Result<ModelInfo> LoadModel(const LoadParams &p) override {
        if (owner || isolated) return ExecutorError{Code::BUSY, Scope::Worker, "executor unavailable"};
        if (p.parallel.rank || p.parallel.world != 1 || p.modelType != "qwen3_5" ||
            p.options.precision != "float16" || p.options.graph || p.options.prefixCache ||
            p.options.pageSize != 128 || p.limits.pages != 16 || p.limits.slots != 1 ||
            p.limits.bytes || GetWeaveInferEnv().cudaGraph || GetWeaveInferEnv().skipWarmup)
            return ExecutorError{Code::UNSUPPORTED, Scope::Operation, "requires TP1 FP16 eager and 2048 positions"};
        std::unique_ptr<Qwen3_5Model> loaded;
        try {
            DenseLayout next;
            auto info = qwen35::ReadPlan(p, next);
            const auto &config = next.config;
            const uint64_t vWidth = uint64_t(config.valueHeads) * config.valueDim;
            const uint64_t channels = 2ULL * config.keyHeads * config.keyDim + vWidth;
            const uint64_t projection = channels + vWidth + 2ULL * config.valueHeads;
            if (projection > INT32_MAX || channels * config.kernel > INT32_MAX ||
                !config.keyDim || vWidth > uint64_t(INT32_MAX) / config.keyDim)
                throw std::invalid_argument("Qwen3.5 linear attention dimensions exceed int32");

            for (const auto &feature : p.required)
                if (std::find(info.enabled.begin(), info.enabled.end(), feature) == info.enabled.end())
                    return ExecutorError{Code::UNSUPPORTED, Scope::Operation, feature};

            // Worker 独立进程不继承旧线程 TP 拓扑和可选生成路径。
            unsetenv("WEAVEINFER_TP");
            unsetenv("WEAVEINFER_QWEN35_THREAD_TP");
            setenv("WEAVEINFER_PREFIX_CACHE", "0", 1);
            setenv("WEAVEINFER_QWEN35_ENABLE_MTP", "0", 1);
            if (cudaSetDevice(p.parallel.device) != cudaSuccess) throw std::runtime_error("invalid CUDA device");
            SetDeviceMap({{"cuda:" + std::to_string(p.parallel.device), 1}});
            SetCudaEmbedding(true);
            SetPageLen(128);
            SetMaxTokens(2048);
            loaded = std::make_unique<Qwen3_5Model>();
            auto *q = loaded.get();
            auto receipt = qwen35::LoadWeights(*q, next, p.parallel.device);
            if (!q->CanUseGPUForward()) throw std::runtime_error("Qwen3.5 CUDA forward unavailable");
            CheckWeights(*q, info, next);
            q->BindProcessLayerPlan(info.layerPlanId);
            const char *trace = std::getenv("WEAVEINFER_QWEN35_LAYER_TRACE");
            traceLayers = trace && std::string(trace) == "1";
            if (traceLayers) {
                std::string order;
                for (int i = 0; i < q->block_cnt; ++i) order += q->IsLinearAttentionLayer(i) ? 'L' : 'F';
                std::fprintf(stderr, "QWEN35_LAYERS plan=%s\n", order.c_str());
            }

            q->SetDataType(DataType::FLOAT16);
            q->SetKVCacheDataType(DataType::FLOAT16);
            q->maxBatch = 1;
            q->chunkedPrefillSize = 2048;
            q->AutoWarmup();
            if (cudaDeviceSynchronize() != cudaSuccess || GetPageLen() != 128 || GetMaxTokens() < 2048)
                throw std::runtime_error("Qwen3.5 warmup or capacity check failed");
            kvLayout = {int(p.options.pageSize), int(next.config.kvHeads), int(next.config.headDim)};
            if (const auto *dir = std::getenv("WEAVEINFER_QWEN35_KV_TRACE_DIR")) kvTraceDir = dir;
            recurrentLayout = {int(config.valueHeads), int(config.keyDim), int(config.valueDim)};
            if (const auto *dir = std::getenv("WEAVEINFER_QWEN35_RECURRENT_TRACE_DIR")) recurrentTraceDir = dir;
            convLayout = {int(channels), int(config.kernel), int(projection)};
            if (const auto *dir = std::getenv("WEAVEINFER_QWEN35_CONV_TRACE_DIR")) convTraceDir = dir;
            plan = info;
            owner = std::move(loaded);
            model = q;
            info.weights = std::move(receipt);
            return info;
        } catch (const std::exception &e) {
            isolated = true;
            std::string reason = "LOAD_FAILED gpu=" + std::to_string(p.parallel.device) +
                                 " rank=" + std::to_string(p.parallel.rank) + " " + e.what();
            // 读取线程已全部退出。若无法确认设备静止，禁止析构复用，交给故障 Worker 退出时销毁。
            if (loaded) {
                const auto status = cudaDeviceSynchronize();
                if (status != cudaSuccess) {
                    loaded.release();
                    reason += std::string("; device access unconfirmed: ") + cudaGetErrorString(status);
                }
            }
            return ExecutorError{Code::LOAD_FAILED, Scope::Worker, std::move(reason)};
        }
    }

    /** 初始化只建立请求记录。首个 Prefill 由后续批次触发。 */
    Completion<BeginInfo> BeginRequest(BeginParams p) override {
        auto reject = [&](Code code, const char *why) {
            return Completion<BeginInfo>(ExecutorError{code, Scope::Request, why, p.key});
        };
        if (!model || isolated) return reject(Code::NOT_READY, "model unavailable");
        if (current) return reject(current->params.key.uuid == p.key.uuid ? Code::REQUEST_EXISTS : Code::BUSY,
                                   "request slot in use");
        if (p.restore || p.positionBegin || p.cancelled) return reject(Code::UNSUPPORTED, "restore not enabled");
        if (!p.key.generation || p.key.uuid == RequestId{} || !p.input || p.input->empty() ||
            p.input->size() > p.capacityTokens || p.capacityTokens > 2048 ||
            std::any_of(p.input->begin(), p.input->end(), [&](uint32_t t) { return t >= plan.vocabSize; }))
            return reject(Code::INVALID_ARGUMENT, "invalid request shape or token");
        if (released && p.key.uuid == released->key.uuid && p.key.generation <= released->key.generation)
            return reject(Code::GENERATION_MISMATCH, "already released generation");

        auto next = std::make_unique<Request>();
        next->params = std::move(p);
        next->handle = ++serial;
        next->cache.Init(model->block_cnt, DataType::FLOAT16, DataType::FLOAT16);
        current = std::move(next);
        return Completion<BeginInfo>(BeginInfo{current->params.key, current->handle, 0, Usage()});
    }

    /** 核对连续区间后执行整段或分块 Prefill、单步 Decode。提交后的错误经完成句柄报告。 */
    Result<BatchSubmission> ExecuteBatch(BatchInput input) override {
        if (isolated || !model) return ExecutorError{Code::NOT_READY, Scope::Worker, "model unavailable"};
        if (input.items.size() != 1 || input.tokens.data || input.positions.data || input.uncachedPosition)
            return ExecutorError{Code::UNSUPPORTED, Scope::Batch, "expected one local item"};
        const auto &item = input.items.front();
        if (auto error = Check(item.key)) return *error;
        auto &req = *current;
        auto &prompt = *req.params.input;
        const bool prefill = req.computed < prompt.size();
        const uint64_t end = uint64_t(item.start) + item.count;
        const bool sample = end >= prompt.size();
        if (item.offset || !item.count || item.start != req.computed || item.context != req.handle ||
            !item.pageMap.empty() || end > req.params.capacityTokens ||
            item.phase != (prefill ? Phase::Prefill : Phase::Decode) ||
            (prefill && (end > prompt.size() || input.localTokens)) ||
            (!prefill && (item.count != 1 || !input.localTokens || input.localTokens->size() != 1 ||
                          input.localTokens->front() >= plan.vocabSize)) ||
            item.sampleStep.has_value() != sample || (sample && *item.sampleStep != req.nextStep))
            return ExecutorError{Code::INVALID_STATE, Scope::Request, "invalid step, range or context", item.key};

        const auto before = Usage();
        std::vector<uint32_t> ids;
        if (prefill) ids.assign(prompt.begin() + item.start, prompt.begin() + end);
        else ids = *input.localTokens;
        auto logits = std::make_shared<Data>();
        std::unique_ptr<qwen35::KVProbe> probe;
        std::unique_ptr<std::FILE, decltype(&std::fclose)> convFile(nullptr, std::fclose);
        std::unique_ptr<std::FILE, decltype(&std::fclose)> recurrentFile(nullptr, std::fclose);
        Qwen3_5Model::ProcessTrace trace;
        try {
            const auto tracePath = [&](const std::string &dir, const char *prefix) {
                return dir + "/" + prefix + "_" + std::to_string(req.handle) + "_" +
                       std::to_string(item.key.generation) + "_" + std::to_string(item.start) + "_" +
                       std::to_string(item.count) + (prefill ? "_prefill.bin" : "_decode.bin");
            };
            if (!kvTraceDir.empty() && int(end) > kvLayout.pageLen - 2 && int(item.start) <= kvLayout.pageLen) {
                const auto file = tracePath(kvTraceDir, "kv");
                probe = std::make_unique<qwen35::KVProbe>(file, kvLayout, int(item.start), int(end));
                trace.beforeAppend = [&probe](int layer, const Data &key, const Data &value) {
                    probe->BeforeAppend(layer, false, key);
                    probe->BeforeAppend(layer, true, value);
                };
            }
            if (!recurrentTraceDir.empty()) {
                recurrentFile.reset(std::fopen(tracePath(recurrentTraceDir, "recurrent").c_str(), "wbx"));
                if (!recurrentFile) throw std::runtime_error("cannot create Qwen3.5 recurrent trace");
                trace.recurrent = [this, &recurrentFile](
                        int layer, Qwen3_5Model::RecurrentEvent event, const Data &state) {
                    recurrentLayout.Write(recurrentFile.get(), layer, event, state);
                };
            }
            if (!convTraceDir.empty()) {
                convFile.reset(std::fopen(tracePath(convTraceDir, "conv").c_str(), "wbx"));
                if (!convFile) throw std::runtime_error("cannot create Qwen3.5 convolution trace");
                trace.convHistory = [this, &convFile, count = int(item.count)](
                        int layer, const Data &merged, const Data &history, bool fusedPrefill) {
                    convLayout.Write(convFile.get(), layer, count, merged, history, fusedPrefill);
                };
            }

            model->ForwardProcessTokens(ids, item.start, req.cache, *logits, !sample,
                                        (traceLayers || probe || convFile || recurrentFile) ? &trace : nullptr);
            if (cudaStreamSynchronize(cudaStreamPerThread) != cudaSuccess ||
                (sample && (logits->dataDevice != DataDevice::CUDA || !logits->cudaData ||
                 logits->dataType != DataType::FLOAT32 || logits->Count(0) != plan.vocabSize)))
                throw std::runtime_error("invalid CUDA logits or forward failure");

            if (!CacheReady(uint32_t(end))) {
                isolated = true;
                return BatchSubmission{std::nullopt, Completion<BatchReport>(ExecutorError{
                    Code::RESOURCE_UNKNOWN, Scope::Worker, "inconsistent hybrid cache layout or progress", item.key})};
            }
            if (probe) {
                for (int i = 0; i < model->block_cnt; ++i) {
                    if (model->IsLinearAttentionLayer(i)) continue;
                    const auto &[key, value] = req.cache.pastKeyValues[i];
                    probe->AfterAppend(i, false, key);
                    probe->AfterAppend(i, true, value);
                }
                probe->Finish();
            }
            if (recurrentFile && std::fclose(recurrentFile.release()) != 0)
                throw std::runtime_error("cannot close Qwen3.5 recurrent trace");
            if (convFile && std::fclose(convFile.release()) != 0)
                throw std::runtime_error("cannot close Qwen3.5 convolution trace");
        } catch (const std::exception &e) {
            isolated = true;
            auto status = cudaDeviceSynchronize();
            ExecutorError failure{status == cudaSuccess ? Code::COMPUTE_FAILED : Code::RESOURCE_UNKNOWN,
                                  Scope::Worker, e.what(), item.key, int(status)};
            return BatchSubmission{std::nullopt, Completion<BatchReport>(failure)};
        }

        const auto after = Usage();
        if (after.pages < before.pages) {
            isolated = true;
            return BatchSubmission{std::nullopt, Completion<BatchReport>(ExecutorError{
                Code::RESOURCE_UNKNOWN, Scope::Worker, "inconsistent hybrid cache progress", item.key})};
        }
        if (traceLayers) {
            std::fprintf(stderr, "QWEN35_LAYERS context=%llu generation=%llu phase=%s start=%u count=%u layers=%s\n",
                         static_cast<unsigned long long>(req.handle), static_cast<unsigned long long>(item.key.generation),
                         prefill ? "prefill" : "decode", item.start, item.count, trace.visited.c_str());
        }
        req.computed = uint32_t(end);
        ItemProgress progress{item.start, item.count, {after.pages - before.pages, 0, 0}, {}, std::nullopt};
        std::optional<LogitsView> view;
        if (sample) {
            const auto vocab = plan.vocabSize;
            DeviceBuffer buffer{std::shared_ptr<const void>(logits, logits->cudaData), sizeof(float) * vocab, {}};
            view = LogitsView{std::move(buffer), vocab, 0, vocab, {{item.key, req.nextStep++}}};
            progress.logitsRow = 0;
        }
        BatchReport report;
        report.items.emplace_back(item.key, progress);
        return BatchSubmission{std::move(view), Completion<BatchReport>(std::move(report))};
    }

    /** 同步确认本卡最后一次访问，再销毁请求缓存。重复通知只返回原回执。 */
    Completion<ReleaseInfo> EndRequest(EndParams p) override {
        if (p.reason == FinishReason::NONE)
            return Completion<ReleaseInfo>(ExecutorError{Code::INVALID_ARGUMENT, Scope::Request, "missing reason", p.key});
        if (released && released->key == p.key) return Completion<ReleaseInfo>(*released);
        if (auto error = Check(p.key)) return Completion<ReleaseInfo>(*error);
        auto status = cudaDeviceSynchronize();
        if (status != cudaSuccess) {
            isolated = true;
            return Completion<ReleaseInfo>(ExecutorError{Code::RESOURCE_UNKNOWN, Scope::Worker,
                                            cudaGetErrorString(status), p.key, int(status)});
        }
        ReleaseInfo info{p.key, {{"qwen35.context", current->handle}}, {}};
        const bool usedPages = current->computed != 0;
        current.reset();
        if (usedPages && !PagesReturned()) {
            isolated = true;
            return Completion<ReleaseInfo>(ExecutorError{Code::RELEASE_FAILED, Scope::Worker,
                                            "KV pool not idle after request release", p.key});
        }
        released = info;
        return Completion<ReleaseInfo>(std::move(info));
    }

    /** 查询本卡已确认的位置和占用，不触发计算。 */
    Result<StateSnapshot> QueryState(const StateQuery &p) const override {
        StateSnapshot snapshot{model && !isolated, std::nullopt, std::nullopt};
        if (p.scope == QueryScope::Request) {
            if (!p.uuid) return ExecutorError{Code::INVALID_ARGUMENT, Scope::Operation, "missing UUID"};
            if (!current || current->params.key.uuid != *p.uuid)
                return ExecutorError{Code::REQUEST_NOT_FOUND, Scope::Operation, "unknown UUID"};
            if (p.generation && current->params.key.generation != *p.generation)
                return ExecutorError{Code::GENERATION_MISMATCH, Scope::Operation, "stale generation"};
            snapshot.request = RequestProgress{current->params.key, current->computed};
        } else if (p.uuid || p.generation) {
            return ExecutorError{Code::INVALID_ARGUMENT, Scope::Operation, "unexpected request key"};
        }
        if (p.scope != QueryScope::Model) snapshot.usage = Usage();
        return snapshot;
    }

    /** 跨请求缓存关闭，只接受显式整库清理，不释放在用页。 */
    Result<ClearInfo> ClearCache(const ClearParams &p) override {
        if (!std::holds_alternative<AllPrefixes>(p.scope))
            return ExecutorError{Code::UNSUPPORTED, Scope::Operation, "prefix selection disabled"};
        return ClearInfo{0, 0, Usage().pages};
    }

    /** 模型卸载只在 Worker 独占设备池且没有活跃请求时进行。 */
    Result<Done> UnloadModel() override {
        if (current || isolated) return ExecutorError{Code::BUSY, Scope::Worker, "model still in use"};
        if (!model) return ExecutorError{Code::NOT_READY, Scope::Worker, "model not loaded"};
        if (cudaDeviceSynchronize() != cudaSuccess)
            return ExecutorError{Code::RESOURCE_UNKNOWN, Scope::Worker, "unload synchronization failed"};
        model = nullptr;
        owner.reset();
        plan = {};
        kvLayout = {};
        kvTraceDir.clear();
        convLayout = {};
        convTraceDir.clear();
        recurrentLayout = {};
        recurrentTraceDir.clear();
        traceLayers = false;
        ClearAllPagedCacheManagers();
        released.reset();
        return Done{};
    }
};
} // namespace

void RegisterQwen35Dense(ExecutorRegistry &registry) {
    registry.Register("qwen3_5", [] { return std::make_unique<DenseExecutor>(); });
}
} // namespace weaveinfer::distributed

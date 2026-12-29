#pragma once

#include "distributed/qwen3_generation.h"
#include "executor_result.h"
#include "qwen3_request_protocol.h"

namespace weaveinfer::distributed {

/**
 * 将旧普通 TP 的单活动请求指令转换为公共操作。只在 Worker 主循环使用，
 * 持有本模型执行器和已确认进度，协议格式、跨卡分数拼接及采样仍归原调用方。
 */
class Qwen3Compat {
    std::unique_ptr<IModelExecutor> executor; ///< 工厂创建，本次卸载成功后随适配器销毁。
    ModelInfo model;                         ///< 加载确认的本卡词表和页上限。
    bool prefixCache;                        ///< 模型加载时确定是否协商共同恢复位置。
    std::optional<BeginInfo> active;          ///< 取消回载后保留至收到收尾确认。
    bool keyed{};                             ///< 合并首批携带协调器身份时置位，直至同一代次确认收尾。
    std::optional<EndParams> lastEnd;          ///< 本模型最近一次带身份的收尾，供重复确认，不保留上下文。
    uint32_t computed{};                      ///< 当前请求已确认的 Token 数，收尾后归零。
    uint64_t step{};                          ///< 已返回的分数行数，首个预填充返回第 1 行。

    /** 核对单项批次的回执和词表分片，拒绝缺失、错位或属于其他生成步的结果。 */
    LogitsView Submit(const BatchItem &item, TokenBufferRef input, std::optional<uint32_t> uncached = std::nullopt,
                      bool device = false) {
        BatchInput plan{{item}, std::move(input)};
        plan.uncachedPosition = uncached;
        plan.deviceScoresOnly = device;
        auto batch = sync_worker::Require(executor->ExecuteBatch(std::move(plan)));
        auto report = sync_worker::Completed(batch.completion);
        if (report.items.size() != 1 || !(report.items.front().first == item.key))
            throw std::runtime_error("mismatched Qwen3 batch response");
        auto progress = sync_worker::Require(std::move(report.items.front().second));
        if (progress.start != item.start || progress.count != item.count || progress.logitsRow != 0 || !batch.logits)
            throw std::runtime_error("mismatched Qwen3 batch progress");

        auto &view = *batch.logits;
        if (view.rows.size() != 1 || !(view.rows.front().key == item.key) || view.rows.front().step != item.sampleStep ||
            view.vocabBegin != model.vocabBegin || view.vocabCount != model.vocabCount ||
            view.stride != model.vocabCount || !view.buffer.data ||
            view.hostCopy.size() != (device ? 0u : model.vocabCount) ||
            view.buffer.bytes != model.vocabCount * sizeof(float))
            throw std::runtime_error("mismatched Qwen3 logits shard");
        return std::move(view);
    }

    /** 只有已确认的有状态前向才能推进兼容会话。 */
    LogitsView Execute(Phase phase, uint32_t count, TokenBufferRef input, bool device = false,
                       const float *slot = nullptr, std::optional<uint32_t> token = std::nullopt) {
        if (!active || active->cancelled) throw std::runtime_error("Qwen3 decode requires active request");
        BatchItem item{active->key, active->context, phase, 0, count, computed, step + 1};
        item.decodeToken = slot;
        item.decodeId = token;
        auto scores = Submit(item, std::move(input), std::nullopt, device);
        computed += count;
        ++step;
        return scores;
    }

    /** 初始化本次分配，返回扣除已恢复前缀后需要实际计算的 Token 数。 */
    uint32_t Prepare(RequestKey key, std::vector<uint32_t> ids, uint32_t capacity, uint32_t position,
                     const std::function<bool()> &cancelled, bool identified) {
        if (active) throw std::runtime_error("Qwen3 request already active");
        if (ids.empty() || ids.size() > capacity) throw std::runtime_error("invalid Qwen3 request capacity/position");
        const uint32_t length = uint32_t(ids.size());
        BeginParams params{key, std::make_shared<const std::vector<uint32_t>>(std::move(ids)),
                           position, capacity, std::nullopt, cancelled};
        if (prefixCache) params.restore = RestorePlan{length - 1, {}};
        auto begin = executor->BeginRequest(std::move(params));
        active = sync_worker::Completed(begin);
        keyed = identified;
        if (!(active->key == key) || !active->context || active->contextPool.empty() || active->restoredTokens >= length ||
            (!prefixCache && active->restoredTokens))
            throw std::runtime_error("unexpected Qwen3 initialization result");
        if (active->cancelled) throw Qwen3GenerationCancelled();
        computed = active->restoredTokens;
        return length - computed;
    }

public:
    /** 按已解析的模型类型选取执行器。加载失败或分片不合法时禁止接收请求。 */
    Qwen3Compat(const ExecutorRegistry &registry, const LoadParams &params)
        : executor(sync_worker::Require(registry.Create(params.modelType))),
          model(sync_worker::Require(executor->LoadModel(params))), prefixCache(params.options.prefixCache) {
        if (model.modelType != "qwen3" || !model.vocabCount || model.vocabBegin >= model.vocabSize ||
            model.vocabCount > model.vocabSize - model.vocabBegin || !model.capacity.pages)
            throw std::runtime_error("invalid Qwen3 TP model plan");
    }

    /** 返回加载时已确认的本卡能力，只能在当前适配器存活期间借用。 */
    const FeatureSet &Features() const { return model.enabled; }

    /**
     * 旧指令不含 UUID。用会话和起始指令序号组成仅在该组内有效的 16 字节兼容键。
     * @param session 进程组会话，重启时变化。
     * @param sequence 组内单调递增的启动或诊断指令号，后续解码不重新生成。
     * @return 各 Rank 相同的本地键，旧协议不支持抢占重入，代次固定为 1。
     */
    static RequestKey Key(uint64_t session, uint64_t sequence) {
        if (!session || !sequence) throw std::invalid_argument("invalid Qwen3 transaction");
        RequestKey key{{}, 1};
        for (size_t i = 0; i < 8; ++i) {
            key.uuid[i] = uint8_t(session >> (8 * i));
            key.uuid[8 + i] = uint8_t(sequence >> (8 * i));
        }
        return key;
    }

    /**
     * 一条兼容指令先初始化再执行未命中后缀。发生回载取消时沿用原有回执和收尾顺序。
     * @param key 本次兼容键，直到回收前保持不变。
     * @param ids 完整输入，至少保留末位置重算。
     * @param capacity 含输入在内的请求逻辑容量。
     * @param position 首个位置的绝对 RoPE 偏移。
     * @param cancelled 仅在本轮同步回载中可调用的取消探针。
     * @param identified 为真时后续解码和收尾必须继续携带本次身份。
     * @return 本卡末位置的 FP32 分数，不做本地采样。
     */
    std::vector<float> Begin(RequestKey key, std::vector<uint32_t> ids, uint32_t capacity, uint32_t position,
                             const std::function<bool()> &cancelled, bool identified = false) {
        const auto remaining = Prepare(key, std::move(ids), capacity, position, cancelled, identified);
        return Execute(Phase::Prefill, remaining, {}).hostCopy;
    }

    /** 为无状态诊断使用独立指令键及空上下文，不读写当前请求进度。 */
    std::vector<float> Prefill(RequestKey key, std::vector<uint32_t> ids, uint32_t position) {
        const auto count = uint32_t(ids.size());
        return Submit({key, 0, Phase::Prefill, 0, count, 0, 1},
                      std::make_shared<const std::vector<uint32_t>>(std::move(ids)), position).hostCopy;
    }

    /**
     * 核对公共首批或解码指令。任何键、进度或生成步不一致都不得进入模型前向。
     * @param bytes 含公共执行行和输入的完整兼容消息体。
     * @param begin 是否由合并首批指令派发。
     * @param cancelled 仅首批回载时借用。
     * @return 本卡末位置的词表分数分片。
     */
    std::vector<float> ExecutePlan(const std::vector<uint8_t> &bytes, bool begin,
                                   const std::function<bool()> &cancelled = nullptr) {
        std::optional<uint32_t> previous;
        auto plan = protocol::DecodeQwen3Plan(bytes, begin, previous);
        if (begin) return Begin(plan.key, std::move(plan.prompt), plan.capacity, 0, cancelled, true);
        if (!keyed || !active || !(plan.key == active->key) || plan.start != computed || plan.step != step + 1)
            throw std::runtime_error("stale Qwen3 decode plan");
        return Execute(Phase::Decode, 1, std::make_shared<const std::vector<uint32_t>>(1, *previous)).hostCopy;
    }

    /**
     * 设备采样入口。只消费已核对的同代槽，输出分片由调用方持有到采样同步完成。
     * @param plan 已解码的公共计算行，首批转移提示词所有权。
     * @param slot 仅解码时传入上一生成步的设备 FP32[1]。
     * @param token 同一结果的本卡回读值，仅用于历史和缓存登记。
     * @param cancelled 首批分层回载使用的取消探针。
     * @return 含请求及生成步的本卡设备分数，禁止附带主机副本。
     */
    LogitsView ExecuteDevice(ExecutorCommand &plan, const float *slot, std::optional<uint32_t> token,
                             const std::function<bool()> &cancelled) {
        if (plan.phase == Phase::Prefill) {
            if (slot || token) throw std::runtime_error("unexpected Qwen3 initial slot");
            const auto remaining = Prepare(plan.key, std::move(plan.prompt), plan.capacity, 0, cancelled, true);
            return Execute(Phase::Prefill, remaining, {}, true);
        }
        if (!slot || !token || !keyed || !active || !(plan.key == active->key) ||
            plan.start != computed || plan.step != step + 1)
            throw std::runtime_error("stale Qwen3 device slot");
        return Execute(Phase::Decode, 1, {}, true, slot, token);
    }

    /** 旧帧只能追加到使用旧帧创建的上下文。 */
    std::vector<float> Decode(uint32_t token) {
        if (keyed) throw std::runtime_error("missing Qwen3 decode identity");
        return Execute(Phase::Decode, 1, std::make_shared<const std::vector<uint32_t>>(1, token)).hostCopy;
    }

    /** 只读核对本代次，模型特有的图及缓存诊断由外层按旧格式补齐。 */
    std::optional<RequestProgress> Query() const {
        StateQuery query{QueryScope::Model};
        if (active) query = {QueryScope::Request, active->key.uuid, active->key.generation};
        auto state = sync_worker::Require(executor->QueryState(query));
        if (!state.loaded || bool(state.request) != bool(active) ||
            (active && (!(state.request->key == active->key) || state.request->tokens != computed)))
            throw std::runtime_error("mismatched Qwen3 request state");
        return state.request;
    }

    /** 查询已建池的最紧张层，保留尚未建池时的全零回执。 */
    Qwen3KVUsage Usage(bool initialized) const {
        auto state = sync_worker::Require(executor->QueryState({QueryScope::Resources}));
        if (!state.loaded || !state.usage || state.usage->pages > model.capacity.pages ||
            model.capacity.pages > UINT32_MAX || (!initialized && state.usage->pages))
            throw std::runtime_error("invalid Qwen3 pool usage");
        if (!initialized) return {};
        return {uint32_t(model.capacity.pages), uint32_t(model.capacity.pages - state.usage->pages)};
    }

    /** 清理本卡目标层，只有 -1 表示全部前缀。 */
    void Clear(int layer) {
        if (layer < -1) throw std::invalid_argument("invalid paged cache layer");
        ClearParams params{CacheKind::Prefix, AllPrefixes{}};
        if (layer >= 0) params.scope = LayerPrefixes{uint32_t(layer)};
        sync_worker::Require(executor->ClearCache(params));
    }

    /**
     * 带身份的请求采用协调器已裁决的原因。仅无活动请求时允许原样重取最近一次确认。
     * @param bytes 公共结束指令，空帧仅适用于旧协议。错误或过期身份不释放活动上下文。
     */
    void End(const std::vector<uint8_t> &bytes = std::vector<uint8_t>()) {
        const bool identified = !bytes.empty();
        if (!active && !identified) return;
        if (active && keyed != identified) throw std::runtime_error("mismatched Qwen3 finish protocol");

        EndParams params{};
        if (identified) {
            auto cmd = protocol::DecodeCommand(bytes);
            if (cmd.op != ExecutorOp::EndRequest) throw std::runtime_error("invalid Qwen3 finish operation");
            if (!active && lastEnd && lastEnd->key == cmd.key && lastEnd->reason == cmd.reason) return;
            if (!active || !(cmd.key == active->key)) throw std::runtime_error("stale Qwen3 finish command");
            params = {cmd.key, cmd.reason};
        } else {
            params = {active->key, active->cancelled ? FinishReason::CANCELLED : FinishReason::STOP};
        }

        auto release = executor->EndRequest(params);
        if (!sync_worker::ContextReturned(*active, sync_worker::Completed(release)))
            throw std::runtime_error("mismatched Qwen3 release");
        if (keyed) lastEnd = params;
        keyed = false;
        active.reset();
        computed = 0;
        step = 0;
    }

    /** 仅为旧帧代做收尾，带身份的请求必须先取得协调器的结束指令。 */
    void Unload() {
        End();
        sync_worker::Require(executor->UnloadModel());
    }
};

} // namespace weaveinfer::distributed

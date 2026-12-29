#pragma once

#include "distributed/process_sampling.h"
#include "executor_sampling.h"
#include "qwen3_request_protocol.h"
#include "vocabulary_logits.h"
#include "worker_memory.h"

namespace weaveinfer::distributed {

/**
 * 普通 TP 单活动请求的采样适配器。每卡随权重建立一次，沿用公共词表汇总、
 * 采样和广播。在图销毁前保持设备结果槽地址不变，不持有模型、KV 或外部通信组。
 */
class CompatSampling {
    ParallelConfig parallel;            ///< 本次加载的设备和组内身份，通信组由 Worker 持有。
    uint32_t pageTokens;                ///< 本组配置的单页 Token 数，供逐卡进度核对。
    SamplingGroup group;                ///< 普通 TP 仅根卡执行采样，其他卡接收广播。
    VocabularyLogits vocab;             ///< 按全局 ID 排列有效列，不采样通信填充。
    SamplingWorkspace layout;           ///< 本卡的排序布局，非根卡不需要排序区。
    WorkerMemory memory;                ///< 只托管采样所需显存，模型及其专有缓存另行管理。
    uint64_t result{};                  ///< 设备 FP32[1] 槽的分配编号，所有请求顺序复用。
    uint64_t gathered{};                ///< 多卡汇总工作区，单卡为零。
    uint64_t scratch{};                 ///< 根卡复用的排序与重复惩罚工作区。
    std::optional<RequestKey> active;    ///< 收到首批后持有到本卡收尾，回载取消也不能跳过收尾。
    std::optional<EndParams> lastEnd;    ///< 最近一次已释放的身份和原因，重复确认不得影响新请求。
    SamplingParameters params{};        ///< 本代固定，后续计算不再传输。
    std::optional<RequestSamplingStream> random; ///< 仅正温度的采样卡持有，按生成步取数。
    RepeatHistory history{};            ///< 本代已采样的输出，不包含提示词和已结束请求。
    uint32_t computed{};                ///< 上一条确认的累计输入位置，包含恢复前缀。
    uint64_t step{};                    ///< 已写入本卡槽的生成步，零表示本代尚未采样。
    std::optional<uint32_t> previous;    ///< 同一设备槽的本卡回执，仅用于更新前缀和历史。

public:
    /**
     * 核对实际输出分片并按单行最大需求分配三类工作区。分配失败即加载失败。
     * @param config 绑定的本卡编号及 TP 规模。
     * @param comm 已初始化的普通 TP 通信组。
     * @param shard 当前模型的实际词表范围。
     * @param page 当前 KV 页长，必须为正。
     */
    CompatSampling(ParallelConfig config, ncclComm_t comm, VocabularyShard shard, uint32_t page)
        : parallel(config), pageTokens(page), group(config, comm),
          vocab(shard.total, config.device, config.rank, config.world, comm),
          layout(group.Samples() ? PlanSampling(shard.total) : SamplingWorkspace{shard.total}),
          memory(CudaMemoryDriver(config.device)) {
        if (!pageTokens || !shard.Valid() || vocab.Local().begin != shard.begin || vocab.Local().count != shard.count ||
            layout.Bytes() > SIZE_MAX - vocab.Bytes() - sizeof(float))
            throw std::runtime_error("invalid compatibility sampling layout");

        memory.SetBudget(sizeof(float) + layout.Bytes() + vocab.Bytes());
        result = memory.Allocate(sizeof(float));
        if (layout.Bytes()) scratch = memory.Allocate(layout.Bytes());
        if (vocab.Bytes()) gathered = memory.Allocate(vocab.Bytes());
    }

    /** 活动期间拒绝不带本请求身份的旧指令。 */
    bool Active() const { return active.has_value(); }

    /**
     * 验证输入身份和已完成步，执行一次模型前向，在同一 Worker 流上汇总并采样。
     * @param bytes 兼容链路的设备采样帧，首批带提示词，续算不带主机 Token。
     * @param begin 外层是否为合并首批，必须与帧内阶段一致。
     * @param forward 在本卡消费上一步结果槽后返回 FP32[local_vocab] 分片。
     * @return 公共计算回执。仅根卡携带结果，诊断开启时才附带完整分数。
     */
    template<class Forward>
    std::vector<uint8_t> Execute(const std::vector<uint8_t> &bytes, bool begin, Forward forward) {
        std::optional<uint32_t> host;
        auto plan = protocol::DecodeQwen3Plan(bytes, begin, host, true);
        if (begin) {
            if (active || (lastEnd && lastEnd->key == plan.key))
                throw std::runtime_error("duplicate compatibility request");
            active = plan.key;
            params = plan.sampling;
            if (group.NeedsDraw(params)) random.emplace(params.seed);
        } else if (!active || !(plan.key == *active) || plan.start != computed || plan.step != step + 1 || !previous) {
            throw std::runtime_error("stale compatibility sampling slot");
        }

        auto *slot = static_cast<float *>(memory.Address(result));
        auto row = forward(plan, begin ? nullptr : slot, previous);
        const auto &local = vocab.Local();
        if (row.rows.size() != 1 || !(row.rows[0].key == *active) || row.rows[0].step != plan.step ||
            row.vocabBegin != local.begin || row.vocabCount != local.count || row.stride != local.count ||
            !row.buffer.data || row.buffer.bytes != local.count * sizeof(float) || !row.hostCopy.empty())
            throw std::runtime_error("invalid local device sampling row");
        if (row.buffer.wait) row.buffer.wait();
        const auto *scores = vocab.Gather(static_cast<const float *>(row.buffer.data.get()), row.stride,
                                          gathered ? memory.Address(gathered) : nullptr, vocab.Bytes());
        DeviceBuffer buffer{std::shared_ptr<const void>(row.buffer.data, scores), sizeof(float) * local.total, {}};
        LogitsView full{std::move(buffer), local.total, 0, local.total, {row.rows.front()}};

        ExecutorReply reply{local.total};
        const auto draw = random ? random->Draw(plan.step) : 0.0;
        auto *trace = !parallel.rank && plan.trace ? &reply.logits : nullptr;
        reply.token = SampleDeviceRow(group, full, slot, params, draw, layout,
                                     scratch ? memory.Address(scratch) : nullptr, trace, history);
        if (params.Penalizes()) history.Push(reply.token);
        previous = reply.token;
        step = plan.step;
        computed = plan.start + plan.count;
        reply.computed = computed;
        // 这两类模型只持有 KV，不能把采样结果槽算成混合注意力的状态槽。
        reply.usage.pages = (uint64_t(computed) + pageTokens - 1) / pageTokens;
        return protocol::EncodeReply(plan, reply, parallel.rank);
    }

    /**
     * 先匹配身份再解除模型引用。本卡释放失败时保留活动记录并隔离。
     * @param bytes 公共结束帧，要求原因非空。
     * @param release 模型所属的同步收尾操作，返回前须销毁借用结果槽的图。
     */
    template<class Release>
    void End(const std::vector<uint8_t> &bytes, Release release) {
        const auto end = protocol::DecodeCommand(bytes);
        if (end.op != ExecutorOp::EndRequest) throw std::runtime_error("missing compatibility finish command");
        if (!active && lastEnd && lastEnd->key == end.key && lastEnd->reason == end.reason) return;
        if (!active || !(end.key == *active)) throw std::runtime_error("stale compatibility finish command");
        release();
        lastEnd = EndParams{end.key, end.reason};
        active.reset();
        previous.reset();
        random.reset();
        history = RepeatHistory{};
        params = SamplingParameters{};
        computed = 0;
        step = 0;
    }

    /** 仅在执行器卸载、所有图解除设备地址引用后释放本卡工作区。 */
    void Close() {
        if (active) throw std::runtime_error("outstanding compatibility sampling request");
        if (gathered) memory.Release(gathered);
        if (scratch) memory.Release(scratch);
        memory.Release(result);
    }
};

} // namespace weaveinfer::distributed

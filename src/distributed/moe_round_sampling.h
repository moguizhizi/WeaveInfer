#pragma once

#include "distributed/process_group.h"
#include "executor_sampling.h"
#include "worker_memory.h"
#include <random>

namespace weaveinfer::distributed {

/**
 * Qwen2 MoE Attention DP/EP 的本卡采样状态。每个 Attention 副本是独立的 TP1，
 * 专家通信组不参与采样。工作区随本卡加载持有，随机流和上一步结果仅属于当前请求。
 */
class MoeRoundSampling {
    SamplingGroup group;            ///< 独立的本卡采样组，绝不向其他 Attention 副本广播。
    SamplingWorkspace layout;       ///< 完整本地词表的公共 GPU 采样布局。
    WorkerMemory memory;            ///< 本卡管理器，仅持有采样临时区和单个结果槽。
    uint64_t slot;                   ///< FP32[1] 结果，前向消费结束后才允许下次采样覆盖。
    uint64_t scratch;                ///< 排序和重复惩罚临时空间的分配编号。
    RequestId active{};              ///< 从 Begin 保留到模型确认收尾，全零表示无活动请求。
    SamplingParameters params{};    ///< 首步设置，后续步禁止更改。
    std::mt19937 random;            ///< 沿用原 EP 的 32 位抽样序列，每次 Begin 重新播种。
    RepeatHistory history{};        ///< 本请求已经采样的输出，收尾时清空。
    uint32_t completed{};           ///< 成功写入设备槽的生成步，零表示槽不可读。
    uint32_t previous{};            ///< 仅供本卡更新已计算前缀，嵌入直接读取设备槽。

public:
    /** 在当前 Worker 绑定的设备上按实际词表分配，失败时禁止改用 CPU 重试。 */
    MoeRoundSampling(int device, uint32_t vocab)
        : group(ParallelConfig{device, 0, 1}, nullptr), layout(PlanSampling(vocab)),
          memory(CudaMemoryDriver(device)) {
        memory.SetBudget(Bytes());
        slot = memory.Allocate(sizeof(float));
        scratch = memory.Allocate(layout.Bytes());
    }

    /** 本实例的全部常驻分配，加载时计入 EP 工作区上限。 */
    size_t Bytes() const { return layout.Bytes() + sizeof(float); }

    bool Active() const { return completed != 0; }

    /**
     * 校验本卡动作，借用上一步结果完成前向，再调用公共 GPU 采样器写入新结果。
     * @param step 已核对二进制布局的动作，普通续算由本卡补入历史记录所需的 ID。
     * @param model 本卡执行器，返回已完成的 FP32 [vocab] 设备分数，采样结束即解除借用。
     * @param graph 本轮一致选定的前向模式，采样在图外执行。
     * @return 当前请求选中的 ID，显式诊断时还带原始分数。失败交由 Worker 退出。
     */
    template<class Layer>
    QwenMoeResult Execute(QwenMoeStep &step, Layer &model, bool graph) {
        auto *output = static_cast<float *>(memory.Address(slot));
        const float *source = nullptr;
        if (step.action == QwenMoeAction::Begin) {
            if (Active()) throw std::runtime_error("overlapping MoE sampler");
            active = step.uuid;
            params = step.sampling;
            random.seed(params.seed);
        } else {
            if (!Active() || active != step.uuid || step.sampleStep != completed + 1)
                throw std::runtime_error("stale MoE sampling slot");
            if (step.forced) {
                if (params.Penalizes()) throw std::runtime_error("forced MoE input with repetition penalty");
            } else {
                step.tokenIds.push_back(previous);
                source = output;
            }
        }

        std::shared_ptr<const void> scores;
        auto host = model.StepMoe(step, graph, &scores, source);
        if (!scores || !host.empty()) throw std::runtime_error("missing MoE device scores");

        QwenMoeResult result;
        result.vocab = layout.vocab;
        // EP 的活动槽无抢占重入，每个新请求使用新的 UUID，资源代次固定为 1。
        const SampleRow row{RequestKey{active, 1}, step.sampleStep};
        LogitsView view{{std::move(scores), sizeof(float) * result.vocab, {}}, result.vocab, 0, result.vocab, {row}};
        const double draw = params.temperature > 0 ? double(random()) / 4294967296.0 : 0.0;
        result.token = SampleDeviceRow(group, view, output, params, draw, layout, memory.Address(scratch),
                                       step.trace ? &result.logits : nullptr, history);
        previous = *result.token;
        if (params.Penalizes()) history.Push(previous);
        completed = step.sampleStep;
        return result;
    }

    /** 模型收尾已成功后撤销结果槽的可读资格，下一次 Begin 可以复用同一分配。 */
    void End() {
        completed = previous = 0;
        active = {};
        history = {};
        params = {};
    }

    /** 在最后一次前向及图销毁后归还常驻工作区。 */
    void Close() {
        if (Active()) throw std::runtime_error("active MoE device sampler at unload");
        memory.Release(scratch);
        memory.Release(slot);
    }
};
} // namespace weaveinfer::distributed

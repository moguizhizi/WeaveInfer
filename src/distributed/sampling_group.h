#pragma once

#include "distributed/model_executor.h"
#include "distributed/sampling_parameters.h"
#include "worker_collective.h"

namespace weaveinfer::distributed {

/**
 * 普通 TP 组在执行前统一确定的采样方式。在 Worker 生命周期内固定，禁止按本卡运行情况切换。
 * 所有卡仍按同一顺序提交词表汇总。未验证一致性时只有组内 Rank 0 执行最终选择。
 */
class SamplingGroup {
public:
    /**
     * @param parallel 本组规模、绑定设备及组内编号。
     * @param comm 借用当前 Worker 通信组，单卡允许为空。
     * @param independent 是否逐卡计算候选。仅一致性检查器和逐步核对的诊断组显式指定。
     *                    还可用于预热核对后只重复同一输入的计时场景。正式部署保持广播直至验证。
     * @param cpu 仅对照会话启用，根卡用主机算法，非根卡接收相同的设备广播。
     */
    SamplingGroup(ParallelConfig parallel, ncclComm_t comm, bool independent = false, bool cpu = false) {
        if (cpu && (independent || parallel.world < 2)) throw std::invalid_argument("invalid CPU comparison group");
        const auto group = WorkerCollective(parallel.device, parallel.rank, parallel.world, comm);
        if (group && !independent) broadcast = group;
        local = !broadcast || parallel.rank == 0;
        cpuReference = cpu && local;
    }

    /** 多卡是否在同一广播中共享最终结果和非法分数标记。独立采样不能单卡提前终止本批次。 */
    bool Broadcasts() const { return broadcast != nullptr; }

    /** 本卡是否需要随机流、排序工作区和最终采样计算。 */
    bool Samples() const { return local; }

    /** 仅主机对照组的根卡实际回读词表并在 CPU 上计算。 */
    bool CpuReference() const { return cpuReference; }

    /** 只有实际执行正温度采样的卡维护请求随机序列，贪心和广播接收均不取数。 */
    bool NeedsDraw(const SamplingParameters &params) const { return local && params.temperature > 0; }

    /**
     * 在采样所在流提交 ID 广播，所有卡都使用各自请求对应的槽，不要求槽号相同。
     * @param output 本卡独占设备 FP32[1]，Rank 0 作为源。单卡和已验证独立采样均无需通信。
     *               非法分数产生的保留值也由同一次广播传递，消费前逐卡检查。
     */
    void Publish(float *output) const {
        if (broadcast)
            RequireNccl(ncclBroadcast(output, output, 1, ncclFloat32, 0, broadcast, cudaStreamPerThread),
                        "sampling token broadcast failed");
    }

private:
    ncclComm_t broadcast{}; ///< 未验证的多卡组借用此句柄。空值表示本卡独立计算结果，诊断时仍需核对。
    bool cpuReference{};    ///< 只在对照组创建时指定，不能因设备异常而启用。
    bool local{};           ///< 创建时确定，接收广播的非根卡不执行采样。
};
} // namespace weaveinfer::distributed

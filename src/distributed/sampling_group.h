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
     * @param verified 所有卡是否已通过相同配置的一致性验证，必须全组相同。
     *                 默认未通过，正式部署不允许通过本卡选项自行开启。
     */
    SamplingGroup(ParallelConfig parallel, ncclComm_t comm, bool verified = false) {
        const auto group = WorkerCollective(parallel.device, parallel.rank, parallel.world, comm);
        if (group && !verified) broadcast = group;
        local = !broadcast || parallel.rank == 0;
    }

    /** 多卡是否在同一广播中共享最终结果和非法分数标记。独立采样不能单卡提前终止本批次。 */
    bool Broadcasts() const { return broadcast != nullptr; }

    /** 本卡是否需要随机流、排序工作区和最终采样计算。 */
    bool Samples() const { return local; }

    /** 只有实际执行正温度采样的卡维护请求随机序列，贪心和广播接收均不取数。 */
    bool NeedsDraw(const SamplingParameters &params) const { return local && params.temperature > 0; }

    /**
     * 在采样所在流提交 ID 广播，所有卡都使用各自请求对应的槽，不要求槽号相同。
     * @param output 本卡独占设备 FP32[1]，Rank 0 作为源。单卡和已验证独立采样均无需通信。
     *               非法分数产生的保留值也由同一次广播传递，消费前逐卡检查。
     */
    void Publish(float *output) const {
        if (broadcast && ncclBroadcast(output, output, 1, ncclFloat32, 0, broadcast, cudaStreamPerThread)
                             != ncclSuccess)
            throw std::runtime_error("sampling token broadcast failed");
    }

private:
    ncclComm_t broadcast{}; ///< 未验证的多卡组借用此句柄。空值表示本卡独立确定结果。
    bool local{};           ///< 创建时确定，接收广播的非根卡不执行采样。
};
} // namespace weaveinfer::distributed

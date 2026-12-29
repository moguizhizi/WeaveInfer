#pragma once

#include "qwen35_moe_weights.h"
#include <cuda_runtime_api.h>
#include <nccl.h>

namespace weaveinfer::distributed::qwen35_moe {

/** 当前层的设备端路由记录。调用者在流完成后、工作区复用前消费，只含归属卡本地行。 */
struct Routes {
    const int *ids;       ///< [capacity, topK] 全局专家编号，填充位置为 -1。
    const float *scores;  ///< [capacity, topK] 对应路由权重，填充位置为零。
    const void *routed;   ///< FP16 [capacity, topK, hidden] 各专家原始返回值，尚未加权。
};

/**
 * Qwen3.5 MoE 一层稀疏前馈的设备绑定。仅借用常驻权重和 EP 组，先于权重卸载失效。
 * 调用者持有每次执行的工作区。请求身份、注意力缓存和残差均由归属卡管理。
 */
class Block {
public:
    /**
     * 在捕获前核对组身份、共享专家及本地路由专家矩阵。
     * @param plan 加载时使用的本卡计划。
     * @param weights 已成功加载的完整本卡权重。
     * @param layer 稀疏层的零起始编号。
     * @param device 当前可见的设备号。
     * @param comm EP 组句柄，单卡可为空。
     * @param prediction 绑定预测层专有专家，仅允许单卡和层号零。
     */
    Block(const Qwen35MoeShardPlan &plan, const Qwen35MoeDeviceWeights &weights,
          size_t layer, int device, ncclComm_t comm, bool prediction = false);

    /** @return 每卡按相同容量规划的本地临时字节数。非法行数或维度溢出时抛异常。 */
    size_t Workspace(size_t capacity) const;

    /**
     * 在当前流异步执行路由、专家计算及回传。计算阶段不做主机读回或逐层等待。
     * @param input FP16 [active, hidden] 行主序的归一化隐藏状态，空闲卡可为空。
     * @param output FP16 [active, hidden] 本地前馈结果，未加残差。空闲卡不写。
     * @param active 本卡实际 Token 数，允许为零。
     * @param capacity 本次各卡共同的行容量，至少一行。
     * @param workspace 本轮独占的设备空间，至少 256 字节对齐。
     * @param bytes 工作区可用字节数。
     * @param failure 调用者置零的设备故障标记，非有限数置一，在批次完成边界核对。
     * @param stream 绑定本轮输入、通信和下游消费的 CUDA 流。
     * @return 本卡路由视图。设备提交错误或通信失败抛出异常，不允许单卡重放。
     */
    Routes Forward(const void *input, void *output, size_t active, size_t capacity,
                   void *workspace, size_t bytes, uint32_t *failure, cudaStream_t stream) const;

private:
    ncclComm_t group;                   ///< EP 组，单卡为空。
    int rank;                           ///< 本卡在 EP 组内的编号。
    int world;                          ///< EP 组实际大小。
    int hidden;                         ///< 每个 Token 的隐藏维度。
    int experts;                        ///< 全局路由专家数，不含共享分支。
    int topK;                           ///< 每个有效 Token 的路由数量。
    int width;                          ///< 每个路由专家的完整中间维度。
    int sharedWidth;                    ///< 共享专家中间维度，未配置时为零。
    bool normalize;                     ///< 服从模型的 Top-K 概率归一化开关。
    const void *router;                 ///< FP16 [experts, hidden]，每卡完整复制。
    const void *gateUp = nullptr;       ///< 首个本地专家的 FP16 [2 * width, hidden]，无本地专家时为空。
    const void *down = nullptr;         ///< 首个本地专家的 FP16 [hidden, width]。
    size_t stride = 0;                  ///< 相邻本地专家的相同投影之间的 FP16 元素数。
    const void *sharedGate = nullptr;   ///< 共享专家 Gate 投影 [sharedWidth, hidden]。
    const void *sharedUp = nullptr;     ///< 共享专家 Up 投影 [sharedWidth, hidden]。
    const void *sharedDown = nullptr;   ///< 共享专家 Down 投影 [hidden, sharedWidth]。
    const void *sharedScale = nullptr;  ///< 共享分支门控 [1, hidden]，仅对本卡输入计算。
};

} // namespace weaveinfer::distributed::qwen35_moe

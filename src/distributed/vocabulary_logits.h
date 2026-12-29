#pragma once

#include "distributed/vocabulary.h"
#include "worker_collective.h"
#include "worker_cuda.h"

namespace weaveinfer::distributed {

/**
 * 普通 TP 的公共采样输入。每个 Worker 在本模型预热时建立一次，只借用通信组。
 * 每次处理一行，工作区由本卡显存管理器持有，在同一线程默认流上顺序复用。
 */
class VocabularyLogits {
public:
    /**
     * @param vocab 全局有效词表长度。
     * @param device 当前 Worker 绑定的 CUDA 设备。
     * @param rank 本卡 TP 编号。
     * @param world TP 组大小，不能超过词表长度。
     * @param comm 通信组句柄，仅单卡允许为空。
     */
    VocabularyLogits(uint32_t vocab, int device, uint32_t rank, uint32_t world, ncclComm_t comm)
        : shard(VocabularyShard::Plan(vocab, rank, world)), world(world), rank(rank),
          width(vocab / world + uint32_t(vocab % world != 0)),
          group(WorkerCollective(device, rank, world, comm)) {
        if (vocab > 250000) throw std::invalid_argument("unsupported sampling vocabulary");
    }

    /** 返回本卡应提交的紧凑分片，物理行跨度由每批输出视图提供。 */
    const VocabularyShard &Local() const { return shard; }

    /** 每次 AllGather 的本卡 FP32 输入元素数，含通信填充，单卡无通信。 */
    uint32_t GatherCount() const { return group ? width : 0; }

    /** 返回一行的总工作区字节数。均分时直接接收，非均分时追加一份紧凑输出。 */
    size_t Bytes() const {
        if (!group) return 0;
        return sizeof(float) * (size_t(width) * world + (shard.total % world ? shard.total : 0));
    }

    /**
     * 按全局 Token ID 汇总一行 FP32 分数。单卡直接返回输入，不读物理行尾。
     * 多卡等长收发。短分片在自己的接收区内补零，汇总后按有效宽度跳过所有通信填充。
     * @param input 本卡投影行首，设备 FP32[stride]，有效分数位于前 count 列。
     * @param stride 本地物理行宽，允许尾部对齐。
     * @param workspace 当前模型独占、与输入不重叠的本卡工作区，单卡可为空。
     * @param bytes 工作区实际可用字节数。
     * @return 同流后续采样可读的 FP32[total]，复用工作区前必须完成本行消费。
     *         形状、通信或设备操作异常交由 Worker 隔离，不在单卡重试。
     */
    const float *Gather(const float *input, uint32_t stride, void *workspace, size_t bytes) const {
        if (!input || uintptr_t(input) % alignof(float) || stride < shard.count)
            throw std::invalid_argument("invalid local vocabulary scores");
        if (!group) return input;
        if (!workspace || uintptr_t(workspace) % alignof(float) || bytes < Bytes())
            throw std::invalid_argument("invalid vocabulary workspace");

        auto *received = static_cast<float *>(workspace);
        auto *send = input;
        if (shard.total % world) {
            auto *slot = received + size_t(rank) * width;
            RequireWorkerCuda(cudaMemcpyAsync(slot, input, sizeof(float) * shard.count, cudaMemcpyDeviceToDevice,
                                               cudaStreamPerThread), "cannot prepare vocabulary scores");
            if (shard.count < width)
                RequireWorkerCuda(cudaMemsetAsync(slot + shard.count, 0, sizeof(float), cudaStreamPerThread),
                                  "cannot pad vocabulary scores");
            send = slot;
        }
        RequireNccl(ncclAllGather(send, received, width, ncclFloat32, group, cudaStreamPerThread),
                    "vocabulary allgather failed");

        const auto extra = shard.total % world;
        if (!extra) return received;
        // 前 extra 张卡均为完整段。其后每段恰少一个有效值，用一次二维拷贝去掉段间空位。
        auto *compact = received + size_t(width) * world;
        const size_t prefix = size_t(extra) * width;
        const size_t rowBytes = (width - 1) * sizeof(float);
        RequireWorkerCuda(cudaMemcpyAsync(compact, received, prefix * sizeof(float), cudaMemcpyDeviceToDevice,
                                          cudaStreamPerThread), "cannot compact vocabulary scores");
        RequireWorkerCuda(cudaMemcpy2DAsync(compact + prefix, rowBytes, received + prefix, width * sizeof(float),
                                            rowBytes, world - extra, cudaMemcpyDeviceToDevice, cudaStreamPerThread),
                          "cannot compact vocabulary tail");
        return compact;
    }

private:
    VocabularyShard shard;  ///< 按全局 ID 连续切分的本卡有效范围，加载后不变。
    uint32_t world;         ///< 本次加载使用的 TP 组大小。
    uint32_t rank;          ///< 组内编号，定位本卡在接收区中的位置。
    uint32_t width;         ///< AllGather 约定的等长 FP32 元素数，向上取整。
    ncclComm_t group;       ///< Worker 持有到模型卸载，单卡为空。
};
} // namespace weaveinfer::distributed

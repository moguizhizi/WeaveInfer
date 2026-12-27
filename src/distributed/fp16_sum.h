#pragma once

#include <cuda_runtime_api.h>
#include <nccl.h>
#include <cstdint>
#include <stdexcept>

namespace weaveinfer::distributed {

/**
 * Worker 在加载模型时核对本卡身份，随后在前向线程默认流上提交 FP16 SUM。
 * 仅借用通信组，所有副本内参与者的调用次序、元素数量和数据布局须由执行计划保证一致。
 */
class ProcessFp16Sum {
public:
    /**
     * @param device 当前 Worker 绑定的 CUDA 设备。
     * @param rank TP 组内的本卡编号。
     * @param world 本副本的 TP 规模，单卡只校验参数。
     * @param comm 借用至模型卸载的通信组，仅单卡可为空。身份不符时拒绝绑定。
     */
    ProcessFp16Sum(int device, uint32_t rank, uint32_t world, ncclComm_t comm) {
        int current = -1;
        if (!world || world > INT32_MAX || rank >= world || cudaGetDevice(&current) != cudaSuccess ||
            current != device)
            throw std::invalid_argument("invalid FP16 SUM device or rank");
        if (world == 1 && !comm) return;

        int size = 0, index = -1, gpu = -1;
        if (!comm || ncclCommCount(comm, &size) != ncclSuccess || size != int(world) ||
            ncclCommUserRank(comm, &index) != ncclSuccess || index != int(rank) ||
            ncclCommCuDevice(comm, &gpu) != ncclSuccess || gpu != device)
            throw std::invalid_argument("invalid FP16 SUM communicator");
        if (world > 1) group = comm;
    }

    /**
     * 将各卡的部分和原地合并。提交失败时抛出异常，不在本卡重试集合通信。
     * @param output 当前卡连续的 FP16 缓冲区，由调用方持有至同流消费完成。
     * @param elements 参与求和的元素数，不含填充。
     */
    void operator()(void *output, size_t elements) const {
        if (!output || uintptr_t(output) % alignof(uint16_t) || !elements || elements > INT32_MAX)
            throw std::invalid_argument("invalid FP16 SUM buffer");
        if (group && ncclAllReduce(output, output, elements, ncclFloat16, ncclSum, group,
                                   cudaStreamPerThread) != ncclSuccess)
            throw std::runtime_error("process FP16 allreduce failed");
    }

private:
    ncclComm_t group{}; ///< 绑定后保持不变，单卡为空，生命周期由 Worker 管理。
};
} // namespace weaveinfer::distributed

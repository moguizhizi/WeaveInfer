#pragma once

#include <cuda_runtime_api.h>
#include <nccl.h>
#include <cstdint>
#include <stdexcept>

namespace weaveinfer::distributed {

/**
 * 绑定模型前核对通信组身份，查表、投影和分数汇总复用同一校验。
 * @param device Worker 启动时绑定的可见 CUDA 设备。
 * @param rank 本卡的组内编号。
 * @param world 当前副本 TP 组大小。
 * @param comm 由 Worker 持有的通信组，仅单卡允许为空。
 * @return 多卡返回借用的组句柄，单卡返回空以跳过通信。设备或组身份不一致时抛出异常。
 */
inline ncclComm_t WorkerCollective(int device, uint32_t rank, uint32_t world, ncclComm_t comm) {
    int current = -1;
    if (!world || world > INT32_MAX || rank >= world || cudaGetDevice(&current) != cudaSuccess ||
        current != device)
        throw std::invalid_argument("invalid worker collective device or rank");
    if (world == 1 && !comm) return nullptr;

    int size = 0, index = -1, gpu = -1;
    if (!comm || ncclCommCount(comm, &size) != ncclSuccess || size != int(world) ||
        ncclCommUserRank(comm, &index) != ncclSuccess || index != int(rank) ||
        ncclCommCuDevice(comm, &gpu) != ncclSuccess || gpu != device)
        throw std::invalid_argument("invalid worker collective communicator");
    return world > 1 ? comm : nullptr;
}
} // namespace weaveinfer::distributed

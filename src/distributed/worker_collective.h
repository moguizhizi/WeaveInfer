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

/**
 * 多槽位加载时，在首次模型集合通信前确认是否有卡需要降低并发上限。
 *
 * 本卡已确认槽位不足时直接参与裁决，其余卡先独立完成本卡准备。使用一个设备
 * uint32 标量归约最小失败编号，所有参与者得到相同结果。每次加载至多调用一次，
 * 不参与正常调度。通信、分配和设备错误均抛出异常，由协调器隔离整组，禁止降档。
 * @param device 当前 Worker 对应的 CUDA 设备。
 * @param rank 本卡组内编号。
 * @param world 当前副本的卡数，单卡不分配缓冲区也不发起通信。
 * @param comm 由 Worker 持有的已初始化通信组。
 * @param insufficient 本卡已经核实模型和单请求能放下，但多槽位预算不足。
 * @return 第一个槽位不足的 Rank，等于 world 表示各卡均可进入联合预热。
 */
inline uint32_t FirstInsufficientSlotRank(int device, uint32_t rank, uint32_t world, ncclComm_t comm,
                                          bool insufficient) {
    const auto group = WorkerCollective(device, rank, world, comm);
    uint32_t value = insufficient ? rank : world;
    if (!group) return value;

    void *buffer = nullptr;
    if (cudaMalloc(&buffer, sizeof(value)) != cudaSuccess)
        throw std::runtime_error("cannot allocate warmup slot status");
    const auto stream = cudaStreamPerThread;
    const bool submitted =
        cudaMemcpyAsync(buffer, &value, sizeof(value), cudaMemcpyHostToDevice, stream) == cudaSuccess &&
        ncclAllReduce(buffer, buffer, 1, ncclUint32, ncclMin, group, stream) == ncclSuccess &&
        cudaMemcpyAsync(&value, buffer, sizeof(value), cudaMemcpyDeviceToHost, stream) == cudaSuccess;

    // 只在本次启动裁决等待设备。访问状态不明时保留缓冲区，由故障进程退出清理。
    if (cudaStreamSynchronize(stream) != cudaSuccess)
        throw std::runtime_error("unconfirmed warmup slot exchange");
    if (cudaFree(buffer) != cudaSuccess || !submitted || value > world || (insufficient && value > rank))
        throw std::runtime_error("invalid warmup slot exchange");
    return value;
}
} // namespace weaveinfer::distributed

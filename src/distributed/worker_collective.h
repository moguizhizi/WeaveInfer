#pragma once

#include <cuda_runtime_api.h>
#include "worker_nccl.h"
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
 * 对同组 Worker 的离散前缀位置逐项取交集。所有卡使用同一输入和页长，未命中也提交全零。
 * @param group 已核实身份的本副本多卡通信组。
 * @param flags 主机 uint8[count]，第 i 个位置为 1 表示可恢复前 i+1 页。同步返回交集。
 * @param count 固定候选数，只由模型服务上限和页长确定。
 * @param workspace 本次操作独占的设备通信区，不得覆盖仍在消费的采样结果。
 * @param bytes 通信区可用字节数。设备或通信失败抛出异常，不能作为未命中继续执行。
 */
inline void IntersectPrefixPositions(ncclComm_t group, uint8_t *flags, size_t count,
                                     void *workspace, size_t bytes) {
    if (!group || !flags || !count || !workspace || bytes < count)
        throw std::invalid_argument("invalid prefix exchange buffer");
    const auto stream = cudaStreamPerThread;
    const bool copied = cudaMemcpyAsync(workspace, flags, count, cudaMemcpyHostToDevice, stream) == cudaSuccess;
    const auto reduction = copied ? ncclAllReduce(workspace, workspace, count, ncclUint8, ncclMin, group, stream)
                                  : ncclSuccess;
    const bool submitted = copied && reduction == ncclSuccess &&
        cudaMemcpyAsync(flags, workspace, count, cudaMemcpyDeviceToHost, stream) == cudaSuccess;
    // 即使归约提交失败，也须先收尾前一笔借用主机缓冲区的异步拷贝。
    const auto done = cudaStreamSynchronize(stream);
    RequireNccl(reduction, "NCCL prefix positions");
    if (done != cudaSuccess || !submitted)
        throw std::runtime_error("prefix position exchange failed");

    ConfirmWorkerCollective(group);
}

/**
 * 在模型启动的必要决策点对本副本取最小值。调用方须保证各卡以相同顺序进入。
 * @param group Worker 已核对身份的多卡通信组，仅在此调用期间借用。
 * @param local 本卡提供的无符号状态值或页数。
 * @return 全组最小值。设备访问或通信未确认时抛出异常，禁止继续捕获或降档。
 */
inline uint32_t WorkerWarmupMin(ncclComm_t group, uint32_t local) {
    if (!group) throw std::invalid_argument("missing warmup communicator");
    uint32_t value = local;
    void *buffer = nullptr;
    if (cudaMalloc(&buffer, sizeof(value)) != cudaSuccess)
        throw std::runtime_error("cannot allocate warmup scalar status");
    const auto stream = cudaStreamPerThread;
    const bool copied = cudaMemcpyAsync(buffer, &value, sizeof(value), cudaMemcpyHostToDevice, stream) == cudaSuccess;
    const auto reduction = copied ? ncclAllReduce(buffer, buffer, 1, ncclUint32, ncclMin, group, stream)
                                  : ncclSuccess;
    const bool submitted = copied && reduction == ncclSuccess &&
        cudaMemcpyAsync(&value, buffer, sizeof(value), cudaMemcpyDeviceToHost, stream) == cudaSuccess;

    // 只在本次启动裁决等待设备。访问状态不明时保留缓冲区，由故障进程退出清理。
    const auto done = cudaStreamSynchronize(stream);
    RequireNccl(reduction, "NCCL warmup capacity");
    if (done != cudaSuccess)
        throw std::runtime_error("unconfirmed warmup scalar exchange");
    ConfirmWorkerCollective(group);
    if (cudaFree(buffer) != cudaSuccess || !submitted || value > local)
        throw std::runtime_error("invalid warmup scalar exchange");
    return value;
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
    const uint32_t value = insufficient ? rank : world;
    if (!group) return value;

    return WorkerWarmupMin(group, value);
}
} // namespace weaveinfer::distributed

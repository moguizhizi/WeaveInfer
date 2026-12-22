#pragma once

#include <atomic>
#include <cstdint>
#include <map>
#include <string>
#include <cuda_runtime_api.h>

// 仅独立测试 worker 的 HiCache 传输对象引用这些入口。按进程累计成功调用，
// 不保存句柄，不改变流和事件所有权。创建、销毁失败仍由原调用方处理。
namespace soak {
static std::atomic<uint64_t> eventsCreated{0}, eventsDestroyed{0};
static std::atomic<uint64_t> streamsCreated{0}, streamsDestroyed{0};
static std::atomic<uint64_t> errors{0}, snapshots{0};

/**
 * 记录一次传输资源操作的结果。
 * @param code 原 CUDA 调用的返回码。
 * @param counter 对应资源成功创建或销毁的累计次数。
 * @return 原样返回 CUDA 错误码。
 */
cudaError_t Count(cudaError_t code, std::atomic<uint64_t> &counter) {
    if (code == cudaSuccess) ++counter;
    else ++errors;
    return code;
}

/**
 * 在请求收尾或清缓存时附加只读快照。调用方依次持有回载队列锁和目录锁。
 * 只检查弱引用是否存活，不持有任务或等待传输。显存统计覆盖当前整张卡。
 * @param state 当前进程的分层缓存实例状态。
 * @param out 本次原生指标副本，不写回累计计数器。
 */
template<typename State>
void Snapshot(const State &state, std::map<std::string, uint64_t> &out) {
    uint64_t readers = 0, reads = 0, held = 0;
    for (const auto &item : state.entries) {
        readers += item.second.readers.size();
        held += item.second.slot.use_count() > 1;
    }
    for (const auto &weak : state.readsInFlight) reads += !weak.expired();

    out["soak_sample"] = ++snapshots;
    out["soak_held_slots"] = held;
    out["soak_readers"] = readers;
    out["soak_active"] = state.active.size();
    out["soak_reads"] = reads;
    out["soak_pending_bytes"] = state.cost.pending;
    out["soak_queued"] = state.normal.size() + state.urgent.size();
    out["soak_writes"] = state.flights.size();
    out["soak_events_created"] = eventsCreated.load();
    out["soak_events_destroyed"] = eventsDestroyed.load();
    out["soak_streams_created"] = streamsCreated.load();
    out["soak_streams_destroyed"] = streamsDestroyed.load();

    size_t available = 0, total = 0;
    if (cudaMemGetInfo(&available, &total) != cudaSuccess || total < available) ++errors;
    out["soak_gpu_bytes"] = total - available;
    out["soak_cuda_errors"] = errors.load();
}
} // namespace soak

/**
 * 在原有设备和线程上创建传输事件。
 * @param event 原调用方接收事件的地址。
 * @param flags 原始创建标志。
 * @return CUDA 创建结果。
 */
extern "C" cudaError_t SoakEventCreate(cudaEvent_t *event, unsigned flags) {
    return soak::Count(cudaEventCreateWithFlags(event, flags), soak::eventsCreated);
}

/**
 * 记录事件释放，不延长事件寿命。
 * @param event 由传输批次拥有的事件。
 * @return CUDA 销毁结果。
 */
extern "C" cudaError_t SoakEventDestroy(cudaEvent_t event) {
    return soak::Count(cudaEventDestroy(event), soak::eventsDestroyed);
}

/**
 * 按原始标志创建传输流。
 * @param stream 原调用方接收流的地址。
 * @param flags 原始创建标志。
 * @return CUDA 创建结果。
 */
extern "C" cudaError_t SoakStreamCreate(cudaStream_t *stream, unsigned flags) {
    return soak::Count(cudaStreamCreateWithFlags(stream, flags), soak::streamsCreated);
}

/**
 * 记录传输流释放，不额外同步。
 * @param stream 由传输批次拥有的流。
 * @return CUDA 销毁结果。
 */
extern "C" cudaError_t SoakStreamDestroy(cudaStream_t stream) {
    return soak::Count(cudaStreamDestroy(stream), soak::streamsDestroyed);
}

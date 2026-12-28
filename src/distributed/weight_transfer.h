#pragma once
#include "distributed/weight_loading.h"
#include <cuda_runtime_api.h>
#include <charconv>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace weaveinfer::distributed::checkpoint {

/** 只读取当前 Worker 的加载参数，直接启动未指定时也使用两个读取线程。 */
inline size_t WorkerReaderCount() {
    const char *value = std::getenv("WEAVEINFER_WORKER_WEIGHT_READERS");
    if (!value) return 2;
    size_t readers = 0;
    const auto *end = value + std::strlen(value);
    const auto result = std::from_chars(value, end, readers);
    if (result.ec != std::errc{} || result.ptr != end || !readers || readers > 32)
        throw std::invalid_argument("invalid Qwen3.5 weight reader count");
    return readers;
}

/**
 * 全部权重读取前累计本卡常驻字节，已放在 CPU 或分页池的张量只核对源预算。
 * @param model 诊断中的模型名。
 * @param tensor 本卡的一段原始权重。
 * @param used 已计入的本卡设备字节数，包括预先分配的资源池。
 * @param sourceLimit 单个源分片允许的主机暂存字节上限。
 * @param deviceLimit 本卡设备权重字节上限。
 * @param resident 常驻权重单独计费，已计入池或只驻留在主机上的权重传假。
 * @param fp32 输出是否采用 FP32，默认采用 FP16。
 * @return 加入该段后的累计字节数，越界或超出上限时抛异常。
 */
uint64_t ReserveWeight(const std::string &model, const ShardTensorPlan &tensor, uint64_t used,
                       uint64_t sourceLimit, uint64_t deviceLimit, bool resident, bool fp32 = false);

/** 在当前设备上核对尚未分配的字节数，已分配的池不应再次扣除。 */
void CheckFreeMemory(const std::string &model, uint64_t required);

/** 仅用于 CPU 卸载、专家分页和在主机上准备的参数。调用结束前消费当前转换块，不得保留指针。 */
using HostWriter = std::function<void(size_t offset, const void *data, size_t bytes)>;

/**
 * 将连续行主序的本卡数据按块转为小端 FP16 或 FP32。每块完成写入后才复用暂存区。
 * @param tensor 经过范围检查的本卡计划。
 * @param loaded 读取结果，原精度限 F16、BF16、F32。
 * @param fp32 为真时保留 FP32，否则按最近偶数舍入到 FP16。
 * @param device 本卡目标地址，提供主机写入器时必须为空。
 * @param capacity 目标字节上限。
 * @param stream 当前读取线程的复制流，设备写入返回前确认该流完成。
 * @param host 可选的主机写入方式，与设备写入互斥。非法输入或转换、复制失败均抛异常。
 */
void Transfer(const ShardTensorPlan &tensor, const LoadedShardTensor &loaded, bool fp32, void *device,
              uint64_t capacity, cudaStream_t stream, const HostWriter &host = HostWriter{});
} // namespace weaveinfer::distributed::checkpoint

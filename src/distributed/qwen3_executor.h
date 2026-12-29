#pragma once

#include "distributed/model_executor.h"
#include "distributed/qwen3_layer.h"

namespace weaveinfer::distributed {

/**
 * 绑定普通 TP Worker 已解析的稠密分片与本卡服务。模型执行器负责建立和清理权重及层实例，
 * 存储槽由 Worker 持有，供单层诊断和 PD 专用操作访问同一份状态。卸载前不得销毁所借对象。
 */
struct Qwen3Binding {
    std::unique_ptr<Qwen3DeviceWeights> &weights; ///< 仅本次加载成功后写入，卸载时清空。
    std::unique_ptr<Qwen3LayerExecutor> &layer;   ///< 沿用按需创建，持有 KV、图及分层缓存。
    cudaStream_t stream;                         ///< 当前 Worker 的执行流。
    ncclComm_t comm;                             ///< 由 Worker 创建并在卸载后销毁的通信组。
    ProcessAllReduce &reduce;                    ///< 本卡的归约服务，不随模型卸载。
    const hicache::Runtime *cache;                ///< 分层缓存配置，空值表示未启用。
    uint64_t maxTensorBytes;                     ///< 单个源张量的加载上限，字节。
    uint64_t maxDeviceBytes;                     ///< 权重的本卡显存上限，字节。
};

/**
 * 由已校验的分片计划注册稠密 Qwen3，不为 Qwen2 MoE 创建别名。
 * @param registry 本次模型加载的本地注册表。
 * @param binding 该 Worker 的资源绑定。
 * @param directory 解析本次分片计划时使用的原始路径。
 * @param loader 只在加载期间持有，不重复打开索引。
 */
void RegisterQwen3Dense(ExecutorRegistry &registry, Qwen3Binding binding, const std::string &directory,
                        std::shared_ptr<const Qwen3ShardLoader> loader);

/** 按本卡稠密分片注册常驻执行器。只用于显式公共批次入口，通信组由 Worker 持有。 */
void RegisterQwen3Batch(ExecutorRegistry &registry, ncclComm_t comm, ProcessAllReduce &reduce,
                       const std::string &directory,
                       std::shared_ptr<const Qwen3ShardLoader> loader);

} // namespace weaveinfer::distributed

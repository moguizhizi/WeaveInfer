#pragma once
#include "distributed/model_executor.h"
#include "distributed/qwen35_moe_shard_loader.h"
#include <nccl.h>

namespace weaveinfer::hicache { struct Runtime; }

namespace weaveinfer::distributed::qwen35_moe {

/** Worker 预读期间持有本实例的路径和本卡权重索引。只有相同目录及并行身份的加载才能复用。 */
struct Prepared {
    std::string directory;                              ///< 创建预读任务时的模型目录。
    std::unique_ptr<Qwen35MoeShardLoader> loader;         ///< 首次匹配加载消费，后续加载重新检查文件。
};

/** 按本卡逻辑编号解析文本模型索引，预读失败时不进入模型加载。 */
std::shared_ptr<Prepared> Prepare(const LoadParams &hint);

/**
 * 仅为 qwen3_5_moe 注册专用工厂。多卡仅接受 Attention TP=1 的独立专家通信组。
 * @param registry 当前 Worker 的模型工厂表。
 * @param prepared 可选的本卡索引，只在目录、Rank 和通信组大小都匹配时消费。
 * @param experts 由 Worker 持有至模型卸载的 NCCL 组，普通单卡传空。
 * @param host 本卡分层缓存预算，借用至卸载。仅启用前缀时提供，EP 组每卡独立持有。
 */
void Register(ExecutorRegistry &registry, std::shared_ptr<Prepared> prepared = nullptr, ncclComm_t experts = nullptr,
              const hicache::Runtime *host = nullptr);

} // namespace weaveinfer::distributed::qwen35_moe

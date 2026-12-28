#pragma once
#include "distributed/model_executor.h"
#include "distributed/qwen35_moe_shard_loader.h"

namespace weaveinfer::distributed::qwen35_moe {

/** Worker 预读期间持有本实例的路径和本卡权重索引。只有相同目录及并行身份的加载才能复用。 */
struct Prepared {
    std::string directory;                              ///< 创建预读任务时的模型目录。
    std::unique_ptr<Qwen35MoeShardLoader> loader;         ///< 首次匹配加载消费，后续加载重新检查文件。
};

/** 解析单卡文本模型索引，预读失败时不进入模型加载。 */
std::shared_ptr<Prepared> Prepare(const LoadParams &hint);

/** 仅为 qwen3_5_moe 注册专用工厂，其他架构保留原有的工厂和权重布局。 */
void Register(ExecutorRegistry &registry, std::shared_ptr<Prepared> prepared = {});

} // namespace weaveinfer::distributed::qwen35_moe

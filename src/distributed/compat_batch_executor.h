#pragma once

#include "distributed/model_executor.h"
#include "distributed/qwen3_layer.h"

namespace weaveinfer::distributed {

/**
 * 兼容模型普通 TP 的公共执行资源。仅在模型专属适配器确认分片类型后构造，
 * 借用原有 TP 层接口，不承载任何专家路由、稠密投影或注意力计算逻辑。
 */
struct BatchSource {
    std::string directory; ///< 当前 Worker 启动时固定的模型目录。
    std::string type;      ///< 对应公共加载指令中的模型身份。
    std::string pool;      ///< 用于初始化和归还核对的独占池名。
    FeatureSet features;   ///< 此模型适配器支持的执行能力，按注册顺序上报。
    std::shared_ptr<const Qwen3ShardLoader> loader; ///< 已核对的本卡索引和切分计划，加载时只读。
};

/** 分别由稠密和专家模型的适配器预读，任何身份不符都在创建执行器前拒绝。 */
BatchSource PrepareQwen3Batch(const LoadParams &hint);
/** 仅接受 Qwen2 MoE 普通 TP 权重，不允许 EP 权重路由到批次执行器。 */
BatchSource PrepareQwen2MoeBatch(const LoadParams &hint);

/** 注册公共调度和回收逻辑。归约器及通信组由本卡 Worker 持有，晚于执行器关闭。 */
void RegisterFullAttentionBatch(ExecutorRegistry &registry, ncclComm_t comm, ProcessAllReduce &reduce,
                                BatchSource source);

} // namespace weaveinfer::distributed

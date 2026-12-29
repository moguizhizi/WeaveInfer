#include "compat_batch_executor.h"

namespace weaveinfer::distributed {

/**
 * 仅绑定 Qwen2 MoE 普通 TP 前向。每卡均须持有所有专家在本卡的通道切片，
 * 共享专家和路由专家分别按实际宽度执行，禁止使用按编号分散到各卡的 EP 索引。
 * @param hint 本次服务固定的模型路径及本卡 TP 身份。
 * @return 已验证的专家分片和独立的回执池。缺失任何必需的专家切片时拒绝启动。
 */
BatchSource PrepareQwen2MoeBatch(const LoadParams &hint) {
    auto reader = std::make_shared<Qwen3ShardLoader>(hint.modelDir, hint.parallel.rank, hint.parallel.world,
                                                     ShardModel::Qwen2MoeTP);
    const auto &plan = reader->Plan();
    if (hint.modelType != "qwen2_moe" || plan.model != ShardModel::Qwen2MoeTP ||
        !plan.expertCount || !plan.expertsPerToken || !plan.intermediateCount ||
        !plan.sharedIntermediateCount || !plan.remoteExpertNames.empty())
        throw std::invalid_argument("expected Qwen2 MoE tensor-parallel shards");
    return {hint.modelDir, hint.modelType, "qwen2_moe.batch.context",
            {"text", "greedy", "chunked_prefill", "preempt_release", "moe"}, std::move(reader)};
}

} // namespace weaveinfer::distributed

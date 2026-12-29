#include "compat_batch_executor.h"

namespace weaveinfer::distributed {

/**
 * 绑定稠密 Qwen3 前向。旧分片读取器能识别多种模型，必须独立核对最终架构。
 * @param hint 当前协调器的加载身份、设备及普通 TP 分组。
 * @return 本卡稠密切片和独立的请求回执池，拒绝自动识别出的专家模型。
 */
BatchSource PrepareQwen3Batch(const LoadParams &hint) {
    auto reader = std::make_shared<Qwen3ShardLoader>(hint.modelDir, hint.parallel.rank, hint.parallel.world);
    if (hint.modelType != "qwen3" || reader->Plan().model != ShardModel::DenseQwen3)
        throw std::invalid_argument("expected dense Qwen3 shards");
    return {hint.modelDir, hint.modelType, "qwen3.batch.context",
            {"text", "greedy", "chunked_prefill", "preempt_release"}, std::move(reader)};
}

} // namespace weaveinfer::distributed

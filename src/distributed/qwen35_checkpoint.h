#pragma once
#include "distributed/model_executor.h"

namespace weaveinfer::distributed::qwen35 {
/** 稠密执行器加载期独占的布局信息，不随公共指令传输。 */
struct DenseLayout {
    uint32_t hidden{};   ///< 隐藏向量的有效列数。
    uint32_t mlp{};      ///< 稠密前馈层的中间通道数。
    bool tied{};         ///< 仅明确绑定时才允许省略输出投影。
};

/**
 * 在读取张量内容前核对稠密文本模型的配置、文件区间和逐层原始形状。
 * @param p 执行器收到的加载指令，目录指向本地 HF 快照。
 * @param prefix 同版本执行器使用的文本权重名前缀。
 * @param layout 加载后校验所需的原始尺寸，仅在成功返回后有效。
 * @return 本卡模型计划。配置不兼容、权重缺失或形状不符时抛出带上下文的异常。
 */
ModelInfo ReadPlan(const LoadParams &p, const std::string &prefix, DenseLayout &layout);
} // namespace weaveinfer::distributed::qwen35

#pragma once

#include "fastllm.h"

#include <cstdio>

namespace weaveinfer::distributed::qwen35 {

/** 稠密 TP1 实例的卷积布局。Worker 按加载配置确定尺寸，实际窗口由请求上下文独占。 */
struct ConvLayout {
    int channels{};   ///< 本卡 Q、K、V 的通道总数，按投影中的原始顺序排列。
    int window{};     ///< 每个通道保存最近的输入数，当前版本为 4，历史不足时左侧补零。
    int projection{}; ///< 合并 QKVZBA 投影每个 Token 的总宽度，包含不参与卷积的 Z、B、A。

    /**
     * 校验活动窗口的逻辑布局和实际占用。前缀快照及递归矩阵不计入。
     * @param history 请求本层的 FP16 历史，逻辑形状为 [1, channels, window]。
     * @return 当前单槽路径持有连续、定长的本卡窗口时返回 true。
     */
    bool Valid(const Data &history) const;

    /**
     * 仅在诊断时导出本层实际卷积输入的尾部和更新后的活动窗口。
     * 临时投影由模型复用，须在回调返回前完成读取。布局、设备复制或写入失败时抛出异常。
     * @param file Worker 为本轮独占打开的记录文件，所有权不转移。
     * @param layer 模型层号。
     * @param count 本轮实际前向的 Token 数。
     * @param merged 连续 FP16 合并投影 [1, count, projection]。
     * @param history 卷积完成后的实际活动窗口。
     * @param fusedPrefill 本轮是否已执行融合 Prefill 卷积。
     */
    void Write(std::FILE *file, int layer, int count, const Data &merged,
               const Data &history, bool fusedPrefill) const;
};

}  // namespace weaveinfer::distributed::qwen35

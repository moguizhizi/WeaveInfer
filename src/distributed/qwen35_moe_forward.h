#pragma once

#include "qwen35_moe_attention.h"

namespace weaveinfer::distributed::qwen35_moe {

/** 按 EP 组统一的行容量取逐层最大临时区，包含本轮隐藏行，不含常驻缓存、映射及分数。 */
size_t ForwardBytes(const Model &model, uint32_t capacity);

/**
 * 执行 Qwen3.5 MoE 本卡混合前向。空闲卡跳过本地注意力和词表投影，仍按相同层序处理专家路由。
 * 只向调用方指定的紧凑行输出 FP32 分数，不采样或改变请求进度。结束事件由调用方记录。
 * @param model 本卡权重及只读层计划。
 * @param batch 已准备好逐行输入的设备位置表，持有到最后一个消费者完成。
 * @param capacity EP 组本轮共同约定的最大行数，至少为一。
 * @param blas 已绑定批次流的专用句柄。
 * @param scratch 独占且 256 字节对齐的本卡临时区。
 * @param bytes 临时区的实际字节容量。
 * @param logits 连续 FP32 [采样行数, 词表大小]，无采样时可为空。
 * @param elements 分数区可写的 float 元素数。
 * @param failure 本卡设备标记，首层前清零。失败或非有限值时不得发布本轮结果。
 */
void Forward(const Model &model, const BatchIndex &batch, uint32_t capacity, cublasHandle_t blas,
             void *scratch, size_t bytes, float *logits, size_t elements, uint32_t *failure);

} // namespace weaveinfer::distributed::qwen35_moe

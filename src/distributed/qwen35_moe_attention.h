#pragma once

#include "qwen35_moe_cache.h"
#include "qwen35_moe_model.h"
#include <cublas_v2.h>

namespace weaveinfer::distributed::qwen35_moe {

/** 返回指定有效行数所需的全注意力临时字节数，工作区在同一流上逐层复用。 */
size_t FullBytes(const Qwen35MoeText &config, uint32_t rows);

/**
 * 在本卡写入 K、V，再按各请求的因果范围执行分组查询注意力和输出门控。
 * 仅处理实际行，空闲卡直接返回。每个请求只允许一个连续区间，位置从本次追加起点递增。
 * @param model 本卡已绑定的只读参数。
 * @param layer 模型层号，必须是全注意力层。
 * @param batch 已在本流提交的本卡位置表。
 * @param blas 本流专用 cuBLAS 句柄，采用主机标量。
 * @param input 已完成层前归一化的连续 FP16 [行数, 隐藏维度]。
 * @param output 输出投影 FP16 [行数, 隐藏维度]，残差由调用方处理。
 * @param scratch 只供该执行流使用的连续设备临时区。
 * @param bytes 临时区字节容量，至少为 FullBytes 返回值。
 * @param failure 本批次共用的设备错误标记，调用方在首层前置零，非有限结果置一。
 */
void FullForward(const Model &model, size_t layer, const BatchIndex &batch, cublasHandle_t blas,
                 const void *input, void *output, void *scratch, size_t bytes, uint32_t *failure);

} // namespace weaveinfer::distributed::qwen35_moe

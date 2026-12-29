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

/** 按有效行计算线性注意力临时区字节上限，不包含请求跨轮持有的卷积窗口和递归矩阵。 */
size_t LinearBytes(const Qwen35MoeText &config, uint32_t rows);

/**
 * 在原卡按请求顺序推进因果卷积和门控递归更新，更新完成后由调用者记录缓存事件。
 * @param model 本卡只读参数。
 * @param layer 模型层号，必须为线性注意力。
 * @param batch 本批次在设备上的请求区间和状态地址。
 * @param blas 已绑定同一流的投影句柄。
 * @param input 归一化后的 FP16 [行数, 隐藏维度]。
 * @param output 门控及输出投影后的 FP16 [行数, 隐藏维度]，不含残差。
 * @param scratch 同一流独占的设备临时区，按 8 字节对齐。
 * @param bytes 临时区字节数，至少为 LinearBytes 的返回值。
 * @param failure 本批设备错误标记，存在非有限值时置一，调用方在完成后检查。
 */
void LinearForward(const Model &model, size_t layer, const BatchIndex &batch, cublasHandle_t blas,
                   const void *input, void *output, void *scratch, size_t bytes, uint32_t *failure);

} // namespace weaveinfer::distributed::qwen35_moe

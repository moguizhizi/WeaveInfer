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
 * @param failure 本卡设备标记，MTP 由调用方在候选预测前置零，普通路径在首层前置零。失败或非有限值时不得发布本轮结果。
 * @param target MTP 启用时保存全部有效位置的归一化隐藏态 FP16 [行数, H]，否则为空。
 */
void Forward(const Model &model, const BatchIndex &batch, uint32_t capacity, cublasHandle_t blas,
             void *scratch, size_t bytes, float *logits, size_t elements, uint32_t *failure, void *target = nullptr);

/** 单个请求的一段移位输入。第 i 行将位置 i 的隐藏态与位置 i+1 的 Token 配对。 */
struct DraftInput {
    Page kv;                    ///< 请求槽独占的预测 KV，两个 FP16 [capacity, KV, D] 矩阵。
    uint32_t capacity;          ///< 连续区可容纳的总位置数。
    uint32_t start;             ///< 预测网络起始位置，独立于主模型批次偏移。
    uint32_t count;             ///< 对齐阶段可为多行，采样阶段只处理一行。
    const void *hidden;         ///< FP16 [count, H]，主模型或前一候选的归一化输出。
    const Position *shifted;    ///< 批内下一位置的设备输入，优先于独立单行 Token。
    Position token;             ///< 链式预测和跨块补齐的单行输入，支持本卡采样指针。
};

/** 预测阶段临时显存字节数，主前向和预测前向在同一流上顺序复用。 */
size_t DraftBytes(const Model &model, uint32_t rows);

/**
 * 在本卡推进预测缓存，并按需计算一个候选的词表分数。采样和接受判定归公共 Worker。
 * @param model 绑定预测层的单卡 MoE 模型。
 * @param input 已验证起点、移位和容量的输入。
 * @param blas 对应执行流的 cuBLAS 句柄。
 * @param stream 本卡批次流。
 * @param scratch 本流独占、256 字节对齐的工作区。
 * @param bytes 工作区字节容量。
 * @param logits FP32 [词表]，为空时仅对齐 KV，不执行专家计算。
 * @param next 非空时写入链式预测下一步使用的 FP16 [H]，允许覆盖已消费的输入。
 * @param failure 同一次批次累计的设备错误标记，调用方先清零。
 */
void DraftForward(const Model &model, DraftInput input, cublasHandle_t blas, cudaStream_t stream,
                  void *scratch, size_t bytes, float *logits, void *next, uint32_t *failure);

} // namespace weaveinfer::distributed::qwen35_moe

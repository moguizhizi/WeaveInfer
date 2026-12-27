#pragma once

#include <cstdint>
#include <vector>

namespace weaveinfer::distributed {

/** 服务或 CLI 提交的固定生成参数，协调器在请求开始前校验。 */
struct GenerationOptions {
    uint32_t maxNewTokens = 32;        ///< 最大输出数，包含命中的 EOS。
    double temperature = 0.0;          ///< 零表示贪心选择。
    uint32_t topK = 0;                 ///< 零表示不截断。
    double topP = 1.0;                 ///< 累计概率阈值。
    uint32_t seed = 0;                 ///< 请求级随机种子。
    std::vector<uint32_t> eosTokenIds; ///< 实际词表中的停止 ID。
};

/**
 * 检查公共采样参数，不消耗随机数或访问模型。
 * @param options 请求固定参数，topK 为零表示保留全部候选，超过词表时按有效列数截断。
 * @return 温度非负且有限，topP 位于 (0,1] 时返回真。长度和停止条件由生成入口校验。
 */
bool ValidSamplingParameters(const GenerationOptions &options);

/**
 * 对一行完整词表执行 CPU 参考采样，供兼容生成和设备结果核对共用。
 *
 * 贪心及候选排序同分时取较小 ID。正温度按降序先截取 Top-K，再按截断后
 * 的权重选择达到 Top-P 的最短前缀。保留集合按累计概率左闭右开取样。
 * @param logits 有限 FP32 [vocab]，按全局 Token ID 排列，不含对齐填充。
 * @param options 请求固定生成参数，采样只读取 temperature、topK 和 topP。
 * @param uniform 调用方提供的 [0,1) 随机数。贪心也校验范围，诊断可固定传零。
 * @return 全局 Token ID。参数、词表大小或分数非法时抛出异常，不替换设备输出。
 */
uint32_t SampleCpuReference(const std::vector<float> &logits, const GenerationOptions &options, double uniform);

} // namespace weaveinfer::distributed

#pragma once
#include "distributed/sampling_parameters.h"

#include <cstdint>
#include <random>
#include <stdexcept>
#include <vector>

namespace weaveinfer::distributed {

/** 服务或 CLI 提交的固定生成参数，协调器在请求开始前校验。 */
struct GenerationOptions {
    uint32_t maxNewTokens = 32;        ///< 最大输出数，包含命中的 EOS。
    double temperature = 0.0;          ///< 零表示贪心选择。
    uint32_t topK = 0;                 ///< 零表示不截断。
    double topP = 1.0;                 ///< 累计概率阈值。
    uint32_t seed = 0;                 ///< 请求级随机种子。
    std::vector<uint32_t> eosTokenIds; ///< 本请求启用的模型 EOS，命中时优先于指定停止条件。
    std::vector<uint32_t> stopTokenIds{}; ///< 用户指定的停止 ID，独立于 EOS，抢占重入时原样保留。

    double repeatPenalty{1}; ///< 正的重复惩罚系数，只作用于该请求最近的已接受输出。

    /** 提取 Worker 按请求保留的数值参数，长度和停止条件分别管理。 */
    SamplingParameters Sampling() const { return {temperature, topK, topP, seed, repeatPenalty}; }
};

/**
 * 普通 TP 请求的抽样序列，调用方按请求及步内抽样序号独占一份。
 * 仅实际采样时取数。请求重入时用原种子和已接受步数重建，批次位置不参与寻址。
 */
class RequestSamplingStream {
public:
    /**
     * 还原指定抽样序号的请求随机流。
     * @param seed 请求的 32 位原始种子。
     * @param accepted 经过调用方核对的已接受生成步数，不包含输入及已丢弃的候选。
     * @param ordinal 步内的抽样序号，从零起。普通单次采样固定为零，保留既有序列。
     */
    explicit RequestSamplingStream(uint32_t seed, uint32_t accepted = 0, uint32_t ordinal = 0);

    /** 返回尚未抽样的生成步号。只读访问，供未单独传递步号的 PD 兼容入口使用。 */
    uint64_t NextStep() const { return next; }

    /**
     * 按顺序取本次实际采样所需的随机数。
     * @param step 从一开始的生成步号。零、重复或跳步均抛异常且不推进序列。
     * @return MT19937-64 高 53 位归一化得到的 [0,1) 双精度值。
     */
    double Draw(uint64_t step);

private:
    std::mt19937_64 engine; ///< 种子低 32 位为请求种子，高 32 位区分同一步内的抽样序号。
    uint64_t next;          ///< 下一合法步号，成功取数后加一，暂缓调度和试排不改变此值。
};

/**
 * 检查公共采样参数，不消耗随机数或访问模型。
 * @param options 请求固定参数，topK 为零表示保留全部候选，超过词表时按有效列数截断。
 * @return 温度非负且有限，topP 位于 (0,1] 时返回真。长度和停止条件由生成入口校验。
 */
bool ValidSamplingParameters(const GenerationOptions &options);

/**
 * CPU 参考采样在原始分数或重复惩罚后的 FP32 分数中发现非有限值。
 * 此时只有本卡知道异常。多卡根卡须先广播无效标记，再由各卡确认设备结果。
 */
struct NonfiniteCpuLogits final : std::runtime_error {
    NonfiniteCpuLogits() : std::runtime_error("nonfinite logits") {}
};

/**
 * 对一行完整词表执行 CPU 参考采样，供兼容生成和设备结果核对共用。
 *
 * 贪心及候选排序同分时取较小 ID。正温度按降序先截取 Top-K，再按截断后
 * 的权重选择达到 Top-P 的最短前缀。保留集合按累计概率左闭右开取样。
 * @param logits 有限 FP32 [vocab]，按全局 Token ID 排列，不含对齐填充。
 * @param options 请求固定参数，按重复惩罚、温度及候选限制执行。
 * @param uniform 调用方提供的 [0,1) 随机数。贪心也校验范围，诊断可固定传零。
 * @param history 当前采样步之前的有效生成历史。空记录表示首步。
 * @return 全局 Token ID。参数、词表大小或分数非法时抛出异常，不替换设备输出。
 */
uint32_t SampleCpuReference(const std::vector<float> &logits, const GenerationOptions &options, double uniform,
                            const RepeatHistory &history = RepeatHistory{});

/**
 * 仅使用初始化时传入的固定采样参数，分数布局、抽样规则和异常语义与 SampleCpuReference 相同。
 * @param logits 按全局 ID 排列的完整 FP32 [vocab] 有效分数。
 * @param options 本请求当前分配持有的参数。
 * @param uniform 当前步的 [0,1) 随机数，贪心诊断传零。
 * @param history 当前采样步之前的有效生成历史。空记录表示首步。
 * @return 全局 Token ID。非有限分数抛出 NonfiniteCpuLogits，参数或历史非法时另行报错。
 */
uint32_t SampleCpuRow(const std::vector<float> &logits, const SamplingParameters &options, double uniform,
                      const RepeatHistory &history = RepeatHistory{});

} // namespace weaveinfer::distributed

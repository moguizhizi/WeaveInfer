#pragma once
#include "distributed/model_executor.h"
#include "distributed/sampling_parameters.h"
#include "sampling_group.h"

namespace weaveinfer::distributed {

/** Worker 在当前设备规划一行词表的排序空间，不持有显存。完成本行后下一行复用同一分配。 */
struct SamplingWorkspace {
    uint32_t vocab{};   ///< 不含填充的有效列数，必须与传入的分数行一致。
    size_t stride{};    ///< 单个 64 位键数组向上对齐后的字节数，排序完成后输入数组用作 FP64 权重。
    size_t temporary{}; ///< 当前设备的 CUB 查询结果，紧随两个键数组。

    /** 返回需要由本卡管理器申请的总字节数。 */
    size_t Bytes() const { return stride * 2 + temporary; }
};

/**
 * 加载时按实际词表查询排序临时空间，不分配设备内存。
 * @param vocab 当前完整词表的有效列数，范围为 1 至 250000。
 * @return 两个互不重叠的键数组和临时区布局，查询失败或大小溢出时抛异常。
 */
SamplingWorkspace PlanSampling(uint32_t vocab);

/**
 * 在公共采样流中选取并分发一个临时候选，不推进真实请求的随机流或输出序号。
 * @param group 同一 TP 组的采样策略，未验证独立采样时仅根卡执行选择。
 * @param scores 已按全局 ID 排列的设备 FP32[vocab]，仅在调用期间借用。
 * @param vocab 不含通信填充的完整词表长度。
 * @param output 与请求结果隔离的设备 FP32[1]，所有参与卡各自提供。
 * @return 同步确认的全局候选 ID，分数或通信异常时抛出。
 */
uint32_t SelectDraftToken(const SamplingGroup &group, const float *scores, uint32_t vocab, float *output);

/**
 * 按组内策略选取或接收单个 Token。零温度取最大分数，同分取最小 ID。
 * 正温度按分数降序、ID 升序截取 Top-K，再按累计概率截取 Top-P，使用同一随机数选取。
 * @param group 由全组部署配置确定的本卡职责。通信失败时禁止改成本卡采样。
 * @param view 完整 FP32 词表单行，忽略末尾填充。不得与输出或工作区重叠。
 * @param output 本请求独占的 FP32[1] 设备结果，直接供下一次嵌入读取。
 * @param params 本代固定参数，禁止负温度和非法累计概率。
 * @param uniform 由本请求当前生成步取得的 [0,1) 双精度数，贪心和仅接收结果时传零。
 * @param plan 本卡加载时查询的布局。
 * @param scratch 按布局分配的本卡连续工作区，无惩罚的贪心与仅接收结果时不使用。
 * @param trace 非空时接收惩罚前的原始行，仅诊断使用。
 * @param history 进入当前生成步之前的已接受 ID，仅非默认惩罚时使用。
 * @return 同步确认后的整数 ID。非法分数或设备失败抛异常，不回退主机采样。
 */
uint32_t SampleDeviceRow(const SamplingGroup &group, const LogitsView &view, float *output,
                         const SamplingParameters &params, double uniform,
                         const SamplingWorkspace &plan, void *scratch, std::vector<float> *trace,
                         const RepeatHistory &history = RepeatHistory{});

} // namespace weaveinfer::distributed

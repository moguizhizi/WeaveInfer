#ifndef WEAVEINFER_DISTRIBUTED_QWEN3_GENERATION_H
#define WEAVEINFER_DISTRIBUTED_QWEN3_GENERATION_H

#include "distributed/process_generation.h"
#include <functional>
#include <stdexcept>

namespace weaveinfer {
namespace distributed {

// 保留已有调用点使用的名称，公共会话无需依赖 Qwen3 的采样实现。
using Qwen3GenerationOptions = GenerationOptions;
using Qwen3GenerationResult = GenerationResult;

/** 原有 Qwen3 调用点及 Worker 保留独立的取消类型和诊断消息。 */
class Qwen3GenerationCancelled : public std::runtime_error {
public:
    Qwen3GenerationCancelled() : std::runtime_error("Qwen3 generation cancelled") {}
};

/**
 * 在协调进程从完整词表 logits 选择一个 token。
 *
 * 输入为有限 FP32 [vocab]；temperature=0 取最大值，同分取最小 ID。
 * 否则依次执行 temperature、top-k、top-p，并在保留集合重新归一化。
 * @param logits 按全局 token ID 排列的分数，不能为空。
 * @param options temperature>=0，topP 在 (0,1]，topK=0 表示不截断。
 * @param uniform 协调器随机数，范围 [0,1)，贪心也检查范围。
 * @return 全局 token ID；非法参数或非有限 logits 抛异常，不作隐式回退。
 */
uint32_t SampleQwen3(const std::vector<float> &logits,
    const Qwen3GenerationOptions &options, double uniform);

/**
 * 普通 TP 兼容协议适配层。借用同一进程组，保留最近一次全组确认的诊断快照。
 * 只在协调线程使用，须长于由 Bind 创建的公共生成会话。PD 操作后必须丢弃快照。
 */
class Qwen3GenerationAdapter {
public:
    /** 绑定进程组和单张量读取上限，零表示使用进程组默认限制。 */
    explicit Qwen3GenerationAdapter(ProcessGroup &group, uint64_t maxTensorBytes = 0)
        : group(group), maxTensorBytes(maxTensorBytes) {}
    /** 绑定兼容控制帧、默认主机采样及参数校验，加载后按整组能力启用设备采样，生成调度由公共会话完成。 */
    GenerationBackend Bind() &;
    /** 返回最近一次收尾证据。首次诊断或外部操作后按需向各卡查询。 */
    const std::vector<Qwen3RequestInfo> &States();
    /** 外部调用可能绕过公共会话建立请求，下次准入前需要重新核对。 */
    void Invalidate();
    /** 最近一次合并首批以来已收齐设备采样应答的步数，兼容主机采样始终返回零。 */
    uint32_t DeviceSteps() const { return deviceSteps; }
private:
    ProcessGroup &group;             ///< 进程组由入口持有，适配层不负责启动或停止。
    uint64_t maxTensorBytes;         ///< 每卡读取单张量的主机字节上限，仅用于加载。
    std::vector<Qwen3RequestInfo> states; ///< 按 Rank 排列的已确认状态，空表示无快照。
    uint32_t deviceSteps{};        ///< 逐步核实设备采样和进度后递增，首批和外部操作清零。
    bool deviceSampling = false;   ///< 组内协商成功后使用公共 GPU 采样，卸载时清除。
    bool requestIdentity = false;  ///< 本组普通 TP Worker 加载时一致确认，旧组沿用会话和指令序号。
    bool checkActive = true;        ///< 借用已加载组或 PD 改动后为真，避免结束其他调用的请求。

    /** 将完整首批和后续单步计划映射到原协议，空值仅表示已确认的回载取消。 */
    std::optional<ExecutorReply> Submit(const ExecutorCommand &cmd, const GenerationInput &input);
};

/**
 * 借用已加载进程组，通过公共生成会话完成一次有界生成，采样只在协调进程执行。
 *
 * 已加载的 group 必须没有活动请求；不管理权重和 worker 的启动/停止。
 * Begin 后统一广播每个采样 ID；EOS 或长度上限结束时释放请求 KV。
 * 首个输出来自 Prefill；最后一个输出不再计算，capacity=prompt+maxNewTokens-1。
 * @param group 已就绪、已加载模型的进程组，不允许并发访问。
 * @param prompt Prompt ID，长度 1..2048，容量不能超过 2048。
 * @param options 长度必须为正；EOS ID 必须落在模型词表内。
 * @param observer 可选同步观察回调，收到实际选中的 ID 和对应完整 logits；
 *                 引用仅在调用期间有效，异常将中止生成并尝试释放请求。
 * @param cancelled 可选非阻塞取消探针，在 Prefill 前、可取消回载和逐 token 边界检查。
 *                  不打断已提交的 CUDA/NCCL 操作，取消抛 Qwen3GenerationCancelled。
 * @param cancelFd 会话独占的可读通知句柄，由 cancelled 消费，-1 表示仅在生成边界检查。
 * @return 输出 ID 和 eos/length 原因；失败抛异常，worker 失败沿用整组失败语义。
 */
Qwen3GenerationResult GenerateQwen3(ProcessGroup &group, const std::vector<uint32_t> &prompt,
    const Qwen3GenerationOptions &options,
    const std::function<void(uint32_t, const std::vector<float>&)> &observer = {},
    const std::function<bool()> &cancelled = {}, int cancelFd = -1);

} // namespace distributed
} // namespace weaveinfer
#endif

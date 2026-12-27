#pragma once
#include "distributed/executor_command.h"
#include "worker_memory.h"
#include <map>

namespace weaveinfer::distributed {

/** 单卡 Worker 持有的公共执行服务。模型计算不接触控制连接、会话或请求主状态。 */
class ExecutorWorker {
public:
    explicit ExecutorWorker(int device);
    ExecutorWorker(const ExecutorWorker &) = delete;
    ExecutorWorker &operator=(const ExecutorWorker &) = delete;

    /** 解码并执行单条公共命令。协议、计算或设备访问异常由上层隔离本 Worker。 */
    std::vector<uint8_t> Dispatch(const std::vector<uint8_t> &payload);
    /** 仅在完全卸载后允许切回旧协议。 */
    bool Loaded() const { return executor != nullptr; }

private:
    int device;                                  ///< 当前进程绑定的 CUDA 设备号。
    ExecutorRegistry registry;                   ///< 启动时注册的模型类型。
    std::unique_ptr<IModelExecutor> executor;     ///< 成功加载后持有至卸载确认。
    ModelInfo model;                             ///< 实际词表和容量。
    /** Worker 按 UUID 持有的活动记录，绑定本次分配代次。结束确认后随该请求移除。 */
    struct Active {
        BeginInfo begin;                 ///< 执行器分配的本卡上下文及逐步更新的本请求占用。
        uint32_t computed{};             ///< 已确认的输入位置数，提交时不提前推进。
        std::optional<uint32_t> sample;  ///< 本请求下一步 Decode 所需的 ID，首次采样前为空。
    };
    std::map<RequestId, Active> active;           ///< 本卡请求索引，不依赖本轮批次的位置。
    WorkerMemory memory;                         ///< 本 Worker 独占，托管采样存储。
    uint64_t output{};                           ///< 加载后持有的登记编号，成功卸载后归零。
    std::vector<ExecutorReply> Execute(const std::vector<ExecutorCommand> &plans);
};

/** 选择一行有效 FP32 词表的最大分数，平分时取最小 ID，拒绝非有限分数。 */
uint32_t SampleGreedy(const LogitsView &view, uint32_t *output, std::vector<float> *trace);
}

#pragma once
#include "distributed/executor_command.h"
#include "worker_memory.h"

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
    std::optional<BeginInfo> active;              ///< 当前请求的上下文与已确认占用。
    TokenBufferRef sample;                       ///< 本卡上一轮采样 ID，避免协调器再次回传。
    WorkerMemory memory;                         ///< 本 Worker 独占，托管采样存储。
    uint64_t output{};                           ///< 加载后持有的登记编号，成功卸载后归零。
    uint32_t computed{};                         ///< 本请求最近确认的计算位置。
};

/** 选择一行有效 FP32 词表的最大分数，平分时取最小 ID，拒绝非有限分数。 */
uint32_t SampleGreedy(const LogitsView &view, uint32_t *output, std::vector<float> *trace);
}

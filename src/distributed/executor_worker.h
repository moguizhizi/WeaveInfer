#pragma once
#include "executor_batch.h"
#include "worker_memory.h"
#include <functional>

namespace weaveinfer::distributed {

/** 单卡 Worker 持有的公共执行服务。模型计算不接触控制连接、会话或请求主状态。 */
class ExecutorWorker {
public:
    explicit ExecutorWorker(int device);
    ExecutorWorker(const ExecutorWorker &) = delete;
    ExecutorWorker &operator=(const ExecutorWorker &) = delete;

    /** 解码并执行单条公共命令。协议、计算或设备访问异常由上层隔离本 Worker。 */
    std::vector<uint8_t> Dispatch(const std::vector<uint8_t> &payload,
                                  const std::function<void()> &prefetch = nullptr,
                                  const std::function<uint32_t()> &revoked = nullptr);
    /** 仅在完全卸载后允许切回旧协议。 */
    bool Loaded() const { return executor != nullptr; }

private:
    int device;                                  ///< 当前进程绑定的 CUDA 设备号。
    ExecutorRegistry registry;                   ///< 启动时注册的模型类型。
    std::unique_ptr<IModelExecutor> executor;     ///< 成功加载后持有至卸载确认。
    ModelInfo model;                             ///< 实际词表和容量。
    sync_worker::ActiveRequests active;          ///< 本卡请求索引，不依赖本轮批次的位置。
    std::string sampleTraceDir;                  ///< 仅显式诊断时由本进程独占的采样记录目录，空时不拷贝分数。
    WorkerMemory memory;                         ///< 本 Worker 独占，托管采样存储。
    uint64_t output{};                           ///< 本卡 FP32[最大并发] 采样槽的显存登记编号，成功卸载后归零。
    std::vector<ExecutorReply> Execute(const std::vector<ExecutorCommand> &plans,
                                       const std::function<void()> &prefetch);
};

/**
 * 选择最大分数，平分时取最小 ID。非有限分数或设备错误交给 Worker 隔离。
 * @param view 本卡完整 FP32 词表单行，最多 250000 列，全部整数 ID 可由 FP32 精确表示。
 * @param output 本请求独占的 FP32[1] 设备结果，直接供下一次嵌入读取。
 * @param trace 非空时接收本行有效分数，仅诊断使用。
 * @return 同步确认后的整数 ID，供主机回执使用。
 */
uint32_t SampleGreedy(const LogitsView &view, float *output, std::vector<float> *trace);
}

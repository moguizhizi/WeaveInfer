#pragma once
#include "distributed/executor_command.h"

namespace weaveinfer::distributed {

/**
 * 同一 Nsight Systems 采集中的主机区间。只借用传入的计划构造标签，创建和销毁必须在同一线程。
 * Worker 的区间包含提交和等待回执，实际 GPU 活动必须另查 CUPTI。未显式开启时不调用 NVTX。
 */
class ContinuationTrace final {
public:
    /** 供 Worker 在解析批次后登记身份，空闲、撤销和控制消息不生成额外执行记录。 */
    static void MarkBatch(const std::vector<ExecutorCommand> &plans, bool ahead);

    /** 标记 Worker 从接收计算指令到本轮完成回调返回的区间。 */
    explicit ContinuationTrace(bool batch);

    /** 标记 CPU 试排候选的区间，按在途计划匹配对应的设备批次。 */
    explicit ContinuationTrace(const std::vector<ExecutorCommand> &current);
    ~ContinuationTrace();
    ContinuationTrace(const ContinuationTrace &) = delete;
    ContinuationTrace &operator=(const ContinuationTrace &) = delete;

private:
    bool pushed{}; ///< 仅本线程实际调用过 NVTX 压栈时出栈，异常退出也要配对。
};

} // namespace weaveinfer::distributed

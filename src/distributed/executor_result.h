#pragma once

#include "distributed/executor_command.h"

namespace weaveinfer::distributed::sync_worker {

/**
 * 本卡只有在回执精确归还初始化时取得的独占上下文后才能撤销索引。
 * @param begin 本次初始化的本地记录，包括取消回载后仍待归还的上下文。
 * @param receipt 执行器完成回收后的回执，其他池可使用相同编号。
 * @return 同一身份下该上下文恰好归还一次且未同时列为共享引用时返回 true。
 */
inline bool ContextReturned(const BeginInfo &begin, const ReleaseInfo &receipt) {
    if (!(begin.key == receipt.key) || !begin.context || begin.contextPool.empty() ||
        !receipt.DistinctResources()) return false;
    bool returned = false;
    for (const auto &ref : receipt.returned) {
        if (ref.pool != begin.contextPool) continue;
        if (returned || ref.id != begin.context) return false;
        returned = true;
    }
    for (const auto &ref : receipt.detached) {
        if (ref.pool == begin.contextPool) return false;
    }
    return returned;
}

/**
 * 在模型阶段的异常处理边界保留底层设备错误证据，不依赖错误文本分类。
 * @param failure 原始异常，只有带明确作用域的执行失败能提供原生码。
 * @param phase 当前阶段已经确定的失败类别、诊断与请求身份。
 * @return 普通错误保持原阶段分类，通信失败保留组级分类和 NCCL 原生码。
 */
inline ExecutorError DeviceError(const std::exception &failure, ExecutorError phase) {
    if (const auto *typed = dynamic_cast<const ExecutorFailure *>(&failure)) {
        const auto &detail = typed->detail;
        if (detail.scope == ErrorScope::Group || detail.scope == ErrorScope::Worker) {
            phase.nativeCode = detail.nativeCode;
            if (detail.scope == ErrorScope::Group) phase.scope = ErrorScope::Group;
            if (detail.code == ExecutorCode::COLLECTIVE_FAILED) {
                phase.code = detail.code;
                phase.scope = ErrorScope::Group;
            }
        }
    }
    return phase;
}

/**
 * 隔离设备后合并原始错误和清理阶段的设备状态，后来的成功或失败都不能抹掉首个原生错误码。
 * @param original 原始故障，可能来自模型、通信组或设备。调用方保留诊断文本和请求代次。
 * @param cleanup 清理阶段的 CUDA 状态，零表示同步成功，非零表示设备访问无法确认。
 * @return 设备访问不确定时至少隔离 Worker。集合通信故障保留组级分类，不能缩小影响范围。
 */
inline ExecutorError IsolatedError(ExecutorError original, int cleanup) {
    if (cleanup) {
        if (!original.nativeCode) original.nativeCode = cleanup;
        if (original.code != ExecutorCode::COLLECTIVE_FAILED) original.code = ExecutorCode::RESOURCE_UNKNOWN;
    }
    if (original.code == ExecutorCode::COLLECTIVE_FAILED) original.scope = ErrorScope::Group;
    if (original.scope != ErrorScope::Group) original.scope = ErrorScope::Worker;
    original.inputRejected = false;
    return original;
}

/** 解包公共执行结果，将错误码与原诊断交给 Worker 的进程组隔离路径。 */
template<class T> T Require(Result<T> result) {
    if (auto *e = std::get_if<ExecutorError>(&result)) throw ExecutorFailure(std::move(*e));
    return std::move(std::get<T>(result));
}

/** 同步 Worker 只消费一次完成结果，禁止把未完成的提交当作成功。 */
template<class T> T Completed(Completion<T> &operation) {
    auto value = operation.TryTake();
    if (!value) throw std::logic_error("pending operation on synchronous worker");
    return Require(std::move(*value));
}

} // namespace weaveinfer::distributed::sync_worker

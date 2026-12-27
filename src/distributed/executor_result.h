#pragma once

#include "distributed/model_executor.h"

namespace weaveinfer::distributed::sync_worker {

/**
 * 本卡只有在回执精确归还初始化时取得的独占上下文后才能撤销索引。
 * @param begin 本次初始化的本地记录，包括取消回载后仍待归还的上下文。
 * @param receipt 执行器完成回收后的回执，其他池可使用相同编号。
 * @return 同一身份下该上下文恰好归还一次且未同时列为共享引用时返回 true。
 */
inline bool ContextReturned(const BeginInfo &begin, const ReleaseInfo &receipt) {
    if (!(begin.key == receipt.key) || !begin.context || begin.contextPool.empty()) return false;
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

/** 解包公共执行结果，将错误码与原诊断交给 Worker 的进程组隔离路径。 */
template<class T> T Require(Result<T> result) {
    if (auto *e = std::get_if<ExecutorError>(&result)) {
        const char *scope = "Unknown";
        switch (e->scope) {
            case ErrorScope::Operation: scope = "Operation"; break;
            case ErrorScope::Request: scope = "Request"; break;
            case ErrorScope::Batch: scope = "Batch"; break;
            case ErrorScope::Worker: scope = "Worker"; break;
            case ErrorScope::Group: scope = "Group"; break;
        }
        throw std::runtime_error("executor error " + std::to_string(int(e->code)) +
                                 " scope=" + scope + " " + e->message);
    }
    return std::move(std::get<T>(result));
}

/** 同步 Worker 只消费一次完成结果，禁止把未完成的提交当作成功。 */
template<class T> T Completed(Completion<T> &operation) {
    auto value = operation.TryTake();
    if (!value) throw std::logic_error("pending operation on synchronous worker");
    return Require(std::move(*value));
}

} // namespace weaveinfer::distributed::sync_worker

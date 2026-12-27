#pragma once

#include "distributed/model_executor.h"

namespace weaveinfer::distributed::sync_worker {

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

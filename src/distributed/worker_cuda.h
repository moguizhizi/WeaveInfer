#pragma once

#include "distributed/executor_command.h"
#include <cuda_runtime_api.h>

namespace weaveinfer::distributed {

/**
 * 将已确定失败的设备调用作为 Worker 级错误上报，保留原始 CUDA 状态码。
 * @param status 本次设备调用的结果。异步查询的未完成状态由调用者先行处理。
 * @param operation 当前模型或公共服务的执行阶段。
 */
inline void RequireWorkerCuda(cudaError_t status, const char *operation) {
    if (status == cudaSuccess) return;
    throw ExecutorFailure({ExecutorCode::COMPUTE_FAILED, ErrorScope::Worker,
        std::string(operation) + ": " + cudaGetErrorString(status), std::nullopt, int(status)});
}

} // namespace weaveinfer::distributed

#pragma once

#include "distributed/executor_command.h"
#include <nccl.h>

namespace weaveinfer::distributed {

/**
 * 将通信调用错误交给 Worker 的终止路径，保留原生错误码，禁止将其降为可恢复的行错误。
 * @param status 当前调用或已确认查询成功后取得的异步状态。
 * @param operation 失败的本地通信阶段，供故障记录定位。
 */
inline void RequireNccl(ncclResult_t status, const char *operation) {
    if (status == ncclSuccess) return;
    throw ExecutorFailure({ExecutorCode::COLLECTIVE_FAILED, ErrorScope::Group,
        std::string(operation) + ": " + ncclGetErrorString(status), std::nullopt, int(status)});
}

/**
 * 在已有设备完成边界检查本卡的通信状态。只读取本地句柄，不等待其他卡或替代设备完成凭据。
 * @param comm 当前 Worker 借用的有效通信组。查询失败时不读取输出参数。
 */
inline void ConfirmWorkerCollective(ncclComm_t comm) {
    if (!comm) throw std::logic_error("missing active worker communicator");
    ncclResult_t status = ncclSuccess;
    RequireNccl(ncclCommGetAsyncError(comm, &status), "NCCL status query");
    RequireNccl(status, "NCCL asynchronous failure");
}

} // namespace weaveinfer::distributed

#pragma once
#include "distributed/model_executor.h"
#include <nccl.h>

namespace weaveinfer::distributed {
/**
 * 向本 Worker 注册 Qwen3.5 稠密文本执行器，不为 MoE 注册别名。
 * @param registry 当前 Worker 独占的注册表。
 * @param comm 已初始化的进程通信组，执行器只借用句柄。
 */
void RegisterQwen35Dense(ExecutorRegistry &registry, ncclComm_t comm);
}

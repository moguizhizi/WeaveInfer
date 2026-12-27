#pragma once
#include "distributed/model_executor.h"

namespace weaveinfer::distributed {
/** 向本 Worker 注册 Qwen3.5 稠密文本执行器，不为 MoE 注册别名。 */
void RegisterQwen35Dense(ExecutorRegistry &registry);
}

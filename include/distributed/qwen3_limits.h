#pragma once

#include "distributed/context_limit.h"

namespace weaveinfer {
namespace distributed {
// 仅用于协议防御。实际长度由加载后确认的模型上下文和物理页池约束。
constexpr uint32_t kQwen3MaxContextTokens = kMaxProcessPositions;
constexpr uint32_t kQwen3MaxPromptTokens = kQwen3MaxContextTokens;
}
}

#pragma once

#include <cstdint>

namespace weaveinfer {
namespace distributed {
// 单请求逻辑上限独立于物理页池容量。
constexpr uint32_t kQwen3MaxContextTokens = 2048;
constexpr uint32_t kQwen3MaxPromptTokens = kQwen3MaxContextTokens;
}
}

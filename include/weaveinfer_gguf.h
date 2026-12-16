#pragma once

// 只在读取上游 GGUF 声明时映射命名空间，与 GGUF 编译单元使用同一名称。
#pragma push_macro("fastllm")
#undef fastllm
#define fastllm weaveinfer
#include "gguf.h"
#pragma pop_macro("fastllm")

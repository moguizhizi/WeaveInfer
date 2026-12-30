"""进程后端长度约束；与 distributed/qwen3_limits.h 保持一致。"""

# 协议位置防御上界。实际部署值以协调器启动回执为准，旧版回执沿用原上限。
MAX_CONTEXT_TOKENS = 1 << 20
LEGACY_CONTEXT = 2048
DEFAULT_PREFILL_CHUNK = 2048
MAX_PROMPT_TOKENS = MAX_CONTEXT_TOKENS

#pragma once

#include <cstdint>
#include <stdexcept>

namespace weaveinfer::distributed {

// 位置编码与通信参数的防御上界。实际服务长度由模型、部署配置和预热容量共同确定。
inline constexpr uint32_t kMaxProcessPositions = 1u << 20;
inline constexpr uint32_t kLegacyContext = 2048; ///< 未扩展的旧加载帧和缺少模型长度的兼容入口。
inline constexpr uint32_t kDefaultProcessChunk = 2048; ///< 单次 Prefill 工作区默认上限，长输入可分轮。
inline constexpr uint32_t kProcessPageTokens = 128;

/** 单请求所需整页数，尾页不足一页也要占一页。 */
inline constexpr uint32_t ContextPages(uint32_t tokens) {
    return tokens / kProcessPageTokens + (tokens % kProcessPageTokens != 0);
}

/**
 * 核对部署指定的上下文与缓存容量。零配置表示由系统选择，显式请求不静默缩短。
 * @param model 模型声明的最大位置数，兼容模型缺省时传零。
 * @param requested 单请求上下文上限，单位 Token。
 * @param pool 可选的本卡 KV 页池容量，单位 Token，末页向上取整。
 * @return 本次预热的上下文候选值，冲突时抛出参数异常。
 */
inline uint32_t ResolveContextLimit(uint64_t model, uint32_t requested, uint32_t pool) {
    uint64_t limit = model ? model : kLegacyContext;
    if (limit > kMaxProcessPositions) limit = kMaxProcessPositions;
    if (pool && pool < limit) limit = pool;
    if (requested > limit)
        throw std::invalid_argument("max_context_length exceeds model, position or KV capacity");
    return requested ? requested : uint32_t(limit);
}

} // namespace weaveinfer::distributed

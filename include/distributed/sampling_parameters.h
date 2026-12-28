#pragma once

#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace weaveinfer::distributed {

/**
 * GPU 采样器已经同步并读到非有限词表分数专用的 -1 标记。
 * 只说明本行无法生成有效 ID。外层仍须确认整批归属及共享资源安全，设备、通信故障不得使用此类型。
 */
struct NonfiniteLogits final : std::runtime_error {
    NonfiniteLogits() : std::runtime_error("invalid sampled token or nonfinite model logits") {}
};

/** 公共指令初始化时按值传递的固定采样参数。Worker 持有到本代归还，抽样位置另计。 */
struct SamplingParameters {
    double temperature{}; ///< 零时贪心，正值为温度。禁止负数和非有限值。
    uint32_t topK{};      ///< 零时不截断，超出词表时只考虑有效列。
    double topP{1};       ///< Top-K 后的累计概率阈值，范围为 (0,1]。
    uint32_t seed{};      ///< 原请求的种子，重新分配时不随资源代次变化。

    /** 仅检查参数值域，实际执行能力由使用方核对。 */
    bool Valid() const {
        return std::isfinite(temperature) && temperature >= 0 && topP > 0 && topP <= 1 && std::isfinite(topP);
    }

    /** 默认参数可复用原初始化帧。 */
    bool IsDefault() const {
        return temperature == 0 && topK == 0 && topP == 1 && seed == 0;
    }
};

} // namespace weaveinfer::distributed

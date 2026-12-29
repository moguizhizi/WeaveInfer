#pragma once

#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace weaveinfer::distributed {

/** 常驻普通 TP 对照会话的组级选项，由协调器在启动时统一指定，不接受逐请求切换。 */
enum class SamplingBenchmark : uint32_t {
    Disabled = 0,    ///< 正常部署或独立的逐步一致性诊断，不启用性能对照。
    Cpu = 1,         ///< 根卡 Worker 在主机上用完整分数采样，写回设备后沿用组内广播。
    Independent = 2  ///< 各卡独立采样。预热请求逐步核对，后续重复请求逐卡对照预热结果。
};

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

    double repeatPenalty{1}; ///< 用户指定的正系数，按 FP32 生效。1 表示不修改分数。

    /** 沿用原始生成路径中 FP32 系数与 1 的容差。 */
    bool Penalizes() const { return std::fabs(double(float(repeatPenalty)) - 1.0) > 1e-6; }

    /** 仅检查参数值域，实际执行能力由使用方核对。 */
    bool Valid() const {
        return std::isfinite(temperature) && temperature >= 0 && topP > 0 && topP <= 1 && std::isfinite(topP) &&
               repeatPenalty > 0 && repeatPenalty <= std::numeric_limits<float>::max() && float(repeatPenalty) > 0;
    }

    /** 默认参数可复用原初始化帧。 */
    bool IsDefault() const {
        return temperature == 0 && topK == 0 && topP == 1 && seed == 0 && repeatPenalty == 1;
    }
};

/**
 * 单请求最近 64 个已接受输出的环形记录。按值复制给候选验证与设备核，独占当前分配。
 * 固定窗口对应原生成参数 last_n 的默认值，重复 ID 按出现次数处理，不计入提示词。
 */
struct RepeatHistory {
    static constexpr uint32_t window = 64; ///< 最大保留的生成步数。
    uint32_t ids[window]{}; ///< 前 count 个位置有效，槽位顺序不影响每个 ID 的出现次数。
    uint32_t count{}; ///< 当前有效位置数，达到窗口上限后不再增长。
    uint32_t next{}; ///< 下一次写入位置，窗口已满时覆盖最早输出。

    /** 追加一次有效生成，未命中的候选与中间 Prefill 不得调用。 */
    void Push(uint32_t token) {
        ids[next] = token;
        next = (next + 1) % window;
        if (count < window) ++count;
    }
};

} // namespace weaveinfer::distributed

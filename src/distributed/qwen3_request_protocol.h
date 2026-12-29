#pragma once
#include "distributed/qwen3_limits.h"
#include "executor_protocol.h"

namespace weaveinfer::distributed::protocol {

// QRI1 大于旧帧允许的起始位置。第二个字仍是超时毫秒数，供可取消回载读取。
constexpr uint32_t kQwen3RequestPlan = 0x31495251;

/**
 * 普通 TP 的合并首批及单步解码复用公共计算行。首批另带容量和完整提示词，
 * 后续只追加协调器采样的 Token。旧诊断、PD 和 MoE 均不走该协议。
 * @param plan 含请求身份的单项计划，首批从位置零开始。
 * @param previous 仅 Decode 使用的上一生成步结果，零也是有效 Token。
 * @param timeoutMs 本次指令的超时，单位毫秒。
 * @return 可直接交给兼容控制链路的消息体，字段不匹配时拒绝发送。
 */
inline std::vector<uint8_t> EncodeQwen3Plan(const ExecutorCommand &plan, std::optional<uint32_t> previous,
                                             int timeoutMs) {
    const bool first = plan.phase == Phase::Prefill;
    if (timeoutMs <= 0 || plan.draftCount || !ValidPlanMetadata(plan, false) || !ValidPlanRange(plan) ||
        (first ? previous.has_value() : !previous.has_value()) ||
        (first && (plan.start || plan.step != 1 || plan.count != plan.prompt.size() ||
                   plan.capacity < plan.count || plan.capacity > kQwen3MaxContextTokens)) ||
        (!first && (!plan.prompt.empty() || plan.capacity)))
        throw std::invalid_argument("invalid Qwen3 request plan");

    std::vector<uint8_t> out;
    Put32(out, kQwen3RequestPlan);
    Put32(out, uint32_t(timeoutMs));
    PutPlan(out, plan);
    Put32(out, previous.value_or(plan.capacity));
    for (uint32_t token : plan.prompt) Put32(out, token);
    return out;
}

/**
 * 从兼容控制帧恢复公共执行行。消息类型与阶段必须一致，截断或附加字段均拒绝。
 * @param bytes 当前连接收到的完整消息体。
 * @param begin 外层是否为合并首批指令。
 * @param previous 返回 Decode 输入，首批清空。仅成功时可使用。
 * @return 含实际请求键和生成位置的计划，动态进度由执行前的上下文校验负责。
 */
inline ExecutorCommand DecodeQwen3Plan(const std::vector<uint8_t> &bytes, bool begin,
                                        std::optional<uint32_t> &previous) {
    BodyReader in(bytes);
    if (in.U32() != kQwen3RequestPlan) throw std::runtime_error("missing Qwen3 request plan");
    const auto timeout = in.U32();
    auto plan = ReadPlan(in);
    if (!timeout || timeout > INT32_MAX || !ValidPlanRange(plan) || begin != (plan.phase == Phase::Prefill))
        throw std::runtime_error("invalid Qwen3 batch header");

    if (begin) {
        previous.reset();
        plan.capacity = in.U32();
        if (plan.start || plan.step != 1 || plan.count > plan.capacity || plan.capacity > kQwen3MaxContextTokens)
            throw std::runtime_error("invalid Qwen3 initial plan");
        for (uint32_t i = 0; i < plan.count; ++i) plan.prompt.push_back(in.U32());
    } else {
        previous = in.U32();
    }
    in.Finish();
    return plan;
}

} // namespace weaveinfer::distributed::protocol

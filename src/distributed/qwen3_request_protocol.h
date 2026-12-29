#pragma once
#include "distributed/qwen3_limits.h"
#include "executor_protocol.h"

namespace weaveinfer::distributed::protocol {

// QRI1 大于旧帧允许的起始位置。第二个字仍是超时毫秒数，供可取消回载读取。
constexpr uint32_t kQwen3RequestPlan = 0x31495251;
// QGS1 用独立标记区分设备采样。Decode 仅有执行行，不能混入旧版的主机 ID。
constexpr uint32_t kCompatGpuPlan = 0x31534751;

/**
 * 普通 TP 的合并首批及单步解码复用公共计算行。首批另带容量和完整提示词，
 * 设备采样只在首批传递固定参数。主机采样则在 Decode 追加前一 Token。
 * 旧诊断、PD 和专用专家组不走该协议。
 * @param plan 含请求身份的单项计划，首批从位置零开始。
 * @param previous 仅 Decode 使用的上一生成步结果，零也是有效 Token。
 * @param timeoutMs 本次指令的超时，单位毫秒。
 * @param device 非空表示使用本卡结果槽，首批读取固定参数。
 * @return 可直接交给兼容控制链路的消息体，字段不匹配时拒绝发送。
 */
inline std::vector<uint8_t> EncodeQwen3Plan(const ExecutorCommand &plan, std::optional<uint32_t> previous,
                                             int timeoutMs, const SamplingParameters *device = nullptr) {
    const bool first = plan.phase == Phase::Prefill;
    if (timeoutMs <= 0 || plan.draftCount || !ValidPlanMetadata(plan, false) || !ValidPlanRange(plan) ||
        previous.has_value() != (!first && !device) || (first && device && !device->Valid()) ||
        (first && (plan.start || plan.step != 1 || plan.count != plan.prompt.size() ||
                   plan.capacity < plan.count || plan.capacity > kQwen3MaxContextTokens)) ||
        (!first && (!plan.prompt.empty() || plan.capacity)))
        throw std::invalid_argument("invalid Qwen3 request plan");

    std::vector<uint8_t> out;
    Put32(out, device ? kCompatGpuPlan : kQwen3RequestPlan);
    Put32(out, uint32_t(timeoutMs));
    PutPlan(out, plan);
    if (first) {
        Put32(out, plan.capacity);
        for (uint32_t token : plan.prompt) Put32(out, token);
        if (device) {
            PutSamplingValues(out, *device);
            PutSamplingDouble(out, device->repeatPenalty);
        }
    } else if (previous) {
        Put32(out, *previous);
    }
    return out;
}

/**
 * 从兼容控制帧恢复公共执行行。消息类型与阶段必须一致，截断或附加字段均拒绝。
 * @param bytes 当前连接收到的完整消息体。
 * @param begin 外层是否为合并首批指令。
 * @param previous 返回主机 Decode 输入，其他路径清空。仅成功时可使用。
 * @param device 要求设备采样帧，首批参数随返回的计划交给本卡采样模块。
 * @return 含实际请求键和生成位置的计划，动态进度由执行前的上下文校验负责。
 */
inline ExecutorCommand DecodeQwen3Plan(const std::vector<uint8_t> &bytes, bool begin,
                                        std::optional<uint32_t> &previous, bool device = false) {
    BodyReader in(bytes);
    if (in.U32() != (device ? kCompatGpuPlan : kQwen3RequestPlan)) throw std::runtime_error("missing Qwen3 request plan");
    const auto timeout = in.U32();
    auto plan = ReadPlan(in);
    if (!timeout || timeout > INT32_MAX || !ValidPlanRange(plan) || begin != (plan.phase == Phase::Prefill))
        throw std::runtime_error("invalid Qwen3 batch header");

    previous.reset();
    if (begin) {
        plan.capacity = in.U32();
        if (plan.start || plan.step != 1 || plan.count > plan.capacity || plan.capacity > kQwen3MaxContextTokens)
            throw std::runtime_error("invalid Qwen3 initial plan");
        for (uint32_t i = 0; i < plan.count; ++i) plan.prompt.push_back(in.U32());
        if (device) {
            plan.sampling = {ReadSamplingDouble(in), in.U32(), ReadSamplingDouble(in), in.U32(), ReadSamplingDouble(in)};
            if (!plan.sampling.Valid()) throw std::runtime_error("invalid device sampling parameters");
        }
    } else if (!device) {
        previous = in.U32();
    }
    in.Finish();
    return plan;
}

/**
 * 兼容进程组保留原回载取消事务，成功的计算应答使用公共单行协议。
 * @param plan 本步原始执行行，逐卡校验 UUID、代次、进度和生成步号。
 * @param replies 已核实会话、序号、连接和类型的应答，按 Rank 排列。
 * @param world 本次普通 TP 组实际卡数。
 * @param pageSize 本副本配置的逻辑页长，零表示沿用默认的 128。
 * @return 根卡的 Token 和可选诊断分数，附全部参与卡的逐卡占用。
 */
inline ExecutorReply DecodeCompatSamples(const ExecutorCommand &plan, const std::vector<Message> &replies,
                                          size_t world, uint32_t pageSize) {
    if (!world || replies.size() != world || plan.op != ExecutorOp::ExecuteBatch || !plan.step)
        throw std::runtime_error("incomplete device sampling response");
    const uint32_t page = pageSize ? pageSize : 128;
    const uint64_t expected = (uint64_t(plan.start) + plan.count + page - 1) / page;
    ExecutorReply result;
    for (size_t rank = 0; rank < world; ++rank) {
        auto row = DecodeReply(plan, replies[rank].payload, rank, page);
        if (row.usage.pages != expected || row.usage.bytes || row.nextDraftLimit || row.readyPages)
            throw std::runtime_error("invalid compatibility sampling progress");
        if (rank) MergePlanProgress(result, row, rank);
        else {
            result = std::move(row);
            result.rankUsage.push_back(result.usage);
        }
    }
    return result;
}

} // namespace weaveinfer::distributed::protocol

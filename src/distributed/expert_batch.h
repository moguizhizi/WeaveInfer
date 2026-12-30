#pragma once

#include "executor_protocol.h"
#include <set>

namespace weaveinfer::distributed::protocol {

/** EPB1 只扩展批次指令，EPR1 只用于响应。空闲参与和抢占释放不可共用编码。 */
inline constexpr uint32_t kExpertBatch = 0x31425045;
inline constexpr uint32_t kExpertDone = 0x31525045;

/** 单轮临时布局，外层进程序号关联轮次，内部字段同时约束路由和通信缓冲区。 */
struct ExpertLayout {
    uint32_t rank;  ///< 实际连接的 EP 组内编号，从零开始，与本地词表编号无关。
    uint32_t world; ///< 组内总卡数，执行期间不变。
    uint32_t rows;  ///< 所有卡本轮最大真实 Token 数，含空闲卡在内按这个行数参与通信。
};

/** 执行计划只拥有本卡行，不包含其他卡的请求和缓存位置。 */
struct ExpertBatch {
    ExpertLayout layout;                 ///< 解码时核实来源，完成时原样反馈。
    std::vector<ExecutorCommand> plans;   ///< 空列表只参加专家计算，不在本卡采样。
};

/** 核对单卡普通 Eager 计算，禁止 MTP 验证行及没有输入位置的解码。 */
inline uint32_t ExpertTokens(const std::vector<ExecutorCommand> &plans) {
    if (plans.empty()) return 0;
    ValidatePlans(plans);
    CheckMtpPlans(plans, 0);
    uint32_t count = 0;
    for (const auto &plan : plans) {
        if (plan.phase == Phase::Decode && (!plan.start || plan.step < 2))
            throw std::invalid_argument("invalid expert decode step");
        count += plan.count;
    }
    return count;
}

/**
 * 在发送首帧之前一次检查全组归属和通信行数，禁止重复提交同一个 UUID。
 * @param plans 按逻辑卡编号分组的输入。无本卡计算的成员保留空列表。
 * @return 各卡通信采用的最小共同行数。全空轮不允许发送。
 */
inline uint32_t ExpertRows(const std::vector<std::vector<ExecutorCommand>> &plans) {
    if (plans.size() < 2 || plans.size() > 1024) throw std::invalid_argument("invalid expert group size");
    uint32_t width = 0;
    std::set<RequestId> owners;
    for (const auto &local : plans) {
        width = std::max(width, ExpertTokens(local));
        for (const auto &item : local)
            if (!owners.insert(item.key.uuid).second) throw std::invalid_argument("duplicate expert owner");
    }
    if (!width) throw std::invalid_argument("empty expert round");
    return width;
}

inline void CheckExpertLayout(ExpertLayout layout, const std::vector<ExecutorCommand> &plans) {
    if (layout.world < 2 || layout.world > 1024 || layout.rank >= layout.world ||
        !layout.rows || layout.rows > kMaxProcessPositions * kMaxLocalRequests || layout.rows < ExpertTokens(plans))
        throw std::invalid_argument("invalid expert communication layout");
}

inline bool IsExpertBatch(const std::vector<uint8_t> &payload) {
    return payload.size() >= 8 && Get32(payload, 0) == uint32_t(ExecutorOp::ExecuteBatch) &&
           Get32(payload, 4) == kExpertBatch;
}

/** 写入通信身份及本卡项数。行数与项数分开，空闲卡也有完整身份。 */
inline void PutExpertLayout(std::vector<uint8_t> &frame, ExpertLayout layout, size_t count) {
    Put32(frame, layout.rank);
    Put32(frame, layout.world);
    Put32(frame, layout.rows);
    Put32(frame, uint32_t(count));
}

inline std::vector<uint8_t> EncodeExpertBatch(ExpertLayout layout, const std::vector<ExecutorCommand> &plans) {
    CheckExpertLayout(layout, plans);
    std::vector<uint8_t> frame;
    Put32(frame, uint32_t(ExecutorOp::ExecuteBatch));
    Put32(frame, kExpertBatch);
    PutExpertLayout(frame, layout, plans.size());
    for (const auto &plan : plans) PutPlan(frame, plan);
    return frame;
}

/** 先按固定上限解码，再由调用者与连接绑定的组及本卡容量比对。 */
inline ExpertBatch DecodeExpertBatch(const std::vector<uint8_t> &frame) {
    BodyReader in(frame);
    if (in.U32() != uint32_t(ExecutorOp::ExecuteBatch) || in.U32() != kExpertBatch)
        throw std::runtime_error("expected expert batch");
    ExpertBatch batch{{in.U32(), in.U32(), in.U32()}, {}};
    const uint32_t count = in.U32();
    if (count > kMaxLocalRequests) throw std::runtime_error("too many expert requests");
    while (batch.plans.size() < count) batch.plans.push_back(ReadPlan(in));
    in.Finish();
    CheckExpertLayout(batch.layout, batch.plans);
    return batch;
}

/**
 * 每卡均为自己的采样源，即使 EP 编号非零也要返回本卡 Token。
 * @param layout 执行前已确认的通信身份。
 * @param plans 本次提交的本卡请求，顺序不变。
 * @param replies 仅包含本卡的执行进度与采样结果，空闲卡须为空。
 * @return 带 EP 身份的完成回执，空闲卡仅返回头部。
 */
inline std::vector<uint8_t> EncodeExpertReplies(ExpertLayout layout, const std::vector<ExecutorCommand> &plans,
                                               const std::vector<ExecutorReply> &replies) {
    CheckExpertLayout(layout, plans);
    if (plans.size() != replies.size()) throw std::invalid_argument("invalid expert reply count");
    std::vector<uint8_t> frame;
    Put32(frame, kExpertDone);
    PutExpertLayout(frame, layout, plans.size());
    if (!plans.empty()) {
        const auto body = EncodePlanReplies(plans, replies);
        if (body.size() > kMaxPayload - frame.size() - 4) throw std::invalid_argument("oversized expert reply");
        Put32(frame, uint32_t(body.size()));
        frame.insert(frame.end(), body.begin(), body.end());
    }
    return frame;
}

/** 逐卡比对提交时的归属和宽度，再按本卡的实际请求顺序检查全部进度和 Token。 */
inline std::vector<ExecutorReply> DecodeExpertReplies(ExpertLayout layout, const std::vector<ExecutorCommand> &plans,
                                                     const std::vector<uint8_t> &frame) {
    CheckExpertLayout(layout, plans);
    BodyReader in(frame);
    if (frame.size() > kMaxPayload || in.U32() != kExpertDone || in.U32() != layout.rank ||
        in.U32() != layout.world || in.U32() != layout.rows || in.U32() != plans.size())
        throw std::runtime_error("expert reply identity mismatch");
    std::vector<ExecutorReply> replies;
    if (!plans.empty()) replies = DecodePlanReplies(plans, in.ReplyFrame());
    in.Finish();
    return replies;
}

} // namespace weaveinfer::distributed::protocol

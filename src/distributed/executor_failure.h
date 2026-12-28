#pragma once

#include "executor_protocol.h"

namespace weaveinfer::distributed::protocol {

// EFR1。按固定表下标加一编码，不依赖本地枚举的整数值。零值和未来未知项都拒绝。
inline constexpr uint32_t kExecutorFailureTag = 0x31524645;
inline constexpr size_t kExecutorFailureLimit = 4096;
inline constexpr std::array<ExecutorCode, 17> kFailureCodes = {
    ExecutorCode::INVALID_ARGUMENT, ExecutorCode::UNSUPPORTED, ExecutorCode::MODEL_NOT_REGISTERED,
    ExecutorCode::LOAD_FAILED, ExecutorCode::NOT_READY, ExecutorCode::REQUEST_EXISTS,
    ExecutorCode::REQUEST_NOT_FOUND, ExecutorCode::GENERATION_MISMATCH, ExecutorCode::BUSY,
    ExecutorCode::RESOURCE_EXHAUSTED, ExecutorCode::RESTORE_FAILED, ExecutorCode::INVALID_STATE,
    ExecutorCode::COMPUTE_FAILED, ExecutorCode::COLLECTIVE_FAILED, ExecutorCode::RELEASE_FAILED,
    ExecutorCode::RESOURCE_UNKNOWN, ExecutorCode::INTERNAL_ERROR
};
inline constexpr std::array<ErrorScope, 5> kFailureScopes = {
    ErrorScope::Operation, ErrorScope::Request, ErrorScope::Batch, ErrorScope::Worker, ErrorScope::Group
};

/** 只编码公共表中的值，加载试探专用的两种容量反馈仍走原有专用回执。 */
template<class T, size_t N>
inline uint32_t FailureField(const std::array<T, N> &values, T value) {
    const auto it = std::find(values.begin(), values.end(), value);
    if (it == values.end()) throw std::invalid_argument("invalid executor failure field");
    return uint32_t(it - values.begin()) + 1;
}

/** 请求范围必须能关联到请求，按 UUID 只读查询允许不指定代次。 */
inline void CheckFailureKey(const ExecutorError &error, ExecutorOp op) {
    if ((error.scope == ErrorScope::Request && !error.key) ||
        (error.key && (error.key->uuid == RequestId{} || (!error.key->generation && op != ExecutorOp::QueryState))))
        throw std::runtime_error("invalid executor failure identity");
}

/**
 * 仅为已识别的公共执行指令构造终止帧。正文按小端编码，空占用与显式零占用严格区分。
 * @param error 执行器保留的本地错误，不将本地指针或枚举布局直接写入协议。
 * @param origin 已接收的原指令，延迟归还使用首发号。
 * @return 完整的有界错误帧，必要时只截短尾部诊断文本。
 */
inline Message EncodeExecutorFailure(const ExecutorError &error, ExecutorOrigin origin) {
    if (!origin.session || !origin.sequence || origin.op < ExecutorOp::LoadModel || origin.op > ExecutorOp::UnloadModel)
        throw std::invalid_argument("invalid executor failure origin");
    CheckFailureKey(error, origin.op);

    Message failure{Kind::ExecutorFailure, origin.session, origin.sequence, {}};
    auto &data = failure.payload;
    Put32(data, kExecutorFailureTag);
    Put32(data, origin.rank);
    Put32(data, uint32_t(origin.op));
    Put32(data, FailureField(kFailureCodes, error.code));
    Put32(data, FailureField(kFailureScopes, error.scope));
    Put32(data, (error.key ? 1u : 0u) | (error.nativeCode ? 2u : 0u) | (error.usage ? 4u : 0u));
    if (error.key) PutKey(data, *error.key);
    if (error.nativeCode) Put32(data, uint32_t(*error.nativeCode));
    if (error.usage) {
        Put64(data, error.usage->pages);
        Put64(data, error.usage->slots);
        Put64(data, error.usage->bytes);
    }

    const size_t size = std::min(error.message.size(), kExecutorFailureLimit - data.size() - 4);
    Put32(data, uint32_t(size));
    for (size_t i = 0; i < size; ++i) data.push_back(error.message[i] ? uint8_t(error.message[i]) : uint8_t('?'));
    return failure;
}

/**
 * 按调用方期待的控制序号和连接身份解包，返回保留原始字段的异常对象。
 * @param frame 已完整接收的帧，不对半帧作成功推断。
 * @param session 当前进程组启动会话。
 * @param sequence 此次事务允许的控制序号。
 * @param rank 收到帧的连接对应的组内 Rank。
 * @return 结构化错误，协议错误一律抛出普通异常，不能作为有效的任务反馈。
 */
inline ExecutorFailure DecodeExecutorFailure(const Message &frame, uint64_t session, uint64_t sequence, uint32_t rank) {
    if (frame.kind != Kind::ExecutorFailure || !session || !sequence || frame.session != session ||
        frame.sequence != sequence || frame.payload.size() > kExecutorFailureLimit)
        throw std::runtime_error("invalid executor failure frame");
    BodyReader in(frame.payload);
    if (in.U32() != kExecutorFailureTag || in.U32() != rank)
        throw std::runtime_error("invalid executor failure source");
    const auto op = static_cast<ExecutorOp>(in.U32());
    const auto code = in.U32(), scope = in.U32(), flags = in.U32();
    if (op < ExecutorOp::LoadModel || op > ExecutorOp::UnloadModel ||
        !code || code > kFailureCodes.size() || !scope || scope > kFailureScopes.size() || flags > 7)
        throw std::runtime_error("invalid executor failure status");

    ExecutorError error{kFailureCodes[code-1], kFailureScopes[scope-1], {}};
    if (flags & 1) error.key = in.Key();
    if (flags & 2) {
        const uint32_t raw = in.U32();
        error.nativeCode = raw <= INT32_MAX ? int(raw) : -1 - int(UINT32_MAX - raw);
    }
    if (flags & 4) error.usage = ResourceUsage{in.U64(), in.U64(), in.U64()};
    CheckFailureKey(error, op);
    if (in.NextIs(0)) in.U32();
    else error.message = in.Text(kExecutorFailureLimit);
    in.Finish();
    return ExecutorFailure(std::move(error), ExecutorOrigin{session, sequence, rank, op});
}

/** 指令关联只比较提交时的身份，查询未指定代次时允许返回该 UUID 的实际代次。 */
inline bool FailureMatches(const ExecutorFailure &failure, const ExecutorCommand &cmd) {
    if (!failure.origin || failure.origin->op != cmd.op) return false;
    const auto &key = failure.detail.key;
    return !key || (*key == cmd.key) || (cmd.op == ExecutorOp::QueryState && !cmd.key.generation &&
                                         key->uuid == cmd.key.uuid);
}

/** 批次失败可定位到任意一个原始请求，不接受其他批次或旧资源代次。 */
inline bool FailureMatches(const ExecutorFailure &failure, const std::vector<ExecutorCommand> &plans) {
    return std::any_of(plans.begin(), plans.end(), [&](const auto &cmd) { return FailureMatches(failure, cmd); });
}

/** 仅在异常路径回读本地已发消息，正常热路径不重复解析请求内容。 */
inline bool FailureMatches(const ExecutorFailure &failure, const std::vector<uint8_t> &body) {
    if (Get32(body, 0) == uint32_t(ExecutorOp::ExecuteBatch) && Get32(body, 4))
        return FailureMatches(failure, DecodePlans(body, IsAhead(body)));
    return FailureMatches(failure, DecodeCommand(body));
}

/** 用原指令或原计划校验运行中事务，错误帧绝不转成成功回执。 */
template<class Plan>
inline void ValidateExecution(const Message &message, uint64_t session, uint64_t sequence, uint32_t rank,
                              const Plan &plan) {
    if (message.kind == Kind::ExecutorFailure) {
        auto failure = DecodeExecutorFailure(message, session, sequence, rank);
        if (!FailureMatches(failure, plan)) throw std::runtime_error("executor failure command mismatch");
        throw failure;
    }
    Validate(message, Kind::ExecutorReply, session, sequence);
}
} // namespace weaveinfer::distributed::protocol

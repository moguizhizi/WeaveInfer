#pragma once

#include "expert_batch.h"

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
 * @param expected 必须由当前事务决定是否允许接收预检拒绝。
 * @return 结构化错误，协议错误一律抛出普通异常，不能作为有效的任务反馈。
 */
inline ExecutorFailure DecodeExecutorFailure(const Message &frame, uint64_t session, uint64_t sequence,
                                             uint32_t rank, Kind expected = Kind::ExecutorFailure) {
    if ((expected != Kind::ExecutorFailure && expected != Kind::ExecutorRejected) ||
        frame.kind != expected || !session || !sequence || frame.session != session ||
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

/** 仅在加载或卸载尚未修改现有实例时，允许本卡反馈可继续使用的忙碌状态。 */
inline Message EncodeModelBusy(const ModelBusy &busy, ExecutorOrigin origin) {
    if ((origin.op != ExecutorOp::LoadModel && origin.op != ExecutorOp::UnloadModel) ||
        busy.origin || busy.confirmedRanks)
        throw std::invalid_argument("unexpected model busy response");
    auto frame = EncodeExecutorFailure(busy.detail, origin);
    frame.kind = Kind::ExecutorRejected;
    return frame;
}

/**
 * 按原始操作核实整组均未开始模型变更。卸载已开始或清理失败时不得走此路径。
 * @param op 请求的加载或卸载。
 * @param replies 按连接排列的拒绝帧。
 * @param session 当前进程组的启动会话号。
 * @param sequence 本次变更的指令号。
 * @param ranks 参与卡数。
 * @return 全组确认的操作级忙碌异常，任何信息缺失或不一致时抛出协议故障。
 */
inline ModelBusy ConfirmModelBusy(ExecutorOp op, const std::vector<Message> &replies,
                                  uint64_t session, uint64_t sequence, size_t ranks) {
    if ((op != ExecutorOp::LoadModel && op != ExecutorOp::UnloadModel) ||
        !ranks || ranks > UINT32_MAX || replies.size() != ranks)
        throw std::runtime_error("incomplete model busy response");

    std::string reason;
    for (size_t i = 0; i < ranks; ++i) {
        const auto failure = DecodeExecutorFailure(replies[i], session, sequence, uint32_t(i), Kind::ExecutorRejected);
        const auto &detail = failure.detail;
        if (failure.origin->op != op || detail.code != ExecutorCode::BUSY || detail.scope != ErrorScope::Operation ||
            detail.usage || detail.nativeCode || detail.key || detail.message.empty())
            throw std::runtime_error("inconsistent model busy response");
        if (!i) reason = detail.message;
    }
    return ModelBusy(std::move(reason), ExecutorOrigin{session, sequence, 0, op}, ranks);
}

/** 仅清理前的明确拒绝可复用操作拒绝帧，不改变终止错误的处理。 */
inline Message EncodeClearRejection(const CacheClearRejected &rejection, ExecutorOrigin origin) {
    if (origin.op != ExecutorOp::ClearCache || rejection.origin || rejection.confirmedRanks)
        throw std::invalid_argument("unexpected cache rejection");
    auto frame = EncodeExecutorFailure(rejection.detail, origin);
    frame.kind = Kind::ExecutorRejected;
    return frame;
}

/**
 * 按原连接顺序核对清理请求没有在任何卡上生效。缺失、混合或包含资源变化的应答都必须隔离。
 * @param replies 各参与卡的完整应答帧。
 * @param session 本组当前会话。
 * @param sequence 本轮清理指令序号。
 * @param ranks 预计收到应答的卡数。
 * @return 保留首卡诊断和全组确认数的操作级错误。
 */
inline CacheClearRejected ConfirmClearRejection(const std::vector<Message> &replies, uint64_t session,
                                                uint64_t sequence, size_t ranks) {
    if (!ranks || ranks > UINT32_MAX || replies.size() != ranks)
        throw std::runtime_error("incomplete cache rejection");
    std::string reason;
    for (size_t i = 0; i < ranks; ++i) {
        const auto failure = DecodeExecutorFailure(replies[i], session, sequence, uint32_t(i), Kind::ExecutorRejected);
        const auto &detail = failure.detail;
        if (failure.origin->op != ExecutorOp::ClearCache || detail.code != ExecutorCode::UNSUPPORTED ||
            detail.scope != ErrorScope::Operation || detail.key || detail.usage || detail.nativeCode || detail.message.empty())
            throw std::runtime_error("inconsistent cache rejection");
        if (!i) reason = detail.message;
    }
    return CacheClearRejected(std::move(reason), ExecutorOrigin{session, sequence, 0, ExecutorOp::ClearCache}, ranks);
}

/** 将工作进程确认无新增占用的初始化失败编码为独立帧，终止错误与请求拒绝不可混用。 */
inline Message EncodeBeginRejection(const BeginRejected &rejection, ExecutorOrigin origin) {
    if (origin.op != ExecutorOp::BeginRequest || rejection.confirmedRanks || !rejection.released.empty() ||
        !BeginRejected::Supported(rejection.key, rejection.code, rejection.usage))
        throw std::invalid_argument("invalid initial request rejection");
    auto frame = EncodeExecutorFailure({rejection.code, ErrorScope::Request, rejection.what(), rejection.key,
                                        std::nullopt, rejection.usage}, origin);
    frame.kind = Kind::ExecutorRejected;
    return frame;
}

/**
 * 在常规初始化收齐回执后确认本次没有产生任何新分配。每卡独立预检，沿用原事务的连接顺序。
 * @param cmd 当前代首次申请上下文的原始指令。缩短恢复点的重试不属于新申请。
 * @param replies 按 Rank 排列的原始回执，不能混入成功、迟到或终止帧。
 * @param session 启动会话号。
 * @param sequence 本次初始化发出的指令号。
 * @param ranks 当前参与卡数。
 * @param firstRank 普通 TP 从零开始，EP 初始化仅核对归属卡的实际连接。
 * @return 仅全组拒绝同一输入且原因一致时返回请求级异常，否则必须隔离。
 */
inline BeginRejected ConfirmBeginRejection(const ExecutorCommand &cmd, const std::vector<Message> &replies,
                                           uint64_t session, uint64_t sequence, size_t ranks, uint32_t firstRank = 0) {
    if (cmd.op != ExecutorOp::BeginRequest || cmd.retryPrefix || !cmd.key.generation ||
        !ranks || ranks > UINT32_MAX || replies.size() != ranks || (firstRank && ranks != 1))
        throw std::runtime_error("incomplete initial request rejection");

    std::optional<ExecutorError> first;
    for (size_t i = 0; i < ranks; ++i) {
        const auto failure = DecodeExecutorFailure(replies[i], session, sequence, firstRank + uint32_t(i), Kind::ExecutorRejected);
        const auto &detail = failure.detail;
        if (failure.origin->op != cmd.op || !detail.key || !(*detail.key == cmd.key) ||
            detail.scope != ErrorScope::Request || detail.nativeCode || detail.message.empty() ||
            !BeginRejected::Supported(cmd.key, detail.code, detail.usage) || (first && first->code != detail.code))
            throw std::runtime_error("inconsistent initial request rejection");
        if (!first) first = detail;
    }
    return BeginRejected(cmd.key, first->code, first->message, ranks, first->usage);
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
    if (IsExpertBatch(body)) {
        const auto batch = DecodeExpertBatch(body);
        if (!failure.origin || failure.origin->rank != batch.layout.rank) return false;
        if (batch.plans.empty()) return failure.origin->op == ExecutorOp::ExecuteBatch && !failure.detail.key;
        return FailureMatches(failure, batch.plans);
    }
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

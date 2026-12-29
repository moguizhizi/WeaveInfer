#pragma once
#include "distributed/control_retry.h"
#include "distributed/release_window.h"
#include "executor_protocol.h"

#include <poll.h>

namespace weaveinfer::distributed::protocol {

/** 仅已开启重试的控制事务携带此标记，随后是首次指令号和原始控制消息体。 */
inline constexpr uint32_t kRetryControl = 0x31595452; // RTY1

/** 归还与只读查询可重取原始应答。批次即使携带抢占边界也不能按此路径重发。 */
inline bool Replayable(ExecutorOp op) {
    return op == ExecutorOp::EndRequest || op == ExecutorOp::QueryState;
}

/**
 * 在原有公共指令外关联首次发送的序号。查询对象、请求身份及原因均按原字节保存。
 * @param first 本次事务首次使用的非零序号，不随补发递增。
 * @param body 已编码的查询或正常归还消息体。
 * @return 可供首发和重试共用的消息体，禁止对其他指令构造可重试消息。
 */
inline std::vector<uint8_t> WrapControl(uint64_t first, const std::vector<uint8_t> &body) {
    if (!first || body.size() > 32 || !Replayable(DecodeCommand(body).op))
        throw std::invalid_argument("invalid retry operation");
    std::vector<uint8_t> data;
    Put32(data, kRetryControl);
    Put64(data, first);
    data.insert(data.end(), body.begin(), body.end());
    return data;
}

/**
 * 在原归还事务的最后一次异常核实中，仅向缺少确认的卡查询本代归还记录。
 * @param request 首发 RTY1 帧体，包含原序号、EndRequest、请求键及原因。
 * @return RTY1 下的 QueryState 扩展。保留原操作号、请求键和原因，禁止作为普通请求进度查询执行。
 */
inline std::vector<uint8_t> ReleaseQuery(const std::vector<uint8_t> &request) {
    if (request.size() != 44 || Get32(request, 0) != kRetryControl || !Get64(request, 4))
        throw std::invalid_argument("expected wrapped release");
    const auto original = DecodeCommand(std::vector<uint8_t>(request.begin() + 12, request.end()));
    if (original.op != ExecutorOp::EndRequest) throw std::invalid_argument("expected release command");

    std::vector<uint8_t> query(request.begin(), request.begin() + 12);
    Put32(query, uint32_t(ExecutorOp::QueryState));
    PutKey(query, original.key);
    Put32(query, 0x314c4552); // REL1，普通归还记录
    Put32(query, uint32_t(original.reason));
    return query;
}

/** 只用于选择核实路径，完整消息随后须和本连接的首次归还逐字节比对。 */
inline bool IsReleaseQuery(const Message &message) {
    return message.kind == Kind::ExecutorCommand && message.payload.size() == 48 &&
           Get32(message.payload, 0) == kRetryControl && Get32(message.payload, 12) == uint32_t(ExecutorOp::QueryState);
}

/**
 * Worker 控制连接独占的最近一次可重试操作。通信线程按连接顺序提交，同卡新事务
 * 意味着此前的补发已全部送达或不再发送。这里只缓存小型协议结果，不持有请求或设备资源。
 */
class ControlReplay {
    uint64_t first{}; ///< 首发序号。未记录、换用其他事务或原始执行失败时为零。
    uint64_t session{}; ///< 本次首发所属的 Worker 会话，重启后不可沿用。
    std::vector<uint8_t> request; ///< 首发完整控制体，防止同序号对应不同的操作对象。
    std::vector<uint8_t> response; ///< 首次处理得到的原始回执，含当时的引用数、空闲页或查询未命中信息。
public:
    /** 延迟完成的首发在核销后补入最终回执，后续重试只取这份副本。 */
    void Complete(const Message &origin, const std::vector<uint8_t> &bytes) {
        if (origin.session != session || origin.sequence != first || origin.payload != request ||
            !response.empty() || bytes.empty()) throw std::runtime_error("invalid deferred control response");
        response = bytes;
    }

    /**
     * 只读核实本代归还。传输层缓存仅用于核对首发身份和当时的页数，不替代执行器的持有记录。
     * @param message 单独分配指令序号的查询，必须属于本连接上尚可核实的原事务。
     * @param lookup 从模型回收历史和 Worker 活动表核实本代状态，禁止再次调用 EndRequest。
     * @return 原回执的精确副本。记录缺失、换代、页数冲突均按核实失败处理。
     */
    template<class Lookup>
    std::vector<uint8_t> QueryRelease(const Message &message, Lookup lookup) const {
        if (!IsReleaseQuery(message) || !first || message.sequence <= first || message.session != session ||
            response.empty() || message.payload != ReleaseQuery(request))
            throw std::runtime_error("unmatched release query");

        auto result = lookup(DecodeCommand(std::vector<uint8_t>(request.begin() + 12, request.end())));
        if (result != response) throw std::runtime_error("conflicting release history");
        return result;
    }

    /** 同卡开始其他操作，释放上一条事务的应答副本。执行器独立维护资源代次记录。 */
    void Clear() {
        first = session = 0;
        request.clear();
        response.clear();
    }

    /**
     * 识别首发及其后续重试。只有首发允许调用实际执行器。
     * @param message 已通过本连接会话和递增序号校验的控制消息。
     * @param execute 首次处理原始指令的同步回调，异常交给 Worker 故障处理。
     * @return 原始应答。普通归还为空时交给控制线程跟踪。序号、内容或会话冲突时拒绝。
     */
    template<class Execute>
    std::vector<uint8_t> Dispatch(const Message &message, Execute execute) {
        const auto &bytes = message.payload;
        if (message.kind != Kind::ExecutorCommand || bytes.size() < 16 || bytes.size() > 44 ||
            Get32(bytes, 0) != kRetryControl)
            throw std::runtime_error("invalid control retry frame");
        const auto original = Get64(bytes, 4);
        if (!original || original > message.sequence) throw std::runtime_error("invalid control retry sequence");
        if (original != message.sequence) {
            if (session != message.session || first != original || request != bytes)
                throw std::runtime_error("unmatched control retry");
            return response;
        }

        Clear();
        std::vector<uint8_t> body(bytes.begin() + 12, bytes.end());
        if (!Replayable(DecodeCommand(body).op)) throw std::runtime_error("unsafe control retry");
        response = execute(body);
        session = message.session;
        first = original;
        request = bytes;
        return response;
    }
};

/**
 * Worker 的一项在途归还。只保存原始控制头、归还身份和相同操作的补发序号。
 * 与模型完成句柄同属控制线程，不保存请求正文或设备数据。普通控制协议每次只有一个归还事务。
 */
class DeferredRelease {
    Message first;                      ///< 已解码并启动的首次归还，兼容未包装的旧协议。
    bool wrapped;                       ///< 首发含 RTY1 时才允许归并在途补发和补填重放缓存。
    std::vector<uint64_t> duplicates;    ///< 进度抵达前已发出的同一操作的补发，完成时逐一应答。

public:
    DeferredRelease(const Message &original, bool retry) : first(original), wrapped(retry) {
        if (first.kind != Kind::ExecutorCommand || !first.sequence || !first.session ||
            (wrapped && (first.payload.size() != 44 || Get32(first.payload, 0) != kRetryControl ||
                         Get64(first.payload, 4) != first.sequence)) ||
            (!wrapped && first.payload.size() != 32) ||
            Get32(first.payload, wrapped ? 12 : 0) != uint32_t(ExecutorOp::EndRequest))
            throw std::runtime_error("expected initial release command");
    }

    /** 异步回收失败也必须关联首发指令，不能沿用之后的查询或计算序号。 */
    uint64_t OriginalSequence() const { return first.sequence; }

    /** 只反馈一次进行中，回显原始身份和原因，严禁附带新容量。 */
    Message Progress() const { return {Kind::ReleasePending, first.session, first.sequence, first.payload}; }

    /** 归并首发的在途补发，禁止启动其他归还或混入另一代次。 */
    void Join(const Message &retry) {
        // 进度帧和核实查询可能在途交错。仍在回收时，查询只订阅本次操作经核验的最终回执。
        if (!wrapped || retry.kind != first.kind || retry.session != first.session ||
            (retry.payload != first.payload && (!IsReleaseQuery(retry) || retry.payload != ReleaseQuery(first.payload))) ||
            retry.sequence <= (duplicates.empty() ? first.sequence : duplicates.back()))
            throw std::runtime_error("conflicting pending release");
        duplicates.push_back(retry.sequence);
    }

    /**
     * 只使用一次实际核销产生的完整确认，按原序号和已收到的补发序号依次应答。
     * @param replay 本卡的控制重放记录。
     * @param bytes 已完成的归还回执。
     * @param send 由 Worker 控制线程写回当前连接，断连或超时交给故障处理。
     */
    template<class SendReply>
    void Finish(ControlReplay &replay, const std::vector<uint8_t> &bytes, SendReply send) const {
        if (bytes.empty()) throw std::runtime_error("missing deferred release receipt");
        if (wrapped) replay.Complete(first, bytes);
        send(Message{Kind::ExecutorReply, first.session, first.sequence, bytes});
        for (auto sequence : duplicates) send(Message{Kind::ExecutorReply, first.session, sequence, bytes});
    }
};

/**
 * 协调器按连接保留一次已完成事务的剩余应答序号，允许下一条操作立即发送。
 * 单连接严格有序，收到更晚事务的应答后，之前遗漏的帧不再可能从该连接到达。
 */
struct ControlTail {
    Message accepted{}; ///< 首份已确认的原始应答，仅在仍有在途补发时保存，不重复交付业务层。
    std::vector<uint64_t> outstanding; ///< 仅本卡实际收到过发送的其他序号，每个最多核销一次。

    /**
     * 仅丢弃已知重试的逐字节相同应答。陌生序号交由当前事务严格校验。
     * @param message 收到的完整控制帧，尚未对当前操作产生影响。
     * @return 已核对并消费重复应答时为真。对应回执内容冲突时抛出协议错误。
     */
    bool Consume(const Message &message) {
        if (outstanding.empty()) return false;
        auto match = std::find(outstanding.begin(), outstanding.end(), message.sequence);
        const bool duplicate = match != outstanding.end();
        if (duplicate) {
            Validate(message, Kind::ExecutorReply, accepted.session, *match);
            if (message.payload != accepted.payload) throw std::runtime_error("conflicting control retry reply");
            outstanding.erase(match);
        } else if (message.sequence > outstanding.back()) {
            outstanding.clear();
        }
        if (outstanding.empty()) accepted = {};
        return duplicate;
    }
};

/**
 * 通信线程的定向诊断入口，只借用当前事务的逐卡监听位、就绪事件和截止时间。
 * 传入零事件时返回附加监听的描述符，允许将本次唤醒时刻提前到查询补发时刻。
 * 不改变外层事务的截止时间。未启用时留空。
 */
using QueryMonitor = std::function<int(const std::vector<pollfd> &, short, Deadline &)>;

/**
 * 接收归还进度和最终回执，可选用独立序号重取尚未确认的查询或归还结果。
 * 未启用重试的归还沿用原帧。已明确进行中的卡不再补发，仍按原截止时刻核对最终回执。
 * @param watch 通信线程借用的组内连接和退出监听，逐卡维护未消费的重发应答。
 * @param sequence 组内最近使用的序号，每次实际发送前更新。
 * @param timeoutMs 整个事务的总等待上限，单位毫秒。
 * @param policy 本次操作的重试配置。普通归还允许关闭。
 * @param body 与首次操作完全一致的原始控制消息体。
 * @param target 只读查询或 EP 独立归还的目标卡。普通 TP 归还传空，覆盖所有参与卡。
 * @param progress 可选的本次归还凭据。普通及定向归还均以物理 Rank 报告重取和在途。
 *                 仅普通 TP 可单独报告非末卡归还，查询不发布进度。
 * @param monitor 仅普通整组归还可在本卡最终确认后处理单卡查询。
 * @return 按 Rank 排列的确认消息，定向查询只返回一条。无法核实安全时抛出异常。
 */
std::vector<Message> ExchangeRetryControl(WaitContext watch, uint64_t &sequence, int timeoutMs,
                                          ControlRetryPolicy policy, const std::vector<uint8_t> &body,
                                          std::optional<size_t> target, WorkerReceipt *progress = nullptr,
                                          const QueryMonitor &monitor = nullptr);

/**
 * 通信线程在本卡确认归还或报告在途后下发独立计划。各批分别汇总，不补发计算。
 * @param watch 借用本组各卡连接与退出句柄。
 * @param sequence 全组最新预留或使用的序号，包含追加批次。
 * @param timeoutMs 归还和各批计算分别从首次下发起算的时限，毫秒。追加时保持原归还截止时间。
 * @param policy 仅适用于原归还指令的重试规则。
 * @param end 正在收尾的唯一请求。
 * @param plans 独立于该请求的首批计算。
 * @param window 每一批均在整组校验后发布，通信故障需唤醒等待中的追加计划。
 * @param graphs 本组共同支持的回放规格。
 * @param monitor 可选的定向查询监听入口。
 * @param mtpLimit 已确认的预测数上限，追加批次仍受该限制。
 */
void ExchangeReleaseBatch(WaitContext watch, uint64_t &sequence, int timeoutMs, ControlRetryPolicy policy,
                          const ExecutorCommand &end, const std::vector<ExecutorCommand> &plans,
                          ReleaseBatchWindow &window, DecodeGraphs graphs = DecodeGraphs(),
                          const QueryMonitor &monitor = nullptr, uint32_t mtpLimit = 0);

} // namespace weaveinfer::distributed::protocol

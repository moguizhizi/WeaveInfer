#pragma once

#include "distributed/batch_window.h"
#include "executor_failure.h"

namespace weaveinfer::distributed::protocol {

/**
 * 在同一 TP1 流式连接上等待首帧时接受一次续算，优先处理已到达的撤销信号。
 * @param fd 通信线程独占的本卡控制连接。
 * @param watch 本次会话身份和退出监听快照，发送期间不重复监听窗口。
 * @param sequence 仅通信线程更新的最后一个指令号，续算另占一个，撤销沿用续算号。
 * @param timeout 每轮各自的通信时限，提前发送不延长首轮时限。
 * @param plans 已通过入队校验的本轮计划。
 * @param window 控制线程和通信线程共享的单次交接区，首帧独立发布。
 * @param graphs 首轮可用的组内共同图，提前续算尾批仍按撤销后的真实行执行。
 * @return 逐请求的续算结果。任意帧损坏均抛异常，调用方负责通知和隔离。
 */
inline BatchWindow::Tail ExchangeWindow(int fd, WaitContext watch, uint64_t &sequence,
                                        std::chrono::milliseconds timeout, const std::vector<ExecutorCommand> &plans,
                                        BatchWindow &window, DecodeGraphs graphs = DecodeGraphs()) {
    const auto session = watch.session;
    if (sequence > UINT64_MAX - 2) throw std::overflow_error("continuation sequence exhausted");
    const auto firstSequence = ++sequence;
    auto deadline = Clock::now() + timeout;
    watch.sequence = firstSequence;
    Send(fd, {Kind::ExecutorCommand, session, firstSequence, EncodeScheduledPlans(plans, graphs)}, deadline, &watch);

    std::vector<ExecutorCommand> tail;
    auto context = watch;
    context.cancelFd = window.SignalFd();
    context.onCancel = [&] {
        uint32_t delta = 0;
        auto next = window.Take(delta);
        if (!next.empty()) {
            tail = std::move(next);
            const auto seq = ++sequence;
            // 同一次唤醒携带的撤销位和计划原子交付，避免 Worker 抢先执行已失效的位置。
            Send(fd, {Kind::ExecutorCommand, session, seq, EncodePlans(tail, true, delta)}, deadline, &watch);
            if (tail.size() > 1 && TestReplyPressure()) HoldReplyReader(fd, deadline);
            return;
        }
        if (delta) {
            if (tail.empty() || (delta >> tail.size())) throw std::logic_error("foreign continuation mask");
            std::vector<uint8_t> data;
            Put32(data, delta);
            Send(fd, {Kind::CancelAhead, session, sequence, std::move(data)}, deadline, &watch);
        }
    };

    const auto current = Receive(fd, deadline, &context);
    ValidateExecution(current, session, firstSequence, 0, plans);
    CheckWorkerExits(context);
    auto replies = DecodePlanReplies(plans, current.payload);
    // 读完首帧与最后一次发布计划可能相邻。持交接锁封口，已被接受的计划不得遗漏。
    context.onCancel();
    window.replies = std::move(replies);
    window.first->Publish();
    if (tail.empty()) return {};

    deadline = Clock::now() + timeout;
    context.sequence = watch.sequence = sequence;
    const auto next = Receive(fd, deadline, &context);
    ValidateExecution(next, session, sequence, 0, tail);
    CheckWorkerExits(context);
    return DecodeAheadReplies(tail, next.payload);
}
}

#pragma once

#include "distributed/batch_window.h"
#include "executor_failure.h"

namespace weaveinfer::distributed::protocol {

/**
 * 由进程组事件循环按就绪顺序收取一轮应答，等候期间仍可转发续算或撤销。
 * @param context 借用同一组连接与窗口唤醒事件，仅通信线程可读写。
 * @param deadline 本轮共用绝对时限。
 * @param plans 用于核对事务和结构化错误。
 * @param onValidated 信封核实后按连接触发，调用方校验消息体和转交进度。
 * @return 按组内编号排列的完整应答，任一卡失败则抛异常。
 */
std::vector<Message> ReceiveWindowGroup(WaitContext &context, Deadline deadline,
                                        const std::vector<ExecutorCommand> &plans,
                                        const std::function<void(size_t, const Message &)> &onValidated);

/**
 * 在首轮结果等待期间接受一次续算。逐卡就绪读取，已就绪的回执不受连接顺序限制。
 * @param watch 本次会话身份和退出监听快照，发送期间不重复监听窗口。
 * @param sequence 仅通信线程更新的最后一个指令号，续算另占一个，撤销沿用续算号。
 * @param timeout 每轮各自的通信时限，提前发送不延长首轮时限。
 * @param plans 已通过入队校验的本轮计划。
 * @param window 控制线程和通信线程共享的单次交接区，首帧独立发布。
 * @param graphs 首轮可用的组内共同图，提前续算尾批仍按撤销后的真实行执行。
 * @return 逐请求的续算结果。任意帧损坏均抛异常，调用方负责通知和隔离。
 */
inline BatchWindow::Tail ExchangeWindow(WaitContext watch, uint64_t &sequence,
                                        std::chrono::milliseconds timeout, const std::vector<ExecutorCommand> &plans,
                                        BatchWindow &window, DecodeGraphs graphs = DecodeGraphs()) {
    const auto session = watch.session;
    const auto world = watch.workers.size();
    if (!world || watch.cancelFd != -1) throw std::invalid_argument("invalid continuation group");
    if (sequence > UINT64_MAX - 2) throw std::overflow_error("continuation sequence exhausted");
    const auto firstSequence = ++sequence;
    auto deadline = Clock::now() + timeout;
    watch.sequence = firstSequence;
    // 转发时不递归监听窗口。快速卡可以先排队，不等协调器核对首轮的所有响应。
    const auto send = [&](const Message &frame) {
        for (const auto &worker : watch.workers) Send(worker.fd, frame, deadline, &watch);
    };
    send({Kind::ExecutorCommand, session, firstSequence, EncodeScheduledPlans(plans, graphs)});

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
            send({Kind::ExecutorCommand, session, seq, EncodePlans(tail, true, delta)});
            if (world == 1 && tail.size() > 1 && TestReplyPressure())
                HoldReplyReader(watch.workers.front().fd, deadline);
            return;
        }
        if (delta) {
            if (tail.empty() || (delta >> tail.size())) throw std::logic_error("foreign continuation mask");
            std::vector<uint8_t> data;
            Put32(data, delta);
            send({Kind::CancelAhead, session, sequence, std::move(data)});
        }
    };

    RankBatchReplies<ExecutorReply> initial(plans, world);
    const auto current = ReceiveWindowGroup(context, deadline, plans, [&](size_t rank, const Message &message) {
        initial.Observe(rank, message, window.first.get());
    });
    auto replies = DecodeGroupPlanReplies(plans, current, world, false, &initial);
    // 读完首帧与最后一次发布计划可能相邻。持交接锁封口，已被接受的计划不得遗漏。
    context.onCancel();
    window.replies = std::move(replies);
    window.first->Publish();
    if (tail.empty()) return {};

    deadline = Clock::now() + timeout;
    context.sequence = watch.sequence = sequence;
    RankBatchReplies<std::optional<ExecutorReply>> ahead(tail, world);
    const auto next = ReceiveWindowGroup(context, deadline, tail, [&](size_t rank, const Message &message) {
        ahead.Observe(rank, message, window.done.get());
    });
    return DecodeGroupAheadReplies(tail, next, world, &ahead);
}
}

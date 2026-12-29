#pragma once

#include "distributed/batch_window.h"
#include "executor_failure.h"

namespace weaveinfer::distributed::protocol {

/**
 * 在同一次事件循环接收首轮和可选续算，保留每条连接正在接收的半帧。
 * @param context 借用同一组连接与窗口唤醒事件，仅通信线程可读写。
 * @param deadline 首轮通过整组核对后由通信线程更新的绝对时限。
 * @param waiting 逐卡判断该连接是否还有已下发但未完成的应答。
 * @param observe 按连接交接完整帧，调用方按会话及序号归属到对应计划。
 */
void ReceiveWindowGroup(WaitContext &context, const Deadline &deadline,
                        const std::function<bool(size_t)> &waiting,
                        const std::function<void(size_t, Message &)> &observe);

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
    for (size_t i = 0; i < world; ++i)
        if (watch.workers[i].rank < 0 || size_t(watch.workers[i].rank) != i)
            throw std::invalid_argument("invalid continuation worker rank");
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
    std::vector<Message> current(world), subsequent;
    auto context = watch;
    context.cancelFd = window.SignalFd();
    context.onCancel = [&] {
        uint32_t delta = 0;
        auto next = window.Take(delta);
        if (!next.empty()) {
            tail = std::move(next);
            subsequent.resize(world);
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
    RankBatchReplies<std::optional<ExecutorReply>> ahead(tail, world);
    size_t received = 0;
    auto waiting = [&](size_t rank) {
        return !current[rank].sequence || (!subsequent.empty() && !subsequent[rank].sequence);
    };
    ReceiveWindowGroup(context, deadline, waiting, [&](size_t rank, Message &message) {
        const auto source = uint32_t(context.workers[rank].rank);
        if (message.session != session) throw std::runtime_error("process TP session/sequence mismatch");
        if (message.sequence == firstSequence) {
            if (current[rank].sequence)
                throw std::runtime_error("process TP session/sequence mismatch: duplicate first reply");
            ValidateExecution(message, session, firstSequence, source, plans);
            initial.Observe(rank, message, window.first.get());
            current[rank] = std::move(message);
            if (++received != world) return;

            auto replies = DecodeGroupPlanReplies(plans, current, world, false, &initial);
            CheckWorkerExits(context);
            // 末卡首轮与控制线程发布计划可以并发。封口前已接受的计划必须发出并继续收取。
            context.onCancel();
            window.replies = std::move(replies);
            window.first->Publish();
            if (!tail.empty()) {
                context.sequence = watch.sequence = sequence;
                deadline = Clock::now() + timeout;
            }
            return;
        }

        if (tail.empty() || message.sequence != sequence)
            throw std::runtime_error("process TP session/sequence mismatch");
        if (subsequent[rank].sequence) throw std::runtime_error("duplicate TP continuation reply");
        ValidateExecution(message, session, sequence, source, tail);
        ahead.Observe(rank, message, window.done.get());
        subsequent[rank] = std::move(message);
    });
    if (tail.empty()) return {};
    return DecodeGroupAheadReplies(tail, subsequent, world, &ahead);
}
}

#include "distributed/executor_batch.h"
#include "distributed/executor_window.h"

#include <future>
#include <iostream>
#include <sys/socket.h>
#include <unistd.h>

namespace {
using namespace weaveinfer::distributed;
using namespace weaveinfer::distributed::protocol;
using Plans = std::vector<ExecutorCommand>;

void Check(bool ok, const char *reason) {
    if (!ok) throw std::logic_error(reason);
}

/** 构造两个请求。第二轮调换行序，便于发现用首轮下标替代原始续算位置的错误。 */
Plans Batch(uint32_t step) {
    Plans batch;
    for (uint8_t id : {1, 2}) {
        ExecutorCommand cmd{ExecutorOp::ExecuteBatch, RequestKey{{id}, 2}};
        cmd.phase = Phase::Decode;
        cmd.start = 123 + step;
        cmd.count = 1;
        cmd.step = step;
        batch.push_back(cmd);
    }
    if (step == 3) std::swap(batch.front(), batch.back());
    return batch;
}

/** 模拟本卡结果。不同卡的空闲量允许不同，末行回报才可更新副本预算。 */
std::vector<ExecutorReply> Results(const Plans &plans, uint32_t rank, uint32_t skip) {
    std::vector<ExecutorReply> replies;
    for (size_t i = 0; i < plans.size(); ++i) {
        if (skip & (1u << i)) continue;
        ExecutorReply reply{64};
        reply.token = uint32_t(plans[i].key.uuid[0] * 10 + plans[i].step);
        reply.computed = plans[i].start + 1;
        reply.usage.slots = reply.usage.pages = 1;
        replies.push_back(reply);
    }
    if (!replies.empty()) {
        replies.back().readyPages = 10 - rank;
        replies.back().safePages = 12 - rank;
    }
    return replies;
}

/**
 * 用两条流式连接控制首轮与续算的到达时机，慢卡的完整帧仅在已观察到指定进度后才交付。
 * @param mode 指定撤销、首轮封口、跨轮交错、重复或过期序号等场景。
 */
void Wire(const std::string &mode) {
    WaitContext watch;
    watch.session = 17;
    std::array<int, 4> fd{-1, -1, -1, -1};
    const auto closeAll = [](int *fds) { for (int i = 0; i < 4; ++i) if (fds[i] >= 0) close(fds[i]); };
    std::unique_ptr<int, decltype(closeAll)> cleanup(fd.data(), closeAll);
    for (int rank = 0; rank < 2; ++rank) {
        Check(socketpair(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC | SOCK_NONBLOCK, 0, &fd[2 * rank]) == 0, "socketpair");
        watch.workers.push_back({rank, fd[2 * rank], -1, -1});
    }

    auto wake = std::make_shared<SchedulerWake>();
    BatchWindow window(wake);
    uint64_t sequence = 8;
    const auto first = Batch(2), tail = Batch(3);
    const auto deadline = Clock::now() + std::chrono::seconds(6);
    const uint32_t initial = mode == "initial" ? 1u : (mode == "all" ? 3u : 0u);
    const uint32_t skip = mode == "cancel" ? 2u : initial;
    if (initial) {
        Check(window.Offer(tail), "offer");
        window.Revoke(initial);
    }
    auto job = std::async(std::launch::async, [&] {
        return ExchangeWindow(watch, sequence, std::chrono::seconds(4), first, window);
    });
    for (auto peer : {fd[1], fd[3]}) {
        const auto cmd = Receive(peer, deadline);
        Validate(cmd, Kind::ExecutorCommand, 17, 9);
        Check(cmd.payload == EncodePlans(first), "first plan");
    }
    const auto sendFirst = [&](uint32_t rank) {
        Send(fd[2 * rank + 1], {Kind::ExecutorReply, 17, 9, EncodePlanReplies(first, Results(first, rank, 0), rank)},
             deadline);
    };
    const auto sendTail = [&](uint32_t rank) {
        const uint64_t seq = mode == "stale" && rank ? 9 : 10;
        Send(fd[2 * rank + 1], {Kind::ExecutorReply, 17, seq, EncodeAheadReplies(tail, skip, Results(tail, rank, skip), rank)},
             deadline);
    };
    const auto checkEarly = [&](const WorkerReceipt &sink, const Plans &batch, uint32_t mask, size_t readyRank = 1) {
        std::unique_lock<std::mutex> lock(wake->mutex);
        Check(wake->available.wait_until(lock, deadline, [&] { return sink.HasBatches(lock); }) &&
              !sink.Ready(lock), "missing independent worker progress");
        lock.unlock();
        const auto events = sink.TakeBatches();
        Check(events.size() == 1 && events.front().rank == readyRank &&
              events.front().vocab == (mask == 3 ? 0u : 64u) &&
              events.front().rows.size() == batch.size(), "wrong progress batch");
        for (size_t i = 0; i < batch.size(); ++i) {
            const auto &row = events.front().rows[i];
            const bool omitted = mask & (1u << i);
            Check(row.key == batch[i].key && row.start == batch[i].start && row.skipped == omitted &&
                  row.computed == row.start + !omitted && row.usage.pages == !omitted &&
                  row.usage.slots == !omitted, "wrong rank or row");
        }
    };
    if (mode == "late_offer" || mode == "first_only") {
        sendFirst(1);
        checkEarly(*window.first, first, 0);
        if (mode == "first_only") {
            sendFirst(0);
            Check(job.get().empty() && sequence == 9 && window.replies.size() == 2 &&
                  window.replies[0].token == 12 && !window.Offer(tail), "unsealed first-only window");
            return;
        }
    }
    if (!initial) Check(window.Offer(tail), "late seal");
    for (auto peer : {fd[1], fd[3]}) {
        const auto cmd = Receive(peer, deadline);
        Validate(cmd, Kind::ExecutorCommand, 17, 10);
        Check(cmd.payload == EncodePlans(tail, true, initial), "continuation plan");
    }
    if (mode == "cancel") {
        window.Revoke(skip);
        for (auto peer : {fd[1], fd[3]})
            Check(ReadRevocation(Receive(peer, deadline), 17, 10, 2, 0) == skip, "cancel");
    }

    if (mode == "pressure_root" || mode == "pressure_peer") {
        const uint32_t target = mode == "pressure_root" ? 0u : 1u;
        Check(ReplyPressureRank(2) == target, "pressure target");
        PendingReply pending;
        Message message{Kind::ExecutorReply, 17, 9, EncodePlanReplies(first, Results(first, target, 0), target)};
        Check(pending.Start(fd[2 * target + 1], message, deadline, true) && pending.Pending(), "send did not block");

        // 指定连接实际受阻时，另一卡的两轮结果仍须能分别交给控制线程。
        sendFirst(1 - target);
        checkEarly(*window.first, first, 0, 1 - target);
        sendTail(1 - target);
        checkEarly(*window.done, tail, 0, 1 - target);
        pending.Drain();
        sendTail(target);
        const auto replies = job.get();
        Check(sequence == 10 && window.replies.size() == 2 && window.replies[0].token == 12 &&
              window.replies[1].token == 22 && replies.size() == 2 && replies[0] && replies[1] &&
              replies[0]->token == 23 && replies[1]->token == 13 &&
              replies[0]->rankUsage.size() == 2 && replies[1]->rankUsage.size() == 2, "pressure result");
        Check(window.first->TakeBatches().empty() && window.done->TakeBatches().empty(), "duplicate progress");
        return;
    }

    const bool reversed = mode == "reverse" || mode == "duplicate_tail";
    const bool early = reversed || mode == "skew" || mode == "late_offer";
    if (reversed) {
        sendTail(1);
        checkEarly(*window.done, tail, skip);
        if (mode == "duplicate_tail") {
            sendTail(1);
            job.get();
            throw std::logic_error("accepted duplicate before first reply");
        }
    }
    if (mode != "late_offer") {
        sendFirst(1);
        checkEarly(*window.first, first, 0);
    }
    if (early && !reversed) {
        sendTail(1);
        checkEarly(*window.done, tail, skip);
    }
    if (early) {
        std::unique_lock<std::mutex> lock(wake->mutex);
        Check(!window.first->Ready(lock) && !window.done->Ready(lock), "published incomplete group");
    }
    sendFirst(0);
    {
        std::unique_lock<std::mutex> lock(wake->mutex);
        Check(wake->available.wait_until(lock, deadline, [&] { return window.first->Ready(lock); }), "no first");
    }
    Check(window.replies.size() == 2 && window.replies[0].token == 12 &&
          window.replies[1].rankUsage.size() == 2 && !window.Offer(tail), "first progress");
    if (!early) {
        sendTail(1);
        if (mode != "stale") checkEarly(*window.done, tail, skip);
    }
    sendTail(0);

    const auto replies = job.get();
    Check(window.first->TakeBatches().empty() && window.done->TakeBatches().empty(), "duplicate early event");
    Check(sequence == 10 && replies.size() == 2, "continuation size");
    for (size_t i = 0; i < replies.size(); ++i) {
        Check(bool(replies[i]) == !(skip & (1u << i)), "wrong skip");
        if (!replies[i]) continue;
        Check(replies[i]->token == (i ? 13u : 23u) && replies[i]->rankUsage.size() == 2, "row owner");
        if (i == 1 || (skip & 2))
            Check(replies[i]->rankReadyPages == std::vector<uint32_t>{10, 9} &&
                  replies[i]->rankSafePages == std::vector<uint32_t>{12, 11}, "page budget");
    }
}

/** 复用生产掩码、计划及分卡回执检查。损坏单项时要求命中指定拒绝原因。 */
void Run(const std::string &mode) {
    if (mode == "agree" || mode == "resurrect" || mode == "bad_flag" || mode == "empty" || mode == "local_all") {
        bool called = false;
        const uint32_t skip = mode == "local_all" ? 7u : 2u;
        const auto result = sync_worker::AgreeContinuation(mode == "empty" ? 0 : 3, skip,
            [&](uint8_t *flags, size_t count) {
                called = true;
                Check(count == 3 && flags[1] == 0 && flags[2] == (skip != 7), "local flags");
                flags[0] = mode == "bad_flag" ? 2 : 0;
                if (mode == "resurrect") flags[1] = 1;
            });
        Check(called && result == (skip | 1u), "consensus");
        return;
    }
    if (mode == "pressure_invalid" || mode == "pressure_off") {
        Check(ReplyPressureRank(2) == 2, "inactive pressure");
        return;
    }
    if (mode == "recompute") {
        ExecutorCommand begin{ExecutorOp::BeginRequest, RequestKey{{1}, 2}};
        begin.prompt = {1, 2};
        begin.capacity = 8;
        begin.step = 1;
        begin.guard = ContinuationGuard{81, {9}};
        ExecutorCommand cmd{ExecutorOp::ExecuteBatch, begin.key};
        cmd.phase = Phase::Prefill;
        cmd.count = 2;
        cmd.step = 2;
        Check(IsRecomputeStart(DecodeCommand(EncodeCommand(begin)), cmd), "guarded recompute");
        ++cmd.key.generation;
        Check(!IsRecomputeStart(begin, cmd), "wrong generation");
        return;
    }
    if (mode == "pair" || mode == "initial" || mode == "all" || mode == "cancel" || mode == "skew" ||
        mode == "stale" || mode == "late_offer" || mode == "first_only" || mode == "reverse" ||
        mode == "duplicate_tail" || mode == "pressure_root" || mode == "pressure_peer") {
        Wire(mode);
        return;
    }

    const auto plans = Batch(3);
    std::vector<Message> frames;
    for (uint32_t rank = 0; rank < 4; ++rank) {
        auto copy = plans;
        const auto mask = mode == "mask" && rank == 2 ? 2u : 1u;
        auto local = Results(plans, rank, mask);
        if (rank == 2) {
            if (mode == "owner") ++copy[0].key.generation;
            if (mode == "pages") local.back().usage.pages = 2;
            if (mode == "vocab") local.back().vocab = 65;
            if (mode == "room") local.back().safePages.reset();
        }
        frames.push_back({Kind::ExecutorReply, 17, 10, EncodeAheadReplies(copy, mask, local, rank)});
    }
    if (mode == "missing") frames.pop_back();
    WorkerReceipt receipt(std::make_shared<SchedulerWake>());
    RankBatchReplies<std::optional<ExecutorReply>> arrivals(plans, 4);
    for (size_t rank = frames.size(); rank-- > 0;) arrivals.Observe(rank, frames[rank], &receipt);
    auto replies = DecodeGroupAheadReplies(plans, frames, 4, &arrivals);
    const auto early = receipt.TakeBatches();
    Check(early.size() == 3 && early.front().rank == 3 && early.back().rank == 1, "wrong arrival order");
    Check(mode == "four" && !replies[0] && replies[1] && replies[1]->token == 13 &&
          replies[1]->rankUsage.size() == 4 && replies[1]->readyPages == 7 && replies[1]->safePages == 9, "TP4");
}
} // namespace

int main(int argc, char **argv) {
    if (argc != 3) return 2;
    const std::string mode = argv[1], expected = argv[2];
    try {
        Run(mode);
        if (expected != "ok") throw std::logic_error("missing rejection");
    } catch (const std::exception &e) {
        if (expected == "ok" || std::string(e.what()).find(expected) == std::string::npos) {
            std::cerr << mode << ' ' << e.what() << '\n';
            return 1;
        }
    }
    std::cout << "WINDOW " << mode << " PASS\n";
    return 0;
}

#pragma once

#include "distributed/process_generation.h"
#include "../../src/distributed/executor_batch.h"
#include "../../src/distributed/executor_window.h"
#include "json11.hpp"

#include <array>
#include <future>
#include <memory>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>

namespace weaveinfer::distributed::ahead_check {

inline void Check(bool ok, const std::string &message) {
    if (!ok) throw std::runtime_error(message);
}

/** 产生确定性单页应答。Token 编码请求编号和步号，便于检测串行错位。 */
inline ExecutorReply Result(const ExecutorCommand &cmd) {
    ExecutorReply reply{64};
    reply.computed = cmd.start + cmd.count;
    reply.usage.slots = reply.usage.pages = 1;
    reply.token = uint32_t(cmd.key.uuid[0] >> 4) * 10 + uint32_t(cmd.step);
    return reply;
}

/**
 * 驱动正式提前批次收发，模拟端在收到续算前故意不发首帧，防止串行实现误通过。
 * @param mode 控制正常、撤销、错序、迟到提交或分片帧场景。
 */
inline void Wire(const std::string &mode) {
    using namespace protocol;
    int sockets[2];
    Check(socketpair(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0, sockets) == 0, "socketpair failed");
    const auto closeBoth = [](int *fds) { close(fds[0]); close(fds[1]); };
    std::unique_ptr<int, decltype(closeBoth)> cleanup(sockets, closeBoth);
    const auto deadline = Clock::now() + std::chrono::seconds(5);
    if (mode == "ahead_wire_partial") {
        const std::vector<uint8_t> data{1, 2, 3, 4};
        Send(sockets[0], {Kind::CancelAhead, 1, 2, data}, deadline);
        std::vector<uint8_t> frame(36);
        Check(recv(sockets[1], frame.data(), frame.size(), MSG_WAITALL) == 36, "read partial fixture");
        Message copy{};
        for (size_t i = 0; i < frame.size(); ++i) {
            Check(send(sockets[1], frame.data() + i, 1, MSG_NOSIGNAL) == 1, "partial send");
            Check(TryReceive(sockets[0], copy) == (i == frame.size() - 1), "partial message consumed");
        }
        Validate(copy, Kind::CancelAhead, 1, 2);
        Check(copy.payload == data, "partial payload");
        return;
    }

    auto wake = std::make_shared<SchedulerWake>();
    BatchWindow window(wake);
    ExecutorCommand cmd{ExecutorOp::ExecuteBatch};
    cmd.key.uuid[0] = 16;
    cmd.key.generation = 1;
    cmd.count = 1;
    cmd.step = 1;
    auto next = cmd;
    next.phase = Phase::Decode;
    next.start = 1;
    next.step = 2;
    if (mode == "ahead_wire_guard") {
        ExecutorCommand begin{ExecutorOp::BeginRequest, cmd.key};
        begin.prompt = {3};
        begin.capacity = 2;
        begin.guard = ContinuationGuard{500, {0, 9}};
        const auto decoded = DecodeCommand(EncodeCommand(begin));
        sync_worker::ActiveRequests active;
        auto &req = active[cmd.key.uuid];
        req.guard = decoded.guard;
        req.sample = 8;
        Check(!sync_worker::StoppedRows({next}, active, 499) &&
              sync_worker::StoppedRows({next}, active, 500) == 1, "deadline boundary");
        req.sample = 0;
        Check(sync_worker::StoppedRows({next}, active, 499) == 1, "zero EOS ignored");
        return;
    }
    if (mode == "ahead_wire_initial") {
        const auto payload = EncodePlans({next}, true, 1);
        Check(Get32(payload, 12) == 1 && DecodePlans(payload, true).at(0).key == next.key, "lost revocation");
        auto invalid = payload;
        invalid.at(12) = 2;
        try { DecodePlans(invalid, true); } catch (const std::invalid_argument &e) {
            Check(std::string(e.what()) == "invalid initial revocation", "unrelated mask rejection");
            return;
        }
        throw std::runtime_error("invalid mask accepted");
    }
    uint64_t sequence = 8;
    auto job = std::async(std::launch::async, [&] {
        WaitContext watch;
        watch.session = 17;
        watch.workers.push_back({0, sockets[0], -1, -1});
        return ExchangeWindow(watch, sequence, std::chrono::seconds(4), {cmd}, window);
    });
    auto first = Receive(sockets[1], deadline);
    Validate(first, Kind::ExecutorCommand, 17, 9);
    Check(DecodePlans(first.payload).at(0).key == cmd.key, "first key mismatch");
    const bool late = mode == "ahead_wire_closed";
    const bool cancel = mode == "ahead_wire_cancel";
    if (!late) {
        Check(window.Offer({next}) && !window.Offer({next}), "duplicate offer");
        const auto more = Receive(sockets[1], deadline);
        Validate(more, Kind::ExecutorCommand, 17, 10);
        const auto plan = DecodePlans(more.payload, true);
        Check(plan.size() == 1 && plan[0].key == cmd.key && plan[0].step == 2 && plan[0].start == 1, "wrong next step");
        if (cancel) {
            window.Revoke(1);
            window.Revoke(1);
            Check(ReadRevocation(Receive(sockets[1], deadline), 17, 10, 1, 0) == 1, "missed revocation");
        }
    }
    Send(sockets[1], {Kind::ExecutorReply, 17, 9, EncodePlanReplies({cmd}, {Result(cmd)})}, deadline);
    {
        std::unique_lock<std::mutex> lock(wake->mutex);
        Check(wake->available.wait_until(lock, deadline, [&] { return window.first->Ready(lock); }),
              "first reply blocked by tail");
    }
    Check(window.replies.size() == 1 && window.replies.front().token == 11 && !window.Offer({next}), "open after first");
    const bool bad = mode == "ahead_wire_sequence";
    if (!late) {
        std::vector<ExecutorReply> results;
        if (!cancel) results.push_back(Result(next));
        Send(sockets[1], {Kind::ExecutorReply, 17, bad ? 9u : 10u,
                          EncodeAheadReplies({next}, cancel ? 1u : 0u, results)}, deadline);
    }
    if (bad) {
        try { job.get(); } catch (const std::runtime_error &e) {
            // 后一帧重复了首轮序号，必须拒绝该卡重复提交首轮回执。
            Check(std::string(e.what()) == "rank 0: process TP session/sequence mismatch: duplicate first reply",
                  "unrelated sequence failure");
            return;
        }
        throw std::runtime_error("wrong sequence accepted");
    }
    const auto tail = job.get();
    Check(sequence == (late ? 9u : 10u) && tail.size() == (late ? 0u : 1u), "unexpected window size");
    if (!late) Check(cancel ? !tail[0] : tail[0] && tail[0]->token == 12, "wrong second result");
    Message extra{};
    Check(!TryReceive(sockets[1], extra), "extra frame");
}

/**
 * 用小发送缓冲强制首帧短写。延迟读端接收，检查续算仍可到达且回执按序、按原字节交付。
 * @param mode 选择直接完成、排空、反向收帧、半帧、覆盖、断开、超时或小帧压力。
 */
inline void Backpressure(const std::string &mode) {
    using namespace protocol;
    int sockets[2];
    Check(socketpair(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0, sockets) == 0, "reply socketpair failed");
    const auto closeBoth = [](int *fds) { close(fds[0]); close(fds[1]); };
    std::unique_ptr<int, decltype(closeBoth)> cleanup(sockets, closeBoth);
    const auto deadline = Clock::now() + std::chrono::seconds(5);
    const int size = 4096;
    Check(setsockopt(sockets[0], SOL_SOCKET, SO_SNDBUF, &size, sizeof(size)) == 0, "reply buffer limit");
    PendingReply previous;
    const bool fast = mode == "ahead_reply_fast";
    const bool probe = mode == "ahead_reply_probe";
    std::vector<uint8_t> expected(fast || probe ? 64 : 256 * 1024);
    for (size_t i = 0; i < expected.size(); ++i) expected[i] = uint8_t(i % 251);
    Message first{Kind::ExecutorReply, 100, 1, expected};
    const Message second{Kind::ExecutorReply, 100, 2, {7, 8, 9}};
    if (mode == "ahead_reply_expired") {
        try { previous.Start(sockets[0], first, Clock::now()); } catch (const std::runtime_error &error) {
            Check(std::string(error.what()) == "process TP control timeout", "missing expiry");
            return;
        }
        throw std::runtime_error("sent expired reply");
    }
    const bool blocked = previous.Start(sockets[0], first, deadline, probe);
    Check(!probe || blocked, "expected kernel backpressure on compact reply");
    first.payload.clear();
    Check(previous.Pending() != fast, "expected short write not observed");
    if (mode == "ahead_reply_overwrite") {
        try { previous.Start(sockets[0], second, deadline); } catch (const std::logic_error &error) {
            Check(std::string(error.what()) == "invalid pending worker reply", "wrong overwrite error");
            return;
        }
        throw std::runtime_error("overwrote pending reply");
    }
    if (mode == "ahead_reply_disconnect") {
        Check(shutdown(sockets[1], SHUT_RDWR) == 0, "peer shutdown failed");
        try { previous.Drain(); } catch (const std::runtime_error &) {
            Check(previous.Pending(), "partial reply treated as confirmed");
            return;
        }
        throw std::runtime_error("disconnect unnoticed");
    }

    const bool duplex = mode == "ahead_reply_duplex";
    const bool partial = mode == "ahead_reply_partial";
    const Message reverse{Kind::ExecutorCommand, 100, 2, {1, 3, 5, 7}};
    Message received{};
    std::array<uint8_t, 36> frame{};
    if (duplex || partial) {
        Send(sockets[1], reverse, deadline);
        if (partial) {
            Check(recv(sockets[0], frame.data(), frame.size(), MSG_WAITALL) == 36, "reverse fixture failed");
            Check(send(sockets[1], frame.data(), 33, MSG_NOSIGNAL) == 33, "short reverse send");
        } else {
            // 对端尚未读过首帧。若 Worker 先等首帧写完才接收续算，这里会超时。
            Check(previous.ReceiveOrDrain(received) && previous.Pending(), "could not read during backpressure");
        }
    }

    auto reader = std::async(std::launch::async, [&] {
        const auto original = Receive(sockets[1], deadline);
        Validate(original, Kind::ExecutorReply, 100, 1);
        Check(original.payload == expected, "partial reply corrupted");
        if (partial) Check(send(sockets[1], frame.data() + 33, 3, MSG_NOSIGNAL) == 3, "reverse suffix failed");
        const auto more = Receive(sockets[1], deadline);
        Validate(more, Kind::ExecutorReply, 100, 2);
        Check(more.payload == second.payload, "second reply corrupted");
    });
    if (partial || mode == "ahead_reply_drain")
        Check(previous.ReceiveOrDrain(received) == partial, "wrong partial receive outcome");
    if (duplex || partial) {
        Validate(received, Kind::ExecutorCommand, 100, 2);
        Check(received.payload == reverse.payload, "wrong reverse command");
    }
    previous.Drain();
    Check(!previous.Pending(), "reply still pending");
    Send(sockets[0], second, deadline);
    reader.get();
}

/**
 * 用先后两次可控回执验证提前登记、交付和归还的边界。
 * @param mode 指定停止事件或注入的单个回执故障。
 * @param report 保存两请求实际交付的 Token 和被撤销行。
 */
inline void Run(const std::string &mode, json11::Json::object &report) {
    if (mode.rfind("ahead_wire_", 0) == 0) return Wire(mode);
    if (mode.rfind("ahead_reply_", 0) == 0) return Backpressure(mode);
    const bool eos = mode == "ahead_eos" || mode == "ahead_all_stop";
    const bool cancel = mode == "ahead_cancel";
    const bool expired = mode == "ahead_late_timeout";
    const bool invalidLate = mode == "ahead_late_position" || mode == "ahead_late_pages";
    const bool late = mode == "ahead_late" || expired || invalidLate;
    const bool corrupt = invalidLate || mode == "ahead_bad_position" || mode == "ahead_bad_skip" ||
                         mode == "ahead_stale_skip";
    const bool shortRun = mode == "ahead_length";
    Check(eos || cancel || late || corrupt || shortRun || mode == "ahead_pair", "unknown ahead case");

    std::shared_ptr<BatchWindow> window;
    std::vector<ExecutorCommand> current, next;
    std::promise<BatchWindow::Tail> completion;
    std::map<uint32_t, std::vector<uint32_t>> delivered;
    std::map<uint32_t, GenerationResult> finished;
    std::map<uint32_t, FinishReason> released;
    sync_worker::ActiveRequests active;
    uint32_t cancellations = 0;
    bool cancelled = false, drained = false;

    GenerationBackend backend;
    backend.ranks = 1;
    backend.residentPageTokens = 128;
    backend.validate = [](const auto &, const auto &, uint32_t) {};
    backend.submit = [&](const ExecutorCommand &cmd, const GenerationInput &) {
        ExecutorReply reply{64};
        if (cmd.op == ExecutorOp::LoadModel) reply.kvPages = 16;
        else if (cmd.op == ExecutorOp::BeginRequest) {
            const auto decoded = protocol::DecodeCommand(protocol::EncodeCommand(cmd));
            Check(cmd.guard && decoded.guard && decoded.guard->eos == cmd.guard->eos, "lost stop conditions");
            if (mode == "ahead_eos" && (cmd.key.uuid[0] >> 4) == 1)
                Check(decoded.guard->eos == std::vector<uint32_t>({1, 11}), "duplicate or missing EOS in guard");
            auto &entry = active[cmd.key.uuid];
            entry.guard = decoded.guard;
            entry.begin.key = decoded.key;
            reply.usage.slots = 1;
        } else if (cmd.op == ExecutorOp::EndRequest) {
            Check(drained && active.erase(cmd.key.uuid) == 1, "early release");
            released[cmd.key.uuid[0] >> 4] = cmd.reason;
        } else Check(cmd.op == ExecutorOp::UnloadModel && active.empty(), "unexpected command");
        return reply;
    };
    backend.batch = [](const auto &) -> std::vector<ExecutorReply> { throw std::runtime_error("unexpected sync"); };
    backend.batchAsync = [](const auto &, auto) -> std::future<std::vector<ExecutorReply>> {
        throw std::runtime_error("unexpected split");
    };
    backend.windowAsync = [&](const auto &plans, auto w) {
        Check(!window && plans.size() == 2, "not one pair");
        window = std::move(w);
        current = plans;
        return completion.get_future();
    };

    GenerationEvents events;
    events.measureContinuation = true;
    using Clock = AdmissionTicket::Clock;
    const auto due = Clock::now() + std::chrono::milliseconds(300);
    bool woke = false;
    events.wake = std::make_shared<SchedulerWake>();
    events.cancelled = [&](uint32_t id) { return id == 1 && cancelled; };
    events.wait = [&](const WorkerReceipt &receipt, auto deadline) {
        uint32_t delta = 0;
        auto plans = window->Take(delta);
        cancellations |= delta;
        if (&receipt == window->first.get()) {
            if (!plans.empty()) next = std::move(plans);
            Check(next.size() == (shortRun ? 0u : 2u) && delivered.empty(), "wrong advance depth");
            if (cancel && !cancelled) {
                cancelled = true;
                return false;
            }
            for (const auto &cmd : current) {
                window->replies.push_back(Result(cmd));
                active.at(cmd.key.uuid).sample = Result(cmd).token;
            }
            window->first->Publish();
            return true;
        }

        Check(&receipt == window->done.get() && !drained && plans.empty(), "third plan or unexpected completion");
        if (expired && !woke) {
            Check(deadline == due && delivered.at(1) == std::vector<uint32_t>{11} && !cancellations,
                  "deadline not retained across replies");
            std::this_thread::sleep_until(due);
            woke = true;
            return false;
        }
        if (late)
            Check(deadline == Clock::time_point::max() && cancellations == 1 && released.empty(),
                  "late result lost its recovery boundary");
        BatchWindow::Tail tail;
        if (!shortRun) {
            auto skipped = sync_worker::StoppedRows(next, active, 1);
            if (cancel) skipped |= cancellations;
            if (mode == "ahead_bad_skip" || mode == "ahead_stale_skip") skipped |= 1;
            std::vector<ExecutorReply> ready;
            for (size_t i = 0; i < next.size(); ++i) {
                Check(next[i].start == 1 && next[i].step == 2 && next[i].key == current[i].key, "invalid advance");
                if (!(skipped & (1u << i))) ready.push_back(Result(next[i]));
            }
            auto payload = protocol::EncodeAheadReplies(next, skipped, ready);
            if (mode == "ahead_stale_skip") payload.at(12) ^= 1;
            tail = protocol::DecodeAheadReplies(next, payload);
            if (mode == "ahead_bad_position") ++tail.back()->computed;
            // 即使目标已经取消，这一行的进度或资源矛盾仍要隔离整批。
            if (mode == "ahead_late_position") ++tail.front().value().computed;
            if (mode == "ahead_late_pages") ++tail.front().value().usage.pages;
        }
        completion.set_value(std::move(tail));
        drained = true;
        window->done->Publish();
        return true;
    };
    events.token = [&](uint32_t id, uint32_t token, const auto &) {
        delivered[id].push_back(token);
        if (id == 1 && late && !expired) cancelled = true;
    };
    events.done = [&](uint32_t id, const GenerationResult &result, const std::string &error) {
        Check(released.count(id) && finished.emplace(id, result).second, "unconfirmed cleanup");
        Check(!error.empty() == (id == 1 && (cancel || late)), "incorrect error");
    };

    ProcessGeneration session(std::move(backend), "host", "ahead", 2, 0.9, {2, 2});
    for (uint32_t id : {1u, 2u}) {
        GenerationOptions options;
        options.maxNewTokens = shortRun ? 1 : 2;
        if (mode == "ahead_eos" && id == 1) {
            // JSON 中的重复数字能放进服务帧，直接写成 uint32 则连初始化帧头都放不下。
            options.eosTokenIds.assign(protocol::kMaxPayload / sizeof(uint32_t), 1);
            options.eosTokenIds.back() = 11;
        } else if (eos && id == 1) options.eosTokenIds = {id * 10 + 1};
        if (mode == "ahead_all_stop") options.stopTokenIds = {id * 10 + 1};
        session.Enqueue(id, std::to_string(id) + "0112233445546778899aabbccddeeff", {id}, options,
                        RequestPriority{}, expired && id == 1 ? due : Clock::time_point::max());
    }
    if (corrupt) {
        try { session.Advance(events); } catch (const std::runtime_error &e) {
            const char *expected = (invalidLate || mode == "ahead_bad_position") ? "invalid generation batch progress" :
                                   mode == "ahead_bad_skip" ? "active continuation skipped" :
                                   "skipped continuation identity mismatch";
            Check(std::string(e.what()) == expected && released.empty() && finished.empty() &&
                  delivered[1].size() == 1 && delivered[2].size() == 1, "wrong corruption boundary");
            report["rejected"] = e.what();
            return;
        }
        throw std::runtime_error("bad continuation accepted");
    }
    session.Advance(events);
    session.RequireIdle();
    session.Unload();
    for (uint32_t id : {1u, 2u}) {
        const bool stopped = eos && (id == 1 || mode == "ahead_all_stop");
        const bool aborted = id == 1 && (cancel || late);
        const auto &stats = finished.at(id).continuation;
        const bool skipped = shortRun || stopped || (id == 1 && cancel);
        Check(stats.drafted == uint64_t(!shortRun) && stats.adopted == stats.drafted &&
              stats.ahead == uint64_t(!skipped), "incorrect executed continuation count");
        std::vector<uint32_t> expected;
        if (!aborted || late) expected.push_back(id * 10 + 1);
        if (!aborted && !stopped && !shortRun) expected.push_back(id * 10 + 2);
        Check(delivered[id] == expected && finished.at(id).tokenIds == expected, "delivered invalid token");
        const auto abortReason = expired ? FinishReason::TIMEOUT : FinishReason::CANCELLED;
        const auto stopReason = id == 1 ? FinishReason::EOS : FinishReason::STOP;
        Check(released.at(id) == (aborted ? abortReason : stopped ? stopReason : FinishReason::LENGTH),
              "wrong end reason");
        report["tokens_" + std::to_string(id)] = json11::Json(std::vector<int>(expected.begin(), expected.end()));
    }
    Check(cancellations == (mode == "ahead_all_stop" ? 3u : (cancel || late || eos ? 1u : 0u)), "wrong revoked mask");
    report["revoked"] = int(cancellations);
}
}

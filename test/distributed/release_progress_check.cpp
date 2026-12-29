// 主机用真实流式连接验证回收进行中通知、同一完成句柄和逐卡补发，不初始化设备。
#include "distributed/control_replay.h"
#include "distributed/executor_batch.h"

#include <array>
#include <cerrno>
#include <future>
#include <iostream>
#include <thread>
#include <sys/socket.h>
#include <unistd.h>

namespace {
using namespace weaveinfer::distributed;
using namespace weaveinfer::distributed::protocol;
using namespace std::chrono_literals;
using Bytes = std::vector<uint8_t>;
constexpr RequestKey key{{7}, 3};
constexpr RequestKey peer{{9}, 1};
constexpr uint64_t session = 9, original = 21;

/** 检查真实收发、句柄状态及活动项归属。 */
void Check(bool condition, const char *reason) {
    if (!condition) throw std::runtime_error(reason);
}

/** 按两次未就绪、一次最终结果驱动 Worker 的同一完成句柄。 */
void Observe(const std::string &mode, const ExecutorCommand &cmd) {
    sync_worker::ActiveRequests active;
    active[key.uuid].begin = BeginInfo{key, 12, 256, {2, 1, 0}, false, "context"};
    active[peer.uuid].begin = BeginInfo{peer, 13, 256, {2, 1, 0}, false, "context"};
    unsigned checks = 0;
    Completion<ReleaseInfo> operation([&]() -> std::optional<Result<ReleaseInfo>> {
        if (++checks < 3) return std::nullopt;
        if (mode == "failed") return ExecutorError{ExecutorCode::RELEASE_FAILED, ErrorScope::Worker,
                                                   "release failed", key};
        ReleaseInfo info{key, {{"context", 12}}, {}, 2, 19};
        if (mode == "handle") info.returned.front().id = 13;
        if (mode == "generation") ++info.key.generation;
        return info;
    });
    sync_worker::ReleaseWatch watch(cmd, std::move(operation));
    Check(watch.Owns(key) && !watch.Owns(peer) && watch.Owns({key.uuid, 4}), "wrong release protection");
    for (int i = 0; i < 2; ++i) Check(!watch.Poll(active, 32) && active.size() == 2, "premature reuse");
    try {
        auto result = watch.Poll(active, 32);
        Check(mode == "complete" && result && result->sharedPages == 2 && result->readyPages == 19 &&
              active.size() == 1 && active.count(peer.uuid), "wrong release result");
    } catch (const std::runtime_error &e) {
        const std::string expected = mode == "failed" ? "release failed" :
                                     mode == "handle" ? "release context mismatch" : "invalid release receipt";
        Check(mode != "complete" && active.size() == 2 && std::string(e.what()).find(expected) != std::string::npos,
              "bad failure handling");
    }
    Check(checks == 3, "resubmitted operation");
    std::cout << ",\"polls\":" << checks;
}

/** 两个模拟 Rank 的端点、退出监听和迟到帧记录仅由本例持有。 */
struct Connections {
    WaitContext group;                     ///< 主线程借用两个本地端口运行正式接收循环。
    std::array<ControlTail, 2> tail{};      ///< 各卡在途补发的迟到应答，寿命覆盖下一次收包。
    std::array<int, 2> remote{-1, -1};      ///< 对端任务完成后才关闭。

    void Open() {
        group.session = session;
        group.sequence = original - 1;
        for (int rank = 0; rank < 2; ++rank) {
            int pair[2];
            Check(socketpair(AF_UNIX, SOCK_STREAM | SOCK_NONBLOCK, 0, pair) == 0, "socketpair");
            group.workers.push_back({rank, pair[0], -1, -1, &tail[rank]});
            remote[rank] = pair[1];
        }
    }

    ~Connections() {
        for (const auto &worker : group.workers) close(worker.fd);
        for (int fd : remote) if (fd >= 0) close(fd);
    }
};

/** 对端用正式重放缓存及延迟回执关联序号。只有尚未反馈进度的卡才应继续收到补发。 */
void Respond(Connections &io, const ExecutorCommand &cmd, const std::string &mode,
             const std::shared_ptr<SchedulerWake> &wake, const WorkerReceipt &receipt) {
    const bool plain = mode == "plain";
    const bool race = mode == "race";
    const auto end = Clock::now() + 4s;
    const auto fd = io.remote[0];
    const auto first = Receive(fd, end);
    const auto other = Receive(io.remote[1], end);
    Validate(first, Kind::ExecutorCommand, session, original);
    Validate(other, Kind::ExecutorCommand, session, original);
    const auto body = EncodeCommand(cmd);
    Check(first.payload == other.payload && first.payload == (plain ? body : WrapControl(original, body)),
          "incorrect release body");
    ControlReplay cache;
    unsigned calls = 0;
    auto start = [&](const Bytes &data) {
        Check(data == body && ++calls == 1, "duplicate release");
        return Bytes{};
    };
    if (plain) start(body);
    else cache.Dispatch(first, start);

    DeferredRelease pending(first, !plain);
    ExecutorReply reply{32};
    reply.readyPages = 18;
    Message progress = pending.Progress();
    if (mode == "identity") progress.payload.back() ^= 1;
    if (mode == "session") ++progress.session;
    if (mode == "sequence") ++progress.sequence;
    if (!race) Send(fd, progress, end);
    if (plain || mode == "mixed" || mode == "silent" || mode == "error") {
        // 另一张卡尚未作答，控制线程必须已经能取走本卡的在途事件。
        std::unique_lock<std::mutex> lock(wake->mutex);
        Check(wake->available.wait_until(lock, end, [&] { return receipt.HasReleases(lock); }) &&
              !receipt.Ready(lock), "progress blocked on peer");
        lock.unlock();
        const auto records = receipt.TakeReleases();
        Check(records.size() == 1 && records[0].stage == RankRelease::Stage::Draining &&
              records[0].key == cmd.key && records[0].rank == 0 && !records[0].vocab, "wrong draining event");
    }
    if (mode == "duplicate") Send(fd, progress, end);
    if (mode == "identity" || mode == "session" || mode == "sequence" || mode == "duplicate") return;

    if (race || mode == "mixed" || mode == "unsent") {
        const auto retry = Receive(io.remote[1], end);
        Validate(retry, Kind::ExecutorCommand, session, original + 1);
        Check(retry.payload == first.payload, "changed peer retry");
        if (mode == "mixed") {
            // 收到补发时本卡尚未回报，另一卡已明确在途，不应再进入未知状态。
            const auto records = receipt.TakeReleases();
            Check(records.size() == 1 && records[0].stage == RankRelease::Stage::Rechecking &&
                  records[0].key == cmd.key && records[0].rank == 1 && !records[0].vocab, "wrong retry scope");
        }
        if (race) {
            const auto joined = Receive(fd, end);
            pending.Join(joined);
            Send(fd, progress, end);
        }
        Send(io.remote[1], {Kind::ExecutorReply, session, retry.sequence, EncodeReply(cmd, reply, 1)}, end);
    } else {
        Send(io.remote[1], {Kind::ExecutorReply, session, original, EncodeReply(cmd, reply, 1)}, end);
    }
    if (plain || mode == "mixed" || mode == "silent" || mode == "error") {
        std::unique_lock<std::mutex> lock(wake->mutex);
        Check(wake->available.wait_until(lock, end, [&] { return receipt.HasReleases(lock); }) &&
              !receipt.Ready(lock), "missing independent final reply");
        lock.unlock();
        const auto records = receipt.TakeReleases();
        Check(records.size() == 1 && records[0].stage == RankRelease::Stage::Released &&
              records[0].rank == 1 && records[0].key == cmd.key && records[0].vocab == 32,
              "pending worker credited or wrong receipt");
    }
    if (mode == "silent") return;
    if (mode == "unsent") {
        Send(fd, {Kind::ExecutorReply, session, original + 1, EncodeReply(cmd, reply)}, end);
        return;
    }
    if (mode == "error") {
        Send(fd, {Kind::Error, session, original, {'b', 'a', 'd'}}, end);
        return;
    }
    if (mode == "delayed") std::this_thread::sleep_for(350ms);
    const auto bytes = EncodeReply(cmd, reply);
    pending.Finish(cache, bytes, [&](const Message &result) { Send(fd, result, end); });
    if (!plain) {
        auto late = first;
        late.sequence += 3;
        Check(cache.Dispatch(late, start) == bytes && calls == 1, "missing deferred replay");
    }
}

/**
 * 只向物理卡 1 归还，验证控制线程在最终结果前可见回收进度，卡 0 不参与也不接收补发。
 * @param retry 等到首个补发才发回首帧的在途消息，覆盖补发与迟到进度交错。
 * @param cmd 本次归还身份和结束原因，两次发送必须使用同一原始操作。
 */
void TargetRelease(bool retry, const ExecutorCommand &cmd) {
    Connections io;
    io.Open();
    auto wake = std::make_shared<SchedulerWake>();
    WorkerReceipt receipt(wake);
    const auto body = EncodeCommand(cmd);
    const auto expected = retry ? WrapControl(original, body) : body;
    auto remote = std::async(std::launch::async, [&] {
        const auto end = Clock::now() + 4s;
        const auto fd = io.remote[1];
        const auto first = Receive(fd, end);
        Validate(first, Kind::ExecutorCommand, session, original);
        Check(first.payload == expected, "wrong owner release");
        DeferredRelease pending(first, retry);
        if (retry) {
            const auto duplicate = Receive(fd, end);
            Validate(duplicate, Kind::ExecutorCommand, session, original + 1);
            pending.Join(duplicate);
            const auto records = receipt.TakeReleases();
            Check(records.size() == 1 && records.front().stage == RankRelease::Stage::Rechecking &&
                  records.front().key == cmd.key && records.front().rank == 1 && !records.front().vocab,
                  "wrong owner recheck");
        }

        Send(fd, pending.Progress(), end);
        std::unique_lock<std::mutex> lock(wake->mutex);
        Check(wake->available.wait_until(lock, end, [&] { return receipt.HasReleases(lock); }) &&
              !receipt.Ready(lock), "missing owner progress");
        lock.unlock();
        const auto records = receipt.TakeReleases();
        Check(records.size() == 1 && records.front().stage == RankRelease::Stage::Draining &&
              records.front().key == cmd.key && records.front().rank == 1 && !records.front().vocab,
              "wrong physical rank");
        ExecutorReply result{32};
        result.readyPages = 18;
        Send(fd, {Kind::ExecutorReply, session, original, EncodeReply(cmd, result, 1)}, end);
    });

    uint64_t sequence = original - 1;
    const auto policy = retry ? ControlRetryPolicy{200, 1} : ControlRetryPolicy{};
    const auto replies = ExchangeRetryControl(io.group, sequence, 2000, policy, body, 1, &receipt);
    remote.get();
    Check(replies.size() == 1 && DecodeReply(cmd, replies.front().payload, 1).readyPages == 18 &&
          sequence == original + retry && receipt.TakeReleases().empty(), "unexpected target acknowledgement");
    char byte;
    Check(recv(io.remote[0], &byte, 1, MSG_DONTWAIT) == -1 && (errno == EAGAIN || errno == EWOULDBLOCK),
          "release sent to non-owner");
    std::cout << ",\"rank\":1,\"draining\":1,\"sends\":" << sequence - original + 1
              << ",\"rechecks\":" << int(retry) << ",\"ready_pages\":18";
}

/** 协调器用正式接收循环核对两卡的进度和最终确认，不用进度代替容量回报。 */
void Exchange(const std::string &mode, const ExecutorCommand &cmd) {
    Connections io;
    io.Open();
    const auto start = Clock::now();
    auto wake = std::make_shared<SchedulerWake>();
    WorkerReceipt receipt(wake);
    auto remote = std::async(std::launch::async, [&] { Respond(io, cmd, mode, wake, receipt); });
    uint64_t sequence = original - 1;
    std::string failure;
    const auto policy = mode == "plain" ? ControlRetryPolicy{} : ControlRetryPolicy{200, 2};
    try {
        auto replies = ExchangeRetryControl(io.group, sequence, 700, policy, EncodeCommand(cmd), std::nullopt, &receipt);
        auto result = DecodeGroupControlReply(cmd, replies, 2);
        Check(result.readyPages == 18 && result.rankReadyPages == std::vector<uint32_t>{18, 18}, "lost final reply");
    } catch (const std::runtime_error &error) {
        failure = error.what();
    }
    const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - start).count();
    remote.get();
    const auto remaining = receipt.TakeReleases();
    size_t draining = mode == "plain" || mode == "mixed" || mode == "silent" || mode == "error" ? 1 : 0;
    size_t finals = 0;
    unsigned rechecking = 0;
    for (const auto &event : remaining) {
        Check(event.key == cmd.key, "wrong event owner");
        if (event.stage == RankRelease::Stage::Rechecking) {
            Check(event.rank < 2 && !event.vocab && !(rechecking & (1u << event.rank)), "duplicate retry event");
            rechecking |= 1u << event.rank;
            continue;
        }
        if (mode == "race") Check(rechecking == 3, "missing retry before late response");
        if (event.stage == RankRelease::Stage::Draining) {
            Check(!event.rank && !event.vocab, "invalid progress identity");
            ++draining;
        } else {
            Check(event.rank < 2 && event.vocab == 32, "invalid release identity");
            ++finals;
        }
    }
    const bool invalid = mode == "identity" || mode == "session" || mode == "sequence";
    Check(rechecking == (mode == "race" ? 3u : mode == "unsent" ? 2u : 0u), "invalid retry participants");
    Check(draining == (invalid ? 0u : 1u), "incorrect progress count");
    if (mode == "unsent") Check(finals <= 1, "accepted unsent confirmation");
    else Check(finals == (mode == "delayed" || mode == "race" ? 1u : 0u), "wrong rank receipt count");
    const bool second = mode == "mixed" || mode == "race" || mode == "unsent";
    Check(sequence == original + second, "unexpected retry for pending release");
    if (mode == "silent") {
        Check(failure.find("control timeout") != std::string::npos && elapsed >= 700 && elapsed < 2200,
              "progress changed total deadline");
    } else if (mode == "identity" || mode == "duplicate") {
        Check(failure.find("invalid release progress") != std::string::npos, "bad progress accepted");
    } else if (mode == "session" || mode == "sequence") {
        Check(failure.find("session/sequence mismatch") != std::string::npos, "wrong association accepted");
    } else if (mode == "unsent") {
        Check(failure.find("unmatched control reply sequence") != std::string::npos, "accepted unsent reply");
    } else if (mode == "error") {
        Check(failure.find("worker: bad") != std::string::npos, "lost asynchronous error");
    } else {
        Check(failure.empty(), "deferred confirmation failed");
        if (mode == "delayed") Check(elapsed >= 350, "returned before final acknowledgement");
        if (mode == "race") {
            Send(io.remote[0], {Kind::Pong, session, sequence + 1, {}}, Clock::now() + 1s);
            auto message = Receive(io.group.workers[0].fd, Clock::now() + 1s, &io.group);
            Validate(message, Kind::Pong, session, sequence + 1);
            Check(io.tail[0].outstanding.empty(), "pending extra receipt");
        }
    }
    Message unwanted{};
    Check(!TryReceive(io.remote[0], unwanted), "resent to acknowledged worker");
    std::cout << ",\"draining\":" << draining;
    std::cout << ",\"sends\":" << (sequence - original + 1) << ",\"elapsed_ms\":" << elapsed;
}
/**
 * 用第二条连接截取正式编码的短帧，第一条连接按指定断点交付。
 * @param io 仅本次场景借用的成对连接。
 * @param message 待分段的短指令，编码错误或收不全时检查失败。
 * @return 完整控制头和消息体，供半帧、越界及断连场景共用。
 */
Bytes WireFrame(Connections &io, const Message &message) {
    Send(io.remote[1], message, Clock::now() + 1s);
    Bytes frame(32 + message.payload.size());
    for (size_t offset = 0; offset < frame.size();) {
        const auto n = recv(io.group.workers[1].fd, frame.data() + offset, frame.size() - offset, 0);
        Check(n > 0, "cannot capture control frame");
        offset += size_t(n);
    }
    return frame;
}

/**
 * 在正式 Worker 接收循环中交错归还确认与短读。收到确认才补齐半帧，检查原始字节及后续心跳。
 * @param mode 指定断点、超出缓冲的长帧或故障类型。
 * @param cmd 本次归还指令，只在模拟完成后回传其确认。
 */
void ReceiveWhilePending(const std::string &mode, const ExecutorCommand &cmd) {
    Connections io;
    io.Open();
    const int fd = io.group.workers[0].fd, sender = io.remote[0];
    const Deadline deadline = Clock::now() + 4s;
    const Message ping{Kind::Ping, session, original + 2, {}};
    Message expected{Kind::ExecutorCommand, session, original + 1,
                     EncodeCommand(ExecutorCommand{ExecutorOp::QueryState, peer})};
    const bool idle = mode == "rx_idle";
    const bool partial = mode == "rx_header" || mode == "rx_boundary" || mode == "rx_body";
    const size_t split = mode == "rx_header" ? 7 : mode == "rx_boundary" ? 32 : 35;
    Bytes frame;
    std::future<void> writer;
    if (mode == "rx_large") {
        int bytes = 4096;
        Check(setsockopt(sender, SOL_SOCKET, SO_SNDBUF, &bytes, sizeof(bytes)) == 0, "small buffer");
        expected.payload.resize(kMaxPayload);
        for (size_t i = 0; i < kMaxPayload; ++i) expected.payload[i] = uint8_t(i * 13);
        writer = std::async(std::launch::async, [&] {
            Send(sender, expected, deadline);
            Send(sender, ping, deadline);
        });
    } else if (mode == "rx_ping") {
        expected = {Kind::Ping, session, original + 1, {}};
        Send(sender, expected, deadline);
        Send(sender, ping, deadline);
    } else if (!idle) {
        frame = WireFrame(io, expected);
        if (mode == "rx_oversize") frame[15] = 1;
        Check(send(sender, frame.data(), split, MSG_NOSIGNAL) == ssize_t(split), "short initial fragment");
    }

    unsigned probes = 0;
    bool confirmed = false;
    auto advance = [&] {
        Check(!confirmed && Clock::now() < deadline, "extra probe or missed deadline");
        ++probes;
        if (idle) {
            confirmed = probes == 3;
            return confirmed;
        }
        if (!partial && mode != "rx_closed" && mode != "rx_fault") return false;
        uint8_t byte;
        const auto n = recv(fd, &byte, 1, MSG_DONTWAIT | MSG_PEEK);
        if (n > 0 || (n < 0 && errno == EINTR)) return false;
        Check(n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK), "missing partial frame");
        if (mode == "rx_fault") throw std::runtime_error("release failed");
        if (mode == "rx_closed") {
            Check(shutdown(sender, SHUT_RDWR) == 0, "shutdown");
            return false;
        }

        const auto bytes = EncodeReply(cmd, ExecutorReply{32});
        Send(fd, {Kind::ExecutorReply, session, original, bytes}, deadline);
        const auto result = Receive(sender, deadline);
        Validate(result, Kind::ExecutorReply, session, original);
        Check(result.payload == bytes, "corrupted final confirmation");
        confirmed = true;
        const auto rest = frame.size() - split;
        Check(send(sender, frame.data() + split, rest, MSG_NOSIGNAL) == ssize_t(rest), "short remaining fragment");
        Send(sender, ping, deadline);
        return true;
    };

    Message incoming{};
    bool read = false;
    std::string failure;
    try {
        read = ReceiveDuringRelease(fd, incoming, advance);
    } catch (const std::runtime_error &error) {
        failure = error.what();
    }
    if (writer.valid()) writer.get();
    const std::string reason = mode == "rx_oversize" ? "process TP payload exceeds limit" :
                               mode == "rx_closed" ? "release monitor disconnected" :
                               mode == "rx_fault" ? "release failed" : "";
    Check(failure == reason && confirmed == (idle || partial), "wrong progress outcome");
    Check(read == (!idle && reason.empty()), "wrong frame status");
    if (read) {
        Validate(incoming, expected.kind, session, original + 1);
        Check(incoming.payload == expected.payload, "corrupted incoming message");
        if (partial) {
            const auto query = DecodeCommand(incoming.payload);
            Check(query.op == ExecutorOp::QueryState && query.key == peer, "wrong peer query");
        }
        Validate(Receive(fd, deadline), Kind::Ping, session, ping.sequence);
    }
    Check(probes >= (idle ? 3u : (partial || mode == "rx_large" ? 2u : 1u)), "missing progress checks");
    std::cout << ",\"probes\":" << probes << ",\"confirmed\":" << (confirmed ? "true" : "false")
              << ",\"payload_bytes\":" << (read ? int(incoming.payload.size()) : -1)
              << ",\"error\":\"" << failure << "\"";
}
} // namespace

int main(int argc, char **argv) {
    try {
        Check(argc == 2, "expected scenario");
        const std::string mode = argv[1];
        ExecutorCommand cmd{ExecutorOp::EndRequest, key};
        cmd.reason = FinishReason::LENGTH;
        std::cout << "{\"backend\":\"process/release-progress\"";
        if (mode == "complete" || mode == "handle" || mode == "failed" || mode == "generation") Observe(mode, cmd);
        else if (mode.rfind("rx_", 0) == 0) ReceiveWhilePending(mode, cmd);
        else if (mode == "owner_plain" || mode == "owner_retry") TargetRelease(mode == "owner_retry", cmd);
        else Exchange(mode, cmd);
        std::cout << ",\"status\":\"PASS\"}\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        std::cout << ",\"status\":\"FAIL\"}\n";
        return 1;
    }
}

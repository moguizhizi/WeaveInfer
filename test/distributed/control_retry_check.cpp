// 主机检查使用非阻塞 Unix 流连接驱动正式控制收发和 Worker 回执缓存，不启动 CUDA。
#include "distributed/control_replay.h"

#include <array>
#include <future>
#include <iostream>
#include <sys/socket.h>
#include <unistd.h>

namespace {
using namespace weaveinfer::distributed;
using namespace weaveinfer::distributed::protocol;
using Bytes = std::vector<uint8_t>;
constexpr uint64_t sessionId = 91;
constexpr uint64_t initial = 40;
constexpr size_t slow = 2;

/** 检查连接、报文和实际回调次数，任一不符都让检查进程返回非零。 */
void Check(bool ok, const char *reason) {
    if (!ok) throw std::runtime_error(reason);
}

/** 四条本地连接由主线程持有，模拟 Worker 在异步任务退出前借用对端。 */
struct Peers {
    std::array<ControlTail, 4> tails{}; ///< 每条连接的迟到确认，寿命覆盖下一次操作。
    std::array<int, 4> remote{-1, -1, -1, -1}; ///< 模拟 Worker 端点，断连用例提前关闭。
    WaitContext watch; ///< 协调器端点，不涉及真实进程退出句柄。

    void Open() {
        watch.session = sessionId;
        watch.sequence = initial;
        for (int rank = 0; rank < 4; ++rank) {
            int sockets[2];
            Check(socketpair(AF_UNIX, SOCK_STREAM | SOCK_NONBLOCK, 0, sockets) == 0, "socketpair");
            watch.workers.push_back({rank, sockets[0], -1, -1, &tails[rank]});
            remote[rank] = sockets[1];
        }
    }
    ~Peers() {
        for (const auto &worker : watch.workers) close(worker.fd);
        for (int fd : remote) if (fd >= 0) close(fd);
    }
};

/**
 * 返回指定请求的初次回执。正常归还同时报告共享页和空闲页，重试时二者都不能丢失。
 * @param command 只读查询或归还。
 * @param rank 使用独立页数区分不同连接。
 * @param miss 是否模拟该代次已经不存在。
 * @return 可直接发给协调器的真实二进制应答。
 */
Bytes Reply(const ExecutorCommand &command, size_t rank, bool miss) {
    if (miss) return EncodeQueryError(command, ExecutorCode::GENERATION_MISMATCH);
    ExecutorReply value{64};
    if (command.op == ExecutorOp::EndRequest) {
        value.sharedPages = 1;
        value.readyPages = uint32_t(10 + rank);
    } else {
        value.computed = 128;
        value.usage = {1, 1, 0};
    }
    return EncodeReply(command, value, rank);
}

/** 按控制头格式独立拼接一条完整应答，模拟跨越重试时刻的短读。 */
Bytes Frame(const Message &reply) {
    Bytes data;
    for (uint32_t part : {0x46545031u, kVersion, uint32_t(reply.kind), uint32_t(reply.payload.size())})
        Put32(data, part);
    Put64(data, reply.session);
    Put64(data, reply.sequence);
    data.insert(data.end(), reply.payload.begin(), reply.payload.end());
    return data;
}

/**
 * 模拟四卡中只有一张卡的确认延迟，独立记录每张卡的接收和实际处理次数。
 * @param mode 故障场景名，只有原始指令调用实际归还逻辑。
 * @param peers 主线程持有的测试连接。
 * @param command 首发的请求和操作。
 * @param sends 慢卡预期收到的指令总数。
 * @return 各卡实际收到的命令数，错误时由 future 传递异常。
 */
std::array<int, 4> Respond(const std::string &mode, Peers &peers, const ExecutorCommand &command, int sends) {
    const auto end = Clock::now() + std::chrono::seconds(35);
    std::array<int, 4> received{};
    const bool query = command.op == ExecutorOp::QueryState;
    for (size_t rank : {0u, 1u, 3u, 2u}) {
        if (query && rank != slow) continue;
        const int fd = peers.remote[rank];
        const int count = rank == slow ? sends : 1;
        ControlReplay cache;
        int calls = 0;
        Message first{};
        Bytes partial;
        for (int n = 1; n <= count; ++n) {
            const auto input = Receive(fd, end);
            Validate(input, Kind::ExecutorCommand, sessionId, initial + n);
            ++received[rank];
            const bool lookup = rank == slow && !query && n == 3;
            Check(IsReleaseQuery(input) == lookup, "wrong recovery operation");
            auto reply = lookup ? cache.QueryRelease(input, [&](const ExecutorCommand &original) {
                Check(original.op == ExecutorOp::EndRequest && original.key == command.key &&
                      original.reason == command.reason && calls == 1, "unexpected history query");
                return Reply(original, rank, false);
            }) : cache.Dispatch(input, [&](const Bytes &body) {
                ++calls;
                Check(body == EncodeCommand(command), "changed request");
                return Reply(command, rank, mode == "miss");
            });
            Message result{Kind::ExecutorReply, sessionId, input.sequence, std::move(reply)};
            if (rank != slow) {
                Send(fd, result, end);
                continue;
            }
            if (n == 1) first = result;
            if (mode == "disconnect") {
                shutdown(fd, SHUT_RDWR);
                continue;
            }
            if (mode == "timeout" || mode == "candidate") continue;
            if (mode == "split" || mode == "split_body") {
                const size_t cut = mode == "split" ? 11 : 45;
                if (n == 1) {
                    partial = Frame(first);
                    Check(send(fd, partial.data(), cut, MSG_NOSIGNAL) == ssize_t(cut), "split start");
                    continue;
                }
                Check(send(fd, partial.data() + cut, partial.size() - cut, MSG_NOSIGNAL) ==
                      ssize_t(partial.size() - cut), "split end");
            }
            if (n < count) continue;
            if (mode == "old_first" || mode == "conflict") Send(fd, first, end);
            if (mode == "bad_session") ++result.session;
            if (mode == "bad_sequence") result.sequence += 20;
            if (mode == "conflict" || mode == "wrong_key") result.payload.at(4) ^= 1;
            Send(fd, result, end);
            if (mode == "new_first") Send(fd, first, end);
        }
        Check(calls == 1, "operation executed twice");
    }
    return received;
}

/**
 * 核对独立查询遇到在途归还、冲突记录或身份变化时的行为。
 * @param mode 预期情形。查询不能重新执行归还，只有匹配的在途查询能订阅最终确认。
 */
void Lookup(const std::string &mode) {
    ExecutorCommand cmd{ExecutorOp::EndRequest, {{7}, 3}};
    cmd.reason = FinishReason::LENGTH;
    const Message original{Kind::ExecutorCommand, sessionId, initial, WrapControl(initial, EncodeCommand(cmd))};
    Message query{Kind::ExecutorCommand, sessionId, initial + 2, ReleaseQuery(original.payload)};
    ControlReplay cache;
    const auto receipt = Reply(cmd, 1, false);
    const bool delayed = mode == "lookup_deferred";
    cache.Dispatch(original, [&](const Bytes &) { return delayed ? Bytes{} : receipt; });

    if (delayed) {
        DeferredRelease pending(original, true);
        pending.Join({Kind::ExecutorCommand, sessionId, initial + 1, original.payload});
        pending.Join(query);
        size_t count = 0;
        pending.Finish(cache, receipt, [&](const Message &reply) {
            Validate(reply, Kind::ExecutorReply, sessionId, initial + count);
            Check(reply.payload == receipt, "wrong joined receipt");
            ++count;
        });
        Check(count == 3, "missing deferred confirmation");
        return;
    }

    if (mode == "lookup_stale") query.payload.at(32) ^= 1;
    bool checked = false;
    try {
        cache.QueryRelease(query, [&](const ExecutorCommand &) {
            checked = true;
            return Reply(cmd, 2, false);
        });
    } catch (const std::runtime_error &e) {
        const bool conflict = mode == "lookup_conflict";
        Check(checked == conflict && std::string(e.what()) == (conflict ? "conflicting release history" :
                                                                    "unmatched release query"), "wrong failure");
        return;
    }
    throw std::runtime_error("invalid query accepted");
}

/**
 * 核对不可重发的指令与同次操作的完整身份，拒绝后不能继续调用模型。
 * @param mode 输入损坏类型或被禁止的操作类型。
 */
void Reject(const std::string &mode) {
    if (mode == "bounds") {
        Check(ControlRetryPolicy{10000, 2}.Valid(30000) && ControlRetryPolicy{}.Valid(30000) &&
              !ControlRetryPolicy{0, 1}.Valid(30000) && !ControlRetryPolicy{1, 0}.Valid(30000) &&
              !ControlRetryPolicy{15000, 2}.Valid(30000) && !ControlRetryPolicy{1, 2}.Valid(60000) &&
              !ControlRetryPolicy{UINT32_MAX, UINT32_MAX}.Valid(30000), "bad retry bounds");
        return;
    }
    const auto op = mode == "load" ? ExecutorOp::LoadModel : mode == "begin" ? ExecutorOp::BeginRequest :
                    mode == "batch" ? ExecutorOp::ExecuteBatch : mode == "clear" ? ExecutorOp::ClearCache :
                    mode == "unload" ? ExecutorOp::UnloadModel : ExecutorOp::EndRequest;
    if (op != ExecutorOp::EndRequest) {
        Check(!Replayable(op), "unsafe replay");
        return;
    }

    ExecutorCommand cmd{op, {{7}, 3}};
    cmd.reason = FinishReason::EOS;
    ControlReplay cache;
    int calls = 0;
    const auto execute = [&](const Bytes &) { ++calls; return Reply(cmd, 0, false); };
    Message msg{Kind::ExecutorCommand, sessionId, initial, WrapControl(initial, EncodeCommand(cmd))};
    cache.Dispatch(msg, execute);
    ++msg.sequence;
    if (mode == "expired") cache.Clear();
    else if (mode == "session") ++msg.session;
    else if (mode == "reason") msg.payload.at(40) = uint8_t(FinishReason::CANCELLED);
    else if (mode == "generation") msg.payload.at(32) ^= 1;
    else if (mode == "original") msg.payload.at(4) = 1;
    else throw std::runtime_error("unknown rejection case");
    try {
        cache.Dispatch(msg, execute);
    } catch (const std::runtime_error &error) {
        Check(calls == 1 && std::string(error.what()) == "unmatched control retry", "wrong rejection");
        return;
    }
    throw std::runtime_error("accepted stale retry");
}

/**
 * 通过正式通信函数发送查询或归还。先确认的卡不得收到补发，迟到帧不能变成下一条命令的结果。
 * @param mode 正常、延迟、消息损坏或超时场景。
 * @param count 预期慢卡收到的初次加重发总数。
 */
void Exercise(const std::string &mode, int count) {
    Peers peers;
    peers.Open();
    const bool query = mode == "query" || mode == "miss";
    const bool timeout = mode == "timeout" || mode == "candidate";
    ExecutorCommand command{query ? ExecutorOp::QueryState : ExecutorOp::EndRequest, {{7}, 3}};
    if (!query) command.reason = FinishReason::LENGTH;
    std::optional<size_t> target;
    if (query) target = slow;
    const uint32_t interval = mode == "candidate" ? 10000 : 150;
    const int total = int(interval * 3);
    auto jobs = std::async(std::launch::async, [&] { return Respond(mode, peers, command, count); });
    uint64_t sequence = initial;
    const auto start = Clock::now();
    std::string error;
    try {
        auto messages = ExchangeRetryControl(peers.watch, sequence, total, {interval, 2},
                                             EncodeCommand(command), target);
        if (query) {
            Check(messages.size() == 1, "broadcast state query");
            const auto result = DecodeReply(command, messages[0].payload, slow);
            Check(result.computed == 128 && result.usage.slots == 1, "wrong query");
        } else {
            const auto result = DecodeGroupControlReply(command, messages, 4);
            Check(result.sharedPages == 1 && result.readyPages == 10 &&
                  result.rankReadyPages == std::vector<uint32_t>({10, 11, 12, 13}), "lost original pages");
        }
    } catch (const RequestQueryError &e) {
        Check(mode == "miss" && e.key == command.key && e.code == ExecutorCode::GENERATION_MISMATCH, "wrong miss");
        error = "miss";
    } catch (const std::exception &e) {
        error = e.what();
    }
    const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - start).count();
    const auto received = jobs.get();
    Check(sequence == initial + count, "wrong sequence count");
    for (size_t rank = 0; rank < 4; ++rank) {
        Check(received[rank] == (rank == slow ? count : query ? 0 : 1), "wrong retry recipient");
        if (mode == "disconnect" && rank == slow) continue;
        Message extra{};
        Check(!TryReceive(peers.remote[rank], extra), "unnecessary resend");
    }
    if (timeout) {
        Check(error.find("control timeout") != std::string::npos && elapsed >= total && elapsed < total + 1500,
              "deadline changed");
    } else if (mode == "bad_session") {
        Check(error.find("session/sequence mismatch") != std::string::npos, "wrong session diagnostic");
    } else if (mode == "bad_sequence") {
        Check(error.find("unmatched control reply sequence") != std::string::npos, "wrong sequence diagnostic");
    } else if (mode == "wrong_key") {
        Check(error.find("executor reply identity mismatch") != std::string::npos, "wrong identity diagnostic");
    } else if (mode == "disconnect") {
        Check(error.find("disconnected") != std::string::npos || error.find("socket") != std::string::npos,
              "missed disconnect");
    } else {
        Check(error == (mode == "miss" ? "miss" : ""), "unexpected control error");
        const auto end = Clock::now() + std::chrono::seconds(1);
        Send(peers.remote[slow], {Kind::Pong, sessionId, sequence + 1, {}}, end);
        bool conflict = false;
        try {
            const auto next = Receive(peers.watch.workers[slow].fd, end, &peers.watch);
            Validate(next, Kind::Pong, sessionId, sequence + 1);
        } catch (const std::runtime_error &e) {
            if (std::string(e.what()) != "conflicting control retry reply") throw;
            conflict = true;
        }
        Check(conflict == (mode == "conflict"), "unmatched duplicate");
        if (!conflict) Check(peers.tails[slow].outstanding.empty(), "stale reply tracking");
    }
    std::cout << ",\"received\":[" << received[0] << "," << received[1] << "," << received[2] << ","
              << received[3] << "],\"elapsed_ms\":" << elapsed;
}
} // namespace

int main(int argc, char **argv) {
    try {
        Check(argc == 2, "expected scenario");
        const std::string mode = argv[1];
        std::cout << "{\"backend\":\"process/control-retry\"";
        if (mode == "normal" || mode == "bad_session" || mode == "bad_sequence" ||
            mode == "wrong_key" || mode == "disconnect") Exercise(mode, 1);
        else if (mode == "once" || mode == "old_first" || mode == "new_first" || mode == "split" ||
                 mode == "split_body" || mode == "conflict" || mode == "query" || mode == "miss") Exercise(mode, 2);
        else if (mode == "twice" || mode == "timeout" || mode == "candidate") Exercise(mode, 3);
        else if (mode == "lookup_stale" || mode == "lookup_conflict" || mode == "lookup_deferred") Lookup(mode);
        else Reject(mode);
        std::cout << ",\"status\":\"PASS\"}\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        std::cout << ",\"status\":\"FAIL\"}\n";
        return 1;
    }
}

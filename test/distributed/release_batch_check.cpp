// 主机控制面检查。使用正式调度器和归还通信事务，用本地流式连接代替 GPU Worker。
#include "distributed/process_generation.h"
#include "distributed/control_replay.h"

#include <algorithm>
#include <chrono>
#include <future>
#include <iostream>
#include <thread>
#include <sys/socket.h>
#include <unistd.h>

namespace {
using namespace weaveinfer::distributed;
using namespace weaveinfer::distributed::protocol;
using namespace std::chrono_literals;
constexpr uint64_t session = 11, first = 50;

/** 保留首个协议、生命周期或交付错误。 */
void Check(bool ok, const char *reason) {
    if (!ok) throw std::runtime_error(reason);
}

/** 一例独占的模拟进程组。所有异步读写均结束后再销毁连接。 */
struct Peers {
    WaitContext watch;              ///< 真实通信线程的套接字，未创建子进程故不监听 pidfd。
    std::vector<ControlTail> tails;  ///< 每条连接独立跟踪补发回执，使用期间不扩容。
    std::vector<int> endpoints;     ///< 模拟设备端，由响应任务独占。

    void Open(size_t world) {
        watch.session = session;
        tails.resize(world);
        for (size_t rank = 0; rank < world; ++rank) {
            int pair[2];
            Check(!socketpair(AF_UNIX, SOCK_STREAM | SOCK_NONBLOCK, 0, pair), "socketpair");
            watch.workers.push_back({int(rank), pair[0], -1, -1, &tails[rank]});
            endpoints.push_back(pair[1]);
        }
    }

    ~Peers() {
        for (auto &worker : watch.workers) close(worker.fd);
        for (int fd : endpoints) close(fd);
    }
};

/** 固定词表与采样结果，按指令的位置核算真实逻辑页数。 */
ExecutorReply Compute(const ExecutorCommand &plan) {
    ExecutorReply reply{32};
    reply.computed = plan.start + plan.count;
    reply.token = plan.step ? 6 + plan.step : 0;
    reply.usage = {(reply.computed + 127) / 128, 1, 0};
    if (plan.trace) reply.logits.resize(32);
    return reply;
}

/** 本组保留一次归还，在实际控制连接上追加零至两批，错误注入在首次追加时发生。 */
size_t StreamSteps(const std::string &mode) {
    if (mode.rfind("stream", 0) != 0) return 1;
    return mode == "stream_cancel" || mode == "stream_bad" ? 2 : 3;
}

/**
 * 每张卡收到独立批次后才允许下一张卡反馈归还状态，检查没有额外的全组屏障。
 * @param peers 模拟进程组，两端共用生产编解码。
 * @param mode 应答顺序、单卡补发或故障场景。
 * @param end 请求 A 的归还。
 * @param plans 请求 B 的独立计算。
 * @param delivered 主线程已经交付先到的结果后才解除的等待，避免靠睡眠推断先后。
 * @param registered 调度线程核实第一张卡的归还时置位，才允许其他卡提交最终回执。
 * @param reported 四卡时确认末号卡的计算进度后才让其余卡返回。
 * @param received 模拟首卡收齐每批计划的时间。仅由对端写，主线程等对端结束后检查。
 */
void Respond(Peers &peers, const std::string &mode, const ExecutorCommand &end,
             const std::vector<ExecutorCommand> &plans, std::future<void> &delivered,
             std::future<void> &registered, std::future<void> &reported, std::vector<Deadline> &received) {
    const auto limit = Clock::now() + 4s;
    const auto world = peers.endpoints.size();
    const bool retry = mode == "retry";
    const auto sequence = first + 1 + retry;
    const auto body = EncodeCommand(end);
    const bool reverse = mode == "release_first" || mode == "bad_batch";
    auto finish = [&](size_t rank, bool invalid) {
        ExecutorReply reply{32};
        if (mode == "prefix" || mode == "stream_prefix") reply.readyPages = rank ? 12 : 15;
        if (invalid) reply.usage.slots = 1;
        Send(peers.endpoints[rank], {Kind::ExecutorReply, session, first, EncodeReply(end, reply, rank)}, limit);
    };
    auto compute = [&](size_t rank, bool invalid) {
        auto reply = Compute(plans.front());
        if (mode == "prefix") reply.readyPages = rank ? 11 : 14;
        if (invalid) ++reply.computed;
        Send(peers.endpoints[rank], {Kind::ExecutorReply, session, sequence, EncodeReply(plans.front(), reply, rank)}, limit);
    };

    for (size_t rank = 0; rank < world; ++rank) {
        const auto fd = peers.endpoints[rank];
        const auto original = Receive(fd, limit);
        Validate(original, Kind::ExecutorCommand, session, first);
        Check(original.payload == (retry ? WrapControl(first, body) : body), "wrong original");
        if (!rank && mode == "forged") {
            compute(rank, false);
            return;
        }
        if (retry && rank) {
            auto again = Receive(fd, limit);
            Validate(again, Kind::ExecutorCommand, session, first + 1);
            Check(again.payload == original.payload, "wrong retry");
        }
        if ((mode == "mixed" || mode == "prefix" || mode == "stream_prefix") && !rank) {
            finish(rank, false);
        } else {
            auto progress = DeferredRelease(original, retry).Progress();
            if (!rank && mode == "stale") progress.payload.at(20) ^= 1;
            Send(fd, progress, limit);
            if (!rank && mode == "stale") return;
        }
        auto next = Receive(fd, limit);
        if (!rank) received.push_back(Clock::now());
        Validate(next, Kind::ExecutorCommand, session, sequence);
        Check(next.payload == EncodePlans(plans), "changed batch or duplicate retry");
    }

    if (StreamSteps(mode) > 1) {
        const auto steps = StreamSteps(mode);
        auto expected = plans.front();
        for (size_t step = 0; step < steps; ++step) {
            if (step) {
                ++expected.start;
                ++expected.step;
                for (auto fd : peers.endpoints) {
                    auto next = Receive(fd, limit);
                    if (fd == peers.endpoints.front()) received.push_back(Clock::now());
                    Validate(next, Kind::ExecutorCommand, session, sequence + step);
                    Check(next.payload == EncodePlans({expected}), "wrong continuation order or progress");
                }
            }
            if (mode == "stream_late" && step + 1 == steps) {
                for (size_t rank = 0; rank < world; ++rank) finish(rank, false);
                Check(delivered.wait_until(limit) == std::future_status::ready, "final release held by extra batch");
            }

            for (size_t rank = 0; rank < world; ++rank) {
                auto row = Compute(expected);
                if (mode == "stream_prefix") row.readyPages = uint32_t(14 - 2 * step + (step ? rank : 0));
                if (mode == "stream_bad" && step && !rank) ++row.computed;
                Send(peers.endpoints[rank], {Kind::ExecutorReply, session, sequence + step,
                     EncodeReply(expected, row, rank)}, limit);
            }
        }
        if (mode == "stream_bad" || mode == "stream_late") return;
        Check(delivered.wait_until(limit) == std::future_status::ready, "last token held by release");
        for (size_t rank = 0; rank < world; ++rank)
            if (rank || mode != "stream_prefix") finish(rank, false);
        return;
    }

    if (mode == "tp4") {
        compute(world - 1, false);
        Check(reported.wait_until(limit) == std::future_status::ready, "blocked individual computation");
    }
    for (size_t rank = 0; rank < world; ++rank) {
        if (reverse) finish(rank, false);
        else if (mode != "tp4" || rank + 1 < world) compute(rank, false);
    }
    if (reverse || mode == "batch_first" || mode == "bad_release" || mode == "tp4")
        Check(delivered.wait_until(limit) == std::future_status::ready, "first result blocked");
    if (mode == "tp4" || mode == "timeout") {
        finish(world - 1, false);
        Check(registered.wait_until(limit) == std::future_status::ready, "blocked rank release");
        if (mode == "tp4")
            for (size_t rank = 0; rank + 1 < world; ++rank) finish(rank, false);
        return;
    }
    for (size_t rank = 0; rank < world; ++rank) {
        if (reverse) compute(rank, !rank && mode == "bad_batch");
        else if (rank || (mode != "mixed" && mode != "prefix")) finish(rank, !rank && mode == "bad_release");
    }
}

/**
 * 用真实套接字检查两帧归属及完成顺序。回执不全或指令不符时向调度器传递异常。
 * @param mode 指定对端的应答场景。
 * @param world 本例模拟的卡数。
 * @param end 原请求归还指令。
 * @param plans 与归还独立的批次。
 * @param window 两次交付共用的结果区。
 * @param delivered 控制线程交付首项后的通知，仅由模拟对端等待。
 * @param registered 控制线程独立登记单卡确认后的通知，仅由模拟对端等待。
 * @param reported 第一张卡的计算反馈已经过控制线程检查，尚未交付批次结果。
 */
void Exchange(const std::string &mode, size_t world, const ExecutorCommand &end,
              const std::vector<ExecutorCommand> &plans, ReleaseBatchWindow &window,
              std::future<void> &delivered, std::future<void> &registered, std::future<void> &reported) {
    Peers peers;
    peers.Open(world);
    uint64_t sequence = first - 1;
    std::vector<Deadline> received, deadlines;
    auto response = std::async(std::launch::async, [&] {
        Respond(peers, mode, end, plans, delivered, registered, reported, received);
    });
    try {
        // 借用监听入口记录实际交给 poll 的截止时间，不发查询，不依赖固定休眠。
        QueryMonitor observe = [&](const std::vector<pollfd> &, short, Deadline &deadline) {
            if (deadlines.empty() || deadlines.back() != deadline) deadlines.push_back(deadline);
            return -1;
        };
        const auto policy = mode == "retry" ? ControlRetryPolicy{300, 1} : ControlRetryPolicy{};
        ExchangeReleaseBatch(peers.watch, sequence, mode == "timeout" ? 500 : 3000, policy, end, plans, window,
                             DecodeGraphs(), observe);
        Check(sequence == first + StreamSteps(mode) + policy.retries, "wrong batch sequence");
        if (mode == "stream_prefix")
            Check(window.LatestReadyPages(world) == 10, "reused first batch page snapshot");
        if (mode == "mixed" || mode == "prefix")
            Check(window.batchLast == std::vector<uint8_t>{1, 0}, "wrong per-rank ordering");
        if (mode == "prefix")
            Check(window.LatestReadyPages(world) == 12, "stale peer snapshot");
    } catch (...) {
        response.get();
        throw;
    }
    response.get();

    if (mode == "release_first" || mode == "stream_late") {
        Check(deadlines.size() == 2 && received.size() == StreamSteps(mode), "missing batch deadline");
        const auto sent = deadlines.back() - 3s;
        const auto previous = received.size() > 1 ? received[received.size() - 2] : deadlines.front() - 3s;
        Check(previous < sent && sent <= received.back(), "timer not anchored to current batch");
    } else if (mode == "batch_first" || mode == "stream2") {
        Check(deadlines.size() == 1, "continued batch extended release timeout");
    }
}

/** 走常驻调度器，检查独立续算只提交一次、实际输出、回收前的预算与错误归属。 */
void Drive(const std::string &mode) {
    const auto steps = StreamSteps(mode);
    const bool stream = steps > 1;
    const size_t world = mode == "tp1" || mode == "stream1" ? 1 : mode == "tp4" || mode == "stream4" ? 4 : 2;
    const bool prefix = mode == "prefix" || mode == "stream_prefix", prefill = mode == "prefill";
    const bool budget = mode == "budget" || mode == "cancel_budget";
    const bool late = mode == "discard" || mode == "cancel_budget";
    const bool between = mode == "prior" || mode == "expired";
    const bool third = mode == "queued" || mode == "two_end";
    bool firstComputed = false, cancelBetween = false;
    std::vector<AdmissionRoom> snapshots;
    const bool skip = budget || mode == "trace";
    const bool broken = mode == "stale" || mode == "forged" || mode == "timeout" ||
                        mode == "bad_batch" || mode == "bad_release" || mode == "stream_bad";
    std::promise<void> firstDelivery;
    auto delivered = firstDelivery.get_future();
    std::promise<void> firstRank;
    auto registered = firstRank.get_future();
    std::promise<void> firstProgress;
    auto reported = firstProgress.get_future();
    std::vector<size_t> partial, draining, early;
    ExecutorCommand independent{ExecutorOp::ExecuteBatch};
    RequestKey retiring{};
    int submitted = 0, cleanup = 0, done = 0, ordinary = 0;
    std::string order;
    std::vector<uint32_t> tokens;
    GenerationBackend backend;
    backend.ranks = world;
    backend.residentPageTokens = 128;
    backend.validate = [](const auto &, const auto &, uint32_t) {};
    auto group = [&](ExecutorReply reply) {
        if (world > 1) {
            reply.rankUsage.assign(world, reply.usage);
            if (reply.readyPages) reply.rankReadyPages.assign(world, *reply.readyPages);
        }
        return reply;
    };
    backend.submit = [&](const ExecutorCommand &cmd, const GenerationInput &) {
        ExecutorReply reply{32};
        if (cmd.op == ExecutorOp::LoadModel) {
            reply.kvPages = 16;
            if (world > 1) reply.rankKVPages.assign(world, 16);
        } else if (cmd.op == ExecutorOp::BeginRequest) {
            reply.usage.slots = 1;
        } else if (cmd.op == ExecutorOp::EndRequest) {
            ++ordinary;
            if (prefix) reply.readyPages = 16;
        }
        return group(reply);
    };
    backend.batch = [&](const std::vector<ExecutorCommand> &plans) {
        std::vector<ExecutorReply> result;
        for (const auto &plan : plans) result.push_back(group(Compute(plan)));
        firstComputed = true;
        if (prefix) {
            result.back().readyPages = 14;
            result.back().rankReadyPages.assign(world, 14);
        }
        return result;
    };
    backend.releaseBatchAsync = [&](const ExecutorCommand &end, const std::vector<ExecutorCommand> &plans,
                                    std::shared_ptr<ReleaseBatchWindow> window) {
        Check(!skip && ++submitted == 1 && plans.size() == 1 && end.key.uuid != plans.front().key.uuid &&
              plans.front().phase == (prefill ? Phase::Prefill : Phase::Decode), "invalid paired submission");
        if (late || between || third) {
            Check(snapshots.size() == 2 && !snapshots.back().slots && !snapshots.back().stateSlots &&
                  snapshots.back().pages == (mode == "two_end" ? 13 : 14) &&
                  snapshots.back().tokens == 2047, "released capacity or double token charge");
            const auto reason = mode == "expired" ? FinishReason::TIMEOUT :
                                late || between ? FinishReason::CANCELLED : FinishReason::LENGTH;
            Check(end.reason == reason, "wrong ending request");
        }
        retiring = end.key;
        independent = plans.front();
        return std::async(std::launch::async, [&, end, plans, window] {
            try {
                Exchange(mode, world, end, plans, *window, delivered, registered, reported);
            } catch (...) {
                window->Interrupt();
                window->first->Publish();
                window->done->Publish();
                throw;
            }
            window->done->Publish();
        });
    };

    const uint32_t chunk = budget ? 2048 : 128;
    const uint32_t slots = mode == "two_end" ? 3 : 2;
    ProcessGeneration engine(std::move(backend), "host", "text", chunk, 0.9, {slots, 2048}, {},
                             prefix ? std::optional<PrefixOptions>(PrefixOptions{}) : std::nullopt);
    GenerationOptions options;
    options.maxNewTokens = between ? 2 : 1;
    const auto deadline = mode == "expired" ? Clock::now() + 500ms : Deadline::max();
    engine.Enqueue(1, "10112233445546778899aabbccddeeff", {1}, options, RequestPriority{}, deadline);
    options.maxNewTokens = stream ? 4 : prefill ? 1 : 2;
    engine.Enqueue(2, "20112233445546778899aabbccddeeff", std::vector<uint32_t>(budget ? 1920 : prefill ? 129 : 1, 2),
                   options);
    if (third) {
        options.maxNewTokens = 1;
        engine.Enqueue(3, "30112233445546778899aabbccddeeff", {3}, options);
    }
    Check(engine.ActivePages() == 0 && engine.ResidentCapacity(world - 1) == 16, "wrong startup load");
    std::vector<uint64_t> active;
    GenerationEvents events;
    events.resident = [&](uint32_t) { active.push_back(engine.ActivePages()); };
    events.budget = [&](BudgetPoint point, uint32_t, AdmissionRoom room) {
        if (point == BudgetPoint::Submit) snapshots.push_back(room);
    };
    events.wake = std::make_shared<SchedulerWake>();
    events.wait = [&](const WorkerReceipt &receipt, auto until) {
        std::unique_lock<std::mutex> lock(events.wake->mutex);
        events.wake->available.wait_until(lock, std::min(until, Clock::now() + 5s),
                                          [&] { return receipt.Ready(lock) || receipt.HasReleases(lock) || receipt.HasBatches(lock); });
        return receipt.Ready(lock);
    };
    events.rankProgress = [&](const RankBatchProgress &progress) {
        const size_t index = stream ? tokens.size() - 1 : 0;
        const auto identity = progress.rank + index * world;
        Check(progress.rank < world && progress.vocab == 32 && progress.rows.size() == 1 &&
              std::find(early.begin(), early.end(), identity) == early.end(), "duplicate early reply");
        const auto &row = progress.rows.front();
        Check(row.key == independent.key && row.start == independent.start + index && !row.skipped &&
              row.computed == row.start + independent.count, "wrong independent row");
        if (mode == "tp4" && early.empty())
            Check(progress.rank == world - 1 && !done && engine.ActivePages() == 2 && order.empty(),
                  "partial result delivered");
        early.push_back(identity);
        if (early.size() == 1) firstProgress.set_value();
    };
    events.rankDraining = [&](const RequestKey &key, size_t rank) {
        Check(key == retiring && rank < world && engine.ActivePages() &&
              std::find(draining.begin(), draining.end(), rank) == draining.end() &&
              std::find(partial.begin(), partial.end(), rank) == partial.end(), "wrong draining event");
        Check(rank || (mode != "mixed" && mode != "prefix"), "spurious pending event");
        draining.push_back(rank);
    };
    events.rankReleased = [&](const RequestKey &key, size_t rank) {
        Check(key == retiring && rank < world && !done && engine.ActivePages() &&
              std::find(partial.begin(), partial.end(), rank) == partial.end(), "wrong rank confirmation");
        if (mode == "tp4" || mode == "timeout") {
            Check(engine.ActivePages() == 2, "early budget credit");
            if (partial.empty()) Check(rank == world - 1, "changed first worker");
        }
        partial.push_back(rank);
        if (partial.size() == 1) firstRank.set_value();
    };
    events.cancelled = [&](uint32_t seq) {
        if (seq == 1) return (late && firstComputed) || cancelBetween;
        if (mode == "stream_cancel") return seq == 2 && tokens.size() == 3;
        return mode == "cancel" && seq == 2 && submitted;
    };
    events.trace = [&](uint32_t seq) { return mode == "trace" && seq == 2 && !tokens.empty(); };
    events.cleanupFailed = [&](uint32_t seq, const std::string &) {
        Check(seq == 1 && ++cleanup == 1 && engine.CleanupFailure().has_value(), "wrong cleanup owner");
    };
    auto notify = [&](char event) {
        order += event;
        if (order.size() == 1) firstDelivery.set_value();
    };
    events.token = [&](uint32_t seq, uint32_t token, const auto &) {
        Check(seq != 1 || !late, "delivered cancelled token");
        if (seq == 2) {
            tokens.push_back(token);
            if (tokens.size() == (prefill ? 1u : steps + 1)) notify('B');
        }
    };
    events.done = [&](uint32_t seq, const GenerationResult &result, const std::string &error) {
        ++done;
        if (seq == 1) {
            Check(result.tokenIds == (late ? std::vector<uint32_t>{} : std::vector<uint32_t>{7}), "wrong A output");
            Check(error.empty() == !(late || between) && result.finishReason ==
                  (mode == "expired" ? "timeout" : late || between ? "cancelled" : "length"), "wrong A outcome");
            notify('A');
        } else if (seq == 3) {
            Check(third && !order.empty() && error.empty() && result.tokenIds == std::vector<uint32_t>{7},
                  "incorrect third result");
        } else {
            Check(seq == 2 && result.tokenIds == tokens && ((mode == "cancel" || mode == "stream_cancel") ? result.finishReason == "cancelled" :
                  error.empty() && result.finishReason == "length"), "wrong B output");
        }
    };

    std::string failure;
    try {
        engine.Advance(events);
        if (between) {
            Check(!done && !submitted && tokens.size() == 1, "first round not active");
            if (mode == "expired") std::this_thread::sleep_until(deadline);
            else cancelBetween = true;
        }
        if (mode == "queued") Check(engine.NextWaiting() == 3 && done == 2, "admitted before release");
        if (skip || between || mode == "queued") engine.Advance(events);
        engine.RequireIdle();
        Check(engine.ActivePages() == 0, "activity persisted after group release");
        const uint64_t firstPages = budget ? 16 : mode == "two_end" ? 3 : 2;
        Check(active.size() >= slots && active[0] == firstPages && active[1] == firstPages,
              "inconsistent first batch load");
    } catch (const std::exception &error) {
        failure = error.what();
    }
    Check(submitted == !skip && done == (!broken ? 2 + third : int(mode == "bad_batch")) &&
          cleanup == (broken && mode != "bad_batch") && ordinary == (broken ? 0 : skip ? 2 : 1 + third), "wrong retirement");
    const std::string expectedFailure = mode == "stale" ? "invalid release progress" :
        mode == "forged" ? "unexpected independent batch reply" : mode == "timeout" ? "control timeout" :
        broken ? "invalid executor progress or usage" : "";
    Check(broken ? failure.find(expectedFailure) != std::string::npos : failure.empty(), "wrong failure");
    if (stream) {
        const auto expected = mode == "stream_bad" ? std::vector<uint32_t>{7, 8} :
                              mode == "stream_cancel" ? std::vector<uint32_t>{7, 8, 9} :
                                                        std::vector<uint32_t>{7, 8, 9, 10};
        Check(tokens == expected && snapshots.size() == steps + 1, "wrong streamed tokens or debit count");
        for (size_t i = 1; i < snapshots.size(); ++i)
            Check(!snapshots[i].slots && !snapshots[i].stateSlots && snapshots[i].tokens == 2047 &&
                  snapshots[i].pages <= 14, "borrowed pending release or reused previous token budget");
        Check(draining.size() == world - (mode == "stream_prefix") && partial.size() == (broken ? 0 : world - 1),
              "missing independent release");
        Check(broken ? (early.size() == 1 || early.size() == 2) && order.empty() :
              early.size() == steps * (world - 1) && order == (mode == "stream_late" ? "AB" : "BA"),
              "wrong streamed delivery order");
        std::cout << ",\"order\":\"" << order << "\",\"world\":" << world << ",\"rounds\":" << snapshots.size() - 1
                  << ",\"paired\":" << submitted << ",\"done\":" << done << ",\"cleanup\":" << cleanup
                  << ",\"partial\":" << partial.size() << ",\"early_workers\":" << early.size() << ",\"output\":[";
        for (size_t i = 0; i < tokens.size(); ++i) std::cout << (i ? "," : "") << tokens[i];
        std::cout << "],\"budget\":[";
        for (size_t i = 1; i < snapshots.size(); ++i)
            std::cout << (i > 1 ? "," : "") << "[" << snapshots[i].tokens << "," << snapshots[i].pages
                      << "," << snapshots[i].slots << "," << snapshots[i].stateSlots << "]";
        std::cout << "]";
        return;
    }
    const bool noRank = skip || mode == "stale" || mode == "forged";
    if (mode == "bad_batch") Check(early.empty() || early == std::vector<size_t>{1}, "invalid progress");
    else Check(early.size() == (noRank ? 0 : world - 1), "wrong number of early replies");
    const auto expectedDraining = noRank ? 0 : world - (mode == "mixed" || mode == "prefix");
    Check(draining.size() == expectedDraining, "missing in-flight notification");
    // 无效归还前若另一张卡先返回，其独立确认仍有效。
    if (mode == "bad_release") Check(partial.empty() || partial == std::vector<size_t>{1}, "accepted invalid rank");
    else Check(partial.size() == (noRank ? 0 : world - 1), "lost rank confirmation");
    const bool completeB = !broken || mode == "bad_release" || mode == "timeout";
    Check(tokens == (prefill || mode == "cancel" || !completeB ? std::vector<uint32_t>{7} :
                     std::vector<uint32_t>{7, 8}), "bad token delivery");
    if (mode == "batch_first" || mode == "tp4") Check(order == "BA", "late B");
    if (mode == "release_first" || skip) Check(order == "AB", "late A");
    std::cout << ",\"order\":\"" << order << "\",\"paired\":" << submitted << ",\"done\":" << done
              << ",\"early_workers\":" << early.size()
              << ",\"draining\":" << draining.size()
              << ",\"partial\":" << partial.size() << ",\"cleanup\":" << cleanup << ",\"tokens\":" << tokens.size() << ",\"world\":" << world;
}
} // namespace

int main(int argc, char **argv) {
    std::cout << "{\"backend\":\"process/release-batch\"";
    try {
        Check(argc == 2, "expected scenario");
        Drive(argv[1]);
        std::cout << ",\"status\":\"PASS\"}\n";
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        std::cout << ",\"status\":\"FAIL\"}\n";
        return 1;
    }
}

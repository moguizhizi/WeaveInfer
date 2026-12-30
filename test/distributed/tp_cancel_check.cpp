// 多卡普通生成的取消边界。设备路径使用正式进程组，主机路径只替代逐卡执行及收发。
#include "distributed/executor_protocol.h"
#include "distributed/process_generation.h"

#include <algorithm>
#include <chrono>
#include <future>
#include <iostream>
#include <set>
#include <stdexcept>
#include <thread>

namespace {
using namespace weaveinfer::distributed;
using Plans = std::vector<ExecutorCommand>;
using Results = std::vector<ExecutorReply>;
using Clock = AdmissionTicket::Clock;

/** 同一场景内按提交号生成不重复的固定测试 UUID。 */
std::string Id(uint32_t sequence) {
    return std::to_string(sequence) + "0112233445546778899aabbccddeeff";
}

/**
 * 主机用逐卡二进制回执经过正式汇总，再在控制线程等待时交付。
 * @param world 参与本批次的模拟卡数。
 * @param fault 非空时仅破坏已取消行的第二轮证据。
 * @param complete 模拟通信线程尚未交付的事务，由等待回调取走，生命周期覆盖会话。
 * @return 使用正式控制和批次协议的测试后端。
 */
GenerationBackend Host(size_t world, const std::string &fault, std::function<void()> &complete) {
    GenerationBackend backend;
    backend.ranks = world;
    backend.residentPageTokens = 128;
    backend.validate = [](const auto &, const auto &, uint32_t) {};
    backend.submit = [world](const ExecutorCommand &cmd, const GenerationInput &) {
        ExecutorReply reply{32};
        if (cmd.op == ExecutorOp::LoadModel) {
            reply.kvPages = 16;
            reply.rankKVPages.assign(world, 16);
            return reply;
        }
        if (cmd.op == ExecutorOp::BeginRequest) reply.usage.slots = 1;
        std::vector<protocol::Message> frames(world);
        for (size_t rank = 0; rank < world; ++rank)
            frames[rank].payload = protocol::EncodeReply(cmd, reply, rank);
        return protocol::DecodeGroupControlReply(cmd, frames, world);
    };
    backend.batch = [world, fault](const Plans &plans) {
        Results rows;
        for (const auto &cmd : plans) {
            ExecutorReply reply{32};
            reply.computed = cmd.start + cmd.count;
            reply.usage = {(reply.computed + 127) / 128, 1, 0};
            reply.token = uint32_t(cmd.key.uuid.front() >> 4) * 4 + uint32_t(cmd.step);
            rows.push_back(reply);
        }
        std::vector<protocol::Message> frames(world);
        for (size_t rank = 0; rank < world; ++rank)
            frames[rank].payload = protocol::EncodePlanReplies(plans, rows, rank);
        auto merged = protocol::DecodeGroupPlanReplies(plans, frames, world);
        for (size_t i = 0; i < plans.size(); ++i) {
            if (plans[i].step != 2 || Id(3) != RequestIdText(plans[i].key.uuid).data()) continue;
            if (fault == "missing") merged[i].rankUsage.pop_back();
            if (fault == "pages") --merged[i].rankUsage.back().pages;
        }
        return merged;
    };
    backend.batchAsync = [batch = backend.batch, &complete](const Plans &plans, auto receipt) {
        if (complete) throw std::runtime_error("prior receipt unconsumed");
        auto pending = std::make_shared<std::promise<Results>>();
        auto future = pending->get_future();
        complete = [batch, plans, receipt, pending] {
            pending->set_value(batch(plans));
            receipt->Publish();
        };
        return future;
    };
    backend.releaseAsync = [submit = backend.submit, world](const ExecutorCommand &end, auto receipt) {
        std::promise<ExecutorReply> pending;
        auto reply = submit(end, GenerationInput{}).value();
        for (size_t rank = 1; rank < world; ++rank) receipt->PublishRelease({end.key, rank, reply.vocab});
        pending.set_value(std::move(reply));
        receipt->Publish();
        return pending.get_future();
    };
    return backend;
}

/**
 * 在第二轮三行 Decode 已提交、控制线程尚未消费回执时交付取消，检查整批进度与逐行交付。
 * @param engine 已加载的正式调度会话，设备对照使用同一组进程。
 * @param world 组内卡数。只有整组核实后才允许交付任何一行。
 * @param target 要停止的请求序号，取 1、2 或 3。
 * @param fault 损坏回执时必须在第二轮任意一行输出前拒绝整批。
 * @param complete 仅主机模式提供待完成的模拟事务。
 */
void Exercise(ProcessGeneration &engine, size_t world, uint32_t target, bool fault, std::function<void()> &complete) {
    GenerationOptions options;
    options.maxNewTokens = 4;
    for (uint32_t id = 1; id <= 3; ++id)
        engine.Enqueue(id, Id(id), std::vector<uint32_t>(128, id), options);

    GenerationEvents events;
    events.wake = std::make_shared<SchedulerWake>();
    std::map<uint32_t, std::vector<uint32_t>> output;
    std::map<std::string, std::set<size_t>> partial;
    std::set<uint32_t> finished;
    std::vector<uint32_t> planned;
    bool armed = false, cancelled = false, charged = false;
    unsigned round = 0;
    events.budget = [&](BudgetPoint point, uint32_t id, AdmissionRoom) {
        if (point == BudgetPoint::Planned) planned.push_back(id);
        if (point != BudgetPoint::Submit) return;
        if (++round <= 2) {
            if (planned.size() != 3 || std::set<uint32_t>(planned.begin(), planned.end()) != std::set<uint32_t>{1, 2, 3})
                throw std::runtime_error("expected three rows");
            armed = round == 2;
        } else if (std::find(planned.begin(), planned.end(), target) != planned.end()) {
            throw std::runtime_error("rescheduled revoked row");
        }
        planned.clear();
    };
    events.wait = [&](const WorkerReceipt &receipt, auto until) {
        // 提前提交时第二轮已入队，第一次等待仍在收第一轮回执。保留撤销触发器，
        // 直到首轮对外交付完毕，再在控制线程读取第二轮结果之前送达取消。
        if (armed && !output.empty()) {
            if (engine.ActivePages() != 3 || cancelled || output.at(target).size() != 1)
                throw std::runtime_error("unexpected cancellation boundary");
            armed = false;
            cancelled = true;
            std::cout << "CANCEL " << target << " 2 3\n";
            return false;
        }
        if (complete) {
            auto publish = std::move(complete);
            complete = {};
            publish();
        }
        std::unique_lock<std::mutex> lock(events.wake->mutex);
        if (!events.wake->available.wait_until(lock, std::min(until, Clock::now() + std::chrono::seconds(300)),
                [&] { return receipt.Ready(lock) || receipt.HasReleases(lock); }))
            throw std::runtime_error("transaction timeout");
        return receipt.Ready(lock);
    };
    events.cancelled = [&](uint32_t id) { return cancelled && target == id; };
    events.resident = [&](uint32_t id) {
        if (cancelled && id == target) {
            if (charged || engine.ActivePages() != 6) throw std::runtime_error("lost cancelled page growth");
            charged = true;
            std::cout << "HELD " << target << " 6\n";
        }
    };
    events.rankReleased = [&](const RequestKey &key, size_t rank) {
        const std::string uuid = RequestIdText(key.uuid).data();
        if (rank >= world || key.generation != 1 || !partial[uuid].insert(rank).second)
            throw std::runtime_error("bad partial release");
        if (uuid == Id(target) && (!charged || engine.ActivePages() != 6))
            throw std::runtime_error("early cancellation credit");
    };
    events.token = [&](uint32_t id, uint32_t token, const auto &) {
        if (finished.count(id) || (cancelled && (fault || id == target)))
            throw std::runtime_error("late output");
        output[id].push_back(token);
    };
    events.done = [&](uint32_t id, const GenerationResult &result, const std::string &error) {
        const bool stop = id == target;
        if (fault || !charged || !finished.insert(id).second || id < 1 || id > 3 ||
            partial[Id(id)].size() != world - 1 || !result.admitted || output.at(id) != result.tokenIds ||
            result.tokenIds.size() != (stop ? 1u : 4u) || !error.empty() != stop ||
            result.finishReason != (stop ? "cancelled" : "length") || (stop && engine.ActivePages() != 4))
            throw std::runtime_error("bad final delivery");
        std::cout << "DONE " << id << ' ' << result.finishReason << ' ' << partial[Id(id)].size();
        for (auto token : result.tokenIds) std::cout << ' ' << token;
        std::cout << '\n';
    };

    try {
        for (unsigned i = 0; i < 4 && finished.size() < 3; ++i) engine.Advance(events);
    } catch (const std::runtime_error &e) {
        if (!fault || !cancelled || charged || !finished.empty() || !partial.empty() ||
            std::string(e.what()) != "invalid generation batch progress") throw;
        for (uint32_t id = 1; id <= 3; ++id)
            if (output.at(id).size() != 1) throw std::runtime_error("partial delivery after corrupt reply");
        std::cout << "ISOLATED 3\n";
        return;
    }
    if (fault || !cancelled || finished.size() != 3 || engine.RunningCount() || engine.NextWaiting() ||
        engine.ActivePages()) throw std::runtime_error("unfinished cancellation");
}

/**
 * 在首个输出已交付后分别交接隔离、取消和超时，推迟第二轮原事务的异常。
 * @param mode 同次唤醒时错误优先，较早确认的原因不可被后续故障覆盖。
 * @param world 模拟参与卡数。以正常协议完成首轮，故障轮不得发布额外输出。
 */
void FaultOrder(const std::string &mode, size_t world) {
    const bool timed = mode == "lost_timeout" || mode == "timeout_first" || mode == "lost_both";
    const bool earlier = mode == "cancel_first" || mode == "timeout_first";
    const bool recover = mode != "lost_no_restart";
    const std::string expected = earlier ? (timed ? "timeout" : "cancelled") : "error";
    bool failed = false, cancelled = false, delivered = false, expiredWaiting = false;
    size_t frames = 0, wakes = 0;
    std::vector<uint32_t> output;
    std::function<void()> complete;
    auto backend = Host(world, "none", complete);
    backend.batchAsync = [&, submit = backend.batchAsync](const Plans &plans, auto receipt) {
        if (++frames == 1) return submit(plans, receipt);
        if (frames != 2 || plans.size() != 1 || plans[0].step != 2 || complete)
            throw std::runtime_error("unexpected fault frame");
        auto pending = std::make_shared<std::promise<Results>>();
        complete = [pending, receipt] {
            pending->set_exception(std::make_exception_ptr(std::runtime_error("lost worker")));
            receipt->Publish();
        };
        return pending->get_future();
    };

    ProcessGeneration old(backend, "host", "text", 128, 0.9, {1, 512});
    GenerationOptions options;
    options.maxNewTokens = 4;
    const auto limit = timed ? Clock::now() + std::chrono::milliseconds(300) : Clock::time_point::max();
    old.Enqueue(1, Id(1), {1, 2}, options, RequestPriority{}, limit);
    GenerationEvents events;
    events.wake = std::make_shared<SchedulerWake>();
    events.groupFailed = [&] { return failed; };
    if (recover) events.noOutput = [](uint32_t) { return false; };
    events.cancelled = [&](uint32_t id) { return id == 1 && cancelled; };
    events.wait = [&](const WorkerReceipt &receipt, auto until) {
        if (frames == 2 && !wakes) {
            if (until != limit || output != std::vector<uint32_t>{5})
                throw std::runtime_error("lost prior output or deadline");
            if (timed) std::this_thread::sleep_until(limit);
            // 已交接的无资源请求仍按自身截止时间结束。
            old.Enqueue(2, Id(2), {2}, options, RequestPriority{}, Clock::now());
            failed = !earlier;
            cancelled = !timed || mode == "lost_both";
            ++wakes;
            return false;
        }
        if (frames == 2) {
            if (until != Clock::time_point::max() || !expiredWaiting || delivered || !complete)
                throw std::runtime_error("stale deadline or lost transaction");
            failed = true;
            if (wakes++ == 1) return false;
        }
        auto publish = std::move(complete);
        complete = {};
        publish();
        std::unique_lock<std::mutex> lock(events.wake->mutex);
        return receipt.Ready(lock);
    };
    events.token = [&](uint32_t, uint32_t token, const auto &) { output.push_back(token); };
    events.done = [&](uint32_t id, const GenerationResult &result, const std::string &error) {
        if (id == 2 && !expiredWaiting && !result.admitted && result.finishReason == "timeout" &&
            result.tokenIds.empty() && !error.empty()) {
            expiredWaiting = true;
            return;
        }
        if (id != 1 || delivered || failed || error.empty() || result.finishReason != expected ||
            result.tokenIds != output || result.interruptedGeneration != (earlier ? 0u : 1u) ||
            result.cleanupGeneration != (earlier ? 1u : 0u))
            throw std::runtime_error("incorrect fault handoff");
        delivered = true;
    };

    old.Advance(events);
    try {
        old.Advance(events);
        throw std::runtime_error("accepted worker failure");
    } catch (const std::runtime_error &error) {
        if (std::string(error.what()) != "lost worker") throw;
    }
    if (frames != 2 || wakes != 3 || delivered || complete || !expiredWaiting ||
        output != std::vector<uint32_t>{5} || old.Interrupted() != recover)
        throw std::runtime_error("invalid fault boundary");
    if (!recover) return;

    const auto snapshot = old.RecoveryRequests();
    if (snapshot.size() != 1 || snapshot[0].sequence != 1 || snapshot[0].generated != 1 ||
        snapshot[0].kind != (earlier ? "cleanup" : "interrupted") || snapshot[0].finishReason != expected)
        throw std::runtime_error("changed original stop reason");
    failed = false;
    ProcessGeneration next(backend, "host", "text", 128, 0.9, {1, 512});
    next.RecoverFrom(old, events);
    if (!delivered || frames != 2 || next.NextWaiting() || next.RunningCount())
        throw std::runtime_error("missing handoff or duplicate submission");
    next.Unload();
}
} // namespace

/** 主机检查可控故障，设备模式另在同一组上执行两个未取消请求的独立对照。 */
int main(int argc, char **argv) {
    try {
        if (argc != 5 && argc != 7) throw std::invalid_argument("case world target fault [worker model]");
        const auto world = size_t(std::stoul(argv[2]));
        const auto target = uint32_t(std::stoul(argv[3]));
        const std::string fault = argv[4];
        if ((world != 2 && world != 4) || target < 1 || target > 3) throw std::invalid_argument("case parameters");
        if (argc == 5 && fault == "race") {
            FaultOrder(argv[1], world);
            std::cout << "CHECKED " << argv[1] << ' ' << world << '\n';
            return 0;
        }
        if (fault != "none" && ((fault != "missing" && fault != "pages") || target != 3))
            throw std::invalid_argument("invalid host failure");
        std::function<void()> complete;
        if (argc == 7) {
            if (fault != "none") throw std::invalid_argument("device fault injection forbidden");
            ProcessGroupOptions options;
            options.workerPath = argv[5];
            for (size_t i = 0; i < world; ++i) options.devices.push_back(int(i));
            options.operationTimeoutMs = 300000;
            options.pageSize = 128;
            options.cacheTokens = 2048;
            ProcessGroup group;
            group.Start(options);
            ProcessGeneration engine(group, argv[6], "qwen3_5", 128, 0.9, {3, 512});
            Exercise(engine, world, target, false, complete);

            GenerationOptions generation;
            generation.maxNewTokens = 4;
            for (uint32_t id = 1; id <= 3; ++id) {
                if (id == target) continue;
                auto result = engine.Generate(std::vector<uint32_t>(128, id), generation, Id(id + 3), false, {}, {});
                if (result.finishReason != "length" || result.tokenIds.size() != 4)
                    throw std::runtime_error("incomplete reference");
                std::cout << "SOLO " << id;
                for (auto token : result.tokenIds) std::cout << ' ' << token;
                std::cout << '\n';
            }
            engine.Unload();
            group.Stop();
            if (group.State() != ProcessGroupState::Stopped || !group.LastError().empty())
                throw std::runtime_error("unclean shutdown");
        } else {
            ProcessGeneration engine(Host(world, fault, complete), "host", "text", 128, 0.9, {3, 512});
            Exercise(engine, world, target, fault != "none", complete);
            if (fault == "none") engine.Unload();
        }
        std::cout << "CHECKED " << argv[1] << ' ' << world << '\n';
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}

#include "distributed/executor_failure.h"
#include "distributed/executor_pending.h"
#include "distributed/prefix_participation.h"
#include "distributed/process_generation.h"
#include "distributed/process_group.h"
#include "distributed/process_sampling.h"

#include <array>
#include <chrono>
#include <iostream>
#include <set>

namespace {
using namespace weaveinfer::distributed;
using namespace weaveinfer::distributed::protocol;

/** 检查器自身的证据或参数错误不能算作预期的协议拒绝。 */
void Check(bool ok, const char *reason) {
    if (!ok) throw std::logic_error(reason);
}

/**
 * 通过正式编解码构建每卡独立的拒绝记录。只有所有参与卡确认相同操作才能保留进程组。
 * @param mode 需要破坏的单一条件，正常组按原始回执核验。
 */
void VerifyReceipts(const std::string &mode) {
    const size_t ranks = mode == "tp1" ? 1 : 4;
    ExecutorCommand cmd{ExecutorOp::BeginRequest, {{1}, 1}};
    cmd.capacity = 3;
    cmd.prompt = {2, 1};
    std::vector<Message> replies;
    for (size_t i = 0; i < ranks; ++i) {
        const BeginRejected rejected(cmd.key, mode == "slots" ? ExecutorCode::BUSY :
                                      ExecutorCode::INVALID_ARGUMENT, "initial rejection");
        replies.push_back(EncodeBeginRejection(rejected, {19, 8, uint32_t(i), cmd.op}));
    }

    auto &last = replies.back();
    if (mode == "partial") replies.pop_back();
    else if (mode == "success") last.kind = Kind::ExecutorReply;
    else if (mode == "terminal") last.kind = Kind::ExecutorFailure;
    else if (mode == "worker") last.payload.at(4) = 0;
    else if (mode == "session") ++last.session;
    else if (mode == "sequence") ++last.sequence;
    else if (mode == "uuid") last.payload.at(24) = 2;
    else if (mode == "generation") last.payload.at(40) = 2;
    else if (mode == "scope") last.payload.at(16) = 3;
    else if (mode == "changed_reason") last.payload.at(12) = 6;
    else if (mode == "transient") {
        for (auto &r : replies) r.payload.at(12) = 10;
    } else if (mode == "retry") cmd.retryPrefix = 128;
    else if (mode == "recompute") cmd.key.generation = 2;
    else if (mode == "usage") {
        ExecutorError detail{ExecutorCode::INVALID_ARGUMENT, ErrorScope::Request, "bad token", cmd.key};
        detail.usage = ResourceUsage{};
        last = EncodeExecutorFailure(detail, {19, 8, uint32_t(ranks-1), cmd.op});
        last.kind = Kind::ExecutorRejected;
    } else Check(mode == "tp1" || mode == "tp4" || mode == "slots", "unknown case");

    const bool valid = mode == "tp1" || mode == "tp4" || mode == "slots";
    try {
        auto rejection = ConfirmBeginRejection(cmd, replies, 19, 8, ranks);
        Check(valid && rejection.Confirmed(cmd.key, ranks) &&
              rejection.code == (mode == "slots" ? ExecutorCode::BUSY : ExecutorCode::INVALID_ARGUMENT),
              "unexpected rejection evidence");
        std::cout << "CONFIRMED " << rejection.confirmedRanks << '\n';
    } catch (const std::runtime_error &error) {
        Check(!valid, "valid evidence lost");
        std::cout << "ISOLATE " << error.what() << '\n';
    }
}

/**
 * 核对每代首次初始化的私有分配失败。先检查 Worker 对即时和延迟回执的处置，再独立核对协议证据。
 * @param mode 每次仅注入一个异常条件。错误的拒绝回执必须扩大隔离范围。
 */
void VerifyAllocation(const std::string &mode) {
    ExecutorCommand cmd{ExecutorOp::BeginRequest, {{1}, 1}};
    if (mode == "reentry" || mode == "old_generation") cmd.key.generation = 2;
    const size_t ranks = mode == "single" || mode == "owner" ? 1 : 4;
    const uint32_t owner = mode == "owner" ? 3 : 0;
    std::vector<Message> replies;
    for (size_t i = 0; i < ranks; ++i) {
        const bool last = i + 1 == ranks;
        const ExecutorOrigin origin{19, 8, uint32_t(owner + i), cmd.op};
        ExecutorError failure{ExecutorCode::RESOURCE_EXHAUSTED, ErrorScope::Request, "allocation failed",
                              cmd.key, std::nullopt, ResourceUsage{}};
        if (last) {
            if (mode == "pages") failure.usage->pages = 1;
            if (mode == "slots") failure.usage->slots = 1;
            if (mode == "bytes") failure.usage->bytes = 64;
            if (mode == "absent") failure.usage.reset();
            if (mode == "native") failure.nativeCode = 1;
            if (mode == "scope") failure.scope = ErrorScope::Worker;
            if (mode == "generation") ++failure.key->generation;
            if (mode == "old_generation") --failure.key->generation;
            if (mode == "uuid") ++failure.key->uuid[0];
            if (mode == "retry") cmd.retryPrefix = 128;
            if (mode == "late") failure.inputRejected = true;
        }

        sync_worker::PendingExecution pending;
        const bool delayed = last && mode == "pending";
        const bool untrusted = last && (mode == "absent" || mode == "pages" || mode == "slots" ||
            mode == "bytes" || mode == "native" || mode == "scope" || mode == "generation" || mode == "old_generation" || mode == "uuid" ||
            mode == "retry" || mode == "late" || delayed);
        Completion<BeginInfo> value([failure, wait = delayed]() mutable -> std::optional<Result<BeginInfo>> {
            if (std::exchange(wait, false)) return std::nullopt;
            return Result<BeginInfo>{failure};
        });
        try {
            pending.Start(std::move(value), [](BeginInfo) -> std::vector<uint8_t> {
                throw std::logic_error("unexpected context registration");
            }, nullptr, cmd.retryPrefix ? nullptr : &cmd.key);
            Check(delayed && pending.Pending(), "missing pending error");
            pending.Poll();
            Check(false, "accepted unconfirmed completion");
        } catch (const BeginRejected &error) {
            Check(!untrusted && error.usage && !pending.Pending() && !error.SlotsBusy(), "unproven local rejection");
            replies.push_back(EncodeBeginRejection(error, origin));
        } catch (const ExecutorFailure &) {
            Check(untrusted, "valid rejection lost");
            if (mode == "late" || delayed) {
                std::cout << "ISOLATE\n";
                return;
            }
            // 本地已拒绝降级。再构造伪造的拒绝帧验证协调器也独立拒绝。
            auto frame = EncodeExecutorFailure(failure, origin);
            frame.kind = Kind::ExecutorRejected;
            replies.push_back(std::move(frame));
        }
    }
    if (mode == "partial") replies.pop_back();
    if (mode == "success") replies.back().kind = Kind::ExecutorReply;
    if (mode == "different")
        replies.back() = EncodeBeginRejection(BeginRejected(cmd.key, ExecutorCode::BUSY, "busy"), {19, 8, 3, cmd.op});

    const bool valid = mode == "single" || mode == "group" || mode == "owner" || mode == "reentry";
    try {
        const auto confirmed = ConfirmBeginRejection(cmd, replies, 19, 8, ranks, owner);
        Check(valid && confirmed.Confirmed(cmd.key, ranks) && confirmed.usage && !confirmed.SlotsBusy() &&
              confirmed.code == ExecutorCode::RESOURCE_EXHAUSTED, "wrong confirmed allocation failure");
        std::cout << "CLEAN " << ranks << '\n';
    } catch (const std::runtime_error &) {
        Check(!valid, "lost allocation rejection");
        std::cout << "ISOLATE\n";
    }
}

/**
 * 用内存后端驱动正式调度器。拒绝 B 后 A、C 仍可使用完整预算，严禁向 B 发归还指令。
 * @param mode 直接调用、同步连续批次或带等待通知的异步连续批次。
 * @param allocation 为真时走零占用分配拒绝协议，默认模拟输入越界。
 * @param partial 模拟两张卡分别确认未分配和归还，调度器不应再次归还或重复增加额度。
 */
void Drive(const std::string &mode, bool allocation = false, bool partial = false) {
    std::set<uint8_t> held;
    std::vector<uint8_t> executed, released;
    GenerationBackend backend;
    backend.ranks = partial ? 2 : 1;
    backend.residentPageTokens = 128;
    backend.validate = [](const auto &, const auto &, uint32_t) {};
    const auto forward = [&](const ExecutorCommand &cmd) {
        const auto id = cmd.key.uuid.front();
        Check(held.count(id) && cmd.count == 1 && cmd.step == 1, "incorrect schedule");
        executed.push_back(id);
        ExecutorReply reply{32};
        reply.computed = 1;
        reply.usage = {1, 1, 0};
        reply.token = id / 16 + 7;
        if (partial) reply.rankUsage.assign(2, reply.usage);
        return reply;
    };
    backend.batch = [&](const std::vector<ExecutorCommand> &commands) {
        Check(commands.size() == 2, "unrelated requests split");
        std::vector<ExecutorReply> replies;
        for (const auto &cmd : commands) replies.push_back(forward(cmd));
        return replies;
    };
    const auto control = [&](const ExecutorCommand &cmd, const GenerationInput &) {
        ExecutorReply reply{32};
        const auto id = cmd.key.uuid.front();
        if (cmd.op == ExecutorOp::LoadModel) {
            reply.kvPages = 16;
            reply.prefill = PrefillLimits{1, 1, 1};
            auto loaded = DecodeReply(cmd, EncodeReply(cmd, reply));
            if (partial) loaded.rankKVPages.assign(2, loaded.kvPages);
            return loaded;
        }
        if (cmd.op == ExecutorOp::BeginRequest) {
            if (id == 0x20) {
                if (!allocation) throw BeginRejected(cmd.key, ExecutorCode::INVALID_ARGUMENT, "bad token", 1);
                if (partial) throw BeginRejected(cmd.key, ExecutorCode::RESOURCE_EXHAUSTED,
                                                 "allocation failed", 2, ResourceUsage{}, {1, 0});
                const auto frame = EncodeBeginRejection(BeginRejected(cmd.key, ExecutorCode::RESOURCE_EXHAUSTED,
                    "allocation failed", 0, ResourceUsage{}), {19, 8, 0, cmd.op});
                throw ConfirmBeginRejection(cmd, {frame}, 19, 8, 1);
            }
            Check(held.insert(id).second, "duplicate initialization");
            reply.usage.slots = 1;
        } else if (cmd.op == ExecutorOp::EndRequest) {
            Check(held.erase(id) == 1, "foreign release");
            released.push_back(id);
        } else if (cmd.op == ExecutorOp::ExecuteBatch) return forward(cmd);
        if (partial) reply.rankUsage.assign(2, reply.usage);
        return reply;
    };
    backend.submit = control;
    GenerationEvents events;
    bool cancel = false;
    bool notified = false;
    if (mode == "async" || mode == "cancel" || mode == "tie") {
        events.cancelled = [&](uint32_t seq) { return seq == 2 && cancel; };
        backend.beginAsync = [&](const ExecutorCommand &cmd, auto receipt) {
            std::promise<ExecutorReply> pending;
            try {
                pending.set_value(control(cmd, GenerationInput{}));
            } catch (...) {
                if (mode == "cancel" || mode == "tie") cancel = true;
                pending.set_exception(std::current_exception());
            }
            receipt->Publish();
            return pending.get_future();
        };
        events.wake = std::make_shared<SchedulerWake>();
        events.wait = [&](const WorkerReceipt &receipt, auto) {
            std::unique_lock<std::mutex> lock(events.wake->mutex);
            Check(receipt.Ready(lock), "missing completion notification");
            if (mode == "cancel" && cancel && !notified) {
                notified = true;
                return false; // 取消已先交给控制线程，下一次等待才消费拒绝。
            }
            return true;
        };
    }

    const auto id = [](uint32_t seq) { return std::to_string(seq) + "0112233445546778899aabbccddeeff"; };
    ProcessGeneration session(std::move(backend), "host", "text", 2, 0.9, {2, 2});
    GenerationOptions options;
    options.maxNewTokens = 1;
    if (mode == "direct") {
        try {
            session.Generate({5}, options, id(2), false, {}, {});
            Check(false, "unexpected successful generation");
        } catch (const BeginRejected &error) {
            Check(error.confirmedRanks == (partial ? 2u : 1u) && bool(error.usage) == allocation, "incomplete evidence");
        }
        for (uint32_t seq : {1u, 3u}) {
            const auto result = session.Generate({5}, options, id(seq), false, {}, {});
            Check(result.tokenIds == std::vector<uint32_t>{seq+7} && result.finishReason == "length",
                  "direct session not reusable");
        }
    } else {
        std::set<uint32_t> done;
        events.done = [&](uint32_t seq, const GenerationResult &result, const std::string &error) {
            Check(done.insert(seq).second, "duplicate delivery");
            Check(result.admitted == (seq != 2), "incorrect admission after initial rejection");
            if (seq == 2)
                Check(result.tokenIds.empty() &&
                      (notified ? (result.finishReason == "cancelled" && error == GenerationCancelled().what()) :
                                (result.finishReason == "error" && error == (allocation ? "allocation failed" : "bad token"))),
                      "unexpected failed row");
            else
                Check(error.empty() && result.finishReason == "length" &&
                      result.tokenIds == std::vector<uint32_t>{seq+7}, "unrelated request changed");
        };
        for (uint32_t seq : {1u, 2u, 3u}) session.Enqueue(seq, id(seq), {5}, options);
        session.Advance(events);
        Check(notified == (mode == "cancel"), "wrong cancellation timing");
        Check(done == std::set<uint32_t>{1, 2, 3} && !session.NextWaiting(), "missing delivery");
    }
    session.Unload();
    Check(held.empty() && executed == std::vector<uint8_t>{16, 48} && released == executed, "wrong ownership");
    std::cout << "PRESERVED 1 3\n";
}

/**
 * A 使用唯一可用槽位，B 首次申请时各卡明确未执行，C 不能绕过该物理限制。
 * @param mode 核对等待、恢复排队后的取消、等待应答期间取消，以及无已知占用的异常。
 */
void DriveBusy(const std::string &mode) {
    using Clock = AdmissionTicket::Clock;
    const bool untracked = mode == "untracked";
    const bool awaiting = mode == "defer_wait";
    const bool cancelled = awaiting || mode == "defer_cancel";
    bool busy = false;
    std::vector<int> attempts, executed, released;
    std::set<int> held;
    // 请求 1～3 的初次入队和最近一次出队各取两个时间界限，无需假定初始化耗时。
    std::array<Clock::time_point, 4> beforeEnqueue{}, afterEnqueue{}, candidate{}, begin{};
    GenerationBackend backend;
    backend.ranks = 1;
    backend.residentPageTokens = 128;
    backend.validate = [](const auto &, const auto &, uint32_t) {};
    const auto control = [&](const ExecutorCommand &cmd, const GenerationInput &) {
        ExecutorReply reply{32};
        const int id = cmd.key.uuid.front() / 16;
        if (cmd.op == ExecutorOp::LoadModel) {
            reply.kvPages = 16;
            reply.prefill = PrefillLimits{1, 1, 1};
            return DecodeReply(cmd, EncodeReply(cmd, reply));
        }
        if (cmd.op == ExecutorOp::BeginRequest) {
            Check(cmd.key.generation == 1 && !cmd.step, "wrong retry generation");
            begin.at(id) = Clock::now();
            attempts.push_back(id);
            if (id == 2 && !busy) {
                busy = true;
                throw BeginRejected(cmd.key, ExecutorCode::BUSY, "no slot", 1);
            }
            Check(!held.count(1) && held.insert(id).second, "attempt before release");
            reply.usage.slots = 1;
        } else if (cmd.op == ExecutorOp::EndRequest) {
            Check(held.erase(id) == 1, "released foreign slot");
            released.push_back(id);
        }
        return reply;
    };
    backend.submit = control;
    backend.batch = [&](const std::vector<ExecutorCommand> &batch) {
        std::vector<ExecutorReply> replies;
        for (const auto &cmd : batch) {
            const int id = cmd.key.uuid.front() / 16;
            Check(held.count(id) && cmd.step == cmd.start + 1 && cmd.count == 1, "wrong batch");
            executed.push_back(id);
            ExecutorReply reply{32};
            reply.computed = cmd.start + cmd.count;
            reply.usage = {1, 1, 0};
            reply.token = id + 7;
            replies.push_back(reply);
        }
        return replies;
    };

    GenerationEvents events;
    if (mode == "defer") {
        events.measureContinuation = true;
        events.budget = [&](BudgetPoint point, uint32_t seq, AdmissionRoom) {
            if (point == BudgetPoint::Candidate) candidate.at(seq) = Clock::now();
        };
    }
    bool notified = false;
    if (awaiting) {
        events.cancelled = [&](uint32_t seq) { return seq == 2 && busy; };
        backend.beginAsync = [&](const ExecutorCommand &cmd, auto receipt) {
            std::promise<ExecutorReply> promise;
            try {
                promise.set_value(control(cmd, GenerationInput{}));
            } catch (...) {
                promise.set_exception(std::current_exception());
            }
            receipt->Publish();
            return promise.get_future();
        };
        events.wake = std::make_shared<SchedulerWake>();
        events.wait = [&](const WorkerReceipt &receipt, auto) {
            std::unique_lock<std::mutex> lock(events.wake->mutex);
            Check(receipt.Ready(lock), "missing busy receipt");
            if (busy && !notified) {
                notified = true;
                return false;
            }
            return true;
        };
    }
    std::set<uint32_t> done;
    events.done = [&](uint32_t seq, const GenerationResult &result, const std::string &error) {
        Check(done.insert(seq).second, "duplicate terminal result");
        if (events.measureContinuation) {
            // 2 首次无槽，重试仍从原入队时刻累计。3 与 2 同轮准入，须计入等待 2 初始化的时间。
            using Ns = std::chrono::nanoseconds;
            const auto lower = std::chrono::duration_cast<Ns>(candidate.at(seq) - afterEnqueue.at(seq));
            const auto upper = std::chrono::duration_cast<Ns>(begin.at(seq) - beforeEnqueue.at(seq));
            const auto elapsed = result.continuation.queuedNs;
            Check(lower >= Ns::zero() && upper >= lower &&
                  elapsed >= uint64_t(lower.count()) && elapsed <= uint64_t(upper.count()),
                  "incorrect cumulative waiting time across admission or retry");
        }
        if (seq == 2 && cancelled)
            Check(result.finishReason == "cancelled" && error == GenerationCancelled().what() &&
                  !result.admitted && result.tokenIds.empty(), "changed cancellation");
        else
            Check(result.admitted && error.empty() && result.finishReason == "length" &&
                  result.tokenIds == std::vector<uint32_t>(seq == 1 ? 3 : 1, seq+7), "incorrect continuation");
    };
    ProcessGeneration session(std::move(backend), "host", "text", 2, 0.9, {2, 2});
    GenerationOptions options;
    for (uint32_t seq : {1u, 2u, 3u}) {
        if (untracked && seq == 1) continue;
        options.maxNewTokens = seq == 1 ? 3 : 1;
        beforeEnqueue.at(seq) = Clock::now();
        session.Enqueue(seq, std::to_string(seq) + "0112233445546778899aabbccddeeff", {5}, options);
        afterEnqueue.at(seq) = Clock::now();
    }
    if (untracked) {
        try {
            session.Advance(events);
            Check(false, "untracked slot not reported");
        } catch (const ExecutorFailure &e) {
            Check(e.detail.code == ExecutorCode::RESOURCE_UNKNOWN && e.detail.scope == ErrorScope::Group &&
                  attempts == std::vector<int>{2} && executed.empty() && released.empty() && done.empty(),
                  "unexpected untracked slot error");
        }
        std::cout << "UNKNOWN\n";
        return;
    }

    session.Advance(events);
    Check(session.NextWaiting() == (awaiting ? 3u : 2u) && session.RunningCount() == 1 &&
          attempts == std::vector<int>{1, 2} && executed == std::vector<int>{1}, "lost waiting position");
    if (mode == "defer_cancel") Check(session.CancelWaiting(2, &events), "missing cancellation index");
    session.Advance(events);
    Check(attempts.size() == 2 && executed == std::vector<int>{1, 1}, "busy retry loop");
    session.Advance(events);
    Check(attempts.size() == 2 && released == std::vector<int>{1}, "retried before release");
    session.Advance(events);
    const std::vector<int> expected = cancelled ? std::vector<int>{1, 3} : std::vector<int>{1, 2, 3};
    Check(done == std::set<uint32_t>{1, 2, 3} && released == expected && held.empty() &&
          !session.NextWaiting() && !session.RunningCount() && notified == awaiting, "incorrect slot ownership");
    Check(attempts == (cancelled ? std::vector<int>{1, 2, 3} : std::vector<int>{1, 2, 2, 3}),
          "incorrect readmission order");
    session.Unload();
    std::cout << "DEFERRED " << attempts.size() << '\n';
}

/**
 * 通过实际完成句柄检查求交前的请求错误。验证失败不会伪造成功、变更错误类型或重发集合通信。
 * @param mode 分别注入重入、缩短重试、延迟完成、资源错误、通信异常及提交后失败。
 */
void FailedVote(const std::string &mode) {
    const bool initial = mode == "vote_fail_initial";
    const bool later = mode == "vote_fail_delayed";
    const bool after = mode == "vote_fail_after";
    const bool device = mode == "vote_fail_native";
    const bool group = mode == "vote_fail_group";
    const bool retry = mode == "vote_fail_retry";
    const bool memory = mode == "vote_fail_memory";
    Check(initial || later || after || device || group || retry || memory || mode == "vote_fail_resume",
          "unknown failure scenario");
    const RequestKey key{{1}, initial || retry ? 1u : 2u};
    ExecutorError fault{retry ? ExecutorCode::INVALID_STATE : ExecutorCode::RESOURCE_EXHAUSTED,
                        group ? ErrorScope::Group : ErrorScope::Request, "begin failed", key,
                        std::nullopt, ResourceUsage{}};
    if (device) fault.nativeCode = 1;

    int calls = 0;
    auto intersect = [&](uint8_t *flags, size_t count) {
        Check(++calls == 1 && count == 16, "wrong participation count");
        Check(flags[0] == uint8_t(after) && std::all_of(flags + 1, flags + count, [](auto bit) { return !bit; }),
              "wrong local candidate");
    };
    PrefixParticipation vote(16);
    vote.Begin(true);
    sync_worker::PendingExecution pending;
    Completion<BeginInfo> operation([fault, wait = later]() mutable -> std::optional<Result<BeginInfo>> {
        if (std::exchange(wait, false)) return std::nullopt;
        return Result<BeginInfo>{fault};
    });
    try {
        vote.Guard([&] {
            if (memory) throw std::bad_alloc();
            if (after) {
                uint8_t flags[16] = {1};
                vote.Submit(flags, 16, intersect);
            }
            return pending.Start(std::move(operation), [](BeginInfo) -> std::vector<uint8_t> {
                throw std::logic_error("unexpected allocation");
            }, nullptr, (initial || mode == "vote_fail_resume") ? &key : nullptr);
        }, intersect);
        Check(later && pending.Pending() && !calls, "vote before completion");
        vote.Guard([&] { return pending.Poll(); }, intersect);
        Check(false, "lost failure");
    } catch (const BeginRejected &error) {
        Check((initial || mode == "vote_fail_resume") && error.key == key && error.code == fault.code, "unsafe downgrade");
    } catch (const ExecutorFailure &failure) {
        const auto &error = failure.detail;
        Check(!initial && mode != "vote_fail_resume" && !memory && error.key && *error.key == key && error.code == fault.code &&
              error.scope == fault.scope && error.nativeCode == fault.nativeCode, "changed failure");
    } catch (const std::bad_alloc &) {
        Check(memory, "unexpected host error");
    }
    Check(calls == int(!group && !device), "incorrect collective count");
    if (calls) vote.Confirm();
    std::cout << "CHECKED " << mode << '\n';
}

/**
 * 在主机上检查单次前缀协商。通信回调模拟位置求交，失败后不得再次进入。
 * @param mode 正常、拒绝、故障或跳过协商的用例名。
 */
void Vote(const std::string &mode) {
    PrefixParticipation vote(16);
    uint8_t flags[16] = {1};
    int calls = 0;
    auto intersect = [&](uint8_t *data, size_t width) {
        ++calls;
        Check(width == 16 && data, "incorrect vote shape");
        if (mode == "vote_zero" || mode == "vote_corrupt") {
            Check(std::all_of(data, data + width, [](uint8_t x) { return !x; }), "nonzero rejected vote");
            if (mode == "vote_corrupt") data[1] = 1;
        } else {
            Check(data[0] == 1, "lost local candidate");
            if (mode == "vote_failure") throw std::runtime_error("collective error");
        }
    };
    auto expect = [](auto action, const std::string &why) {
        try {
            action();
        } catch (const std::exception &error) {
            Check(why == error.what(), error.what());
            return;
        }
        Check(false, "missed invalid vote");
    };

    vote.Begin(mode != "vote_bypass");
    if (mode == "vote_missing") {
        expect([&] { vote.Confirm(); }, "missing prefix participation");
    } else if (mode == "vote_width") {
        expect([&] { vote.Submit(flags, 15, intersect); }, "unexpected prefix participation");
    } else if (mode == "vote_corrupt") {
        expect([&] { vote.Reject(intersect); }, "nonempty rejected prefix");
    } else if (mode == "vote_zero") {
        vote.Reject(intersect);
        vote.Confirm();
    } else if (mode == "vote_bypass") {
        vote.Confirm();
        PrefixParticipation local;
        local.Begin(true);
        local.Confirm();
    } else {
        if (mode == "vote_failure")
            expect([&] { vote.Submit(flags, 16, intersect); }, "collective error");
        else {
            Check(mode == "vote_hit" || mode == "vote_duplicate", "unknown vote test");
            vote.Submit(flags, 16, intersect);
            vote.Confirm();
        }
        if (mode != "vote_hit")
            expect([&] { vote.Reject(intersect); }, "unexpected prefix participation");
    }
    const bool skip = mode == "vote_missing" || mode == "vote_width" || mode == "vote_bypass";
    Check(calls == int(!skip), "wrong number of votes");
    std::cout << "CHECKED " << mode << '\n';
}

/**
 * 通过真实通信线程对接两个独立协议对端，验证非对称首次申请的定向归还。
 * @param name 场景名及实际持有槽位的卡号。
 * @param worker 只模拟控制协议的可执行文件。
 */
void Partial(const std::string &name, const std::string &worker) {
    const auto mode = name.substr(0, name.find('_'));
    const bool valid = mode == "rollok" || mode == "rollretry" || mode == "rollpending" ||
                       mode == "rollxok" || mode == "rollxresume";
    ProcessGroupOptions options;
    options.workerPath = worker;
    options.devices = {0, 1};
    options.heartbeatIntervalMs = 30000;
    options.operationTimeoutMs = 3000;
    if (mode == "rollretry") options.releaseRetry = {100, 1};
    ProcessGroup group;
    group.Start(options);

    ExecutorCommand begin{ExecutorOp::BeginRequest, {{1}, 1}};
    begin.capacity = 3;
    begin.prompt = {1};
    if (mode == "rollxresume") begin.key.generation = 2;
    if (mode.rfind("rollx", 0) == 0) {
        begin.capacity = 130;
        begin.prompt.assign(129, 1);
        begin.restoreLimit = 128;
        begin.restorePages = 1;
    }
    try {
        group.ExecuteModelAsync(begin).get();
        Check(false, "accepted partial allocation");
    } catch (const BeginRejected &error) {
        const uint8_t owner = name.back() == '1' ? 1 : 0;
        Check(valid && error.Confirmed(begin.key, 2) && error.released.size() == 2 &&
              error.released[owner] == 1 && error.released[1 - owner] == 0 &&
              std::string(error.what()) == "test" && group.State() == ProcessGroupState::Ready,
              "invalid partial allocation evidence");
    } catch (const std::runtime_error &error) {
        const std::string why = error.what();
        const std::string expected = mode == "rollbusy" ? "inconsistent process TP replies" :
            mode == "rollrank" ? "invalid executor failure source" :
            mode == "rollkey" || mode == "rollusage" ? "inconsistent initial request rejection" :
            mode == "rollxclaim" || mode == "rollxbytes" || mode == "rollxmissing" || mode == "rollxdecline" ?
                "inconsistent partial prefix allocation" :
            mode == "rollxabsent" || mode == "rollxready" || mode == "rollxsafe" ?
                "changed partial prefix capacity" :
            mode == "rollvocab" ? "inconsistent rollback receipt" :
            mode == "rollstale" ? "unmatched control reply sequence" : "invalid executor progress or usage";
        Check(!valid && why.find(expected) != std::string::npos &&
              group.State() == ProcessGroupState::Failed && group.Workers().empty(), error.what());
        std::cout << "ISOLATED " << name << '\n';
        return;
    }

    group.Ping();
    group.Stop();
    Check(group.State() == ProcessGroupState::Stopped && group.Workers().empty() &&
          group.LastError().empty(), "failed after selective release");
    std::cout << "RECOVERED " << name << '\n';
}

/**
 * 使用正式独立 GPU Worker，验证未知模型类型的终止错误或首次请求冲突后的续算。
 * @param mode 对应真实设备用例。
 * @param worker 已构建的工作进程可执行文件。
 * @param directory 本机模型目录。
 * @param ranks 顺序使用的可见设备数。
 * @param type 正式加载的模型类型。保留不传类型的稠密旧入口以覆盖原有回归。
 */
void Device(const std::string &mode, const std::string &worker, const std::string &directory, size_t ranks,
            const std::string &type) {
    ProcessGroupOptions options;
    const bool unloaded = mode == "unready";
    const bool missing = mode == "badload";
    if (!type.empty() && mode != "unregistered" && !unloaded && !missing) {
        options.startupModelType = type;
        options.startupModelDir = directory;
    }
    options.workerPath = worker;
    for (size_t i = 0; i < ranks; ++i) options.devices.push_back(int(i));
    options.operationTimeoutMs = options.shutdownTimeoutMs = 30000;
    options.pageSize = 128;
    options.cacheTokens = 2048;
    ProcessGroup group;
    group.Start(options);
    const auto workers = group.Workers();
    Check(workers.size() == ranks, "incorrect worker count");
    ExecutorCommand load{ExecutorOp::LoadModel};
    load.modelType = mode == "unregistered" ? "unregistered_qwen35_check" : (type.empty() ? "qwen3_5" : type);
    load.modelDir = directory;
    if (unloaded || missing) {
        // 专用目录为空，仅触发加载器自身的读取失败。未加载场景直接调用卸载，禁止提前创建模型。
        Check(ranks == 1, "expected one worker for startup error");
        const auto command = unloaded ? ExecutorCommand{ExecutorOp::UnloadModel} : load;
        try {
            group.ExecuteModelAsync(command).get();
            Check(false, "unexpected operation success before a valid load");
        } catch (const ExecutorFailure &error) {
            std::cerr << error.what() << '\n';
            const auto &detail = error.detail;
            Check(error.origin && error.origin->op == command.op && error.origin->rank == 0 &&
                  error.origin->session && error.origin->sequence && !detail.key && !detail.message.empty() &&
                  detail.code == (unloaded ? ExecutorCode::NOT_READY : ExecutorCode::LOAD_FAILED) &&
                  detail.scope == (unloaded ? ErrorScope::Operation : ErrorScope::Worker) &&
                  group.State() == ProcessGroupState::Failed && group.Workers().empty(), "lost executor startup failure");
        }
        std::cout << "ISOLATED " << (unloaded ? "NOT_READY" : "LOAD_FAILED") << '\n';
        return;
    }

    const bool busy = mode == "busy";
    load.requestSlots = busy ? 1 : 2;
    const bool prefix = mode == "prefix";
    load.prefillLimit = prefix ? 256 : 8;
    if (prefix) load.prefix = PrefixOptions{128, 0};
    if (mode == "unregistered") {
        Check(ranks == 1, "expected a single worker");
        try {
            group.ExecuteModelAsync(load).get();
            Check(false, "unexpected registered model");
        } catch (const ExecutorFailure &error) {
            Check(error.origin && error.origin->op == ExecutorOp::LoadModel && error.origin->rank == 0 &&
                  error.origin->session && error.origin->sequence && !error.detail.key &&
                  error.detail.code == ExecutorCode::MODEL_NOT_REGISTERED &&
                  error.detail.scope == ErrorScope::Operation && error.detail.message == load.modelType &&
                  group.State() == ProcessGroupState::Failed && group.Workers().empty(), "lost startup error");
        }
        std::cout << "ISOLATED unregistered_qwen35_check\n";
        return;
    }

    const bool guarded = mode == "guarded";
    const bool allocation = mode == "allocation" || mode == "partial" || prefix;
    Check(mode == "duplicate" || mode == "invalid" || busy || guarded || allocation, "unknown device case");
    const auto loaded = group.ExecuteModel(load);
    // 小型专家权重词表仅含 16 项。稠密模型继续沿用原输入，拒绝用例始终取实际词表边界。
    const uint32_t token = type == "qwen3_5_moe" ? 1u : 1000u;
    Check(loaded.vocab > token + 1, "unexpected vocabulary");
    ExecutorCommand seed{ExecutorOp::BeginRequest, {{4}, 1}};
    if (prefix) {
        // 独立发布一页快照，B 的健康卡必须放弃该命中，C 则必须能恢复它。
        seed.prompt.assign(129, 1000);
        seed.capacity = 132;
        seed.restoreLimit = 128;
        seed.restorePages = 1;
        Check(!group.ExecuteModel(seed).computed, "unexpected seed hit");
        ExecutorCommand publish{ExecutorOp::ExecuteBatch, seed.key};
        publish.count = 128;
        Check(group.ExecuteModel(publish).computed == 128, "missing prefix publication");
        ExecutorCommand release{ExecutorOp::EndRequest, seed.key};
        release.reason = FinishReason::CANCELLED;
        Check(group.ExecuteModel(release).HasUsageFrom(ranks), "seed release failed");
    }

    const RequestKey key{{1}, 1};
    ExecutorCommand begin{ExecutorOp::BeginRequest, key};
    begin.capacity = 3;
    begin.prompt = {token, token + 1};
    if (guarded) {
        Check(ranks > 1, "expected multiple workers");
        begin.guard.emplace();
        try {
            group.ExecuteModel({ExecutorOp::QueryState});
            Check(false, "unqualified group query accepted");
        } catch (const std::invalid_argument &error) {
            Check(std::string(error.what()) == "multi-worker query requires a target rank", "wrong query error");
        }
    }
    Check(group.ExecuteModel(begin).HasUsageFrom(ranks), "missing initial allocation");
    ExecutorCommand step{ExecutorOp::ExecuteBatch, key};
    step.count = 2;
    step.trace = true;
    step.step = 1;
    const auto first = group.ExecuteModel(step);
    Check(first.computed == 2 && first.logits.size() == loaded.vocab &&
          first.token == SampleCpuRow(first.logits, SamplingParameters{}, 0.0), "incorrect first token");

    auto invalid = prefix ? seed : begin;
    const bool duplicate = mode == "duplicate";
    if (!duplicate) {
        invalid.key.uuid[0] = 2;
        if (guarded) invalid.guard->eos = {loaded.vocab};
        else if (!busy && !allocation) invalid.prompt[0] = loaded.vocab;
    }
    try {
        group.ExecuteModelAsync(invalid).get();
        Check(false, "unexpected successful allocation");
    } catch (const BeginRejected &error) {
        Check(error.Confirmed(invalid.key, ranks) && error.code == (duplicate ? ExecutorCode::REQUEST_EXISTS :
              busy ? ExecutorCode::BUSY : allocation ? ExecutorCode::RESOURCE_EXHAUSTED :
              ExecutorCode::INVALID_ARGUMENT), "invalid rejection reason");
        if (allocation)
            Check(error.usage && !error.SlotsBusy() && std::string(error.what()) == "request descriptor allocation failed",
                  "missing verified descriptor rollback");
        if (mode == "partial" || prefix) {
            Check(error.released.size() == ranks, "missing per-rank release");
            for (size_t rank = 0; rank < ranks; ++rank)
                Check(error.released[rank] == (ranks == 2 ? rank : 1 - rank % 2), "wrong rollback rank");
        } else Check(error.released.empty(), "unexpected owner");
    }

    for (size_t i = 0; i < ranks; ++i) {
        Check(group.Workers().at(i).pid == workers[i].pid &&
              group.QueryWorker(i, {ExecutorOp::QueryState, key}).computed == 2, "original request changed");
    }
    if (allocation) {
        // A 仍持有一槽，C 必须能立即领到 B 撤回的另一槽，禁止借 A 的归还掩盖泄漏。
        auto other = prefix ? seed : begin;
        other.key.uuid[0] = 3;
        const auto admitted = group.ExecuteModel(other);
        Check(admitted.HasUsageFrom(ranks) && admitted.computed == (prefix ? 128u : 0u) &&
              admitted.usage.pages == uint64_t(prefix) && !admitted.sharedPages && admitted.usage.slots == 1,
              "lost released slot or snapshot");
        ExecutorCommand release{ExecutorOp::EndRequest, other.key};
        release.reason = FinishReason::CANCELLED;
        Check(group.ExecuteModel(release).HasUsageFrom(ranks), "unconfirmed replacement release");
        std::cout << "REUSED " << ranks << '\n';
    }
    step.phase = Phase::Decode;
    step.start = 2;
    step.count = 1;
    step.step = 2;
    const auto next = group.ExecuteModel(step);
    Check(next.computed == 3 && next.logits.size() == loaded.vocab &&
          next.token == SampleCpuRow(next.logits, SamplingParameters{}, 0.0), "incorrect continuation");
    ExecutorCommand end{ExecutorOp::EndRequest, key};
    end.reason = FinishReason::LENGTH;
    Check(group.ExecuteModel(end).HasUsageFrom(ranks), "incomplete release");
    if (busy) {
        const auto retry = group.ExecuteModel(invalid);
        Check(retry.HasUsageFrom(ranks) && !retry.computed && retry.usage.slots == 1, "slot not restored");
        step.key = invalid.key;
        step.phase = Phase::Prefill;
        step.start = 0;
        step.count = 2;
        step.step = 1;
        const auto result = group.ExecuteModel(step);
        Check(result.computed == 2 && result.logits.size() == loaded.vocab &&
              result.token == SampleCpuRow(result.logits, SamplingParameters{}, 0.0), "invalid new occupant");
        end.key = invalid.key;
        end.reason = FinishReason::CANCELLED;
        Check(group.ExecuteModel(end).HasUsageFrom(ranks), "missing retry release");
        std::cout << "READMITTED " << result.token << '\n';
    }
    Check(group.ExecuteModel({ExecutorOp::UnloadModel}).HasUsageFrom(ranks), "incomplete unload");
    group.Stop();
    Check(group.State() == ProcessGroupState::Stopped && group.Workers().empty() && group.LastError().empty(),
          "unclean shutdown");
    std::cout << "RESUMED " << ranks << ' ' << first.token << ' ' << next.token << ' ' << loaded.vocab << '\n';
}
} // namespace

/** 每次进程只检查一个场景，任何证据异常以非零状态保留。 */
int main(int argc, char **argv) {
    try {
        Check(argc == 2 || argc == 5 || argc == 6 || (argc == 3 && std::string(argv[1]).rfind("roll", 0) == 0),
              "expected case [worker [model world [type]]]");
        const std::string mode = argv[1];
        if (argc >= 5) Device(mode, argv[2], argv[3], std::stoul(argv[4]), argc == 6 ? argv[5] : "");
        else if (argc == 3) Partial(mode, argv[2]);
        else if (mode.rfind("vote_fail_", 0) == 0) FailedVote(mode);
        else if (mode.rfind("vote_", 0) == 0) Vote(mode);
        else if (mode.rfind("rollback_", 0) == 0) Drive(mode.substr(9), true, true);
        else if (mode.rfind("alloc_drive_", 0) == 0) Drive(mode.substr(12), true);
        else if (mode.rfind("alloc_", 0) == 0) VerifyAllocation(mode.substr(6));
        else if (mode == "defer" || mode == "defer_cancel" || mode == "defer_wait" || mode == "untracked")
            DriveBusy(mode);
        else if (mode == "direct" || mode == "round" || mode == "async" || mode == "cancel" ||
                 mode == "tie") Drive(mode);
        else VerifyReceipts(mode);
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}

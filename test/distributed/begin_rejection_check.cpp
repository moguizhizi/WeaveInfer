#include "distributed/executor_failure.h"
#include "distributed/process_generation.h"
#include "distributed/process_group.h"
#include "distributed/process_sampling.h"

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
        const BeginRejected rejected(cmd.key, ExecutorCode::INVALID_ARGUMENT, "bad token");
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
    } else Check(mode == "tp1" || mode == "tp4", "unknown case");

    const bool valid = mode == "tp1" || mode == "tp4";
    try {
        auto rejection = ConfirmBeginRejection(cmd, replies, 19, 8, ranks);
        Check(valid && rejection.Confirmed(cmd.key, ranks) &&
              rejection.code == ExecutorCode::INVALID_ARGUMENT, "unexpected rejection evidence");
        std::cout << "CONFIRMED " << rejection.confirmedRanks << '\n';
    } catch (const std::runtime_error &error) {
        Check(!valid, "valid evidence lost");
        std::cout << "ISOLATE " << error.what() << '\n';
    }
}

/**
 * 用内存后端驱动正式调度器。拒绝 B 后 A、C 仍可使用完整预算，严禁向 B 发归还指令。
 * @param mode 直接调用、同步连续批次或带等待通知的异步连续批次。
 */
void Drive(const std::string &mode) {
    std::set<uint8_t> held;
    std::vector<uint8_t> executed, released;
    GenerationBackend backend;
    backend.ranks = 1;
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
            return DecodeReply(cmd, EncodeReply(cmd, reply));
        }
        if (cmd.op == ExecutorOp::BeginRequest) {
            if (id == 0x20) throw BeginRejected(cmd.key, ExecutorCode::INVALID_ARGUMENT, "bad token", 1);
            Check(held.insert(id).second, "duplicate initialization");
            reply.usage.slots = 1;
        } else if (cmd.op == ExecutorOp::EndRequest) {
            Check(held.erase(id) == 1, "foreign release");
            released.push_back(id);
        } else if (cmd.op == ExecutorOp::ExecuteBatch) return forward(cmd);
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
            Check(error.confirmedRanks == 1, "incomplete evidence");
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
            if (seq == 2)
                Check(result.tokenIds.empty() &&
                      (notified ? (result.finishReason == "cancelled" && error == GenerationCancelled().what()) :
                                (result.finishReason == "error" && error == "bad token")),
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
 * 使用正式独立 GPU Worker，验证未知模型类型的终止错误或首次请求冲突后的续算。
 * @param mode 对应真实设备用例。
 * @param worker 已构建的工作进程可执行文件。
 * @param directory 本机稠密模型目录。
 * @param ranks 顺序使用的可见设备数。
 */
void Device(const std::string &mode, const std::string &worker, const std::string &directory, size_t ranks) {
    ProcessGroupOptions options;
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
    load.modelType = mode == "unregistered" ? "unregistered_qwen35_check" : "qwen3_5";
    load.modelDir = directory;
    load.requestSlots = 2;
    load.prefillLimit = 8;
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

    Check(mode == "duplicate" || mode == "invalid", "unknown device case");
    const auto loaded = group.ExecuteModel(load);
    Check(loaded.vocab > 1001, "unexpected vocabulary");
    const RequestKey key{{1}, 1};
    ExecutorCommand begin{ExecutorOp::BeginRequest, key};
    begin.capacity = 3;
    begin.prompt = {1000, 1001};
    Check(group.ExecuteModel(begin).HasUsageFrom(ranks), "missing initial allocation");
    ExecutorCommand step{ExecutorOp::ExecuteBatch, key};
    step.count = 2;
    step.trace = true;
    step.step = 1;
    const auto first = group.ExecuteModel(step);
    Check(first.computed == 2 && first.logits.size() == loaded.vocab &&
          first.token == SampleCpuRow(first.logits, SamplingParameters{}, 0.0), "incorrect first token");

    auto invalid = begin;
    const bool duplicate = mode == "duplicate";
    if (!duplicate) {
        invalid.key.uuid[0] = 2;
        invalid.prompt[0] = loaded.vocab;
    }
    try {
        group.ExecuteModelAsync(invalid).get();
        Check(false, "unexpected successful allocation");
    } catch (const BeginRejected &error) {
        Check(error.Confirmed(invalid.key, ranks) && error.code == (duplicate ? ExecutorCode::REQUEST_EXISTS :
              ExecutorCode::INVALID_ARGUMENT), "invalid rejection reason");
    }

    for (size_t i = 0; i < ranks; ++i) {
        Check(group.Workers().at(i).pid == workers[i].pid &&
              group.QueryWorker(i, {ExecutorOp::QueryState, key}).computed == 2, "original request changed");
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
        Check(argc == 2 || argc == 5, "expected case [worker model world]");
        const std::string mode = argv[1];
        if (argc == 5) Device(mode, argv[2], argv[3], std::stoul(argv[4]));
        else if (mode == "direct" || mode == "round" || mode == "async" || mode == "cancel" ||
                 mode == "tie") Drive(mode);
        else VerifyReceipts(mode);
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}

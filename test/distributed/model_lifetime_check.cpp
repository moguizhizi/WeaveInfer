#include "devices/cuda/worker_cache_release.h"
#include "distributed/executor_failure.h"
#include "distributed/process_group.h"
#include "distributed/process_sampling.h"

#include <cstdio>
#include <iostream>
#include <sys/socket.h>
#include <unistd.h>

namespace {
using namespace weaveinfer::distributed;
using namespace weaveinfer::distributed::protocol;

/** 检查器的断言不能作为模型拒绝的有效证据。 */
void Check(bool ok, const char *why) {
    if (!ok) throw std::logic_error(why);
}

/**
 * 用不同对象的地址模拟分配标识，在主机上核对卸载记录，不操作 CUDA。
 * @param mode 每项只破坏一个约束，检查错误不会被后续有效通知掩盖。
 */
void CacheLedger(const std::string &mode) {
    char keys[3]{};
    const auto id = reinterpret_cast<uintptr_t>(keys);
    weaveinfer::CacheReleaseLedger ledger(2);
    const bool good = mode == "release_ok" || mode == "release_other";
    if (mode == "release_empty") {
        Check(!ledger.Confirmed(), "empty release accepted");
    } else {
        Check(ledger.Track(keys, 32, true) && ledger.Track(keys + 1, 8, false), "registration failed");
        if (mode == "release_duplicate") Check(!ledger.Track(keys, 32, true), "duplicate registration");
        else if (mode == "release_null") Check(!ledger.Track(nullptr, 4, true), "null registration");
        else if (mode == "release_zero") Check(!ledger.Track(keys + 2, 0, false), "zero registration");
        else if (mode == "release_overflow") Check(!ledger.Track(keys + 2, UINT64_MAX, true), "overflow");
        else if (mode == "release_other") ledger.Pooled(keys + 2, 1, 24, false);
        else if (mode == "release_mode") ledger.Direct(reinterpret_cast<uintptr_t>(keys + 1), true);
        else if (mode == "release_short") ledger.Pooled(keys + 1, 2, 7, true);
        else if (mode == "release_busy") ledger.Pooled(keys + 1, 2, 8, false);
        else if (mode == "release_device") ledger.Pooled(keys + 1, 0, 16, true);
        else if (mode == "release_failed") ledger.Direct(id, false);
        else if (mode == "release_repeat") ledger.Direct(id, true);
        else if (mode == "release_repeat_pool") ledger.Pooled(keys + 1, 2, 16, true);
        else Check(mode == "release_missing" || mode == "release_ok", "unknown release case");

        ledger.Pooled(keys + 1, 2, 16, true);
        if (mode != "release_missing") ledger.Direct(id, true);
        Check(ledger.Confirmed() == good, "wrong cache release decision");
        if (good) Check(ledger.DirectBytes() == 32 && ledger.PooledBytes() == 8 &&
                        ledger.Count() == 2, "wrong cache accounting");
    }
    std::cout << (good ? "RELEASED" : "UNCONFIRMED") << '\n';
}

/** 使用真实本地连接验证线上只有控制头，再恢复本卡指令并检查目标没有额外字段。 */
void EmptyFrame() {
    int pair[2];
    Check(!socketpair(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0, pair), "socketpair failed");
    try {
        const auto limit = Clock::now() + std::chrono::seconds(2);
        auto frame = WireCommand({Kind::ExecutorCommand, 17, 9, EncodeCommand({ExecutorOp::UnloadModel})});
        Send(pair[0], frame, limit);
        auto reply = Receive(pair[1], limit);
        Validate(reply, Kind::ExecutorUnload, 17, 9);
        Check(reply.payload.empty(), "nonempty wire body");
        ExpandUnload(reply);
        Check(reply.kind == Kind::ExecutorCommand && reply.payload.size() == 4 &&
              DecodeCommand(reply.payload).op == ExecutorOp::UnloadModel, "wrong local operation");
    } catch (...) {
        close(pair[0]);
        close(pair[1]);
        throw;
    }
    close(pair[0]);
    close(pair[1]);
    std::cout << "UNLOAD 0\n";
}

/** 检查协调器是否拒绝丢弃无效参数，发送和接收两端是否都拒绝非空卸载帧。 */
void Invalid(const std::string &mode) {
    ExecutorCommand cmd{ExecutorOp::UnloadModel};
    if (mode == "target") cmd.modelType = "other";
    else if (mode == "path") cmd.modelDir = "/unused";
    else if (mode == "identity") cmd.key = {{2}, 1};
    else if (mode == "slots") cmd.requestSlots = 2;
    else if (mode == "reason") cmd.reason = FinishReason::ERROR;
    else if (mode == "prompt") cmd.prompt = {1};
    else Check(mode == "outbound" || mode == "inbound", "unknown invalid case");

    if (mode == "inbound") {
        Message raw{Kind::ExecutorUnload, 17, 9, {1}};
        try {
            ExpandUnload(raw);
        } catch (const std::runtime_error &error) {
            std::cout << "REJECT " << error.what() << '\n';
            return;
        }
    } else {
        try {
            auto body = EncodeCommand(cmd);
            if (mode == "outbound") body.push_back(0);
            WireCommand({Kind::ExecutorCommand, 17, 9, body});
        } catch (const std::invalid_argument &error) {
            std::cout << "REJECT " << error.what() << '\n';
            return;
        }
    }
    throw std::logic_error("invalid unload accepted");
}

/** 只有来自原组所有连接的同一操作拒绝才可以继续使用原实例。 */
void Busy(const std::string &mode) {
    const auto op = mode == "busy_load" ? ExecutorOp::LoadModel : ExecutorOp::UnloadModel;
    const size_t count = mode == "busy_single" ? 1 : 4;
    std::vector<Message> responses;
    for (size_t rank = 0; rank < count; ++rank)
        responses.push_back(EncodeModelBusy(ModelBusy("in use"), {17, 9, uint32_t(rank), op}));

    const bool valid = mode == "busy_single" || mode == "busy_load" || mode == "busy_unload";
    if (mode == "busy_missing") responses.pop_back();
    else if (mode == "busy_success") responses.back().kind = Kind::ExecutorReply;
    else if (mode == "busy_fatal") responses.back().kind = Kind::ExecutorFailure;
    else if (mode == "busy_stale") --responses.back().sequence;
    else if (mode == "busy_rank") responses.back().payload[4] = 0;
    else if (mode == "busy_op") responses.back().payload[8] = uint8_t(ExecutorOp::LoadModel);
    else if (mode == "busy_scope") responses.back().payload[16] = 4;
    else if (mode == "busy_code") responses.back().payload[12] = 15;
    else Check(valid, "unknown busy case");

    try {
        auto busy = ConfirmModelBusy(op, responses, 17, 9, count);
        Check(valid && busy.origin && busy.origin->op == op && busy.confirmedRanks == count &&
              busy.detail.code == ExecutorCode::BUSY && busy.detail.message == "in use", "unverified busy");
        std::cout << "BUSY " << count << '\n';
    } catch (const std::runtime_error &error) {
        Check(!valid, "valid busy lost");
        std::cout << "ISOLATE " << error.what() << '\n';
    }
}

/**
 * 两张卡必须逐条确认清理未执行。任一成功或终止回执、附带资源占用或身份错误都不允许复用原组。
 * @param mode 选择合法应答或仅破坏一张卡的一项证明。
 */
void CacheRejection(const std::string &mode) {
    const ExecutorOrigin root{17, 9, 0, ExecutorOp::ClearCache}, peer{17, 9, 1, ExecutorOp::ClearCache};
    const CacheClearRejected unsupported("prefix disabled");
    std::vector<Message> frames{EncodeClearRejection(unsupported, root), EncodeClearRejection(unsupported, peer)};
    if (mode == "clear_mixed") frames.back().kind = Kind::ExecutorReply;
    else if (mode == "clear_fatal") frames.back().kind = Kind::ExecutorFailure;
    else if (mode == "clear_missing") frames.pop_back();
    else if (mode == "clear_duplicate") frames.back() = frames.front();
    else if (mode == "clear_wrong_op")
        frames.back() = EncodeModelBusy(ModelBusy("busy"), {17, 9, 1, ExecutorOp::UnloadModel});
    else if (mode == "clear_usage") {
        auto detail = unsupported.detail;
        detail.usage = ResourceUsage{1, 0, 0};
        frames.back() = EncodeExecutorFailure(detail, peer);
        frames.back().kind = Kind::ExecutorRejected;
    } else Check(mode == "clear_valid", "unknown cache case");

    try {
        const auto error = ConfirmClearRejection(frames, 17, 9, 2);
        Check(mode == "clear_valid" && error.origin && error.confirmedRanks == 2 &&
              error.origin->op == ExecutorOp::ClearCache && error.detail.code == ExecutorCode::UNSUPPORTED,
              "wrong cache rejection");
        std::cout << "UNSUPPORTED 2\n";
    } catch (const std::runtime_error &error) {
        Check(mode != "clear_valid", "valid cache rejection lost");
        std::cout << "ISOLATE " << error.what() << '\n';
    }
}

/** 通过正式异步调用核对模型变更被拒绝，仅限当前操作，不能改写进程状态。 */
void ExpectBusy(ProcessGroup &group, const ExecutorCommand &command, size_t world) {
    try {
        group.ExecuteModelAsync(command).get();
    } catch (const ModelBusy &error) {
        Check(error.origin && error.origin->op == command.op && error.confirmedRanks == world &&
              error.detail.code == ExecutorCode::BUSY && group.State() == ProcessGroupState::Ready &&
              !error.detail.message.empty() && group.LastError().empty(), "group unusable after busy");
        return;
    }
    throw std::logic_error("unexpected model replacement");
}

/**
 * 使用同一组 Worker 完成两次加载和卸载。两次使用相同请求键，确保首轮资源和已归还记录均未残留。
 * @param worker 服务器已有 Worker 二进制。
 * @param directory 稠密模型目录，以绝对路径绑定预读任务。
 * @param world 单卡或双卡普通 TP，首轮中途尝试卸载后继续 Decode。
 */
void Exercise(const std::string &worker, const std::string &directory, size_t world) {
    Check(world == 1 || world == 2, "unsupported TP size");
    ProcessGroupOptions options;
    options.workerPath = worker;
    options.startupModelDir = directory;
    options.startupModelType = "qwen3_5";
    options.pageSize = 128;
    options.cacheTokens = 2048;
    options.operationTimeoutMs = options.shutdownTimeoutMs = 30000;
    for (size_t i = 0; i < world; ++i) options.devices.push_back(int(i));
    ProcessGroup group;
    group.Start(options);
    const auto original = group.Workers();
    Check(original.size() == world, "unexpected worker count");

    ExecutorCommand load{ExecutorOp::LoadModel};
    load.modelDir = directory;
    load.modelType = options.startupModelType;
    load.prefillLimit = 8;
    const RequestKey key{{1}, 1};
    for (int cycle = 0; cycle < 2; ++cycle) {
        const auto config = group.ExecuteModel(load);
        Check(config.vocab > 1002, "missing vocabulary");
        Check(config.rankKVPools.size() == world, "missing per-layer capacity");
        for (size_t rank = 0; rank < world; ++rank) {
            const auto common = world == 1 ? config.kvPages : config.rankKVPages.at(rank);
            Check(ValidKVPoolReport(config.rankKVPools.at(rank), common), "inconsistent reloaded KV pools");
        }
        if (!cycle) ExpectBusy(group, load, world);
        for (size_t rank = 0; rank < world; ++rank) {
            const auto idle = group.QueryWorker(rank, {ExecutorOp::QueryState});
            Check(!idle.usage.pages && !idle.usage.slots && !idle.computed, "stale allocation");
        }

        ExecutorCommand begin{ExecutorOp::BeginRequest, key};
        begin.prompt = {1000, uint32_t(1001+cycle)};
        begin.capacity = 3;
        auto start = group.ExecuteModel(begin);
        Check(start.HasUsageFrom(world) && !start.computed && start.usage.slots == 1, "stale context");
        ExecutorCommand step{ExecutorOp::ExecuteBatch, key};
        step.trace = true;
        step.count = 2;
        step.step = 1;
        for (int i = 0; i < 2; ++i) {
            const auto out = group.ExecuteModel(step);
            Check(out.HasUsageFrom(world) && out.computed == uint32_t(2+i) && out.logits.size() == config.vocab &&
                  out.token == SampleCpuRow(out.logits, SamplingParameters{}, 0.0), "bad greedy result");
            std::cout << "SAMPLE " << cycle << ' ' << step.step << ' ' << out.token << ' ' << config.vocab << '\n';
            if (!cycle && !i) ExpectBusy(group, {ExecutorOp::UnloadModel}, world);
            step.phase = Phase::Decode;
            step.start = 2;
            step.count = 1;
            step.step = 2;
        }

        ExecutorCommand end{ExecutorOp::EndRequest, key};
        end.reason = FinishReason::LENGTH;
        const auto done = group.ExecuteModel(end);
        Check(done.HasUsageFrom(world) && !done.usage.pages && !done.usage.slots, "release incomplete");

        // 仅检查器按需查询本卡实际持有量。生产卸载无需轮询 Worker。
        for (size_t rank = 0; rank < world; ++rank) {
            ExecutorCommand query{ExecutorOp::QueryState};
            query.memoryStats = true;
            const auto state = group.QueryWorker(rank, query);
            Check(state.memory && !state.usage.slots && !state.usage.pages, "missing idle storage");
            const auto &held = state.memory->storage;
            std::fprintf(stderr, "QWEN35_CACHE_HELD cycle=%d rank=%zu kv=%llu conv=%llu recurrent=%llu\n",
                         cycle, rank, static_cast<unsigned long long>(held.kvPool),
                         static_cast<unsigned long long>(held.convolution),
                         static_cast<unsigned long long>(held.recurrent));
        }
        const auto released = group.ExecuteModel({ExecutorOp::UnloadModel});
        Check(released.HasUsageFrom(world) && !released.usage.pages && !released.usage.slots &&
              !released.usage.bytes, "incomplete model unload");
        group.Ping();
        const auto current = group.Workers();
        Check(current.size() == world && group.State() == ProcessGroupState::Ready, "workers lost after unload");
        for (size_t i = 0; i < world; ++i) {
            Check(current[i].pid == original[i].pid && current[i].device == original[i].device, "worker changed");
            std::cout << "ALIVE " << cycle << ' ' << i << ' ' << current[i].pid << '\n';
        }
    }
    group.Stop();
    Check(group.Workers().empty() && group.State() == ProcessGroupState::Stopped && group.LastError().empty(),
          "unclean shutdown");
    std::cout << "STOPPED\n";
}
} // namespace

/** 选择主机协议检查或真实 Worker 运行，按单项记录退出状态。 */
int main(int argc, char **argv) {
    try {
        Check(argc == 2 || argc == 5, "expected case [worker directory world]");
        const std::string mode = argv[1];
        if (argc == 5 && mode == "device") Exercise(argv[2], argv[3], std::stoul(argv[4]));
        else if (mode.rfind("release_", 0) == 0) CacheLedger(mode);
        else if (mode == "empty") EmptyFrame();
        else if (mode.rfind("busy_", 0) == 0) Busy(mode);
        else if (mode.rfind("clear_", 0) == 0) CacheRejection(mode);
        else Invalid(mode);
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}

#include "distributed/executor_failure.h"
#include "distributed/executor_batch.h"
#include "distributed/executor_result.h"
#include "distributed/process_group.h"

#include <cstdlib>
#include <fstream>
#include <iostream>
#include <iterator>

using namespace weaveinfer::distributed;
using namespace weaveinfer::distributed::protocol;

namespace {
/** 检查器自身错误必须非零退出，不能伪装成协议正常拒绝。 */
void Check(bool ok) {
    if (!ok) throw std::logic_error("executor failure evidence mismatch");
}

/**
 * 让正式预检在混合批次尾行拒绝错误计划，再经正式协议还原原始请求键。
 * @param a 正常的首行 Prefill，先于错误行通过本卡检查。
 * @param b 原始 Decode 指令，校验失败时其代次不能被活动表中较新代次替换。
 * @param code 本例检查的公共错误编号。
 */
void CheckPreflight(const ExecutorCommand &a, const ExecutorCommand &b, uint32_t code) {
    using namespace sync_worker;
    const RequestKey newer{b.key.uuid, b.key.generation + 1};
    if (code == 6) {
        Check(BeginConflict(b.key, b.key) == ExecutorCode::REQUEST_EXISTS);
        Check(BeginConflict(newer, b.key) == ExecutorCode::GENERATION_MISMATCH);
        Check(BeginConflict(a.key, b.key) == ExecutorCode::BUSY);
        return;
    }
    if (code != 7 && code != 8 && code != 12) return;

    ActiveRequests active;
    const BeginInfo head{a.key, 1, 0, {0, 1, 0}, false, "test"};
    active.emplace(a.key.uuid, ActiveRequest{head, 0, std::nullopt, 0, 0});
    if (code != 7) {
        const BeginInfo tail{code == 8 ? newer : b.key, 2, 0, {1, 1, 0}, false, "test"};
        active.emplace(b.key.uuid, ActiveRequest{tail, b.start + 1, 7, 1, 1});
    }
    float slots[]{3, 7};
    SampleBindings previous{slots, 2, 1};
    previous.slots[0] = 1;
    try {
        (void)PrepareBatch({a, b}, active, slots, 2, 0, &previous);
        Check(false);
    } catch (const ExecutorFailure &error) {
        Check(previous.count == 1 && previous.slots.front() == 1 && !active.at(a.key.uuid).computed);
        if (code != 7) Check(active.at(b.key.uuid).computed == b.start + 1);
        const auto frame = EncodeExecutorFailure(error.detail, {17, 9, 1, ExecutorOp::ExecuteBatch});
        try {
            ValidateExecution(frame, 17, 9, 1, EncodePlans({a, b}));
            Check(false);
        } catch (const ExecutorFailure &decoded) {
            const auto &detail = decoded.detail;
            Check(uint32_t(detail.code) + 1 == code && detail.scope == ErrorScope::Request);
            Check(detail.key && *detail.key == b.key && !detail.usage && !detail.nativeCode);
        }
    }
}

/** 区分空值和已知为零的资源。对照由 Python 独立编码的报文和本地结果解包路径。 */
void CheckFailure(const ExecutorFailure &failure, const Message &frame, uint32_t code) {
    const auto &detail = failure.detail;
    Check(failure.origin && failure.origin->session == 17 && failure.origin->sequence == 9 &&
          failure.origin->rank == 1 && failure.origin->op == ExecutorOp::ExecuteBatch);
    Check(uint32_t(detail.code) + 1 == code && uint32_t(detail.scope) == (code-1)%5);
    Check(bool(detail.key) == (code != 1) && bool(detail.nativeCode) == (code % 2 == 0) &&
          bool(detail.usage) == (code % 3 == 0));
    if (detail.key) Check(*detail.key == RequestKey{{1}, 2});
    if (detail.nativeCode) Check(*detail.nativeCode == (code == 2 ? INT32_MIN : -int(code)));
    if (detail.usage) Check(detail.usage->pages == (code == 3 ? 0u : 9u) &&
                            detail.usage->slots == 0 && detail.usage->bytes == (code == 3 ? 0u : UINT64_MAX));
    Check(detail.message == (code == 1 ? "" : code == 17 ? std::string(4096-52, 'm') : "diagnostic"));

    auto copy = detail;
    if (code == 17) copy.message.append(100, 'm');
    try {
        sync_worker::Require<Done>(Result<Done>{std::move(copy)});
        Check(false);
    } catch (const ExecutorFailure &local) {
        Check(!local.origin);
        const auto encoded = EncodeExecutorFailure(local.detail, *failure.origin);
        Check(encoded.kind == frame.kind && encoded.session == frame.session && encoded.sequence == frame.sequence &&
              encoded.payload == frame.payload);
    }
}

/**
 * 在隔离的 GPU 进程组中提交与在用资源代次不符的命令。必须由正式异步调用返回原错误，
 * 再确认旧组拒绝新工作，所有子进程已回收。本项不制造设备故障或强制终止外部进程。
 * @param mode 控制请求、混排尾行、提前续算或与独立批次交错的归还。
 * @param worker 服务器已编译的正式 GPU Worker。
 * @param directory 本机模型目录。
 * @param world 本次独占的 GPU 数量，按可见设备序号建组。
 * @param type 模型注册类型。旧命令不传此参数时保持原来的 Qwen3.5 稠密加载路径。
 */
void Terminal(const std::string &mode, const char *worker, const char *directory, uint32_t world,
              const std::string &type) {
    const RequestKey a{{1}, 1}, b{{2}, 1}, conflict{{2}, 2};
    const bool deferred = mode == "deferred";
    Check((world == 1 || world == 2) &&
          (mode == "begin" || mode == "mixed" || mode == "ahead" || mode == "release" || deferred));
    // 每个检查器只启动一个独立进程组。延迟取回真实的代次错误，不篡改回执或设备状态。
    if (deferred)
        Check(setenv("WEAVEINFER_TEST_DEFER_RELEASE_UUID", RequestIdText(conflict.uuid).data(), 1) == 0);
    else
        Check(unsetenv("WEAVEINFER_TEST_DEFER_RELEASE_UUID") == 0);
    ProcessGroupOptions options;
    options.workerPath = worker;
    if (!type.empty()) {
        options.startupModelType = type;
        options.startupModelDir = directory;
    }
    options.operationTimeoutMs = 30000;
    // 本检查按首发序号逐条核对指令。大模型加载可能超过 30 秒，定时心跳也会消耗序号，
    // 因此将本组的心跳间隔设为单个用例的总时限。指令超时和子进程退出监测保持生效。
    options.heartbeatIntervalMs = 300000;
    options.pageSize = 128;
    options.cacheTokens = 2048;
    for (uint32_t i = 0; i < world; ++i) options.devices.push_back(int(i));
    ProcessGroup group;
    group.Start(options);
    const auto workers = group.Workers();
    Check(workers.size() == world);

    // CreateId、Initialize、Load、两次 Begin、一次 Prefill 占用序号 1 到 6。
    ExecutorCommand load{ExecutorOp::LoadModel};
    load.modelDir = directory;
    load.modelType = type.empty() ? "qwen3_5" : type;
    load.prefillLimit = 8;
    load.requestSlots = 2;
    const uint32_t token = type == "qwen3_5_moe" ? 1u : 1000u;
    Check(group.ExecuteModel(load).vocab > token + 2);
    ExecutorCommand begin{ExecutorOp::BeginRequest, a};
    begin.guard = ContinuationGuard{};
    begin.prompt = {token, token + 1};
    begin.capacity = 5;
    group.ExecuteModel(begin);
    begin.key = b;
    group.ExecuteModel(begin);
    ExecutorCommand prefill{ExecutorOp::ExecuteBatch, b};
    prefill.step = 1;
    prefill.count = 2;
    Check(group.ExecuteModel(prefill).computed == 2);
    prefill.key = a;
    ExecutorCommand decode{ExecutorOp::ExecuteBatch, b};
    decode.phase = Phase::Decode;
    decode.step = 2;
    decode.start = 2;
    decode.count = 1;

    const auto op = mode == "begin" ? ExecutorOp::BeginRequest :
                    (mode == "release" || deferred) ? ExecutorOp::EndRequest : ExecutorOp::ExecuteBatch;
    auto wake = std::make_shared<SchedulerWake>();
    auto release = std::make_shared<ReleaseBatchWindow>(wake);
    auto ahead = std::make_shared<BatchWindow>(wake);
    std::optional<ExecutorOrigin> origin;
    try {
        if (mode == "begin") {
            begin.key = conflict;
            group.ExecuteModelAsync(begin).get();
        } else if (mode == "mixed") {
            decode.key = conflict;
            group.ExecuteModelBatchAsync({prefill, decode}).get();
        } else if (mode == "ahead") {
            auto tail = decode;
            tail.key = conflict;
            ++tail.step;
            ++tail.start;
            Check(ahead->Offer({tail}));
            group.ExecuteWindowAsync({decode}, ahead).get();
        } else {
            ExecutorCommand end{ExecutorOp::EndRequest, conflict};
            end.reason = FinishReason::LENGTH;
            group.ExecuteReleaseBatchAsync(end, {prefill}, release).get();
        }
        throw std::runtime_error("stale generation returned success");
    } catch (const ExecutorFailure &error) {
        origin = error.origin;
        std::cerr << error.what() << '\n';
        Check(origin && origin->rank < world && origin->session && origin->op == op &&
              origin->sequence == (mode == "ahead" ? 8 : 7) && error.detail.key &&
              *error.detail.key == conflict && error.detail.scope == ErrorScope::Request &&
              error.detail.code == ExecutorCode::GENERATION_MISMATCH && !error.detail.usage);
    }
    Check(group.State() == ProcessGroupState::Failed && !group.LastError().empty() && group.Workers().empty());
    if (op == ExecutorOp::EndRequest) {
        Check(release->published == ReleaseBatchWindow::First::None);
        std::vector<bool> draining(world);
        for (const auto &ack : release->first->TakeReleases()) {
            Check(ack.key == conflict && ack.rank < world && !draining[ack.rank] &&
                  ack.stage == RankRelease::Stage::Draining && !ack.vocab);
            draining[ack.rank] = true;
        }
        Check(draining[origin->rank] == deferred);
        if (deferred) std::cout << "PENDING " << origin->rank << ' ' << origin->sequence << '\n';
    }
    if (mode == "ahead") Check(ahead->replies.size() == 1 && ahead->replies.front().computed == 3);
    try {
        group.Ping();
        throw std::logic_error("failed group accepted new work");
    } catch (const std::runtime_error &error) {
        Check(std::string(error.what()).find("group not ready") != std::string::npos);
    }
    group.StopForRebuild();
    const auto stops = group.ForcedStops();
    Check(stops.size() == world);
    for (size_t i = 0; i < world; ++i) {
        const auto &stop = stops[i];
        Check(stop.rank == workers[i].rank && stop.pid == workers[i].pid && stop.session == origin->session &&
              stop.reaped && stop.waitStatus && !stop.timedOut);
        std::cout << "REAPED " << stop.rank << ' ' << stop.pid << ' ' << stop.session << '\n';
    }
    std::cout << "TERMINAL " << mode << ' ' << origin->session << ' ' << origin->sequence << ' '
              << origin->rank << ' ' << int(origin->op) << '\n';
}
}

/** 用协议帧或正式 Worker 校验错误回执，确保只允许原始请求与代次。 */
int main(int argc, char **argv) {
    try {
        if (argc == 5 || argc == 6) {
            Terminal(argv[1], argv[2], argv[3], std::stoul(argv[4]), argc == 6 ? argv[5] : "");
            return 0;
        }
        if (argc != 3) throw std::invalid_argument("expected case and frame");
        std::ifstream source(argv[2], std::ios::binary);
        if (!source) throw std::runtime_error("missing input");
        std::vector<uint8_t> data{std::istreambuf_iterator<char>(source), std::istreambuf_iterator<char>()};
        if (source.bad() || data.size() < 16) throw std::runtime_error("invalid input");
        Message frame{Kind::ExecutorFailure, Get64(data, 0), Get64(data, 8), {data.begin()+16, data.end()}};

        ExecutorCommand a{ExecutorOp::ExecuteBatch, {{2}, 3}};
        a.phase = Phase::Prefill;
        a.count = 3;
        ExecutorCommand b{ExecutorOp::ExecuteBatch, {{1}, 2}};
        b.phase = Phase::Decode;
        b.start = 3;
        b.count = 1;
        b.step = 2;
        const auto plans = EncodePlans({a, b});
        const auto code = uint32_t(std::stoul(argv[1]));
        CheckPreflight(a, b, code);
        try {
            ValidateExecution(frame, 17, 9, 1, plans);
        } catch (const ExecutorFailure &failure) {
            Check(code > 0);
            CheckFailure(failure, frame, code);
            std::cout << "PRESERVED " << code << '\n';
            return 0;
        } catch (const std::runtime_error &error) {
            Check(code == 0);
            std::cout << "REJECTED " << error.what() << '\n';
            return 0;
        }
        throw std::runtime_error("accepted failed batch");
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}

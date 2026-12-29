// 主机专项只以 Python 对端代替 Worker。正式进程组仍负责握手、下发、收帧、隔离和子进程回收。
#include "distributed/process_group.h"
#include "distributed/executor_batch.h"
#include "distributed/executor_failure.h"

#include <cerrno>
#include <chrono>
#include <filesystem>
#include <iostream>
#include <sys/wait.h>
#include <thread>

namespace {
using namespace weaveinfer::distributed;
using namespace std::chrono_literals;
namespace fs = std::filesystem;

/** 检查器失败与正式接口报告的运行异常分开。 */
void Require(bool ok, const std::string &reason) {
    if (!ok) throw std::logic_error(reason);
}

/**
 * 通过正式错误映射及协议模拟主错误与设备清理错误的组合，不创建或破坏实际设备上下文。
 * @param name 用例名。不同原生错误码用于证明首个错误来源未被覆盖。
 */
void DeviceCheck(const std::string &name) {
    using namespace sync_worker;
    const bool nccl = name == "device_nccl" || name == "device_nccl_cleanup";
    const bool typed = nccl || name == "device_cuda" || name == "device_cuda_cleanup" || name == "device_load";
    const int cleanup = name.find("cleanup") != std::string::npos ? 719 : 0;
    const auto phase = name == "device_load" ? ExecutorCode::LOAD_FAILED : ExecutorCode::COMPUTE_FAILED;
    const auto op = name == "device_load" ? ExecutorOp::LoadModel : ExecutorOp::ExecuteBatch;
    const RequestKey key{{1}, 7};
    ExecutorError original{phase, ErrorScope::Worker, "original diagnostic"};
    if (op == ExecutorOp::ExecuteBatch) original.key = key;
    // 诊断里提到 NCCL 并不代表异常来自该库。
    if (typed) {
        const ExecutorFailure first({nccl ? ExecutorCode::COLLECTIVE_FAILED : ExecutorCode::COMPUTE_FAILED,
                                     nccl ? ErrorScope::Group : ErrorScope::Worker, "device error",
                                     std::nullopt, nccl ? 3 : 700});
        original = DeviceError(first, original);
    } else {
        original = DeviceError(std::runtime_error("NCCL text only"), original);
    }
    const auto error = IsolatedError(original, cleanup);
    const ExecutorOrigin origin{123, 3, 1, op};
    const auto frame = protocol::EncodeExecutorFailure(error, origin);
    const auto decoded = protocol::DecodeExecutorFailure(frame, 123, 3, 1);
    const auto &detail = decoded.detail;
    const auto expected = nccl ? ExecutorCode::COLLECTIVE_FAILED :
                          cleanup ? ExecutorCode::RESOURCE_UNKNOWN : phase;
    Require(detail.code == expected && detail.scope == (nccl ? ErrorScope::Group : ErrorScope::Worker) &&
            detail.message == original.message && detail.key == original.key && !detail.inputRejected &&
            !detail.usage && decoded.origin && decoded.origin->op == op, "lost device isolation evidence");
    if (op == ExecutorOp::ExecuteBatch) {
        ExecutorCommand plan{op, key};
        Require(protocol::FailureMatches(decoded, plan), "lost failed request");
        ++plan.key.generation;
        Require(!protocol::FailureMatches(decoded, plan), "accepted wrong generation");
    }
    std::cout << "CHECKED " << name << ' ' << int(detail.code) + 1 << ' '
              << detail.nativeCode.value_or(-1) << '\n';
}

/**
 * 用生产完成入口注入本地通信检查结果，覆盖无采样、正常采样以及非法分数已广播的情况。
 * @param name 本轮批次模式，故障必须在回填活动表或报告局部采样错误前传播。
 */
void CompletionCheck(const std::string &name) {
    using namespace sync_worker;
    const bool sampled = name != "check_prefill" && name != "check_prefill_error";
    const bool nonfinite = name == "check_invalid" || name == "check_invalid_error";
    const int failAt = name == "check_prefill_error" || name == "check_forward_error" ? 1 :
                       name == "check_sample_error" || name == "check_invalid_error" ? 2 : 0;
    ActiveRequests active;
    BatchReport report;
    std::vector<ExecutorCommand> plans;
    std::optional<LogitsView> scores;
    if (sampled) {
        scores.emplace();
        scores->stride = scores->vocabCount = 4;
        auto buffer = std::make_shared<std::array<float, 8>>();
        scores->buffer = {std::shared_ptr<const void>(buffer, buffer->data()), sizeof(*buffer), {}};
    }
    for (uint32_t id = 1; id <= 2; ++id) {
        const RequestKey key{{uint8_t(id)}, 7};
        const BeginInfo begin{key, id, 0, {0, 1, 0}, false, "test"};
        active.emplace(key.uuid, ActiveRequest{begin, 0, {}, 0, id - 1});
        ExecutorCommand plan{ExecutorOp::ExecuteBatch, key};
        plan.count = 2;
        ItemProgress progress{0, 2, {1, 0, 0}, {}, std::nullopt};
        if (sampled) {
            plan.step = 1;
            progress.logitsRow = id - 1;
            scores->rows.push_back({key, 1});
        }
        plans.push_back(plan);
        report.items.emplace_back(key, progress);
    }

    float slots[2]{};
    const auto submitted = PrepareBatch(plans, active, slots, 2);
    int checks = 0;
    size_t samples = 0;
    auto confirm = [&] {
        for (const auto &entry : active)
            Require(!entry.second.computed && !entry.second.accepted && !entry.second.begin.usage.pages &&
                    !entry.second.sample && !entry.second.outputInvalid, "progress before confirmation");
        Require(samples == (checks ? 2u : 0u), "confirmation in wrong phase");
        if (++checks == failAt)
            throw ExecutorFailure({ExecutorCode::COLLECTIVE_FAILED, ErrorScope::Group, "mock NCCL",
                                   std::nullopt, 3});
    };
    try {
        auto result = FinishBatch(active, submitted, std::move(report), scores, VocabularyShard::Plan(8, 0, 2),
            [&](size_t i, size_t row, ExecutorReply &) -> uint32_t {
                Require(i == samples && i == row && checks == 1, "unconfirmed sample");
                ++samples;
                if (i && nonfinite) throw NonfiniteLogits();
                return 5 + uint32_t(i);
            }, true, confirm);
        Require(!failAt && result.size() == 2 && checks == (sampled ? 2 : 1), "missing confirmation");
        for (size_t i = 0; i < result.size(); ++i) {
            const auto &req = active.at(plans[i].key.uuid);
            Require(req.computed == 2 && req.begin.usage.pages == 1 && req.outputInvalid == nonfinite &&
                    result[i].failedSample == (nonfinite ? 2u : 0u), "bad local progress");
            if (!sampled || nonfinite) Require(!req.sample && !req.accepted, "unexpected sample");
            else Require(req.sample == 5 + i && req.accepted == 1, "wrong confirmed sample");
        }
    } catch (const ExecutorFailure &error) {
        Require(failAt && checks == failAt && error.detail.nativeCode == 3 &&
                error.detail.code == ExecutorCode::COLLECTIVE_FAILED && error.detail.scope == ErrorScope::Group,
                "missing group failure");
        for (const auto &entry : active)
            Require(!entry.second.computed && !entry.second.sample && !entry.second.accepted &&
                    !entry.second.outputInvalid && !entry.second.begin.usage.pages, "committed failed result");
    }
    std::cout << "CHECKED " << name << ' ' << checks << ' ' << samples << '\n';
}

/** 在一张卡已经回复时排队第二批，故障后不能交付第一批或下发第二批。 */
void Exercise(const fs::path &root, const std::string &name) {
    const auto mode = name.substr(0, name.find('_'));
    const uint32_t target = name.back() == '1' ? 1 : 0;
    const bool diagnostic = mode == "query" || mode == "split";
    const bool healthy = mode == "ok" || diagnostic;
    ProcessGroupOptions options;
    options.workerPath = (root / "worker").string();
    options.devices = {0, 1};
    options.heartbeatIntervalMs = 30000;
    options.startupTimeoutMs = 10000;
    ProcessGroup group;
    group.Start(options);
    auto workers = group.Workers();
    Require(workers.size() == 2, "incomplete group");
    auto wake = std::make_shared<SchedulerWake>();
    auto failure = std::make_shared<WorkerReceipt>(wake);
    group.WatchFailure(failure);

    std::vector<ExecutorCommand> plans;
    for (uint32_t id = 1; id <= 2; ++id) {
        ExecutorCommand cmd{ExecutorOp::ExecuteBatch, {{uint8_t(id)}, 7}};
        cmd.count = 1;
        cmd.step = 1;
        plans.push_back(cmd);
    }
    auto first = group.ExecuteModelBatchAsync(plans);
    const auto deadline = std::chrono::steady_clock::now() + 5s;
    while (!fs::exists(root / "sent") || !fs::exists(root / "blocked")) {
        Require(std::chrono::steady_clock::now() < deadline, "peer setup timed out");
        std::this_thread::sleep_for(2ms);
    }
    Require(first.wait_for(0s) == std::future_status::timeout, "published incomplete reply");

    if (healthy) {
        auto receipt = std::make_shared<WorkerReceipt>(wake);
        std::future<ExecutorReply> query;
        const size_t fast = 1 - target;
        if (diagnostic) {
            query = group.QueryWorkerAsync(fast, ExecutorCommand{ExecutorOp::QueryState}, receipt);
            if (mode == "split") {
                while (!fs::exists(root / "partial_query")) {
                    Require(std::chrono::steady_clock::now() < deadline, "query blocked by slow peer");
                    std::this_thread::sleep_for(2ms);
                }
            } else {
                Require(query.wait_until(deadline) == std::future_status::ready, "late diagnostic");
            }
            Require(first.wait_for(0s) == std::future_status::timeout, "early group result");
        }

        Require(fs::create_directory(root / "release"), "stale gate");
        Require(first.wait_until(deadline) == std::future_status::ready, "query held batch");
        const auto rows = first.get();
        Require(rows.size() == 2 && rows[0].token == 5 && rows[1].token == 6 &&
                rows[0].HasUsageFrom(2) && rows[1].HasUsageFrom(2), "wrong healthy results");
        if (mode == "split") {
            Require(query.wait_for(0s) == std::future_status::timeout, "published partial query");
            Require(fs::create_directory(root / "finish_query"), "stale query gate");
        }
        if (diagnostic) {
            std::unique_lock<std::mutex> lock(wake->mutex);
            Require(wake->available.wait_until(lock, deadline, [&] { return receipt->Ready(lock); }),
                    "no query notification");
            lock.unlock();
            const auto snapshot = query.get();
            Require(snapshot.vocab == 8 && snapshot.usage.pages == 2 && snapshot.usage.slots == 2 &&
                    snapshot.usage.bytes == 128 + fast, "wrong worker snapshot");
        }
        group.Stop();
        Require(group.LastError().empty() && group.ForcedStops().empty(), "healthy shutdown failed");
    } else {
        for (auto &plan : plans) plan.key.uuid.front() += 2;
        auto queued = group.ExecuteModelBatchAsync(plans);
        Require(fs::create_directory(root / "release"), "stale gate");
        std::string reason;
        try {
            first.get();
            Require(false, "published partial generation");
        } catch (const BatchSamplingFailure &) {
            Require(false, "accepted unconfirmed batch failure");
        } catch (const ExecutorFailure &error) {
            const bool nccl = mode == "nccl";
            Require((nccl || mode == "cuda") && error.origin && error.origin->rank == target &&
                    error.origin->sequence == 3 && error.origin->op == ExecutorOp::ExecuteBatch &&
                    error.detail.code == (nccl ? ExecutorCode::COLLECTIVE_FAILED : ExecutorCode::COMPUTE_FAILED) &&
                    error.detail.scope == (nccl ? ErrorScope::Group : ErrorScope::Worker) &&
                    error.detail.nativeCode == (nccl ? 3 : 700), "lost terminal failure identity");
            reason = error.what();
        } catch (const std::runtime_error &error) {
            reason = error.what();
            Require(mode != "cuda" && mode != "nccl", "lost structured device error");
            if (mode == "stale") Require(reason.find("session/sequence mismatch") != std::string::npos, reason);
            if (mode == "exit" || mode == "short") {
                const auto prefix = "rank " + std::to_string(target) + " exited during process TP control; pid=" +
                                    std::to_string(workers.at(target).pid) + "; sequence=3; exit_code=23";
                Require(reason.rfind(prefix, 0) == 0, "missing original exit evidence: " + reason);
            }
            if (mode == "mixed")
                Require(reason == (target ? "batch reply count mismatch" : "invalid failed batch origin"),
                        "missing inconsistent frame failure: " + reason);
        }
        Require(!reason.empty() && reason.find("timeout") == std::string::npos &&
                group.State() == ProcessGroupState::Failed && group.LastError() == reason, "missing group failure");
        {
            std::unique_lock<std::mutex> lock(wake->mutex);
            Require(failure->Ready(lock), "missing scheduler notification");
        }
        try {
            queued.get();
            Require(false, "queued batch executed");
        } catch (const std::runtime_error &error) {
            Require(std::string(error.what()) == "process TP group closed before dispatch", "queued work sent");
        }
        try {
            group.ExecuteModelBatchAsync(plans);
            Require(false, "failed group accepted new work");
        } catch (const std::runtime_error &error) {
            Require(std::string(error.what()).find("group not ready") != std::string::npos, "wrong refusal");
        }
        Require(group.Workers().empty() && !fs::exists(root / "unexpected_dispatch"), "old workers still active");
        group.StopForRebuild();
        const auto stops = group.ForcedStops();
        Require(stops.size() == 2 && stops.front().session, "missing old group identity");
        for (size_t i = 0; i < stops.size(); ++i) {
            const auto &stop = stops[i];
            Require(stop.rank == workers[i].rank && stop.device == workers[i].device &&
                    stop.pid == workers[i].pid && stop.session == stops.front().session &&
                    stop.reaped && !stop.timedOut && stop.waitStatus, "incomplete worker stop evidence");
            if (i == target && (mode == "exit" || mode == "short"))
                Require(WIFEXITED(*stop.waitStatus) && WEXITSTATUS(*stop.waitStatus) == 23,
                        "lost original exit code");
        }
        std::cerr << reason << '\n';
    }

    Require(group.State() == ProcessGroupState::Stopped && group.Workers().empty(), "unclean shutdown");
    for (const auto &worker : workers) {
        int status{};
        Require(waitpid(worker.pid, &status, WNOHANG) == -1 && errno == ECHILD, "worker not reaped");
    }
    std::cout << "CHECKED " << name << ' ' << workers[0].pid << ' ' << workers[1].pid << '\n';
}
} // namespace

/** 在独立目录启动一组模拟对端。测试中不加载模型或创建 CUDA 上下文。 */
int main(int argc, char **argv) {
    try {
        Require(argc == 3 && *argv[2], "expected directory and case");
        if (std::string(argv[2]).rfind("device_", 0) == 0) DeviceCheck(argv[2]);
        else if (std::string(argv[2]).rfind("check_", 0) == 0) CompletionCheck(argv[2]);
        else Exercise(argv[1], argv[2]);
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}

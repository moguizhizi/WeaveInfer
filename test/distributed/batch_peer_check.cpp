// 主机专项只以 Python 对端代替 Worker。正式进程组仍负责握手、下发、收帧、隔离和子进程回收。
#include "distributed/process_group.h"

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

/** 在一张卡已经回复时排队第二批，故障后不能交付第一批或下发第二批。 */
void Exercise(const fs::path &root, const std::string &name) {
    const auto mode = name.substr(0, name.find('_'));
    const uint32_t target = name.back() == '1' ? 1 : 0;
    const bool healthy = mode == "ok";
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
        Require(fs::create_directory(root / "release"), "stale gate");
        const auto rows = first.get();
        Require(rows.size() == 2 && rows[0].token == 5 && rows[1].token == 6 &&
                rows[0].HasUsageFrom(2) && rows[1].HasUsageFrom(2), "wrong healthy results");
        group.Stop();
        Require(group.LastError().empty(), "healthy shutdown failed");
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
        Exercise(argv[1], argv[2]);
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}

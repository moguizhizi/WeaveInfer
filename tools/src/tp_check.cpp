#include "distributed/process_group.h"
#include "distributed/worker_recovery.h"
#include "json11.hpp"
#include "tp_graph_report.h"
#include "tp_generation_queue.h"
#include "tp_budget_check.h"
#include "tp_preemption_check.h"
#include "tp_ahead_check.h"
#include "../../src/distributed/executor_protocol.h"

#include <algorithm>
#include <chrono>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <dirent.h>
#include <exception>
#include <filesystem>
#include <future>
#include <iostream>
#include <set>
#include <signal.h>
#include <sstream>
#include <stdexcept>
#include <sys/socket.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>

using namespace weaveinfer::distributed;

namespace {
void Require(bool condition, const std::string &reason) {
    if (!condition) {
        throw std::runtime_error(reason);
    }
}

int ParseInt(const std::string &text) {
    Require(!text.empty() && text.find_first_not_of("0123456789") == std::string::npos,
            "expected a nonnegative integer: " + text);
    return std::stoi(text);
}

/**
 * 通过公开控制接口验证等待其他 rank 时的退出唤醒、诊断和正常关闭。
 *
 * 专用 Python worker 通过文件屏障决定退出顺序，避免用随机睡眠猜测执行阶段。
 * 返回耗时包含故障发现和整组回收，不将其标记为纯检测延迟或推理性能。
 * @param options 必须使用 controlOnly 和两个逻辑设备，不初始化 CUDA。
 * @param caseName watch_ 前缀的故障夹具场景。
 * @param report 记录任务截止时间、错误原因、返回耗时及实际回收状态。
 */
void RunWatchCase(ProcessGroupOptions options, const std::string &caseName, json11::Json::object &report) {
    Require(options.controlOnly && options.devices.size() == 2, "watch cases require control-only TP=2");
    const std::string mode = caseName.substr(6);
    const bool startup = mode.rfind("startup_", 0) == 0, stall = mode == "stall";
    const bool shutdown = mode.rfind("shutdown_", 0) == 0;
    options.startupTimeoutMs = 30000;
    options.operationTimeoutMs = stall ? 1000 : 30000;
    options.shutdownTimeoutMs = 1000;
    // 禁止空闲心跳抢先发 Ping；退出监听始终有效，协议故障由夹具收到命令后触发。
    options.heartbeatIntervalMs = 60000;
    report["operation_timeout_ms"] = startup ? options.startupTimeoutMs : options.operationTimeoutMs;
    report["shape"] = "control-only TP=2; protocol fixture; no tensor output";

    ProcessGroup group;
    auto started = std::chrono::steady_clock::now();
    bool rejected = false;
    bool startupComplete = false;
    try {
        group.Start(options);
        startupComplete = true;
        started = std::chrono::steady_clock::now();
        group.Ping();
    } catch (const std::exception &e) {
        rejected = true;
        report["observed_error"] = e.what();
    }
    double elapsed = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
    report["failure_return_ms"] = elapsed;
    report["failure_phase"] = startupComplete ? "ping" : "startup";
    Require(startupComplete != startup, "failure occurred outside the intended phase");

    if (shutdown) {
        Require(!rejected, "normal fixture failed before shutdown: " + group.LastError());
        group.Stop();
        if (mode != "shutdown_order") {
            const auto error = group.LastError();
            report["observed_error"] = error;
            Require(error.rfind("rank 1", 0) == 0 && error.find("timeout") == std::string::npos,
                    "peer shutdown error lost behind partial Bye: " + error);
            Require(group.State() == ProcessGroupState::Stopped && group.Workers().empty(), "shutdown leaked workers");
            group.Stop();
            Require(group.LastError() == error, "second Stop lost the original error");
            report["workers_reaped"] = true;
            return;
        }
        Require(group.LastError().empty(), "normal peer exit was treated as a crash: " + group.LastError());
        group.Stop();
        // 验证上下文未持有上一次启动的失效句柄。
        group.Start(options);
        group.Ping();
        group.Stop();
        Require(group.LastError().empty(), "restart shutdown failed: " + group.LastError());
    } else {
        Require(rejected && group.State() == ProcessGroupState::Failed, "watch case did not fail the group");
        const std::string error = group.LastError();
        if (stall) {
            Require(error.find("timeout") != std::string::npos && elapsed >= 900,
                    "live stalled worker did not follow the original deadline: " + error);
        } else {
            int rank = (mode == "current_error_exit" || mode == "reply_then_exit") ? 0 : 1;
            report["fault_rank"] = rank;
            Require(error.rfind("rank " + std::to_string(rank), 0) == 0,
                    "reported waiting rank instead of failed rank: " + error);
            Require(error.find("timeout") == std::string::npos, "worker exit fell through to timeout: " + error);
            if (mode == "nonzero_exit" || mode == "startup_nonzero_exit" ||
                mode == "signal_exit" || mode == "startup_signal_exit") {
                const bool signaled = mode.find("signal_exit") != std::string::npos;
                Require(error.find(signaled ? "; signal=9; core_dumped=0" : "; exit_code=23") != std::string::npos,
                        "lost original worker exit status: " + error);
                Require(error.find("; pid=") != std::string::npos &&
                        error.find("; sequence=" + std::to_string(startup ? 0 : 2)) != std::string::npos,
                        "lost worker identity or transaction: " + error);
            }
            if (mode == "out_of_order_error") {
                Require(error.find("independent worker error") != std::string::npos,
                        "complete error blocked by another worker's partial frame: " + error);
            }
            if (mode == "buffered_error_exit" || mode == "current_error_exit") {
                Require(error.find("injected worker failure before exit") != std::string::npos,
                        "lost complete worker error: " + error);
            }
            if (mode == "stale_error_exit" || mode == "partial_error_exit") {
                Require(error.find("injected worker failure") == std::string::npos,
                        "accepted stale or incomplete diagnostic: " + error);
            }
        }
        Require(elapsed < 5000, "failure response waited too long (includes cleanup)");
        Require(group.Workers().empty(), "failed group left unreaped workers");
        bool commandRejected = false;
        try { group.Ping(); } catch (const std::exception &) { commandRejected = true; }
        Require(commandRejected, "failed group accepted another command");
        auto stopping = std::chrono::steady_clock::now();
        group.Stop();
        report["stop_return_ms"] = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - stopping).count();
        Require(report["stop_return_ms"].number_value() < 5000, "failed monitor did not wake for Stop");
        group.Stop();
        Require(group.LastError() == error, "cleanup overwrote the original failure");
    }
    Require(group.State() == ProcessGroupState::Stopped && group.Workers().empty(), "watch case leaked workers");
    report["workers_reaped"] = true;
}

/**
 * 统计协调器的打开句柄，检查重复启停是否遗留监控管道或 pidfd 副本。
 * @return 当前 /proc/self/fd 条目数；目录打开失败时抛出异常。
 */
int OpenFdCount() {
    DIR *directory = opendir("/proc/self/fd");
    Require(directory != nullptr, "cannot inspect coordinator file descriptors");
    int count = 0;
    while (auto *entry = readdir(directory)) {
        if (entry->d_name[0] != '.') {
            ++count;
        }
    }
    closedir(directory);
    return count;
}

/**
 * 验证 worker 的退出状态已被协调器回收，而不仅是从内部列表移除。
 * @param workers 故障或关闭前从公开接口取得的 worker 身份。
 */
void RequireReaped(const std::vector<ProcessWorkerInfo> &workers) {
    for (const auto &worker : workers) {
        int status = 0;
        errno = 0;
        auto result = waitpid(worker.pid, &status, WNOHANG);
        Require(result == -1 && errno == ECHILD, "worker is still alive or was not reaped");
    }
}

/**
 * 使用稳定的进程句柄注入故障，避免停止竞态中裸 PID 被复用。
 * @param worker 仍由当前测试进程组管理的 worker。
 * @param signal 要发送的 SIGKILL 或 SIGSTOP。
 */
void SignalWorker(const ProcessWorkerInfo &worker, int signal) {
    int fd = static_cast<int>(syscall(SYS_pidfd_open, worker.pid, 0));
    Require(fd >= 0, "cannot open fault-injection pidfd");
    int result = static_cast<int>(syscall(SYS_pidfd_send_signal, fd, signal, nullptr, 0));
    close(fd);
    Require(result == 0, "cannot inject worker signal");
}

/**
 * 通过正式接口验证控制通信；CUDA 场景同时验证真实 FP32 SUM 输出。
 * @param group 已就绪的进程组。
 * @param options 本次启动配置，决定是否验证 GPU 数值。
 * @param report 保存最近一次求和输出、误差及实际 worker 元数据。
 */
void CheckMonitorWork(ProcessGroup &group, const ProcessGroupOptions &options, json11::Json::object &report) {
    group.Ping();
    json11::Json::array identities;
    for (const auto &worker : group.Workers()) {
        identities.push_back(json11::Json::object{{"rank", worker.rank}, {"pid", worker.pid},
            {"device", worker.device}, {"gpu", worker.deviceName},
            {"cuda_runtime_version", worker.cudaRuntimeVersion}, {"nccl_version", worker.ncclVersion}});
    }
    report["workers"] = identities;
    if (options.controlOnly) {
        return;
    }

    auto values = group.CheckAllReduce();
    double expected = double(options.devices.size()) * (options.devices.size() + 1) / 2;
    double maximum = 0, sum = 0;
    int failed = 0;
    json11::Json::array actual;
    for (float value : values) {
        actual.push_back(double(value));
        double error = std::isfinite(value) ? std::abs(value - expected) : expected + 1;
        maximum = std::max(maximum, error);
        sum += error;
        failed += error != 0;
    }
    report["actual"] = actual;
    report["expected"] = expected;
    report["max_abs_error"] = maximum;
    report["mean_abs_error"] = values.empty() ? 0 : sum / values.size();
    report["failed_elements"] = failed;
    Require(values.size() == options.devices.size() && failed == 0, "monitor lifecycle SUM output mismatch");

    auto states = group.Qwen3Requests();
    Require(states.size() == options.devices.size(), "missing AllReduce path diagnostics");
    for (const auto &state : states) {
        const auto &info = state.allReduce;
        Require(options.customAllReduce ? (info.active && info.customCalls > 0 && info.ncclCalls == 0) :
                                         (!info.enabled && info.ncclCalls > 0 && info.customCalls == 0),
                "monitor lifecycle used unexpected AllReduce path");
    }
    report["custom_calls"] = static_cast<long long>(states.front().allReduce.customCalls);
    report["nccl_calls"] = static_cast<long long>(states.front().allReduce.ncclCalls);
}

void CheckIdleFailure(ProcessGroup &group, const ProcessWorkerInfo &victim, int signal, json11::Json::object &report);

/**
 * 验证空闲退出唤醒、心跳及停止/重启生命周期，避免只验证操作中的退出监听。
 *
 * 退出与停止场景使用 60 秒心跳和 5 秒完成上限，旧的定时检查不能通过。
 * 耗时包含调度、整组清理及回收，仅用于功能断言，不代表纯检测延迟或性能结果。
 * @param options 正式 worker 配置；夹具场景仅允许 controlOnly TP=2。
 * @param caseName monitor_ 前缀的场景名。
 * @param report 保存配置、实际诊断、生命周期耗时和数值验证结果。
 */
void RunMonitorCase(ProcessGroupOptions options, const std::string &caseName, json11::Json::object &report) {
    using Clock = std::chrono::steady_clock;
    const std::string mode = caseName.substr(8);
    const bool heartbeat = mode == "heartbeat_timeout" || mode == "heartbeat_healthy" || mode == "stop_heartbeat";
    const bool fixture = mode == "heartbeat_healthy" || mode == "stop_heartbeat";
    Require(mode == "idle_exit_first" || mode == "idle_exit_last" || mode == "heartbeat_timeout" ||
            mode == "stop_restart" || mode == "destructor" || mode == "group_isolation" || fixture,
            "unknown monitor case: " + mode);
    Require(!fixture || (options.controlOnly && options.devices.size() == 2), "monitor fixture requires control-only TP=2");
    options.heartbeatIntervalMs = heartbeat ? 100 : 60000;
    options.operationTimeoutMs = heartbeat ? 1000 : 30000;
    options.shutdownTimeoutMs = 3000;
    report["heartbeat_interval_ms"] = options.heartbeatIntervalMs;
    report["operation_timeout_ms"] = options.operationTimeoutMs;
    report["shape"] = options.controlOnly ? "process lifecycle; no tensor output" : "one FP32 scalar per rank";
    const int baselineFds = OpenFdCount();

    if (mode == "destructor") {
        std::vector<ProcessWorkerInfo> workers;
        auto stopping = Clock::now();
        {
            ProcessGroup scoped;
            scoped.Start(options);
            CheckMonitorWork(scoped, options, report);
            workers = scoped.Workers();
            // 留出后台线程进入空闲等待的调度机会，耗时断言从真正开始析构时计算。
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
            stopping = Clock::now();
        }
        report["stop_return_ms"] = std::chrono::duration<double, std::milli>(Clock::now() - stopping).count();
        Require(report["stop_return_ms"].number_value() < 5000, "destructor waited for long heartbeat");
        RequireReaped(workers);
    } else {
        ProcessGroup group;
        group.Start(options);
        if (!fixture) {
            CheckMonitorWork(group, options, report);
            if (!heartbeat) {
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
            }
        }
        auto workers = group.Workers();
        if (mode == "stop_restart") {
            double maximum = 0;
            for (int iteration = 0; iteration < 8; ++iteration) {
                if (iteration != 0) {
                    group.Start(options);
                    workers = group.Workers();
                    // 交替覆盖启动后立即 Stop，以及正常通信后的 Stop。
                    if (iteration % 2 == 0) {
                        CheckMonitorWork(group, options, report);
                        std::this_thread::sleep_for(std::chrono::milliseconds(100));
                    }
                }
                auto stopping = Clock::now();
                group.Stop();
                maximum = std::max(maximum, std::chrono::duration<double, std::milli>(Clock::now() - stopping).count());
                Require(maximum < 5000, "Stop waited for long heartbeat");
                Require(group.LastError().empty(), "normal shutdown misclassified as crash: " + group.LastError());
                RequireReaped(workers);
                group.Stop();
                Require(OpenFdCount() == baselineFds, "monitor descriptors leaked across restart");
            }
            report["stop_return_ms"] = maximum;
            report["restarts"] = 7;
        } else if (fixture) {
            const char *directory = std::getenv("WEAVEINFER_TEST_EXIT_DIR");
            Require(directory && *directory, "missing monitor fixture directory");
            const auto root = std::filesystem::path(directory);
            const auto prefix = mode == "heartbeat_healthy" ? "heartbeat.3." : "heartbeat.1.";
            auto deadline = Clock::now() + std::chrono::seconds(5);
            while (!std::filesystem::exists(root / (std::string(prefix) + "0")) ||
                   !std::filesystem::exists(root / (std::string(prefix) + "1"))) {
                Require(Clock::now() < deadline, "background heartbeat did not reach both workers");
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
            }
            if (mode == "heartbeat_healthy") {
                CheckMonitorWork(group, options, report);
            }
            auto stopping = Clock::now();
            group.Stop();
            report["stop_return_ms"] = std::chrono::duration<double, std::milli>(Clock::now() - stopping).count();
            Require(report["stop_return_ms"].number_value() < 5000, "Stop hung during heartbeat");
            Require(mode == "heartbeat_healthy" ? group.LastError().empty() :
                    group.LastError().find("timeout") != std::string::npos, "wrong heartbeat outcome: " + group.LastError());
            report["observed_error"] = group.LastError();
            RequireReaped(workers);
        } else {
            ProcessGroup survivor;
            json11::Json::object peer;
            if (mode == "group_isolation") {
                survivor.Start(options);
                CheckMonitorWork(survivor, options, peer);
                report["healthy_workers"] = peer.at("workers");
            }
            const auto &victim = mode == "idle_exit_first" ? workers.front() : workers.back();
            report["fault_rank"] = victim.rank;
            auto started = Clock::now();
            report["old_workers"] = report.at("workers");
            CheckIdleFailure(group, victim, mode == "heartbeat_timeout" ? SIGSTOP : SIGKILL, report);
            double elapsed = std::chrono::duration<double, std::milli>(Clock::now() - started).count();
            report["failure_return_ms"] = elapsed;
            report["failure_phase"] = "idle_monitor";
            report["observed_error"] = group.LastError();
            Require(elapsed < 5000 && group.State() == ProcessGroupState::Failed,
                    "idle monitor did not isolate the group before heartbeat deadline");
            const auto error = group.LastError();
            if (mode == "heartbeat_timeout") {
                Require(error.find("timeout") != std::string::npos && elapsed >= 900,
                        "live stalled worker did not follow heartbeat timeout: " + error);
            } else {
                Require(error.rfind("rank " + std::to_string(victim.rank), 0) == 0 && error.find("timeout") == std::string::npos,
                        "idle exit lost fault rank or fell through to timeout: " + error);
            }
            bool rejected = false;
            try { group.Ping(); } catch (const std::exception &) { rejected = true; }
            Require(rejected, "failed group accepted a command");
            report["isolation_seen"] = true;

            auto stopping = Clock::now();
            group.StopForRebuild();
            RequireReaped(workers);
            Require(group.Workers().empty() && Clock::now() - started < std::chrono::seconds(5),
                    "worker retirement not confirmed before deadline");
            report["old_group_reaped"] = true;
            report["stop_return_ms"] = std::chrono::duration<double, std::milli>(Clock::now() - stopping).count();
            Require(report["stop_return_ms"].number_value() < 5000 && group.LastError() == error,
                    "failure cleanup hung or overwrote diagnostic");
            group.Stop();
            group.Start(options);
            const auto signal = std::make_shared<SchedulerWake>();
            auto fresh = std::make_shared<WorkerReceipt>(signal);
            group.WatchFailure(fresh);
            CheckMonitorWork(group, options, report);
            workers = group.Workers();
            group.Stop();
            {
                std::unique_lock<std::mutex> lock(signal->mutex);
                Require(!fresh->Ready(lock), "restart inherited old failure or clean stop triggered failure");
            }
            report["fresh_watch_clean"] = true;
            Require(group.LastError().empty(), "restart inherited failed monitor state");
            RequireReaped(workers);
            if (mode == "group_isolation") {
                CheckMonitorWork(survivor, options, peer);
                Require(report.at("healthy_workers") == peer.at("workers"), "healthy group unexpectedly replaced");
                report["healthy_after"] = peer.at("workers");
                auto survivors = survivor.Workers();
                survivor.Stop();
                Require(survivor.LastError().empty(), "one group's failure affected another group");
                RequireReaped(survivors);
            }
        }
        group.Stop();
        Require(group.State() == ProcessGroupState::Stopped && group.Workers().empty(), "monitor case leaked workers");
    }
    report["workers_reaped"] = true;
    report["fd_count_before"] = baselineFds;
    report["fd_count_after"] = OpenFdCount();
    Require(report["fd_count_after"].int_value() == baselineFds, "monitor handles were not released");
}

/**
 * 使用正式进程组接口检查通信线程的交接与退出。夹具只控制应答顺序，不访问 GPU。
 * @param options 仅允许 control-only TP2，禁止在真实模型进程上注入故障。
 * @param mode 队列、关闭、故障或并发提交场景名。
 * @param report 记录在途、完成、撤销和重启结果，任何不匹配直接失败。
 */
void RunIoCase(ProcessGroupOptions options, const std::string &mode, json11::Json::object &report) {
    using namespace std::chrono_literals;
    Require(options.controlOnly && options.devices.size() == 2, "I/O checks require control-only TP2");
    Require(mode == "io_queue" || mode == "io_stop" || mode == "io_error" || mode == "io_concurrent",
            "unknown I/O check");
    options.heartbeatIntervalMs = 60000;
    options.operationTimeoutMs = 5000;
    const auto baseline = OpenFdCount();
    ProcessGroup group;
    group.Start(options);
    const auto workers = group.Workers();
    Require(workers.size() == 2, "missing workers");
    report["shape"] = "control-only TP2; no GPU";
    if (mode == "io_concurrent") {
        // 真实控制 Worker，四个调用方各交替提交同步和异步心跳。
        std::vector<std::future<void>> producers;
        for (int i = 0; i < 4; ++i) {
            producers.push_back(std::async(std::launch::async, [&group] {
                for (int n = 0; n < 4; ++n) {
                    auto ping = group.PingAsync();
                    group.Ping();
                    ping.get();
                }
            }));
        }
        for (auto &producer : producers) producer.get();
        report["completed"] = 32;
    } else {
        const char *directory = std::getenv("WEAVEINFER_TEST_EXIT_DIR");
        Require(directory && *directory, "missing I/O fixture directory");
        const auto root = std::filesystem::path(directory);
        auto first = group.PingAsync();
        const auto deadline = std::chrono::steady_clock::now() + 3s;
        while (!std::filesystem::exists(root / "ping.1.0") || !std::filesystem::exists(root / "ping.1.1")) {
            Require(std::chrono::steady_clock::now() < deadline, "first ping did not reach both ranks");
            std::this_thread::sleep_for(5ms);
        }

        auto second = group.PingAsync();
        Require(group.State() == ProcessGroupState::Ready && group.LastError().empty() &&
                group.Workers().at(0).pid == workers.front().pid, "snapshot blocked or changed during ping");
        Require(first.wait_for(0ms) == std::future_status::timeout &&
                second.wait_for(0ms) == std::future_status::timeout, "premature completion");
        report["snapshot_during_ping"] = true;
        std::future<void> stop;
        if (mode == "io_stop") {
            stop = std::async(std::launch::async, [&group] { group.Stop(); });
            Require(second.wait_for(2s) == std::future_status::ready &&
                    group.State() == ProcessGroupState::Stopping, "Stop did not cancel pending work");
            bool refused = false;
            try { group.PingAsync(); } catch (const std::runtime_error &) { refused = true; }
            Require(refused, "queued new work after Stop");
        }

        std::filesystem::create_directory(root / "release");
        std::string firstError, secondError;
        try { first.get(); } catch (const std::runtime_error &e) { firstError = e.what(); }
        try { second.get(); } catch (const std::runtime_error &e) { secondError = e.what(); }
        if (stop.valid()) stop.get();
        report["first_error"] = firstError;
        report["second_error"] = secondError;
        if (mode == "io_error") {
            Require(firstError.find("queued worker failure") != std::string::npos &&
                    group.State() == ProcessGroupState::Failed && group.Workers().empty(),
                    "lost worker failure or leaked group");
        } else {
            Require(firstError.empty(), "first ping failed: " + firstError);
        }
        Require(mode == "io_queue" ? secondError.empty() :
                secondError == "process TP group closed before dispatch", "wrong queued result: " + secondError);
        for (int rank = 0; rank < 2; ++rank) {
            Require(std::filesystem::exists(root / ("ping.2." + std::to_string(rank))) == (mode == "io_queue"),
                    "unexpected second dispatch");
        }
        report["completed"] = mode == "io_queue" ? 2 : mode == "io_stop" ? 1 : 0;
    }

    group.Stop();
    RequireReaped(workers);
    Require(group.State() == ProcessGroupState::Stopped && group.Workers().empty(), "incomplete stop");
    Require(mode == "io_error" || group.LastError().empty(), "shutdown failed: " + group.LastError());
    if (mode == "io_concurrent") {
        group.Start(options);
        auto restarted = group.Workers();
        group.Ping();
        group.Stop();
        RequireReaped(restarted);
        Require(group.LastError().empty(), "restart failure");
        report["restart"] = true;
    }
    Require(OpenFdCount() == baseline, "worker I/O leaked descriptors");
    report["reaped"] = true;
}

/** 本地会话测试专用的套接字对。测试进程独占两端，通信线程退出后统一关闭。 */
struct SessionPair {
    int fds[2]; ///< 下标 0 借给服务线程，1 模拟 Python 端。

    explicit SessionPair(int type) {
        Require(socketpair(AF_UNIX, type | SOCK_CLOEXEC, 0, fds) == 0, "cannot create session pair");
    }
    SessionPair(const SessionPair &) = delete;
    SessionPair &operator=(const SessionPair &) = delete;
    ~SessionPair() {
        close(fds[0]);
        close(fds[1]);
    }

    /**
     * 仅封装长度，保留嵌套重复字段与不合法编码的原始字节。
     * @param data 未经过重新序列化的测试正文。
     * @return 可直接发送的完整测试帧。
     */
    static std::string RawFrame(const std::string &data) {
        const auto n = htonl(static_cast<uint32_t>(data.size()));
        return std::string(reinterpret_cast<const char *>(&n), sizeof(n)) + data;
    }

    /**
     * 用正式会话的网络序长度头封装测试命令。
     * @param message 待发送的合法命令。
     * @return 对照用的完整测试帧。
     */
    static std::string Frame(const json11::Json &message) {
        return RawFrame(message.dump());
    }

    /** 发送测试命令或半帧，测试数据不超过本地发送缓冲区。 */
    void Put(const std::string &data) {
        Require(send(fds[1], data.data(), data.size(), MSG_NOSIGNAL) == ssize_t(data.size()), "session short write");
    }

    /** 按预期原始正文核对网络序长度和每个字节，包括背压下的长响应。 */
    void ExpectBody(const std::string &body) {
        const auto expected = RawFrame(body);
        std::string data(expected.size(), ' ');
        Require(recv(fds[1], data.data(), data.size(), MSG_WAITALL) == ssize_t(data.size()) && data == expected,
                "session response truncated or reordered");
    }

    /** 普通事件沿用默认 JSON 编码作为独立对照。 */
    void Expect(const json11::Json &message) {
        ExpectBody(message.dump());
    }
};

/**
 * 通过独立流式连接核对协调器和 Worker 复用的正式信封收发路径。
 * @param name 每例只改变一个字段或一种收发边界，错误路径必须给出对应的协议错误。
 * @param report 记录收发结果或拒绝原因。该检查不启动 GPU 进程。
 */
void CheckWorkerFrame(const std::string &name, json11::Json::object &report) {
    using namespace weaveinfer::distributed::protocol;
    SessionPair pair(SOCK_STREAM);
    const auto limit = Clock::now() + std::chrono::seconds(2);
    const auto fd = pair.fds[0];
    constexpr uint64_t sessionId = 0x0807060504030201ULL;
    constexpr uint64_t serial = 0x1817161514131211ULL;
    // 小端版本 7 的 ExecutorReply。独立列出字节，避免编解码对称出错仍通过。
    std::string frame("\x31\x50\x54\x46\x07\0\0\0\x2e\0\0\0\x02\0\0\0"
                      "\x01\x02\x03\x04\x05\x06\x07\x08\x11\x12\x13\x14\x15\x16\x17\x18", 32);
    Message message{Kind::ExecutorReply, sessionId, serial, {0x21, 0x22}};
    if (name == "frame_wire") {
        Send(fd, message, limit);
        std::string bytes(34, ' ');
        Require(recv(pair.fds[1], bytes.data(), bytes.size(), MSG_DONTWAIT) == 34 &&
                bytes == frame + "!\"", "wrong little-endian wire frame");
        report["frame"] = "wire";
        return;
    }
    if (name == "frame_partial") {
        pair.Put(frame.substr(0, 31));
        Message output{};
        Require(!TryReceive(fd, output), "short header accepted");
        pair.Put(frame.substr(31) + "!");
        Require(!TryReceive(fd, output), "short body accepted");
        pair.Put("\"");
        Require(TryReceive(fd, output), "full frame missing");
        Validate(output, message.kind, sessionId, serial);
        Require(output.payload == message.payload && !TryReceive(fd, output), "body lost or delivered twice");
        report["frame"] = "partial";
        return;
    }
    if (name == "frame_startup_error" || name == "frame_hello") {
        const auto kind = name == "frame_hello" ? Kind::Hello : Kind::Error;
        Send(fd, {kind, sessionId, 0, message.payload}, limit);
        const auto got = Receive(pair.fds[1], limit);
        Require(got.kind == kind && got.session == sessionId && got.sequence == 0 &&
                got.payload == message.payload, "startup frame lost");
        report["frame"] = "startup";
        return;
    }

    std::string expected = "process TP session/sequence mismatch";
    if (name == "frame_magic" || name == "frame_version") {
        frame[name == "frame_magic" ? 0 : 4] ^= 1;
        expected = "process TP protocol magic/version mismatch";
    } else if (name == "frame_session") frame.replace(16, 8, 8, '\0');
    else if (name == "frame_sequence") frame.replace(24, 8, 8, '\0');
    else if (name == "frame_hello_sequence") frame[8] = char(Kind::Hello);
    else if (name == "frame_length") {
        frame[14] = 0x10; // 1 MiB + 2，不能等正文到达才拒绝。
        expected = "process TP payload exceeds limit";
    } else if (name == "frame_unload") {
        frame[8] = char(Kind::ExecutorUnload);
        expected = "unexpected process TP unload payload";
    } else {
        Require(name == "frame_zero" || name == "frame_unknown" || name == "frame_send" ||
                name == "frame_release", "unknown frame case");
        frame[8] = name == "frame_zero" ? 0 : 52;
        expected = "unknown process TP frame kind";
    }

    if (name != "frame_send") pair.Put(frame);
    try {
        if (name == "frame_send") {
            message.kind = static_cast<Kind>(52);
            Send(fd, message, limit);
        } else if (name == "frame_release") {
            ReceiveDuringRelease(fd, message, [&] {
                Require(Clock::now() < limit, "release reader waited for invalid body");
                return false;
            });
        } else if (name == "frame_zero") Receive(fd, limit);
        else TryReceive(fd, message);
    } catch (const std::runtime_error &error) {
        Require(error.what() == expected, "unexpected frame error: " + std::string(error.what()));
        if (name == "frame_send") {
            char byte;
            Require(recv(pair.fds[1], &byte, 1, MSG_DONTWAIT) < 0 && (errno == EAGAIN || errno == EWOULDBLOCK),
                    "invalid sender left a partial frame");
        }
        report["frame"] = expected;
        return;
    }
    throw std::logic_error("invalid control header accepted");
}

/**
 * 不发送任何客户端消息，由进程组故障直接唤醒正式服务读取路径，覆盖迟登记和重复登记。
 * @param group 已完成启动的本地测试进程组。
 * @param victim 目标进程身份，仅对当前测试创建的 Worker 注入故障。
 * @param signal 退出信号或心跳超时场景使用的停止信号。
 * @param report 记录服务线程观察到的故障，回收和重建结果由外层独立检查。
 */
void CheckIdleFailure(ProcessGroup &group, const ProcessWorkerInfo &victim, int signal, json11::Json::object &report) {
    SessionPair pair(SOCK_STREAM);
    ServiceIO socket(pair.fds[0], -1);
    group.WatchFailure(socket.NewGroupWatch());
    bool rejected = false;
    try {
        group.WatchFailure(std::make_shared<WorkerReceipt>(socket.Signal()));
    } catch (const std::logic_error &) {
        rejected = true;
    }
    Require(rejected, "second failure watch displaced existing reader");
    rejected = false;
    try {
        socket.NewGroupWatch();
    } catch (const std::logic_error &) {
        rejected = true;
    }
    Require(rejected, "active reader lost its failure watch");

    auto read = [&]() -> std::string {
        json11::Json unused;
        try {
            socket.Read(unused);
        } catch (const std::runtime_error &error) {
            return error.what();
        }
        return {};
    };

    auto result = std::async(std::launch::async, read);
    try {
        SignalWorker(victim, signal);
        Require(result.wait_for(std::chrono::seconds(5)) == std::future_status::ready,
                "idle reader did not wake after worker failure");
    } catch (...) {
        shutdown(pair.fds[1], SHUT_RDWR);
        throw;
    }
    const auto reason = result.get();
    Require(reason == "worker group failed while awaiting service request", "unexpected idle wake: " + reason);
    report["service_woken"] = true;

    auto late = socket.NewGroupWatch();
    group.WatchFailure(late);
    std::unique_lock<std::mutex> lock(socket.Signal()->mutex);
    Require(late->Ready(lock), "late failure watch missed failed group");
    report["late_watch_ready"] = true;
}

/**
 * 在正式控制进程中验证有限重建、失败后的回收、重复故障和主动关停。
 * @param options 使用本地两名控制 Worker，无需 GPU 或模型权重。
 * @param name 决定加载确认时的故障注入点，实际握手和通信仍走 ProcessGroup。
 * @param report 保留累计尝试、加载失败次数和成功次数，任一身份未回收时直接失败。
 */
void RunRebuildCase(ProcessGroupOptions options, const std::string &name, json11::Json::object &report) {
    Require(options.controlOnly && options.devices.size() == 2, "rebuild cases require control-only TP2");
    const bool abort = name == "rebuild_abort", exhaust = name == "rebuild_exhaust";
    const bool repeat = name == "rebuild_repeat", retry = name == "rebuild_retry";
    const bool unknown = name == "rebuild_missing_exit";
    Require(unknown || abort || exhaust || repeat || retry || name == "rebuild_ok" || name == "rebuild_healthy",
            "unknown rebuild case");
    const auto fds = OpenFdCount();
    options.heartbeatIntervalMs = 60000;
    ProcessGroup group;
    group.Start(options);
    WorkerRebuilds recovery(options, 2, 13);
    int failed = 0, ready = 0, waits = 0;
    auto members = group.Workers();
    auto attempt = [&] {
        recovery.Restore(group, [&](auto interval) {
            Require(interval == std::chrono::milliseconds(13), "wrong rebuild interval");
            RequireReaped(members);
            ++waits;
            return !abort;
        }, [&] {
            members = group.Workers();
            Require(members.size() == 2, "partial worker group");
            group.Ping();
            if (exhaust || (retry && failed == 0)) throw std::runtime_error("injected load failure");
        }, [&](uint32_t index, const std::string &reason) {
            RequireReaped(members);
            Require(index == uint32_t(failed + 1) && reason == "injected load failure" &&
                    group.State() == ProcessGroupState::Stopped && group.Workers().empty(),
                    "failed attempt not cleaned up");
            ++failed;
        });
        group.Ping();
        ++ready;
    };

    if (unknown) {
        // 仅在本用例的检查进程内模拟外部回收。pidfd 仍能证明退出，协调器拿不到 waitpid 终态。
        const auto saved = signal(SIGCHLD, SIG_IGN);
        Require(saved != SIG_ERR, "cannot configure automatic child reaping");
        std::string error;
        try {
            CheckIdleFailure(group, members.at(1), SIGKILL, report);
            try { attempt(); } catch (const std::runtime_error &failure) { error = failure.what(); }
        } catch (...) {
            signal(SIGCHLD, saved);
            throw;
        }
        Require(signal(SIGCHLD, saved) != SIG_ERR, "cannot restore child signal disposition");
        const auto stops = group.ForcedStops();
        Require(error.find("missing worker exit status") != std::string::npos && stops.size() == members.size() &&
                std::all_of(stops.begin(), stops.end(), [](const WorkerStopInfo &stop) {
                    return stop.reaped && !stop.waitStatus && !stop.timedOut;
                }) && !recovery.Attempts() && group.Workers().empty(), "rebuilt without worker exit evidence");
        report["recovery_error"] = error;
    } else if (name == "rebuild_healthy") {
        bool rejected = false;
        try { attempt(); } catch (const std::logic_error &) { rejected = true; }
        Require(rejected && group.State() == ProcessGroupState::Ready, "healthy group replaced");
        group.Ping();
    } else {
        for (int i = 0; i < (repeat ? 3 : 1); ++i) {
            CheckIdleFailure(group, members.at(1), SIGKILL, report);
            std::string error;
            try { attempt(); } catch (const std::runtime_error &e) { error = e.what(); }
            if (exhaust || i == 2 || abort) {
                Require(error.find(abort ? "session closed during worker recovery" :
                        "worker rebuild attempts exhausted") == 0, "wrong recovery error: " + error);
                Require(group.State() == ProcessGroupState::Stopped && group.Workers().empty(),
                        "terminal failure retained group");
                report["recovery_error"] = error;
            } else {
                Require(error.empty(), "rebuild failed: " + error);
            }
        }
    }
    group.Stop();
    RequireReaped(members);
    Require(OpenFdCount() == fds, "rebuild leaked descriptors");
    report["attempts"] = int(recovery.Attempts());
    report["waits"] = waits;
    report["load_failures"] = failed;
    report["ready_count"] = ready;
    report["workers_reaped"] = true;
}

/**
 * 在 A 的计算或归还尚未确认时，要求控制线程独立接收并取消 B。
 * 模拟通信端只有收到 B 的取消终态才发布 A 的回执，避免靠睡眠猜测是否交叠。
 * @param release 为真时延迟归还，否则延迟计算。
 * @param report 保存实际输出与交付先后关系。
 */
void CheckInFlight(bool release, json11::Json::object &report) {
    using Json = json11::Json;
    SessionPair stream(SOCK_STREAM);
    const timeval timeout{4, 0};
    Require(setsockopt(stream.fds[1], SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout)) == 0, "recv timeout");
    ServiceIO io(stream.fds[0], -1);
    const std::string uuidA = "10112233445546778899aabbccddeeff", uuidB = "20112233445546778899aabbccddeeff";
    auto submit = [&](int id, const std::string &uuid) {
        stream.Put(SessionPair::Frame(Json::object{{"op", "generate"}, {"id", id}, {"uuid", uuid},
            {"request", Json::object{{"token_ids", Json::array{id}}, {"max_new_tokens", 1}}}}));
    };
    std::future<void> peer;
    auto respond = [&](auto value, std::shared_ptr<WorkerReceipt> receipt, bool delay) {
        std::promise<decltype(value)> result;
        auto future = result.get_future();
        if (delay) {
            Require(!peer.valid(), "duplicate worker submission");
            submit(2, uuidB);
            stream.Put(SessionPair::Frame(Json::object{{"op", "cancel"}, {"id", 2}, {"uuid", uuidB}}));
            stream.Put(SessionPair::Frame(Json::object{{"op", "shutdown"}, {"id", 3}}));
            peer = std::async(std::launch::async, [&, promise = std::move(result), receipt,
                                                  value = std::move(value)]() mutable {
                try {
                    stream.Expect(Json::object{{"event", "result"}, {"id", 2}, {"uuid", uuidB},
                        {"finish_reason", "cancelled"}, {"admitted", false}, {"error", GenerationCancelled().what()}});
                    promise.set_value(std::move(value));
                } catch (...) {
                    promise.set_exception(std::current_exception());
                }
                receipt->Publish();
            });
        } else {
            result.set_value(std::move(value));
            receipt->Publish();
        }
        return future;
    };

    GenerationBackend backend;
    backend.ranks = 1;
    backend.residentPageTokens = 128;
    backend.validate = [](const auto &, const auto &, uint32_t) {};
    backend.submit = [](const ExecutorCommand &cmd, const GenerationInput &) {
        ExecutorReply reply{8};
        if (cmd.op == ExecutorOp::LoadModel) reply.kvPages = 4;
        else if (cmd.op == ExecutorOp::BeginRequest && cmd.prompt == std::vector<uint32_t>{1}) reply.usage.slots = 1;
        else Require(cmd.op == ExecutorOp::UnloadModel, "unexpected allocation or synchronous release");
        return reply;
    };
    backend.batch = [](const auto &) -> std::vector<ExecutorReply> { throw std::runtime_error("sync batch"); };
    backend.batchAsync = [&](const auto &batch, auto receipt) {
        Require(batch.size() == 1 && batch.front().count == 1, "invalid batch");
        ExecutorReply reply{8};
        reply.computed = reply.token = reply.usage.slots = reply.usage.pages = 1;
        return respond(std::vector<ExecutorReply>{reply}, receipt, !release);
    };
    backend.releaseAsync = [&](const auto &cmd, auto receipt) {
        Require(cmd.op == ExecutorOp::EndRequest && cmd.reason == FinishReason::LENGTH, "wrong end request");
        return respond(ExecutorReply{8}, receipt, release);
    };

    ProcessGeneration generation(std::move(backend), "host", "wake");
    const Json::object metadata{{"backend", "host"}, {"workers", Json::array{}}, {"execution", "eager"}};
    session::WaitingSubmissions pending(io, generation, metadata);
    GenerationEvents events;
    events.cancelled = [&](uint32_t id) { return io.Cancelled(id); };
    bool delivered = false, cancelledB = false;
    const Json done = Json::object{{"event", "result"}, {"id", 1}, {"uuid", uuidA}};
    events.done = [&](uint32_t id, const GenerationResult &result, const std::string &error) {
        // 轮次调度通过统一终态回调交付等待中取消，B 不应占用设备或产生 Token。
        if (id == 2) {
            Require(!delivered && !cancelledB && result.tokenIds.empty() && !result.admitted &&
                    result.finishReason == "cancelled" && error == GenerationCancelled().what(),
                    "wrong waiting cancellation");
            cancelledB = true;
            io.Write(Json::object{{"event", "result"}, {"id", 2}, {"uuid", pending.Message(id)["uuid"]},
                {"finish_reason", result.finishReason}, {"admitted", result.admitted}, {"error", error}});
            return;
        }

        Require(!delivered && cancelledB && id == 1 && pending.Message(id)["uuid"].string_value() == uuidA &&
                error.empty() && result.finishReason == "length" &&
                result.tokenIds == std::vector<uint32_t>{1}, "wrong in-flight delivery");
        delivered = true;
        io.Write(done);
    };
    pending.EnableRounds(std::move(events));
    submit(1, uuidA);
    Json message;
    Require(pending.Read(message) && message["op"].string_value() == "shutdown" &&
            message["id"].int_value() == 3 && delivered, "barrier overtook A");
    peer.get();
    stream.Expect(done);
    io.Finish();
    generation.RequireIdle();
    generation.Unload();
    report["order"] = Json::array{2, 1};
    report["token"] = 1;
}

/**
 * 通过正式计时和组批入口验证请求到期时的输出、在途回执和归还次序。
 * @param mode 只运行指定的主机用例。通信回执由本线程在观察到到期处理后发布。
 * @param report 保存实际交付顺序、等待次数及隔离证据。
 */
void CheckDeadline(const std::string &mode, json11::Json::object &report) {
    using Clock = AdmissionTicket::Clock;
    using Json = json11::Json;
    using namespace std::chrono_literals;
    if (mode == "deadline_wire") {
        const auto large = session::RequestDeadline(Json::object{{"deadline_ns", "9007199254740993"}});
        Require(std::chrono::duration_cast<std::chrono::nanoseconds>(large.time_since_epoch()).count() ==
                9007199254740993LL, "rounded deadline");
        Require(session::RequestDeadline(Json::object{}) == Clock::time_point::max(), "unexpected default");
        for (const auto &value : Json::array{0, true, "", "01", "0", "-1", "+1", "1 ", "1.0",
                                             "9223372036854775807", "9223372036854775808"}) {
            try {
                session::RequestDeadline(Json::object{{"deadline_ns", value}});
            } catch (const std::invalid_argument &) {
                continue;
            }
            throw std::runtime_error("bad deadline accepted");
        }
        return;
    }
    if (mode == "deadline_index") {
        AdmissionQueue queue({true, 0, 5000});
        AdmissionTicket a{RequestPriority("-2"), 1}, b{RequestPriority("1"), 2};
        const auto now = Clock::now();
        a.deadline = b.deadline = now + 1s;
        queue.Insert(b, now);
        queue.Insert(a, now);
        Require(queue.Earliest().second == 1, "lost equal deadline");
        queue.Remove(a, now);
        Require(queue.Earliest().second == 2, "lost successor");
        queue.Insert(a, now + 100ms);
        queue.Remove(b, now + 100ms);
        Require(queue.Earliest().first == now + 1s, "requeue extended deadline");
        queue.Remove(a, now + 200ms);
        Require(!queue.Earliest().second, "retained obsolete deadline");
        return;
    }

    const bool interrupted = mode == "deadline_running_cancel" || mode == "deadline_trace_cancel";
    const bool waiting = mode == "deadline_wait", trace = mode == "deadline_trace" || mode == "deadline_trace_cancel";
    const bool cancelled = mode == "deadline_cancel", cleanup = mode == "deadline_cleanup";
    const bool expired = mode == "deadline_expired" || cancelled;
    Require(waiting || trace || expired || cleanup || interrupted || mode == "deadline_running", "unknown deadline case");
    SessionPair stream(SOCK_STREAM);
    ServiceIO io(stream.fds[0], -1);
    std::set<uint32_t> held;
    std::vector<uint32_t> sent, delivered, tokens;
    std::shared_ptr<WorkerReceipt> submission;
    std::promise<std::vector<ExecutorReply>> response;
    std::vector<ExecutorReply> replies;
    const uint32_t target = waiting || trace ? 2 : 1;
    bool confirmed = false, failed = false;
    GenerationBackend backend;
    backend.ranks = 1;
    backend.residentPageTokens = 128;
    backend.validate = [](const auto &, const auto &, uint32_t) {};
    backend.submit = [&](const ExecutorCommand &cmd, const GenerationInput &) {
        ExecutorReply reply{8};
        const auto id = uint32_t(cmd.key.uuid[0] >> 4);
        if (cmd.op == ExecutorOp::LoadModel) reply.kvPages = 8;
        else if (cmd.op == ExecutorOp::BeginRequest) {
            Require(!expired && held.insert(id).second, "unexpected allocation");
            reply.usage.slots = 1;
        } else if (cmd.op == ExecutorOp::EndRequest) {
            const auto reason = interrupted ? FinishReason::CANCELLED : FinishReason::TIMEOUT;
            Require(confirmed && held.count(id) && cmd.reason == (id == target ? reason : FinishReason::LENGTH),
                    "wrong or premature end");
            if (cleanup) throw std::runtime_error("deadline release failed");
            held.erase(id);
        } else Require(cmd.op == ExecutorOp::UnloadModel && held.empty(), "unexpected command");
        return reply;
    };
    backend.batch = [](const auto &) -> std::vector<ExecutorReply> { throw std::runtime_error("sync batch"); };
    backend.batchAsync = [&](const auto &plans, auto receipt) {
        Require(!submission && !expired, "unexpected compute");
        submission = receipt;
        for (const auto &plan : plans) {
            const auto id = uint32_t(plan.key.uuid[0] >> 4);
            Require(held.count(id) && plan.count == 1 && plan.step == 1, "unexpected plan");
            sent.push_back(id);
            ExecutorReply reply{8};
            reply.computed = reply.usage.slots = reply.usage.pages = 1;
            reply.token = id + 1;
            if (plan.trace) reply.logits.resize(8);
            replies.push_back(std::move(reply));
        }
        return response.get_future();
    };

    ProcessGeneration generation(std::move(backend), "host", "deadline", 2048, 0.9, {2, 2048});
    auto enqueue = [&](uint32_t id, Clock::time_point deadline) {
        GenerationOptions options;
        options.maxNewTokens = 1;
        generation.Enqueue(id, std::to_string(id) + "0112233445546778899aabbccddeeff", {id}, options,
                           RequestPriority{}, deadline);
    };
    const auto far = Clock::now() + 60s;
    auto due = Clock::now() + (expired ? -1s : interrupted ? 30s : 200ms);
    enqueue(1, target == 1 ? due : far);
    if (!expired && !waiting && !cleanup) enqueue(2, target == 2 ? due : far);

    GenerationEvents events;
    events.wake = io.Signal();
    events.trace = [&](uint32_t) { return trace; };
    bool receivedCancel = cancelled;
    events.cancelled = [&](uint32_t id) { return receivedCancel && id == target; };
    events.token = [&](uint32_t id, uint32_t token, const auto &) {
        Require(confirmed && id != target && token == id + 1, "delivered obsolete token");
        tokens.push_back(id);
    };
    events.done = [&](uint32_t id, const GenerationResult &result, const std::string &error) {
        Require(!held.count(id) && result.admitted == !(id == target && (waiting || expired)), "wrong release");
        if (id == target) {
            Require((Clock::now() < due) == interrupted && result.tokenIds.empty() && result.finishReason ==
                    (receivedCancel ? "cancelled" : "timeout") && !error.empty(), "wrong expiry");
            if (waiting) Require(!confirmed, "waiting item blocked on compute");
        } else Require(error.empty() && result.finishReason == "length" &&
                       result.tokenIds == std::vector<uint32_t>{id + 1}, "peer result lost");
        delivered.push_back(id);
    };
    events.cleanupFailed = [&](uint32_t id, const std::string &error) {
        Require(cleanup && id == target && error == "request deadline exceeded", "lost timeout before cleanup");
        failed = true;
    };
    int waits = 0;
    events.wait = [&](const WorkerReceipt &receipt, Clock::time_point deadline) {
        Require(++waits <= 3 && &receipt == submission.get(), "wrong receipt or repeated expired deadline");
        if (waiting && waits == 1) {
            Require(deadline == far, "initial deadline");
            due = Clock::now() + 40ms;
            enqueue(2, due);
            return false;
        }
        if (waits == (waiting ? 2 : 1)) {
            Require(deadline == due, "nearest deadline skipped");
            if (interrupted) {
                receivedCancel = true;
                return false;
            }
            auto unrelated = std::async(std::launch::async, [&] {
                for (int i = 0; i < 3; ++i) {
                    std::this_thread::sleep_for(3ms);
                    io.Signal()->available.notify_one();
                }
            });
            Require(!io.WaitWorker(receipt, deadline) && Clock::now() >= due, "early receipt");
            unrelated.get();
            return false;
        }
        Require(deadline == (cleanup ? Clock::time_point::max() : far), "stale deadline");
        if (interrupted)
            Require(held.count(target) && delivered.empty() && tokens.empty(), "cancel treated as acknowledgement");
        response.set_value(std::move(replies));
        submission->Publish();
        confirmed = io.WaitWorker(receipt, Clock::now());
        Require(confirmed, "lost receipt after timeout");
        return true;
    };
    try {
        generation.Advance(events);
        Require(!cleanup, "released without confirmation");
        generation.RequireIdle();
        generation.Unload();
    } catch (const std::runtime_error &error) {
        if (!cleanup || std::string(error.what()) != "deadline release failed") throw;
        const auto failure = generation.CleanupFailure();
        Require(failed && failure && failure->finishReason == "timeout" && held.count(target) &&
                delivered.empty() && tokens.empty(), "lost cleanup error or reused slot");
        report["failure"] = failure->error;
    }
    Require(waits == (expired ? 0 : waiting ? 3 : 2), "incorrect deadline wakeups");
    if (expired) Require(sent.empty() && tokens.empty() && delivered == std::vector<uint32_t>{1}, "expired plan");
    else if (!cleanup) {
        Require(sent == (waiting || trace ? std::vector<uint32_t>{1} : std::vector<uint32_t>{1, 2}) &&
                tokens == std::vector<uint32_t>{3 - target} &&
                delivered == (waiting ? std::vector<uint32_t>{2, 1} : std::vector<uint32_t>{1, 2}), "wrong order");
    }
    Json::array order;
    for (auto id : delivered) order.emplace_back(int(id));
    report["order"] = std::move(order);
    report["waits"] = waits;
}

/**
 * 验证正式服务交接区的条件等待和计时边界。每个分支只运行一个故障或成功场景。
 * @param mode 场景名。
 * @param report 保存等待对象与实际回执证据，不采集 GPU 性能。
 */
void CheckWake(const std::string &mode, json11::Json::object &report) {
    using Clock = AdmissionTicket::Clock;
    using Json = json11::Json;
    using namespace std::chrono_literals;
    if (mode == "wake_compute" || mode == "wake_release") {
        CheckInFlight(mode == "wake_release", report);
        return;
    }
    SessionPair stream(SOCK_STREAM);
    ServiceIO io(stream.fds[0], -1);
    WorkerReceipt receipt(io.Signal());
    const auto until = Clock::now() + 3s;
    if (mode == "wake_early") {
        receipt.Publish();
        Require(io.WaitWorker(receipt, Clock::now()), "lost early notification");
    } else if (mode == "wake_isolation") {
        auto lost = io.NewGroupWatch();
        lost->Publish();
        Require(!io.WaitWorker(receipt, until) && Clock::now() < until, "isolation did not wake pending transaction");
        const auto limit = Clock::now() + 40ms;
        Require(!io.WaitWorker(receipt, limit) && Clock::now() >= limit, "isolation caused repeated wakes");
        receipt.Publish();
        Require(io.WaitWorker(receipt, Clock::now()), "lost original completion after isolation");
        report["original_receipt"] = true;
    } else if (mode == "wake_replacement") {
        const Json a = Json::object{{"op", "generate"}, {"id", 1}, {"uuid", "A"}};
        const Json b = Json::object{{"op", "generate"}, {"id", 2}, {"uuid", "B"}};
        auto lost = io.NewGroupWatch();
        stream.Put(SessionPair::Frame(a));
        Json item;
        Require(io.Read(item) && item == a, "missing original generation");
        stream.Put(SessionPair::Frame(b));
        Require(!io.WaitWorker(receipt, until) && Clock::now() < until, "missing queued request");
        lost->Publish();
        Require(!io.WaitWorker(receipt, until) && Clock::now() < until, "missing failure");
        const auto limit = Clock::now() + 40ms;
        Require(!io.WaitWorker(receipt, limit) && Clock::now() >= limit, "spinning on queued request");

        stream.Put(SessionPair::Frame(Json::object{{"op", "cancel"}, {"id", 1}, {"uuid", "A"}}));
        Require(!io.WaitWorker(receipt, until) && Clock::now() < until, "cancellation blocked by isolation");
        std::vector<Json> requests;
        std::set<uint32_t> cancelled;
        io.TakeReady(requests, cancelled);
        Require(requests.empty() && cancelled == std::set<uint32_t>{1}, "old group accepted work or lost cancellation");
        receipt.Publish();
        Require(io.WaitWorker(receipt, Clock::now()), "original receipt missing");
        auto next = io.NewGroupWatch();
        cancelled.clear();
        io.TakeReady(requests, cancelled);
        Require(requests == std::vector<Json>{b}, "replacement did not receive original command");
        next->Publish();
        WorkerReceipt replacement(io.Signal());
        Require(!io.WaitWorker(replacement, until) && Clock::now() < until, "replacement did not rearm failure");
        report["replacement_id"] = 2;
    } else if (mode == "wake_wrong_group") {
        WorkerReceipt foreign(std::make_shared<SchedulerWake>());
        foreign.Publish();
        try {
            io.WaitWorker(foreign, Clock::now());
        } catch (const std::logic_error &error) {
            Require(std::string(error.what()) == "foreign scheduler receipt", "wrong session error");
            return;
        }
        throw std::runtime_error("cross-session notification");
    } else if (mode == "wake_spurious" || mode == "wake_barrier") {
        if (mode == "wake_barrier") {
            stream.Put(SessionPair::Frame(Json::object{{"op", "clear_prefix_cache"}, {"id", 1}}));
        }
        WorkerReceipt stale(io.Signal());
        const auto deadline = Clock::now() + 30ms;
        auto peer = std::async(std::launch::async, [&] {
            stale.Publish();
            io.Signal()->available.notify_one();
        });
        Require(!io.WaitWorker(receipt, deadline) && Clock::now() >= deadline, "woke before absolute deadline");
        peer.get();
        if (mode == "wake_barrier") {
            Json message;
            Require(io.Read(message) && message["op"].string_value() == "clear_prefix_cache", "lost barrier");
        }
    } else if (mode == "wake_protection") {
        AdmissionQueue queue({true, 0, 50});
        AdmissionTicket first{RequestPriority("5"), 1}, second{RequestPriority("-1"), 2};
        const auto now = Clock::now();
        queue.Insert(first, now - 40ms);
        queue.Insert(second, now);
        const auto deadline = queue.ProtectionDeadline();
        Require(deadline == now + 10ms && !io.WaitWorker(receipt, deadline) &&
                Clock::now() >= deadline, "incorrect protection deadline");
        queue.RefreshProtection(Clock::now());
        Require(queue.ProtectionDeadline() == Clock::time_point::max(), "repeated expired wait");
        AdmissionRoom room{2, 2, 4, 2};
        queue.Scan(Clock::now(), [&](uint64_t) { return room; },
                   [](uint64_t id) { return AdmissionRoom{1, 1, id == 1 ? 8u : 2u, 1}; },
                   [](uint64_t, AdmissionRoom) -> bool { throw std::runtime_error("spent protected budget"); });
        queue.Remove(first, Clock::now());
        Require(queue.ProtectionDeadline() == now + 50ms, "wrong successor deadline");
        queue.Remove(second, Clock::now());
        Require(queue.ProtectionDeadline() == Clock::time_point::max(), "empty deadline");
    } else if (mode == "wake_cancel" || mode == "wake_incoming") {
        const Json a = Json::object{{"op", "generate"}, {"id", 1}, {"uuid", "A"}};
        stream.Put(SessionPair::Frame(a));
        Json received;
        Require(io.Read(received) && received == a, "missing first request");
        const bool cancel = mode == "wake_cancel";
        const Json next = cancel ? Json::object{{"op", "cancel"}, {"id", 1}, {"uuid", "A"}}
                                 : Json::object{{"op", "generate"}, {"id", 2}, {"uuid", "B"}};
        stream.Put(SessionPair::Frame(next));
        Require(!io.WaitWorker(receipt, until) && Clock::now() < until, "missing service notification");
        std::vector<Json> requests;
        std::set<uint32_t> cancelled;
        io.TakeReady(requests, cancelled);
        Require(cancel ? requests.empty() && cancelled == std::set<uint32_t>{1} :
                         requests == std::vector<Json>{next} && cancelled.empty(), "wrong service event");
    } else if (mode == "wake_disconnect") {
        Require(shutdown(stream.fds[1], SHUT_WR) == 0, "disconnect failed");
        try {
            io.WaitWorker(receipt, until);
        } catch (const std::runtime_error &error) {
            Require(!io.Connected() && std::string(error.what()) == "session client disconnected", "wrong disconnect");
            return;
        }
        throw std::runtime_error("disconnect treated as completion");
    } else {
        throw std::invalid_argument("unknown wake case");
    }
}

/**
 * 以控制线程身份使用正式 ServiceIO，Python 侧由套接字对模拟。
 * @param mode 单个收发、取消、协议错误或断连用例。
 * @param report 保存本次核对的协议分支与资源释放证据。
 */
void RunSessionCase(const std::string &mode, json11::Json::object &report) {
    using Json = json11::Json;
    const int baseline = OpenFdCount();
    report["shape"] = "session JSON frames; no tensor output";
    {
        SessionPair stream(SOCK_STREAM), datagram(SOCK_DGRAM);
        const int bytes = 4096;
        Require(setsockopt(stream.fds[0], SOL_SOCKET, SO_SNDBUF, &bytes, sizeof(bytes)) == 0, "session send buffer");
        ServiceIO service(stream.fds[0], datagram.fds[0]);
        const Json a = Json::object{{"op", "generate"}, {"id", 1}, {"uuid", "A"}};
        const Json b = Json::object{{"op", "generate"}, {"id", 2}, {"uuid", "B"}};
        const Json token = Json::object{{"event", "token"}, {"id", 1}, {"uuid", "A"}, {"token_id", 19}};
        const Json result = Json::object{{"event", "result"}, {"id", 1}, {"uuid", "A"}};
        const auto second = SessionPair::Frame(b);
        Json command;
        stream.Put(SessionPair::Frame(a));
        Require(service.Read(command) && command == a, "missing first session command");
        std::string expected;
        Json::object end{{"event", "result"}, {"id", 2}, {"uuid", "B"}};
        if (mode.rfind("session_json_", 0) == 0) {
            // 所有负例都在首个合法请求仍然活动时发送，不能误取消、登记或推进提交。
            const std::map<std::string, std::string> malformed{
                {"id", R"({"op":"generate","id":1,"id":2,"uuid":"B"})"},
                {"alias", R"({"op":"generate","id":1,"\u0069d":2,"uuid":"B"})"},
                {"op", R"({"op":"cancel","id":2,"op":"generate","uuid":"B"})"},
                {"uuid", R"({"op":"generate","id":2,"uuid":"A","uuid":"B"})"},
                {"cancel", R"({"op":"cancel","id":1,"uuid":"B","uuid":"A"})"},
                {"child", R"({"op":"generate","id":2,"request":{"n":1,"n":2}})"},
                {"array", R"({"op":"generate","id":2,"request":[{"k":[],"k":{}}]})"},
                {"overflow", R"({"op":"generate","id":2,"value":1e999})"},
                {"surrogate", R"({"op":"generate","id":2,"value":"\ud800"})"},
                {"badkey", R"({"op":"generate","id":2,"\udc00":"k"})"},
                {"utf8", "{\"op\":\"generate\",\"id\":2,\"uuid\":\"\xc0\x80\"}"},
            };
            const auto name = mode.substr(std::string("session_json_").size());
            if (name == "valid") {
                const auto text = R"({"op":"generate","id":2,"uuid":"B","items":[{"k":"中:\"\\:"},{"k":"\ud83d\ude80"}]})";
                stream.Put(SessionPair::RawFrame(text));
                Require(service.Read(command) && command["uuid"].string_value() == "B" &&
                        command["items"][0]["k"].string_value() == "中:\"\\:" &&
                        command["items"][1]["k"].string_value() == "\xf0\x9f\x9a\x80", "lost escaped text");
            } else if (name == "precision") {
                stream.Put(SessionPair::RawFrame(
                    R"({"op":"generate","id":2,"uuid":"B","request":{"temperature":1e-15,)"
                    R"("top_p":0.3333333333333333,"repeat_penalty":1.0000000000000002,)"
                    R"("seed":4294967295,"token_ids":[12,34]}})"));
                Require(service.Read(command) && command["uuid"].string_value() == "B", "lost sampling command");
                end["request"] = command["request"];
            } else {
                stream.Put(SessionPair::RawFrame(malformed.at(name)));
                if (name == "cancel") Require(shutdown(stream.fds[1], SHUT_WR) == 0, "end cancellation stream");
                expected = name == "overflow" || name == "surrogate" || name == "utf8" ?
                    "invalid session JSON value" : name == "badkey" ? "invalid session JSON key" :
                    "duplicate session JSON key";
            }
        } else if (mode == "session_token_identity" || mode == "session_load_identity") {
            stream.Put(second);
            Require(service.Read(command) && command == b, "missing second session command");
            const bool load = mode == "session_load_identity";
            Json::object event{{"event", load ? "load" : "token"}, {"id", 1}};
            if (!load) event["uuid"] = "B";
            std::string error;
            try {
                service.Write(event);
            } catch (const std::runtime_error &failure) {
                error = failure.what();
            }
            Require(error == "unknown session event", "accepted mismatched generation event");
            report["observed"] = error;
            // 错帧不得出队或解除 A 的取消关联。正确的中间事件也不能提前结束 A。
            event["uuid"] = "A";
            service.Write(event);
            stream.Expect(event);
            Require(!service.Cancelled(1) && !service.Cancelled(2), "lost active session request");
        } else if (mode == "session_duplicate") {
            stream.Put(SessionPair::Frame(Json::object{{"op", "generate"}, {"id", 2}, {"uuid", "A"}}));
            expected = "duplicate active session UUID";
        } else if (mode == "session_bad_uuid") {
            stream.Put(SessionPair::Frame(Json::object{{"op", "cancel"}, {"id", 1}, {"uuid", "B"}}));
            expected = "session cancellation UUID mismatch";
        } else if (mode == "session_truncated") {
            stream.Put(second.substr(0, second.size() - 1));
            Require(shutdown(stream.fds[1], SHUT_WR) == 0, "session half close");
            expected = "truncated session request";
        } else if (mode == "session_bad_id") {
            stream.Put(SessionPair::Frame(a));
            expected = "out-of-order session request id";
        } else if (mode == "session_partial") {
            stream.Put(second.substr(0, 6));
            service.Write(token);
            stream.Expect(token);
            stream.Put(second.substr(6));
            Require(service.Read(command) && command == b, "partial command lost");
        } else {
            Require(mode == "session_cancel" || mode == "session_legacy" || mode == "session_pressure",
                    "unknown session case");
            Json large;
            if (mode == "session_pressure") {
                large = Json::object{{"event", "load"}, {"id", 1}, {"uuid", "A"},
                                     {"details", std::string(1 << 20, 'x')}};
                service.Write(large);
                pollfd readable{stream.fds[1], POLLIN, 0};
                Require(poll(&readable, 1, 3000) == 1 && (readable.revents & POLLIN), "missing partial response");
            }
            stream.Put(second);
            if (mode == "session_legacy") {
                const uint32_t id = htonl(1);
                datagram.Put(std::string(reinterpret_cast<const char *>(&id), sizeof(id)));
            } else {
                stream.Put(SessionPair::Frame(Json::object{{"op", "cancel"}, {"id", 2}, {"uuid", "B"}}));
            }
            pollfd interrupt{service.Interrupt(), POLLIN, 0};
            Require(poll(&interrupt, 1, 3000) == 1 && (interrupt.revents & POLLIN), "cancel not delivered");
            Require(service.Cancelled(1) == (mode == "session_legacy"), "wrong A cancellation");
            Require(service.Read(command) && command == b, "missing B during A");
            Require(service.Cancelled(2) == (mode != "session_legacy"), "wrong B cancellation");
            if (mode == "session_pressure") stream.Expect(large);
        }
        if (!expected.empty()) {
            std::string error;
            try {
                service.Read(command);
            } catch (const std::runtime_error &failure) {
                error = failure.what();
            }
            Require(error == expected && !service.Connected(), "expected protocol failure: " + expected);
            report["observed"] = error;
        } else {
            service.Write(result);
            stream.Put(SessionPair::Frame(Json::object{{"op", "cancel"}, {"id", 1}, {"uuid", "A"}}));
            stream.Put(SessionPair::Frame(Json::object{{"op", "shutdown"}, {"id", 3}}));
            Require(service.Read(command) && command["op"].string_value() == "shutdown", "late cancel changed sequence");
            service.Write(end);
            service.Finish();
            stream.Expect(result);
            if (mode == "session_json_precision") {
                // 对照单次报告和常驻帧，保留原始正文给 Python 核对，避免报告再次格式化小数。
                std::string body;
                session::AppendSessionReport(end, body);
                Require(session::ParseSessionObject(body) == Json(end), "changed sampling request");
                stream.ExpectBody(body);
                report["response_json"] = body;
            } else {
                stream.Expect(end);
            }
        }
    }
    Require(OpenFdCount() == baseline, "service thread leaked descriptors");
    report["session_verified"] = true;
    report["reaped"] = true;
}

/**
 * 通过正式服务收发、等待队列与生成会话验证步间交接。仅用主机应答代替设备执行。
 * @param mode 验证队首顺序、等待或活动取消、参数拒绝、管理命令边界。
 * @param report 记录实际提交给模拟 Worker 的请求顺序与执行步数。
 */
void RunQueueCase(const std::string &mode, json11::Json::object &report) {
    using Json = json11::Json;
    const bool invalid = mode == "queue_invalid";
    const bool malformed = mode == "queue_malformed";
    const bool activeCancel = mode == "queue_active_cancel";
    const bool waitingCancel = mode == "queue_wait_cancel";
    const bool clear = mode == "queue_clear";
    Require(invalid || malformed || activeCancel || waitingCancel || clear || mode == "queue_fcfs",
            "unknown queue case");

    const int baseline = OpenFdCount();
    Json::array started;
    int steps = 0, ended = 0;
    GenerationBackend backend;
    backend.ranks = 1;
    backend.validate = [](const auto &prompt, const auto &options, uint32_t vocab) {
        if (vocab != 8 || prompt.size() != 1 || prompt.front() >= vocab || options.maxNewTokens != 2)
            throw std::invalid_argument("invalid queue input");
    };
    backend.submit = [&](const ExecutorCommand &cmd, const GenerationInput &) {
        ExecutorReply reply{8};
        if (cmd.op == ExecutorOp::BeginRequest) {
            Require(started.size() == size_t(ended), "overlapping request allocations");
            started.emplace_back(int(cmd.prompt.at(0)));
        } else if (cmd.op == ExecutorOp::ExecuteBatch) {
            ++steps;
            reply.computed = cmd.start + cmd.count;
            reply.token = 5;
        } else if (cmd.op == ExecutorOp::EndRequest) {
            const auto expected = activeCancel && !ended ? FinishReason::CANCELLED : FinishReason::LENGTH;
            Require(cmd.reason == expected, "wrong queue finish reason");
            ++ended;
        } else {
            Require(cmd.op == ExecutorOp::LoadModel || cmd.op == ExecutorOp::ClearCache ||
                    cmd.op == ExecutorOp::UnloadModel, "unexpected queue command");
        }
        return reply;
    };

    {
        SessionPair stream(SOCK_STREAM);
        ServiceIO io(stream.fds[0], -1);
        ProcessGeneration executor(std::move(backend), "host", "queue");
        const Json::object metadata{{"backend", "host"}, {"workers", Json::array{}}, {"execution", "eager"}};
        session::WaitingSubmissions pending(io, executor, metadata);
        auto uuid = [](int id) { return std::to_string(id) + "0112233445546778899aabbccddeeff"; };
        auto generate = [&](int id) {
            const int input = id == 2 && invalid ? 8 : id;
            const Json ids = id == 2 && malformed ? Json(false) : Json(Json::array{input});
            stream.Put(SessionPair::Frame(Json::object{{"id", id}, {"uuid", uuid(id)}, {"op", "generate"},
                {"request", Json::object{{"token_ids", ids}, {"max_new_tokens", 2}}}}));
        };
        auto cancel = [&](int id) {
            stream.Put(SessionPair::Frame(Json::object{{"id", id}, {"uuid", uuid(id)}, {"op", "cancel"}}));
            pollfd event{io.Interrupt(), POLLIN, 0};
            Require(poll(&event, 1, 3000) == 1 && (event.revents & POLLIN), "queue cancellation timeout");
        };
        auto expectRejected = [&](int id, const std::string &error, bool cancelled) {
            stream.Expect(Json::object{{"event", "result"}, {"id", id}, {"uuid", uuid(id)},
                {"backend", "host"}, {"workers", Json::array{}}, {"execution", "eager"},
                {"status", "FAIL"}, {"reusable", true}, {"admitted", false}, {"cancelled", cancelled},
                {"steps", Json::array{}}, {"cache_after_error", Json::array{Json::object{{"active", false},
                    {"tokens", 0}, {"capacity", 0}, {"device_bytes", 0}}}}, {"error", error}});
        };

        generate(1);
        Json message;
        Require(pending.Read(message) && message["id"].int_value() == 1, "missing A");
        int boundary = 0;
        auto collect = [&] {
            if (++boundary == 1) {
                generate(2);
                if (clear) stream.Put(SessionPair::Frame(Json::object{{"id", 3}, {"op", "clear_prefix_cache"}}));
                else generate(3);
                generate(4);
                cancel(4);
                pending.Collect();
                if (invalid || malformed)
                    expectRejected(2, invalid ? "invalid queue input" : "generation IDs must be array", false);
                if (!clear) expectRejected(4, "generation cancelled", true);
                Require(executor.NextWaiting() == (invalid || malformed ? 3u : 2u), "wrong queue head");
                Require(started.size() == 1 && !steps && !ended, "request allocated during enqueue");
            } else if (waitingCancel || activeCancel) {
                cancel(activeCancel ? 1 : 2);
                pending.Collect();
                if (waitingCancel) expectRejected(2, "generation cancelled", true);
            }
        };
        auto run = [&](int id) {
            const auto result = executor.GenerateNext(id, false, {}, [&] { return io.Cancelled(id); },
                io.Interrupt(), [&] { if (id == 1) collect(); else pending.Collect(); });
            Require(result.tokenIds == std::vector<uint32_t>{5, 5} && result.finishReason == "length",
                    "wrong queue result");
        };
        bool cancelled = false;
        try {
            run(1);
        } catch (const GenerationCancelled &) {
            cancelled = true;
        }
        Require(boundary == 2 && cancelled == activeCancel && ended == 1, "wrong A completion");
        Require(!executor.CancelWaiting(1) && !executor.CancelWaiting(4), "late cancellation accepted");
        auto complete = [&](int id) {
            const Json result = Json::object{{"event", "result"}, {"id", id}, {"uuid", uuid(id)}};
            io.Write(result);
            stream.Expect(result);
        };
        complete(1);

        for (int op = 0; op < 3; ++op) {
            bool refused = false;
            try {
                if (op == 0) executor.Clear();
                if (op == 1) executor.Unload();
                if (op == 2) run(4);
            } catch (const std::logic_error &) {
                refused = true;
            }
            Require(refused && ended == 1, "bypassed queue");
        }
        Json::array expected{1};
        if (!waitingCancel && !invalid && !malformed) expected.emplace_back(2);
        if (!clear) expected.emplace_back(3);
        for (size_t i = 1; i < expected.size(); ++i) {
            const auto id = expected[i].int_value();
            Require(pending.Read(message) && message["id"].int_value() == id, "FCFS order changed");
            run(id);
            complete(id);
        }
        if (clear) {
            Require(pending.Read(message) && message["op"].string_value() == "clear_prefix_cache",
                    "missing clear boundary");
            executor.Clear();
        }
        stream.Put(SessionPair::Frame(Json::object{{"id", 5}, {"op", "shutdown"}}));
        Require(pending.Read(message) && message["id"].int_value() == 5, "wrong shutdown sequence");
        if (clear) expectRejected(4, "generation cancelled", true);
        Require(!executor.NextWaiting() && started == expected && ended == int(expected.size()) &&
                steps == ended * 2 - int(activeCancel), "lost or repeated computation");
        io.Finish();

        // 用不连续的通信序号检查副本内序号。管理命令和校验拒绝没有入队，取消保留原计数。
        GenerationOptions options;
        options.maxNewTokens = 2;
        const uint64_t next = clear || malformed || invalid ? 4 : 5;
        Require(executor.Enqueue(17, uuid(6), {6}, options) == next && executor.NextWaiting() == 17,
                "replica order coupled to connection sequence");
        Require(executor.CancelWaiting(17) && !executor.NextWaiting(), "order probe not cancelled");
        executor.Unload();
    }
    Require(OpenFdCount() == baseline, "queue leaked descriptors");
    report["started"] = std::move(started);
    report["steps"] = steps;
    report["ended"] = ended;
    report["queue_verified"] = true;
    report["reaped"] = true;
}

/**
 * 以固定的加载回执检查 TP1 公共会话的入队前容量判定，不加载模型。
 * @param mode 覆盖整页边界、分块、输出上限、未知容量、页池重建以及完成请求后的上限。
 * @param report 保存模拟传输实际收到的初始化次数及拒绝证据。
 */
void RunResidentCase(const std::string &mode, json11::Json::object &report) {
    using Json = json11::Json;
    const bool fragment = mode == "resident_fragment";
    const bool unknown = mode == "resident_unknown";
    const bool used = mode == "resident_after_use";
    const bool restore = mode == "resident_restore";
    const bool decode = mode == "resident_decode";
    const bool over = mode == "resident_over";
    Require(fragment || unknown || used || restore || decode || over || mode == "resident_below" ||
            mode == "resident_equal", "unknown KV capacity case");

    const int baseline = OpenFdCount();
    const uint64_t pages = unknown ? 0 : fragment ? 48 : 16;
    int begun = 0, ended = 0;
    GenerationBackend backend;
    backend.ranks = 1;
    backend.residentPageTokens = 128;
    backend.validate = [](const auto &, const auto &, uint32_t) {};
    backend.submit = [&](const ExecutorCommand &cmd, const GenerationInput &) {
        ExecutorReply reply{8};
        if (cmd.op == ExecutorOp::LoadModel) reply.kvPages = pages;
        else if (cmd.op == ExecutorOp::BeginRequest) ++begun;
        else if (cmd.op == ExecutorOp::ExecuteBatch) {
            reply.token = 3;
            reply.computed = cmd.start + cmd.count;
        } else if (cmd.op == ExecutorOp::EndRequest) ++ended;
        else Require(cmd.op == ExecutorOp::UnloadModel, "unexpected capacity query");
        return reply;
    };

    const std::string uuid = "00112233445546778899aabbccddeeff";
    GenerationOptions options;
    options.maxNewTokens = decode ? 8192 : 1;
    if (restore) {
        auto other = backend;
        other.submit = [](const ExecutorCommand &command, const GenerationInput &) {
            ExecutorReply reply{8};
            if (command.op == ExecutorOp::LoadModel) reply.kvPages = 32;
            return reply;
        };
        ProcessGeneration first(std::move(other), "first", "fixture");
        Require(first.ResidentLimit().pages == 32, "missing previous capacity");
        first.Unload();
        Require(!first.ResidentLimit().pages, "unload retained capacity");
    }

    // 覆盖各用例的最长位置，独立于本次模拟的 KV 页数和单轮分块上限。
    // 否则长度检查会遮蔽未知容量放行和输出不预占页这两项验证。
    const uint32_t length = fragment ? 8192 : mode == "resident_below" ? 2047 :
                            (over || used || unknown || restore) ? 2049 : 2048;
    const uint32_t context = length + options.maxNewTokens - 1;
    ProcessGeneration executor(std::move(backend), "current", "fixture", fragment ? 128 : 2048,
                               kDefaultGpuMemoryUtilization, {1, 2048}, {}, std::nullopt, 0, context);
    Require(executor.ResidentLimit().pages == pages, "wrong capacity");
    if (used) {
        const auto result = executor.Generate({1}, options, "10112233445546778899aabbccddeeff", false, {}, {});
        Require(result.tokenIds == std::vector<uint32_t>{3} && ended == 1, "invalid warm request");
    }
    bool rejected = false;
    if (fragment) {
        SessionPair stream(SOCK_STREAM);
        ServiceIO io(stream.fds[0], -1);
        const Json::object metadata{{"backend", "host"}, {"workers", Json::array{}}, {"execution", "eager"}};
        session::WaitingSubmissions pending(io, executor, metadata);
        const Json prompt = Json::array(length, Json(1));
        stream.Put(SessionPair::Frame(Json::object{{"op", "generate"}, {"id", 1}, {"uuid", uuid},
            {"request", Json::object{{"token_ids", prompt}, {"max_new_tokens", 1}}}}));
        stream.Put(SessionPair::Frame(Json::object{{"op", "shutdown"}, {"id", 2}}));
        Json message;
        Require(pending.Read(message) && message["id"].int_value() == 2, "oversized request enqueued");
        stream.Expect(Json::object{{"event", "result"}, {"id", 1}, {"uuid", uuid},
            {"backend", "host"}, {"workers", Json::array{}}, {"execution", "eager"}, {"status", "FAIL"},
            {"admitted", false}, {"cancelled", false}, {"reusable", true}, {"steps", Json::array{}},
            {"cache_after_error", session::UnallocatedCache()}, {"error", "kv_cache_capacity_exceeded"},
            {"kv_rejection", Json::object{{"input_tokens", 8192}, {"required_pages", 64},
                {"max_available_pages", 48}, {"max_supported_input_tokens", 6144}}}});
        io.Finish();
        rejected = true;
    } else {
        try {
            const auto order = executor.Enqueue(7, uuid, std::vector<uint32_t>(length, 1), options);
            Require(order == 1 && executor.NextWaiting() == 7 && executor.CancelWaiting(7), "invalid queue order");
        } catch (const KVCapacityExceeded &error) {
            Require(error.requiredPages == 17 && error.limit.pages == 16 && error.inputTokens == 2049,
                    "bad refusal evidence");
            rejected = true;
        }
    }
    Require(rejected == (fragment || used || over || restore) && !executor.NextWaiting(), "wrong capacity verdict");
    Require(executor.Enqueue(8, "20112233445546778899aabbccddeeff", {1}, options) == (rejected ? 1u : 2u) && executor.CancelWaiting(8),
            "refusal consumed queue order");
    executor.Unload();
    Require(begun == int(used) && ended == begun && OpenFdCount() == baseline, "unexpected worker traffic or leak");
    report["rejected"] = rejected;
    report["begun"] = begun;
    report["resident_verified"] = true;
    report["reaped"] = true;
}

/**
 * 用实际加载应答编码核对预热失败类型、候选回退顺序和显式参数保护。
 * @param mode 检查槽数、块长、固定配置或错误身份。
 */
void CheckRoundStartup(const std::string &mode) {
    const bool fixed = mode == "round_fixed";
    const bool mismatch = mode == "round_slot_identity";
    const bool slots = mode != "round_warmup_retry";
    int attempts = 0, restarts = 0;
    auto load = [&](ScheduleCandidate plan, uint32_t limit) {
        ++attempts;
        Require(limit == plan.maxBatchedTokens && attempts == restarts + 1, "wrong load order");
        if (attempts > 1) return;
        Require(plan.maxBatch == 4 && limit == 10, "wrong initial plan");
        ExecutorCommand cmd{ExecutorOp::LoadModel};
        cmd.requestSlots = plan.maxBatch;
        cmd.prefillLimit = limit;
        const auto payload = protocol::EncodeWarmupCapacity(cmd, "no space", slots);
        if (mismatch) --cmd.requestSlots;
        protocol::CheckWarmupCapacity(cmd, payload);
    };

    try {
        const auto plan = SelectSingleSchedule({4, 10}, fixed ? 4 : -1, fixed ? 10 : -1, 10,
                                               load, [&] { ++restarts; }, 16);
        Require(!fixed && !mismatch && attempts == 2 && restarts == 1 &&
                plan.maxBatch == (slots ? 2u : 4u) && plan.maxBatchedTokens == (slots ? 10u : 5u),
                "unexpected retry candidate");
    } catch (const WarmupCapacityError &error) {
        Require(fixed && error.slotsOnly && attempts == 1 && !restarts, "explicit limits changed");
    } catch (const std::runtime_error &error) {
        Require(mismatch && std::string(error.what()) == "unexpected warmup capacity report" &&
                attempts == 1 && !restarts, "wrong capacity identity handling");
    }
}

/**
 * 模拟多条 Worker 连接，用正式控制协议核对各卡资源。故障只发生在最后一张卡。
 * @param cmd 协调器下发的非计算指令或抢占归还。
 * @param local 各卡未注入故障时的基础回执。
 * @param world 本副本卡数。
 * @param fault 指定单一字段异常，空值表示完整确认。
 * @return 正式汇总结果。缺帧、错代或残留占用必须由协议拒绝。
 */
ExecutorReply ReplicaControl(const ExecutorCommand &cmd, const ExecutorReply &local, size_t world,
                             const std::string &fault = "") {
    std::vector<protocol::Message> messages;
    for (size_t rank = 0; rank < world; ++rank) {
        auto sent = cmd;
        auto reply = local;
        if (cmd.op == ExecutorOp::BeginRequest) reply.usage.bytes = 64 + rank;
        if (rank + 1 == world) {
            if (fault == "restore") {
                reply.computed = 256;
                reply.usage.pages = 2;
            }
            if (fault == "missing") break;
            if (fault == "occupied") reply.usage.bytes = 1;
            if (fault == "stale") --sent.key.generation;
            if (fault == "point") ++sent.release.value().accepted;
            if (fault == "vocab") ++reply.vocab;
            if (fault == "slot") reply.usage.slots = 0;
            if (fault == "sample") reply.token = 1;
        }
        messages.push_back({protocol::Kind::ExecutorReply, 11, 8, protocol::EncodeReply(sent, reply, rank)});
    }
    return protocol::DecodeGroupControlReply(cmd, messages, world);
}

/**
 * 在四条套接字上执行正式恢复交换。前三张卡必须先收到可用批次，最后一张卡才会发出初始化回执。
 * @param begin 由正式抢占后产生的第二代初始化指令。
 * @param plans 前缀恢复期间只有独立任务，从零重算可带首块。
 * @param mode 在恢复重试用例中指定需模拟的位置失效、通信错误或同批共享来源。
 * @param mismatch 最后一个恢复位置与其余卡不一致。
 * @param stale 最后一个批次回执沿用上一条指令的序号。
 * @param report 分别记录末卡确认前收到任务、交回完整进度的连接序号。
 * @return 正式协议解码结果。任何等待顺序错误均在有界期限内失败。
 */
RestoreBatchReply CheckIndependentExchange(const ExecutorCommand &begin, const std::vector<ExecutorCommand> &plans,
                                            const std::string &mode, bool mismatch, bool stale,
                                            json11::Json::object &report) {
    using namespace protocol;
    using namespace std::chrono_literals;
    std::vector<std::unique_ptr<SessionPair>> channels;
    WaitContext watch;
    watch.session = 11;
    for (int i = 0; i < 4; ++i) {
        channels.push_back(std::make_unique<SessionPair>(SOCK_STREAM | SOCK_NONBLOCK));
        watch.workers.push_back({i, channels.back()->fds[0], -1, -1});
    }

    uint64_t sequence = 50;
    const auto deadline = protocol::Clock::now() + 5s;
    auto wake = std::make_shared<SchedulerWake>();
    WorkerReceipt progress(wake);
    auto transaction = std::async(std::launch::async, [&] {
        return ExchangeRestoreBatch(watch, sequence, 4s, begin, plans, DecodeGraphs{}, &progress);
    });
    for (const auto &pair : channels) {
        const auto message = Receive(pair->fds[1], deadline);
        Validate(message, Kind::ExecutorCommand, watch.session, 51);
        Require(message.payload == EncodeCommand(begin), "unexpected restore frame");
    }

    json11::Json::array early, observed;
    const bool restart = !begin.restoreLimit;
    const bool retry = mode.rfind("tp_retry_", 0) == 0;
    const bool zero = mode == "tp_retry_zero" || mode == "tp_retry_lost_room";
    const std::vector<int> order = restart ? std::vector<int>{0, 3, 1, 2} : std::vector<int>{2, 0, 1, 3};
    for (int rank : order) {
        const int fd = channels[rank]->fds[1];
        Message unsolicited{};
        Require(!TryReceive(fd, unsolicited), "sent before local confirmation");
        ExecutorReply local{64};
        local.computed = restart ? 0 : (rank == order.back() && mismatch ? 256 : 512);
        if (retry && rank == 1) {
            local.declinedPrefix = local.computed;
            local.computed = 0;
        }
        local.usage.pages = local.computed / 128;
        local.usage.slots = 1;
        Send(fd, {Kind::ExecutorReply, watch.session, 51, EncodeReply(begin, local, rank)}, deadline);

        const auto message = Receive(fd, deadline);
        Validate(message, Kind::ExecutorCommand, watch.session, 52);
        Require(message.payload == EncodePlans(plans), "changed batch during readmission");
        if (rank != order.back()) early.emplace_back(rank);
        // 恢复位置冲突必须先于独立批次超时报错。该用例特意不提供最后一张卡的计算回执。
        if (mismatch && rank == order.back()) continue;

        std::vector<ExecutorReply> completed;
        for (const auto &plan : DecodePlans(message.payload)) {
            ExecutorReply reply{64};
            reply.computed = plan.start + plan.count;
            reply.usage.slots = 1;
            reply.usage.pages = (reply.computed + 127) / 128;
            if (plan.step) reply.token = uint32_t(plan.key.uuid[0] >> 4) * 8 + plan.step;
            completed.push_back(reply);
        }
        // 独立请求先写一页，恢复重试尚未领取另外两页。此时 15 页余量仍是合法证据。
        if (mode == "tp_retry_short") completed.back().readyPages = 15;
        if (zero) {
            // 独立请求占一页。除拒绝恢复的卡外，其余三卡仍各持有四页旧引用。
            completed.back().readyPages = 11;
            completed.back().safePages = rank == 1 ? 15 : 11;
        }
        const uint64_t replySequence = rank == order.back() && stale ? 51 : 52;
        Send(fd, {Kind::ExecutorReply, watch.session, replySequence, EncodePlanReplies(plans, completed, rank)},
             deadline);
        if (rank == order.back()) continue;

        // 在末卡尚未确认的条件下检查本卡进度。未观察到进度前不允许下一张卡给出回执。
        std::unique_lock<std::mutex> lock(wake->mutex);
        Require(wake->available.wait_until(lock, deadline, [&] { return progress.HasBatches(lock); }) &&
                !progress.Ready(lock), "restore blocked independent progress");
        lock.unlock();
        const auto events = progress.TakeBatches();
        Require(events.size() == 1 && events.front().rank == size_t(rank) && events.front().vocab == 64 &&
                events.front().rows.size() == plans.size(), "incorrect early restore rank");
        for (size_t i = 0; i < plans.size(); ++i) {
            const auto &row = events.front().rows[i];
            Require(row.key == plans[i].key && !row.skipped && row.start == plans[i].start &&
                    row.computed == completed[i].computed && row.usage.pages == completed[i].usage.pages &&
                    row.usage.slots == 1, "wrong row during independent progress");
        }
        observed.emplace_back(int(events.front().rank));
    }
    report["early_ranks"] = early;
    report["progress_ranks"] = observed;
    json11::Json::array limits;
    if (retry && !stale) {
        // 独立批次不能再次出现。每张卡仅接收带相同代次的缩短指令，第二次故障换一张卡。
        const bool twice = mode == "tp_retry_cold" || zero;
        const uint32_t second = zero ? 128 : 256;
        for (uint32_t i = 0; i < (twice ? 2u : 1u); ++i) {
            const uint64_t serial = 53 + i;
            const uint32_t position = i ? second : 512;
            for (int rank : order) {
                const auto fd = channels[rank]->fds[1];
                const auto frame = Receive(fd, deadline);
                Validate(frame, Kind::ExecutorCommand, watch.session, serial);
                const auto next = DecodeCommand(frame.payload);
                Require(next.op == ExecutorOp::BeginRequest && next.key == begin.key && next.prompt.empty() &&
                        next.retryPrefix == position && next.restoreLimit == position - 128 &&
                        next.restorePages == next.restoreLimit / 128, "invalid reduced restore frame");
                if (rank == order.front()) {
                    limits.emplace_back(int(next.restoreLimit));
                    report["retry_limits"] = limits;
                }

                ExecutorReply local{64};
                local.computed = i ? 0 : second;
                if (twice && !i && rank == 0) {
                    local.declinedPrefix = second;
                    local.computed = 0;
                }
                if (zero && !local.declinedPrefix) {
                    local.readyPages = 11;
                    if (!i || mode != "tp_retry_lost_room") local.safePages = i ? 15 : 14;
                }
                if (mode == "tp_retry_mismatch" && rank == order.back()) local.computed = 128;
                if (mode == "tp_retry_short") local.readyPages = 13;
                if (mode == "tp_retry_shared") {
                    // 独立批次恰好发布本次领取的两页。控制端须先验证该批，再接受共享来源。
                    local.sharedPages = 2;
                    local.sharedWith = {plans.front().key};
                }
                local.usage = {local.computed / 128, 1, 0};
                const bool wrong = mode == "tp_retry_stale" && rank == order.back();
                Send(fd, {Kind::ExecutorReply, watch.session, wrong ? serial - 1 : serial,
                          EncodeReply(next, local, rank)}, deadline);
            }
        }
    }

    auto drained = [&] {
        Require(sequence == 52 + limits.size(), "wrong restore command sequence");
        Require(progress.TakeBatches().empty(), "duplicate independent progress");
        for (const auto &pair : channels) {
            Message extra{};
            Require(!TryReceive(pair->fds[1], extra), "duplicate batch after recovery");
        }
    };
    RestoreBatchReply result;
    try {
        result = transaction.get();
    } catch (...) {
        drained();
        throw;
    }
    drained();
    Require(result.retried == retry, "incorrect retry marker");
    if (zero) {
        Require(result.batch.size() == 1 && result.batch.back().safePages == 11 &&
                result.initialization.readyPages == 11,
                "incorrect independent or rollback page evidence");
        if (mode == "tp_retry_zero") {
            Require(result.initialization.safePages == 15, "missing final rollback page capacity");
            report["retry_safe_pages"] = json11::Json::array{
                int(*result.batch.back().safePages), int(*result.initialization.safePages)};
        }
    }
    return result;
}

/**
 * 通过正式调度器将两个请求推进到跨页抢占，再延迟第二代的 TP4 初始化回执。
 * 交接期间取消后继排队项、插入新请求、处理过期项，验证共同恢复与从零重算的下发时机。
 * @param mode 覆盖正常恢复、两类请求的取消、超时、缺卡、恢复位置不一致和批次回执序号错误。
 * @param report 只记录四卡主机协议和调度证据，不代表实际 NCCL 或模型计算。
 */
void CheckRestoreWait(const std::string &mode, json11::Json::object &report) {
    using Clock = AdmissionTicket::Clock;
    constexpr size_t world = 4;
    const bool restart = mode.rfind("tp_recompute_", 0) == 0;
    const bool split = mode == "tp_recompute_split" || mode == "tp_recompute_split_cancel";
    const bool retry = mode.rfind("tp_retry_", 0) == 0;
    const bool shared = mode == "tp_retry_shared";
    const bool lostRoom = mode == "tp_retry_lost_room";
    const bool zero = mode == "tp_retry_zero" || lostRoom;
    const bool failedRetry = mode == "tp_retry_mismatch" || mode == "tp_retry_stale";
    const bool paired = retry || mode.rfind("deadline_restore_peer_", 0) == 0 || mode == "tp_recompute_peer";
    const uint32_t boundary = restart ? 1024 : 512;
    const uint32_t firstCount = split ? boundary - 1 : boundary + 1;
    const auto restored = retry ? (mode == "tp_retry_cold" || zero ? 0u : 256u) : boundary;
    const bool cancelPeer = mode == "deadline_restore_peer_discard" || mode == "tp_retry_discard";
    const bool stale = mode == "deadline_restore_peer_stale" || mode == "tp_recompute_stale" ||
                       mode == "tp_retry_batch_stale";
    const bool cancel = mode == "deadline_restore_cancel" || mode == "deadline_restore_peer_cancel" ||
                        mode == "tp_recompute_cancel" || mode == "tp_recompute_split_cancel" || mode == "tp_retry_cancel";
    const bool timeout = mode == "deadline_restore_timeout";
    const bool missing = mode == "deadline_restore_missing";
    const bool mismatch = mode == "deadline_restore_mismatch" || mode == "deadline_restore_peer_mismatch";
    Require(mode == "deadline_restore_ok" || mode == "deadline_restore_peer_ok" || cancel || timeout ||
            missing || mismatch || stale || cancelPeer || split || mode == "tp_recompute_ok" ||
            mode == "tp_recompute_peer" || mode == "tp_retry_short" || mode == "tp_retry_cold" ||
            shared || failedRetry || zero, "unknown restore case");

    std::map<uint32_t, uint64_t> allocations;
    std::map<uint32_t, GenerationResult> results;
    std::optional<ExecutorCommand> pending;
    std::shared_ptr<WorkerReceipt> signal;
    std::promise<ExecutorReply> response;
    std::promise<RestoreBatchReply> combined;
    std::vector<ExecutorCommand> dispatched;
    bool interrupted = false, acknowledged = false, resumed = false, preempted = false;
    auto number = [](const ExecutorCommand &cmd) { return uint32_t(cmd.key.uuid[0] >> 4); };
    GenerationBackend backend;
    backend.ranks = world;
    backend.residentPageTokens = 128;
    backend.validate = [](const auto &, const auto &, uint32_t) {};
    backend.submit = [&](const ExecutorCommand &cmd, const GenerationInput &) {
        ExecutorReply reply{64};
        if (cmd.op == ExecutorOp::LoadModel) {
            reply.kvPages = 16;
            reply.rankKVPages.assign(world, reply.kvPages);
            return reply;
        }
        if (cmd.op == ExecutorOp::UnloadModel) {
            Require(allocations.empty(), "unload before release");
        } else {
            const auto id = number(cmd);
            Require(!pending && allocations.at(id) == cmd.key.generation, "unexpected control or premature release");
            if (cmd.release) {
                Require(!preempted && id == 2 && cmd.release->computed == boundary && cmd.release->accepted == 2,
                        "unexpected preemption");
                preempted = true;
            } else Require(cmd.op == ExecutorOp::EndRequest, "synchronous begin");
            if (shared && (id == 2 || id == 7) && allocations.count(7) && allocations.count(2))
                reply.sharedPages = 2;
            allocations.erase(id);
            if (mode == "tp_retry_short" && acknowledged) reply.readyPages = 9;
            if (zero && acknowledged) reply.safePages = reply.readyPages = 9;
        }
        return ReplicaControl(cmd, reply, world);
    };
    backend.beginAsync = [&](const ExecutorCommand &cmd, auto receipt) {
        Require(cmd.op == ExecutorOp::BeginRequest && !pending &&
                allocations.emplace(number(cmd), cmd.key.generation).second, "overlapping initialization");
        pending = cmd;
        signal = std::move(receipt);
        response = std::promise<ExecutorReply>();
        return response.get_future();
    };
    if (paired || restart) {
        backend.restoreBatchAsync = [&](const ExecutorCommand &cmd, const auto &plans, auto receipt) {
            Require(!pending && dispatched.empty() && cmd.key.generation == 2 && number(cmd) == 2 &&
                    allocations.emplace(2, 2).second, "unexpected paired initialization");
            Require(plans.size() == size_t(paired) + size_t(restart), "wrong readmission batch size");
            if (paired) Require(number(plans.front()) == 7 && plans.front().step == 1 && !plans.front().start &&
                                plans.front().count == (shared ? 256u : 1u), "incorrect independent batch");
            if (restart) {
                const auto &first = plans.back();
                Require(first.key == cmd.key && !first.start && first.phase == Phase::Prefill &&
                        first.count == firstCount && first.step == (split ? 0u : 3u), "incorrect recompute input");
                report["first_count"] = int(first.count);
                report["first_step"] = int(first.step);
            }
            dispatched = plans;
            pending = cmd;
            signal = std::move(receipt);
            return combined.get_future();
        };
    }
    backend.batch = [&](const std::vector<ExecutorCommand> &plans) {
        Require(!pending, "submitted before confirmation");
        std::vector<ExecutorReply> replies;
        for (const auto &cmd : plans) {
            const auto id = number(cmd);
            Require(allocations.at(id) == cmd.key.generation && id != 3 && id != 6 && id != 7, "invalid batch membership");
            if (cmd.key.generation == 2) {
                Require(id == 2 && acknowledged && !cancel && !timeout && !resumed && (!restart || split) &&
                        cmd.start == (split ? firstCount : restored) && cmd.count == (split ? 2u : boundary + 1 - restored) &&
                        cmd.step == 3, "invalid restored continuation");
                resumed = true;
                if (retry) report["resume_count"] = int(cmd.count);
            }
            ExecutorReply reply{64};
            reply.computed = cmd.start + cmd.count;
            reply.usage.slots = 1;
            reply.usage.pages = (reply.computed + 127) / 128;
            if (cmd.step) reply.token = id * 8 + cmd.step;
            replies.push_back(reply);
        }
        // 恢复完成后，目标请求最多五页，两条独立请求各一页。保守保留其余九页的反馈。
        if (mode == "tp_retry_short" && acknowledged) replies.back().readyPages = 9;
        if (zero && acknowledged) replies.back().safePages = replies.back().readyPages = 9;
        std::vector<protocol::Message> messages;
        for (size_t rank = 0; rank < world; ++rank)
            messages.push_back({protocol::Kind::ExecutorReply, 11, 9, protocol::EncodePlanReplies(plans, replies, rank)});
        return protocol::DecodeGroupPlanReplies(plans, messages, world);
    };

    std::optional<PrefixOptions> prefix;
    if (!restart) prefix = PrefixOptions{256};
    ProcessGeneration generation(std::move(backend), "host", "restore", split ? firstCount : 2048,
                                 0.9, {3, 2048}, {paired}, prefix);
    GenerationEvents events;
    events.wake = std::make_shared<SchedulerWake>();
    const auto due = timeout ? Clock::now() + std::chrono::seconds(1) : Clock::time_point::max();
    auto enqueue = [&](uint32_t id) {
        GenerationOptions options;
        options.maxNewTokens = id <= 2 ? 3 : 1;
        const auto deadline = id == 6 ? Clock::now() : id == 2 ? due : Clock::time_point::max();
        const RequestPriority priority(id == 7 ? "-1" : "0");
        const bool source = shared && id == 7;
        const auto length = id == 1 ? 2047 - boundary : id == 2 ? boundary - 1 : source ? 256u : 1u;
        generation.Enqueue(id, std::to_string(id) + "0112233445546778899aabbccddeeff",
                           std::vector<uint32_t>(length, source ? 2u : id), options, priority, deadline);
    };
    events.cancelled = [&](uint32_t id) {
        return interrupted && ((id == 2 && cancel) || (id == 7 && cancelPeer));
    };
    events.done = [&](uint32_t id, const GenerationResult &result, const std::string &error) {
        Require(!allocations.count(id) && results.emplace(id, result).second, "duplicate or premature completion");
        Require(error.empty() == (id != 3 && id != 6 && !(id == 2 && (timeout || cancel)) && !(id == 7 && cancelPeer)),
                "wrong terminal error");
        if (id == 3) Require(!acknowledged && !result.admitted && result.finishReason == "cancelled",
                             "waiting cancellation did not precede handoff");
        if (id == 6) Require(!acknowledged && !result.admitted && result.finishReason == "timeout",
                             "waiting expiry blocked by initialization");
    };
    events.wait = [&](const WorkerReceipt &receipt, Clock::time_point deadline) {
        Require(pending && signal.get() == &receipt, "wrong transaction");
        const auto &cmd = *pending;
        const bool restore = cmd.key.generation == 2;
        if (restore && !interrupted) {
            Require(preempted && number(cmd) == 2 && cmd.restoreLimit == (restart ? 0u : boundary) &&
                    cmd.restorePages == (restart ? 0u : 4u) && cmd.prompt.size() == boundary + 1 &&
                    cmd.prompt[boundary - 1] == 17 && cmd.prompt[boundary] == 18 && cmd.step == 2,
                    "reentry lost request history");
            Require(generation.CancelWaiting(3, &events) && results.count(3), "next waiting request not cancelled");
            enqueue(5);
            enqueue(6);
            if (timeout) {
                Require(deadline == due, "restore deadline lost");
                std::this_thread::sleep_until(due);
            }
            interrupted = true;
            return false;
        }
        if (restore) Require(results.count(6) && !results.count(2) && !resumed, "wrong delayed handoff");
        if (restore && (paired || restart)) {
            Require(!dispatched.empty(), "missing readmission batch");
            try {
                combined.set_value(CheckIndependentExchange(cmd, dispatched, mode, mismatch, stale, report));
                acknowledged = true;
            } catch (...) {
                combined.set_exception(std::current_exception());
            }
            pending.reset();
            signal->Publish();
            return true;
        }
        ExecutorReply reply{64};
        reply.usage.slots = 1;
        if (restore) {
            reply.computed = 512;
            reply.usage.pages = 4;
        }
        try {
            response.set_value(ReplicaControl(cmd, reply, world, restore && missing ? "missing" :
                                              restore && mismatch ? "restore" : ""));
            if (restore) acknowledged = true;
        } catch (...) {
            response.set_exception(std::current_exception());
        }
        pending.reset();
        signal->Publish();
        return true;
    };

    // 两请求首轮合计占 16 页，下一步恰好写满各自的尾页。再推进时两项均需新页。
    enqueue(1);
    enqueue(2);
    for (int i = 0; i < 3; ++i) generation.Advance(events);
    Require(preempted && results.at(1).tokenIds == std::vector<uint32_t>{9, 10, 11} &&
            generation.NextWaiting() == 2, "expected preempted request");
    // 让请求 7 在被抢占的请求前获得独立的输入、页和状态槽。
    if (paired) enqueue(7);
    enqueue(3);
    enqueue(4);
    bool budgetChecked = false;
    events.budget = [&](BudgetPoint point, uint32_t id, AdmissionRoom room) {
        if (point != BudgetPoint::Candidate || id != 4) return;
        const bool stopped = cancel || timeout;
        const uint32_t extra = paired ? 1 : 0;
        const auto charged = restart ? firstCount : (stopped ? 0u : boundary + 1 - restored);
        const auto pages = restart ? (firstCount + 127) / 128 : (stopped ? restored / 128 : 5u);
        // 已共享的两页由独立请求首次领取，恢复不重复计费。
        const auto peerTokens = shared ? 256u : extra;
        const auto extraPages = shared ? 0u : extra;
        if (retry) {
            report["remaining_tokens"] = int(room.tokens);
            report["remaining_pages"] = int(room.pages);
        }
        Require(acknowledged && room.slots == 2 - extra && room.stateSlots == 2 - extra &&
                room.tokens == 2048 - charged - peerTokens && room.pages == 16 - pages - extraPages,
                "unconfirmed resource reuse or incorrect token charge");
        budgetChecked = true;
    };
    try {
        generation.Advance(events);
    } catch (const std::runtime_error &error) {
        const std::string expected = lostRoom ? "missing post-retry KV capacity" :
                                     stale && restart ? "rank 2: process TP session/sequence mismatch" :
                                     (stale || mode == "tp_retry_stale") ? "rank 3: process TP session/sequence mismatch" :
                                     missing ? "incomplete TP control replies" :
                                               "rank=3 inconsistent TP control progress";
        Require((missing || mismatch || stale || failedRetry || lostRoom) && error.what() == expected &&
                interrupted && acknowledged == lostRoom &&
                !resumed && allocations.count(2) && !results.count(2) && !results.count(7), "unsafe partial recovery");
        report["failure"] = error.what();
        return;
    }
    Require(!missing && !mismatch && !stale && !failedRetry && !lostRoom && interrupted && acknowledged &&
            budgetChecked && results.count(4) && generation.NextWaiting() == 5 && !results.count(5),
            "unexpected admission during restore");
    if (paired) {
        const auto &peer = results.at(7);
        Require(cancelPeer ? (peer.tokenIds.empty() && peer.finishReason == "cancelled") :
                             (peer.tokenIds == std::vector<uint32_t>{57} && peer.finishReason == "length"),
                "wrong independent completion");
        report["peer_finish"] = peer.finishReason;
    }
    events.budget = {};
    const bool stopped = cancel || timeout;
    if (split && !stopped) Require(!results.count(2), "intermediate recompute sampled");
    generation.Advance(events);
    const auto &result = results.at(2);
    const std::vector<uint32_t> expected = stopped ? std::vector<uint32_t>{17, 18} : std::vector<uint32_t>{17, 18, 19};
    Require(resumed == (!stopped && (!restart || split)) && result.tokenIds == expected &&
            result.restoredTokens == ((restart || stopped) ? 0u : restored)
            && result.finishReason == (cancel ? "cancelled" : timeout ? "timeout" : "length"), "bad restore output");
    generation.RequireIdle();
    generation.Unload();
    Require(results.at(4).tokenIds == std::vector<uint32_t>{33} && results.at(5).tokenIds == std::vector<uint32_t>{41},
            "unrelated output lost");
    report["restored_tokens"] = int(result.restoredTokens);
    report["finish_reason"] = result.finishReason;
    if (restart) {
        report["tail_count"] = resumed ? 2 : 0;
        report["output_count"] = int(result.tokenIds.size());
    }
    report["handoff_verified"] = true;
}

/**
 * 检查重算首块的提交与完成边界。先完成一次分配和抢占，确保受测对象具有真实的新代次。
 * @param mode 单项错误来源，覆盖待协商前缀、旧代次、错误起点、过早采样和未确认分配。
 * @param report 记录首次拒绝的阶段及未被错误推进的计算位置。
 */
void CheckRecomputeGuard(const std::string &mode, json11::Json::object &report) {
    RequestLifecycle request({1}, 4, 257);
    request.Enqueue();
    request.Admit();
    const auto old = request.Key();
    for (size_t rank = 0; rank < 4; ++rank) {
        request.AllocationSubmitted(old, rank);
        request.Allocated(old, rank);
    }
    request.Preempt(old);
    request.GroupReleased(old);
    request.Admit();

    auto begin = PlanGenerationBegin(request, std::vector<uint32_t>(257, 1), {}, 259);
    auto first = PlanGenerationStep(request, 128, false);
    for (size_t rank = 0; rank < 4; ++rank) request.AllocationSubmitted(begin.key, rank);
    if (mode == "tp_recompute_guard_pending") {
        request.SubmittedRecompute(begin, first);
        for (size_t rank : {0, 3, 1}) {
            request.Allocated(begin.key, rank);
            request.Execute(begin.key, rank, Phase::Prefill);
        }
        try {
            request.ForwardCompleted(first, 128);
            throw std::runtime_error("progress published before last allocation");
        } catch (const std::logic_error &error) {
            Require(std::string(error.what()) == "unconfirmed recompute allocation", "unexpected guard");
        }
        Require(request.Counts().planned == 128 && !request.Counts().computed, "unexpected pending progress");
        request.Allocated(begin.key, 2);
        request.Execute(begin.key, 2, Phase::Prefill);
        Require(request.ForwardCompleted(first, 128), "confirmed progress lost");
        report["rejected_at"] = "completion";
    } else {
        if (mode == "tp_recompute_guard_prefix") begin.restoreLimit = 128;
        else if (mode == "tp_recompute_guard_generation") first.key = old;
        else if (mode == "tp_recompute_guard_position") first.start = 1;
        else if (mode == "tp_recompute_guard_sample") first.step = 1;
        else throw std::invalid_argument("unknown recompute guard");
        try {
            request.SubmittedRecompute(begin, first);
            throw std::runtime_error("unsafe early submission");
        } catch (const std::logic_error &error) {
            Require(std::string(error.what()) == "invalid pending recompute", "wrong submission guard");
        }
        Require(!request.Counts().planned && !request.HasPendingStep(), "rejected plan retained");
        // 故意不给有效连接。协议若越过发送前校验，序号会被占用且收发失败。
        protocol::WaitContext watch;
        watch.workers.assign(4, protocol::WorkerWatch{0, -1, -1, -1});
        uint64_t sequence = 50;
        try {
            protocol::ExchangeRestoreBatch(watch, sequence, std::chrono::milliseconds(20), begin, {first});
            throw std::runtime_error("invalid batch sent");
        } catch (const std::invalid_argument &error) {
            Require(sequence == 50 && std::string(error.what()) == "invalid independent restore batch",
                    "incorrect wire guard");
        }
        report["rejected_at"] = "submission";
    }
    report["computed"] = int(request.Counts().computed);
}

/**
 * 单独检验错误回执和抢占后的生命周期。所有资源均为主机记录。
 * @param mode 指定一种错误、重复确认或部分保留。
 * @param world 参与卡数。
 * @param report 只在核对异常来源后写入证据。
 */
void CheckReplicaControl(const std::string &mode, size_t world, json11::Json::object &report) {
    RequestLifecycle request({1}, world, 3);
    request.Enqueue();
    const auto allocate = [&] {
        request.Admit();
        const auto key = request.Key();
        for (size_t rank = 0; rank < world; ++rank) {
            request.AllocationSubmitted(key, rank);
            request.Allocated(key, rank);
        }
        return key;
    };
    auto key = allocate();
    if (mode == "stale") {
        request.Preempt(key);
        ReplicaControl(request.PlanPreemptRelease(), ExecutorReply{32}, world);
        request.GroupReleased(key);
        key = allocate();
        Require(key.generation == 2, "failed to create second generation");
    }
    request.Preempt(key);
    if (mode == "retained") {
        request.ConfirmRetained(key, world - 1, 0, 0);
        try { request.PlanPreemptRelease(); }
        catch (const std::logic_error &error) {
            Require(std::string(error.what()) == "no complete preempted allocation to release", error.what());
            report["retained"] = true;
            return;
        }
        throw std::runtime_error("released retained resources");
    }
    auto cmd = request.PlanPreemptRelease();
    ExecutorReply reply{32};
    if (mode == "duplicate") {
        ReplicaControl(cmd, reply, world);
        request.GroupReleased(key);
        request.GroupReleased(key);
        request.Admit();
        Require(request.Key().generation == 2 && request.CanInitialize(), "duplicate release changed allocation");
        report["generation"] = int(request.Key().generation);
        return;
    }

    const std::map<std::string, std::string> reasons{
        {"missing", "incomplete TP control replies"}, {"stale", "executor reply identity mismatch"},
        {"point", "allocation release progress mismatch"}, {"vocab", "inconsistent TP control progress"},
        {"slot", "invalid executor progress or usage"}, {"sample", "invalid executor progress or usage"},
        {"occupied", "invalid executor progress or usage"}, {"query", "expected group control command"}
    };
    const auto expected = reasons.at(mode);
    if (mode == "slot") {
        cmd = ExecutorCommand{ExecutorOp::BeginRequest, key};
        reply.usage.slots = 1;
    } else if (mode == "sample" || mode == "occupied") {
        cmd = ExecutorCommand{ExecutorOp::EndRequest, key};
        cmd.reason = FinishReason::LENGTH;
    } else if (mode == "query") {
        cmd = ExecutorCommand{ExecutorOp::QueryState, key};
    }
    try { ReplicaControl(cmd, reply, world, mode); }
    catch (const std::exception &error) {
        const auto prefix = mode == "missing" || mode == "query" ? std::string{} :
                            "rank=" + std::to_string(world - 1) + " ";
        Require(error.what() == prefix + expected, error.what());
        if (mode == "query") {
            Require(request.AllInUse() && request.Status() == RequestLifecycle::State::Waiting,
                    "read-only query changed request");
        } else {
            request.GroupLost();
            for (size_t rank = 0; rank < world; ++rank)
                Require(request.ResourceAt(rank) == RequestLifecycle::Resource::Unknown, "released unknown resource");
            Require(request.Status() == RequestLifecycle::State::Finishing, "premature completion");
        }
        report["failure"] = error.what();
        return;
    }
    throw std::runtime_error("accepted malformed group control");
}

/**
 * 固定在两块原始输入之间，只改变重算所需的证据，直接调用正式故障分类条件。
 * @param mode 分别检查只剩前半段输入、已有本地输出但服务未交付。
 * @param report 保存正常对照和拒绝理由的判定数据，不访问设备或构造服务成功响应。
 */
void CheckPrefillEvidence(const std::string &mode, json11::Json::object &report) {
    std::vector<uint32_t> prompt(8192, 1);
    RequestLifecycle request({1}, 1, prompt.size());
    request.Enqueue();
    request.Admit();
    const auto key = request.Key();
    request.AllocationSubmitted(key, 0);
    request.Allocated(key, 0);
    request.Execute(key, 0, Phase::Prefill);
    const auto first = PlanGenerationStep(request, 4096, false);
    request.Submitted(first);
    Require(request.ForwardCompleted(first, 4096) && !request.HasPendingStep(), "missing first Prefill block");

    GenerationResult result;
    GenerationEvents events;
    events.noOutput = [](uint32_t id) { return id == 1; };
    const auto restartError = [&] { return events.PrefillRestartError(1, request, prompt.size(), result); };
    report["intact"] = restartError() == nullptr;
    Require(report.at("intact").bool_value(), "complete prompt refused");
    if (mode == "handoff_input") {
        // 已确认位置仍有效，但丢失了尚未执行的输入，不能只重放已计算部分。
        prompt.resize(request.Counts().computed);
    } else {
        // 控制线程已持有结果时，即使服务尚未发出 Token 也不能重算。
        result.tokenIds.push_back(7);
    }
    report["computed"] = int(request.Counts().computed);
    report["retained_input"] = int(prompt.size());
    report["local_output"] = int(result.tokenIds.size());
    const auto *error = restartError();
    report["restart_allowed"] = error == nullptr;
    Require(error != nullptr, "replayed unsafe Prefill");
    report["interruption"] = error;
    report["shape"] = "host Prefill recovery evidence at 4096/8192";
}

/**
 * 用前后两组独立的主机回执驱动正式入队、组批、故障隔离和终态交付。
 * @param mode 指定在分块输入、初始化、Decode 或清理发生的故障。
 * @param report 保存新组准入顺序、输出和原请求的终止原因。没有真实设备或模型。
 */
void CheckRequestHandoff(const std::string &mode, json11::Json::object &report) {
    using Clock = AdmissionTicket::Clock;
    const bool cleanup = mode == "handoff_cleanup";
    const bool decode = mode == "handoff_decode";
    const bool loading = mode == "handoff_stop_cancel" || mode == "handoff_stop_deadline";
    const bool race = mode == "handoff_stop_race";
    const bool cancel = mode == "handoff_cancel" || mode == "handoff_stop_cancel" || race;
    const bool timeout = mode == "handoff_timeout" || mode == "handoff_stop_deadline";
    const bool priority = mode == "handoff_priority";
    const bool missing = mode == "handoff_unknown";
    const bool begin = mode == "handoff_begin";
    Require(cleanup || decode || cancel || timeout || priority || missing || begin || mode == "handoff_prefill",
            "unknown request handoff");
    const uint32_t length = cleanup || decode ? 1 : 5;
    bool failed = false, replacing = false;
    std::vector<uint32_t> admitted;
    std::map<uint32_t, GenerationResult> results;
    std::map<uint32_t, std::vector<uint32_t>> outputs;
    std::map<uint32_t, std::string> errors;
    const auto fail = [&] {
        failed = true;
        throw std::runtime_error("lost test group");
    };

    GenerationBackend backend;
    backend.ranks = 1;
    backend.residentPageTokens = 2;
    backend.validate = [](const auto &, const auto &, uint32_t) {};
    backend.submit = [&](const ExecutorCommand &cmd, const GenerationInput &) {
        ExecutorReply reply{32};
        if (cmd.op == ExecutorOp::LoadModel) reply.kvPages = 16;
        else if (cmd.op == ExecutorOp::BeginRequest) {
            if (!replacing && begin) fail();
            const auto id = uint32_t(cmd.key.uuid[0] >> 4);
            Require(cmd.prompt == std::vector<uint32_t>(id == 1 ? length : 1, id) && !cmd.step,
                    "restarted with stale history");
            Require(cmd.key.generation == (replacing && id == 1 ? 2u : 1u), "wrong resource generation");
            if (replacing) admitted.push_back(id);
            reply.usage.slots = 1;
        } else if (cmd.op == ExecutorOp::EndRequest) {
            if (cleanup && !replacing) fail();
        } else Require(cmd.op == ExecutorOp::UnloadModel, "unexpected control");
        return reply;
    };
    backend.batch = [&](const std::vector<ExecutorCommand> &batch) {
        Require(batch.size() == 1, "wrong handoff batch");
        const auto &cmd = batch.front();
        if (!replacing && cmd.start) fail();
        const auto id = uint32_t(cmd.key.uuid[0] >> 4);
        if (replacing && !cmd.start) Require(admitted.back() == id, "missing new admission");
        ExecutorReply reply{32};
        reply.computed = cmd.start + cmd.count;
        reply.usage.pages = (reply.computed + 1) / 2;
        reply.usage.slots = 1;
        if (cmd.step) reply.token = id + 8;
        return std::vector<ExecutorReply>{reply};
    };
    GenerationEvents events;
    events.groupFailed = [&] { return failed && !replacing; };
    events.noOutput = [&](uint32_t id) { return !missing && outputs[id].empty(); };
    events.cancelled = [&](uint32_t id) { return cancel && replacing && id == 1; };
    events.token = [&](uint32_t id, uint32_t token, const auto &) { outputs[id].push_back(token); };
    events.done = [&](uint32_t id, const GenerationResult &result, const std::string &error) {
        Require(replacing && results.emplace(id, result).second && outputs[id] == result.tokenIds,
                "early, repeated or inconsistent delivery");
        errors.emplace(id, error);
    };

    ProcessGeneration old(backend, "host", "handoff", 2, 0.9, {1, 2}, {priority});
    const auto until = Clock::now() + std::chrono::milliseconds(100);
    for (uint32_t id = 1; id <= 3; ++id) {
        GenerationOptions options;
        options.maxNewTokens = decode && id == 1 ? 3 : 1;
        old.Enqueue(id, std::to_string(id) + "0112233445546778899aabbccddeeff",
                    std::vector<uint32_t>(id == 1 ? length : 1, id), options,
                    RequestPriority(priority && id == 2 ? "1" : "0"),
                    (timeout && id == 2) || (race && id == 1) ? until : Clock::time_point::max());
    }
    try {
        for (int step = 0; step < 2; ++step) old.Advance(events);
    } catch (const std::runtime_error &error) {
        Require(std::string(error.what()) == "lost test group", "unexpected generation exception");
    }
    Require(failed && old.Interrupted() && results.empty(), "failure not isolated");
    const auto snapshot = old.RecoveryRequests();
    Require(snapshot.size() == 3, "missing interrupted submission");
    std::set<uint32_t> identities;
    for (const auto &item : snapshot) {
        const bool first = item.sequence == 1;
        const auto kind = !first ? "waiting" : cleanup ? "cleanup" :
                          (decode || missing) ? "interrupted" : "prefill";
        Require(identities.insert(item.sequence).second && item.sequence >= 1 && item.sequence <= 3 &&
                item.generation == 1 && item.admitted == first && item.kind == kind &&
                item.generated == outputs[item.sequence].size() &&
                item.finishReason == (first && cleanup ? "length" : "error"), "wrong group failure detail");
    }
    replacing = true;
    if (loading) {
        // 启动任务必须在原请求停止以后才能完成。若控制线程同步等待启动，独立的三秒保护会报错。
        SessionPair stream(SOCK_STREAM);
        ServiceIO io(stream.fds[0], -1);
        using Json = json11::Json;
        for (int id = 1; id <= 3; ++id) {
            stream.Put(SessionPair::Frame(Json::object{{"op", "generate"}, {"id", id}, {"uuid", std::to_string(id)}}));
            Json frame;
            Require(io.Read(frame) && frame["id"].int_value() == id, "invalid test submission");
        }
        std::promise<void> stopped;
        auto signal = stopped.get_future();
        auto handlers = events;
        handlers.cancelled = [&](uint32_t id) { return io.Cancelled(id); };
        handlers.done = [&](uint32_t id, const GenerationResult &result, const std::string &error) {
            events.done(id, result, error);
            io.Write(Json::object{{"event", "result"}, {"id", int(id)}, {"uuid", std::to_string(id)}});
            stopped.set_value();
        };
        io.StartDuringRecovery([&] {
            if (cancel) stream.Put(SessionPair::Frame(Json::object{{"op", "cancel"}, {"id", 1}, {"uuid", "1"}}));
            Require(signal.wait_for(std::chrono::seconds(3)) == std::future_status::ready,
                    "worker loading blocked recovery stop");
        }, [&] { return old.PollRecovery(handlers); });
        io.Finish();
    } else if (race) {
        std::this_thread::sleep_until(until);
        old.PollRecovery(events);
    } else if (timeout) std::this_thread::sleep_until(until);
    if (loading || race) {
        Require(results.size() == 1 && results.at(cancel ? 1 : 2).admitted == cancel &&
                old.RecoveryRequests().size() == 2, "missing stop before replacement");
        report["before_load"] = int(results.size());
    }
    ProcessGeneration next(backend, "host", "handoff", 2, 0.9, {1, 2}, {priority});
    next.RecoverFrom(old, events);
    Require(!old.Interrupted(), "repeat handoff possible");
    for (int step = 0; step < 12 && results.size() < 3; ++step) next.Advance(events);
    Require(results.size() == 3 && !next.NextWaiting() && !next.ActivePages(), "unfinished requests");
    next.RequireIdle();
    next.Unload();

    std::vector<uint32_t> expected;
    if (!(decode || cleanup || missing || cancel)) expected.push_back(1);
    if (priority) expected.push_back(3);
    if (!timeout) expected.push_back(2);
    if (!priority) expected.push_back(3);
    Require(admitted == expected, "lost original order or replayed output");
    for (uint32_t id = 1; id <= 3; ++id) {
        const auto &result = results.at(id);
        const bool interrupted = id == 1 && (decode || missing);
        const std::string reason = interrupted ? "error" : cancel && id == 1 ? "cancelled" :
                                   timeout && id == 2 ? "timeout" : "length";
        Require(result.finishReason == reason && errors.at(id).empty() == (reason == "length") &&
                result.interruptedGeneration == uint64_t(interrupted) &&
                result.cleanupGeneration == uint64_t(id == 1 && cleanup), "wrong retained reason");
        if (interrupted)
            Require(errors.at(id) == "generation interrupted by worker group failure", "missing interruption error");
        const bool generated = reason == "length" || (decode && id == 1);
        Require(outputs[id] == (generated ? std::vector<uint32_t>{id + 8} : std::vector<uint32_t>{}),
                "unexpected generated output");
    }
    json11::Json::array order;
    for (auto id : admitted) order.emplace_back(int(id));
    report["order"] = std::move(order);
    report["first_reason"] = results.at(1).finishReason;
    report["second_reason"] = results.at(2).finishReason;
    report["first_output_count"] = int(outputs[1].size());
    report["deliveries"] = int(results.size());
    report["shape"] = "host scheduler handoff, one slot, three submissions";
}

/**
 * 用确定性主机回执驱动正式生成调度器，核对逐轮计划、实际输出、释放和隔离。
 * @param mode 启动、调度、抢占、诊断或异常路径。
 * @param report 仅记录主机控制流证据，不视为 GPU 生成结果。
 * @param preview 在明确等到控制线程准备候选后才发布主机回执，复核计划采用与撤销边界。
 * @param world 模拟连接数。多卡用例逐卡编解码后把正式汇总结果送入调度器。
 */
void RunRoundCase(const std::string &mode, json11::Json::object &report, bool preview = false, size_t world = 1) {
    if (mode == "round_slot_retry" || mode == "round_warmup_retry" ||
        mode == "round_fixed" || mode == "round_slot_identity") {
        CheckRoundStartup(mode);
        return;
    }
    const bool priority = mode == "policy_preempt" || mode == "policy_tie";
    const bool earlier = mode == "policy_preempt";
    const bool releaseCancel = mode == "wake_preempt_cancel";
    const bool preempt = priority || releaseCancel || mode == "round_recompute" || mode == "round_requeue_cancel";
    const uint32_t pageTokens = earlier ? 3 : 2;
    const uint32_t victim = earlier ? 1 : 2;
    const bool growth = mode == "round_growth";
    const bool shrink = mode == "round_overflow";
    const bool longInputs = mode == "round_chunk" || mode == "round_rotation";
    const bool corrupt = mode == "round_bad_pages" || mode == "round_bad_count" || mode == "round_bad_position";
    const bool endFailure = mode == "round_end_failure" || mode == "wake_failed_release";
    const uint32_t budget = shrink ? 5 : 3;
    const uint32_t chunk = shrink ? 3 : 2;
    bool cancelled = false;
    int releases = 0, restarts = 0, cleanupFailures = 0;
    std::map<uint32_t, uint64_t> active;
    std::vector<std::vector<ExecutorCommand>> frames;
    std::map<uint32_t, GenerationResult> finished;
    std::map<uint32_t, std::vector<uint32_t>> streamed;
    std::map<uint32_t, std::string> errors;
    auto number = [](const ExecutorCommand &cmd) { return uint32_t(cmd.key.uuid[0] >> 4); };

    GenerationBackend backend;
    backend.ranks = world;
    backend.residentPageTokens = pageTokens;
    backend.validate = [](const auto &, const auto &, uint32_t) {};
    backend.submit = [&](const ExecutorCommand &cmd, const GenerationInput &) {
        ExecutorReply reply{32};
        const auto id = number(cmd);
        if (cmd.op == ExecutorOp::LoadModel) {
            Require(cmd.requestSlots == 2 && cmd.prefillLimit == chunk, "bad model limits");
            reply.kvPages = preempt || growth || shrink ? 2 : 16;
            if (world > 1) reply.rankKVPages.assign(world, reply.kvPages);
        } else if (cmd.op == ExecutorOp::BeginRequest) {
            Require(active.emplace(id, cmd.key.generation).second, "duplicate begin");
            if (cmd.key.generation != 1) {
                const std::vector<uint32_t> history = earlier ? std::vector<uint32_t>{1, 9, 10, 11} :
                                                               std::vector<uint32_t>{2, 17, 18};
                Require(preempt && id == victim && cmd.key.generation == 2 && cmd.step == pageTokens &&
                        cmd.prompt == history, "lost preempted history");
                ++restarts;
            }
            reply.usage.slots = 1;
        } else if (cmd.op == ExecutorOp::UnloadModel) {
            Require(active.empty(), "unload with active allocations");
        } else {
            Require(active.at(id) == cmd.key.generation, "stale cleanup");
            if (cmd.release) {
                Require(preempt && id == victim && cmd.op == ExecutorOp::ExecuteBatch &&
                        cmd.release->computed == pageTokens && cmd.release->accepted == pageTokens,
                        "wrong victim or release point");
                ++releases;
            } else {
                Require(cmd.op == ExecutorOp::EndRequest, "unexpected command");
                if (endFailure) {
                    if (world > 1) return ReplicaControl(cmd, reply, world, "occupied");
                    throw std::runtime_error("injected cleanup failure");
                }
            }
            active.erase(id);
        }
        if (world > 1 && cmd.op != ExecutorOp::LoadModel) return ReplicaControl(cmd, reply, world);
        return reply;
    };
    backend.batch = [&](const std::vector<ExecutorCommand> &plans) {
        frames.push_back(plans);
        std::vector<ExecutorReply> replies;
        uint32_t remaining = budget;
        for (const auto &cmd : plans) {
            const auto id = number(cmd);
            Require(active.at(id) == cmd.key.generation && cmd.count && cmd.count <= chunk &&
                    cmd.count <= remaining && !cmd.release, "invalid scheduled range");
            remaining -= cmd.count;
            ExecutorReply reply{32};
            reply.computed = cmd.start + cmd.count;
            reply.usage.pages = (reply.computed + pageTokens - 1) / pageTokens;
            reply.usage.slots = 1;
            if (cmd.step) reply.token = uint32_t(id * 8 + cmd.step);
            if (cmd.trace) reply.logits.resize(32, float(id));
            replies.push_back(std::move(reply));
        }
        if (mode == "round_bad_pages") ++replies.back().usage.pages;
        if (mode == "round_bad_position") ++replies.back().computed;
        if (mode == "round_bad_count") replies.pop_back();
        if (mode == "round_sample_cancel") cancelled = true;
        if (world > 1) {
            std::vector<protocol::Message> messages;
            for (size_t rank = 0; rank < world; ++rank)
                messages.push_back({protocol::Kind::ExecutorReply, 11, 9, protocol::EncodePlanReplies(plans, replies, rank)});
            return protocol::DecodeGroupPlanReplies(plans, messages, world);
        }
        return replies;
    };

    const bool asyncRelease = releaseCancel || mode == "wake_failed_release";
    if (asyncRelease) {
        backend.releaseAsync = [&, submit = backend.submit](const ExecutorCommand &cmd, auto receipt) {
            std::promise<ExecutorReply> promise;
            auto reply = promise.get_future();
            if (cmd.release) cancelled = true;
            try {
                promise.set_value(submit(cmd, GenerationInput{}).value());
            } catch (...) {
                promise.set_exception(std::current_exception());
            }
            receipt->Publish();
            return reply;
        };
    }

    GenerationEvents events;
    std::function<void()> publish;
    std::map<uint32_t, std::pair<size_t, ExecutorCommand>> candidates;
    int drafted = 0, adopted = 0, received = 0;
    const bool comparison = mode == "round_serial" || mode == "round_prepare";
    if (preview) {
        if (comparison) {
            const auto name = mode.substr(6);
            events.continuationMode = ParseContinuationMode(name.c_str());
            events.measureContinuation = true;
            Require(events.continuationMode == (mode == "round_serial" ? ContinuationMode::Serial :
                                                ContinuationMode::Prepare), "wrong continuation mode");
            Require(ParseContinuationMode(nullptr) == ContinuationMode::Submit &&
                    ParseContinuationMode("submit") == ContinuationMode::Submit, "changed default continuation");
            report["continuation_mode"] = name;
            // 保留可用的提前下发入口，确保仅准备与串行两组不会意外使用它。
            backend.windowAsync = [](const auto &, auto) -> std::future<BatchWindow::Tail> {
                throw std::logic_error("unexpected advance window");
            };
        }
        events.wake = std::make_shared<SchedulerWake>();
        backend.batchAsync = [&, run = backend.batch](const auto &plans, auto receipt) {
            Require(!publish, "submitted a candidate before confirmation");
            auto result = std::make_shared<std::promise<std::vector<ExecutorReply>>>();
            auto future = result->get_future();
            publish = [result, receipt, replies = run(plans)]() mutable {
                result->set_value(std::move(replies));
                receipt->Publish();
            };
            return future;
        };
        events.wait = [&](const WorkerReceipt &receipt, auto) {
            Require(bool(publish), "missing pending batch");
            publish();
            publish = {};
            std::unique_lock<std::mutex> lock(events.wake->mutex);
            Require(receipt.Ready(lock), "wrong delayed receipt");
            ++received;
            return true;
        };
        events.continuation = [&](uint32_t id, const ExecutorCommand &cmd, bool reuse) {
            Require(bool(publish) != reuse && id == number(cmd) && active.at(id) == cmd.key.generation,
                    "incorrect candidate ownership or timing");
            if (!reuse) {
                const auto previous = candidates.find(id);
                Require(previous == candidates.end() || previous->second.first < frames.size(), "duplicate draft");
                candidates.insert_or_assign(id, std::make_pair(frames.size(), cmd));
                report["drafted"] = ++drafted;
                return;
            }
            const auto &row = candidates.at(id);
            const auto &old = row.second;
            Require(row.first == frames.size() && old.key == cmd.key && old.start == cmd.start &&
                    old.phase == cmd.phase && old.count == cmd.count && old.step == cmd.step &&
                    !(id == 2 && (cancelled || mode == "round_eos")), "obsolete continuation");
            candidates.erase(id);
            report["adopted"] = ++adopted;
        };
    }
    ProcessGeneration session(std::move(backend), "host", "round", chunk, 0.9, {2, budget}, {priority});
    if (asyncRelease) {
        events.wake = std::make_shared<SchedulerWake>();
        events.wait = [&](const WorkerReceipt &receipt, auto) {
            std::unique_lock<std::mutex> lock(events.wake->mutex);
            Require(receipt.Ready(lock), "missed pre-published release");
            return true;
        };
    }
    events.cancelled = [&](uint32_t id) { return id == 2 && cancelled; };
    events.trace = [&](uint32_t id) { return id == 2 && mode == "round_trace"; };
    events.token = [&](uint32_t id, uint32_t token, const std::vector<float> &logits) {
        Require(logits.size() == (events.trace(id) ? 32u : 0u), "trace not bound to request");
        if (id == 2 && mode == "round_observer") throw std::runtime_error("observer failed");
        streamed[id].push_back(token);
    };
    events.done = [&](uint32_t id, const GenerationResult &result, const std::string &error) {
        Require(!active.count(id) && finished.emplace(id, result).second, "early or duplicate delivery");
        if (!error.empty()) errors[id] = error;
    };
    events.cleanupFailed = [&](uint32_t id, const std::string &error) {
        Require(id == 1 && error.empty() && session.CleanupFailure().has_value(), "missing cleanup evidence");
        ++cleanupFailures;
    };
    auto enqueue = [&](uint32_t id, uint32_t length, uint32_t count) {
        GenerationOptions options;
        options.maxNewTokens = count;
        if (id == 2 && mode == "round_eos") options.eosTokenIds = {17};
        const auto rank = priority ? (earlier && id == 2 ? "-10" : "5") : "0";
        session.Enqueue(id, std::to_string(id) + "0112233445546778899aabbccddeeff",
                        std::vector<uint32_t>(length, id), options, RequestPriority(rank));
    };
    enqueue(1, longInputs ? 5 : 1, endFailure || shrink ? 1 : pageTokens + 1);
    const bool join = mode == "round_join" || growth || earlier;
    if (join) session.Advance(events);
    if (!endFailure) enqueue(2, longInputs ? 5 : shrink || mode == "round_mix" ? 3 : mode == "round_join" ? 2 : 1,
                             shrink ? 2 : pageTokens + 1);

    if (corrupt || endFailure) {
        std::string detail;
        try { session.Advance(events); } catch (const std::runtime_error &error) { detail = error.what(); }
        const std::string expected = endFailure && world > 1 ?
            "rank=" + std::to_string(world - 1) + " invalid executor progress or usage" :
            endFailure ? "injected cleanup failure" : mode == "round_bad_count" ?
            "invalid generation batch size" : "invalid generation batch progress";
        Require(detail == expected && finished.empty() && frames.size() == 1, "wrong failure boundary");
        if (preview) Require(drafted == 2 && !adopted && !publish, "candidate survived failed batch");
        if (corrupt) Require(streamed.empty() && frames.front().size() == 2, "delivered part of invalid batch");
        if (endFailure) {
            const auto failure = session.CleanupFailure().value();
            Require(cleanupFailures == 1 && failure.error == expected && failure.finishReason == "length" &&
                    failure.generation == 1 && failure.uuid == "10112233445546778899aabbccddeeff", "lost cleanup error");
        }
        bool isolated = false;
        try { session.RequireIdle(); } catch (const std::runtime_error &) { isolated = true; }
        Require(isolated, "uncertain resources became available");
        report["failure"] = detail;
        return;
    }

    int rounds = join ? 1 : 0;
    while (session.NextWaiting() || session.RunningCount()) {
        Require(++rounds < 25, "generation stalled");
        session.Advance(events);
        if (mode == "round_cancel" && rounds == 1) cancelled = true;
        if (growth && rounds == 2)
            Require(session.NextWaiting() == 2 && session.RunningCount() == 1, "growth reservation ignored");
        if (mode == "round_requeue_cancel" && rounds == 3)
            Require(session.CancelWaiting(2, &events), "victim not requeued");
    }
    session.RequireIdle();
    session.Unload();
    if (preview) {
        Require(!publish, "pending work at shutdown");
        if (comparison) {
            const auto expected = mode == "round_serial" ? 0 : 4;
            Require(drafted == expected && adopted == expected && frames.size() == 3 && received == 3,
                    "unexpected preparation, submission or receipt count");
            for (const auto &entry : finished) {
                const auto &data = entry.second.continuation;
                Require(data.drafted == uint64_t(expected / 2) && data.adopted == data.drafted &&
                        !data.ahead && data.sharedDecode == 2, "wrong per-request comparison counts");
            }
            report["async_receipts"] = received;
            report["drafted"] = drafted;
            report["adopted"] = adopted;
        } else if (mode == "round_trace") Require(!drafted && !adopted, "prepared a partial trace frame");
        else Require(drafted && adopted, "no confirmed continuation used");
        if (cancelled || mode == "round_eos") Require(drafted > adopted, "stale candidate not discarded");
    }
    const bool abort = cancelled || mode == "round_requeue_cancel";
    const bool observer = mode == "round_observer";
    Require(finished.size() == 2 && errors.size() == size_t(abort || observer) &&
            releases == int(preempt) && restarts == int(priority || mode == "round_recompute"), "wrong completion count");
    for (uint32_t id : {1u, 2u}) {
        const bool early = id == 2 && (observer || abort || mode == "round_eos");
        const uint32_t count = earlier ? 4 : id == 1 ? (shrink ? 1 : 3) : mode == "round_sample_cancel" ? 0 :
            (releaseCancel || mode == "round_requeue_cancel" || shrink) ? 2 : early ? 1 : 3;
        std::vector<uint32_t> expected;
        for (uint32_t step = 1; step <= count; ++step) expected.push_back(8 * id + step);
        const auto reason = !early ? "length" : observer ? "error" : abort ? "cancelled" : "eos";
        Require(finished.at(id).tokenIds == expected && finished.at(id).finishReason == reason,
                "wrong accepted history or reason");
        if (observer && id == 2) Require(errors.at(id) == "observer failed", "wrong observer error");
        else Require(streamed[id] == expected, "duplicate or misdirected stream");
    }
    if (mode == "round_mix" || mode == "round_join" || earlier)
        Require(frames.at(1).size() == 2 && frames[1][0].phase == Phase::Decode &&
                frames[1][1].phase == Phase::Prefill && number(frames[1][1]) == 2, "no mixed batch");
    if (longInputs) {
        Require(frames.front().size() == 2 && frames[0][0].count == 2 && frames[0][1].count == 1,
                "wrong prompt split");
        if (mode == "round_rotation")
            Require(number(frames.at(1).front()) == 1 && number(frames.at(2).front()) == 2, "no rotation");
    }
    if (shrink) Require(frames.at(0).at(1).count == 2 && frames.at(1).front().count == 1, "page limit ignored");
    if (mode == "round_trace")
        Require(frames.size() == 6 && std::all_of(frames.begin(), frames.end(),
                [](const auto &f) { return f.size() == 1; }), "trace framing invalid");
    report["rounds"] = rounds;
    report["submissions"] = int(frames.size());
    report["releases"] = releases;
}

/**
 * 用可控单调时钟和不同首块需求验证正式等待队列，避免依赖真实线程唤醒时间。
 * @param mode 检查场景。抢占相关场景另由生成会话执行。
 * @param report 保存实际准入次序与每轮搜索范围。
 */
void CheckAdmission(const std::string &mode, json11::Json::object &report) {
    using Clock = AdmissionTicket::Clock;
    using Millis = std::chrono::milliseconds;
    using Orders = std::vector<uint64_t>;
    const auto epoch = Clock::time_point{} + Millis(10000);
    AdmissionPolicy policy;
    policy.priority = mode != "policy_fcfs" && mode != "policy_unblocked";
    if (mode == "policy_disabled" || mode == "policy_bypass") policy.lookahead = 0;
    if (mode == "policy_no_reset" || mode == "policy_reset") policy.lookahead = 2;
    if (mode == "policy_resume") policy.protectionMs = 30;
    AdmissionQueue queue(policy);
    std::map<uint64_t, AdmissionTicket> tickets;
    std::map<uint64_t, AdmissionRoom> needs;
    Orders admitted, inspected;
    auto add = [&](uint64_t id, const std::string &rank, uint64_t pages, int ms = 0) {
        auto &ticket = tickets[id];
        ticket.order = id;
        ticket.priority = RequestPriority(rank);
        needs[id] = {1, 1, pages, 1};
        queue.Insert(ticket, epoch + Millis(ms));
    };
    auto scan = [&](int ms, uint32_t slots, uint64_t pages) {
        AdmissionRoom room{slots, slots, pages, slots};
        const auto now = epoch + Millis(ms);
        inspected.clear();
        queue.Scan(now, [&](uint64_t) { return room; }, [&](uint64_t id) {
            inspected.push_back(id);
            return needs.at(id);
        }, [&](uint64_t id, AdmissionRoom available) {
            const auto need = needs.at(id);
            Require(available.Fits(need) && room.Fits(available), "overcommitted admission");
            room.Withhold(need);
            queue.Remove(tickets.at(id), now);
            admitted.push_back(id);
            return true;
        });
    };

    if (mode == "policy_fcfs" || mode == "policy_invalid") {
        bool rejected = false;
        try {
            add(1, mode == "policy_fcfs" ? "1" : "-01", 1);
        } catch (const std::invalid_argument &) {
            rejected = true;
        }
        Require(rejected && !queue.First(), "bad priority entered queue");
    } else if (mode == "policy_stable" || mode == "policy_signed" || mode == "policy_large") {
        add(1, "0", 1);
        add(2, mode == "policy_large" ? "9007199254740993" : "-10", 1);
        add(3, mode == "policy_large" ? "9007199254740992" : mode == "policy_stable" ? "-10" : "-11", 1);
        add(4, "5", 1);
        for (int ms = 0; ms < 4; ++ms) scan(ms, 1, 1);
        const Orders expected = mode == "policy_large" ? Orders{1, 4, 3, 2} :
                                mode == "policy_stable" ? Orders{2, 3, 1, 4} : Orders{3, 2, 1, 4};
        Require(admitted == expected && !queue.First(), "incorrect integer or tie order");
    } else if (mode == "policy_reset" || mode == "policy_no_reset") {
        add(1, "0", 9);
        for (int i = 2; i <= 4; ++i) add(i, "0", 1);
        scan(0, 4, 4);
        Require(admitted == Orders{2, 3} && inspected == Orders{1, 2, 3} && queue.First() == 1,
                "successful admission reset lookahead or changed order");
        if (mode == "policy_reset") {
            scan(1, 1, 1);
            Require(admitted == Orders{2, 3, 4} && inspected == Orders{1, 4}, "lookahead not restored");
            scan(2, 1, 9);
            Require(admitted.back() == 1 && !queue.First(), "missed original head");
        }
    } else if (mode == "policy_skip" || mode == "policy_cutoff" || mode == "policy_disabled" ||
               mode == "policy_unblocked") {
        const bool all = mode == "policy_unblocked";
        const int first = mode == "policy_cutoff" ? 10 : mode == "policy_disabled" ? 2 : 9;
        for (int i = 1; i <= 10; ++i) add(i, "0", all || i >= first ? 1 : 11);
        scan(0, 10, 10);
        Require(inspected.size() == (all ? 10 : first == 2 ? 1 : 9), "wrong search count");
        if (all) Require(admitted.size() == 10, "unblocked FCFS unexpectedly capped");
        else Require(admitted == (first == 9 ? Orders{9} : Orders{}) && queue.First() == 1, "wrong skip limit");
    } else if (mode == "policy_resume") {
        add(1, "5", 1);
        queue.Remove(tickets.at(1), epoch + Millis(20));
        add(1, "5", 1, 200);
        add(2, "0", 1, 200);
        add(3, "0", 1, 200);
        scan(209, 1, 1);
        scan(210, 1, 1);
        Require(admitted == Orders{2, 1}, "counted runtime or lost accumulated wait");
    } else if (mode == "policy_surplus" || mode == "policy_cancel") {
        add(1, "5", 4);
        add(2, "0", 0, 1000);
        add(3, "0", 0, 1000);
        add(4, "0", 1, 1000);
        scan(5001, 2, 2);
        Require(admitted == Orders{2}, "did not withhold one slot or allow independent work");
        scan(5002, 3, 2);
        Require(admitted == Orders{2, 3}, "reserved pages reused");
        if (mode == "policy_cancel") queue.Remove(tickets.at(1), epoch + Millis(5003));
        scan(5004, 2, mode == "policy_cancel" ? 1 : 5);
        Require(admitted == (mode == "policy_cancel" ? Orders{2, 3, 4} : Orders{2, 3, 1, 4}) &&
                !queue.First(), "stale protection or reservation counted twice");
    } else {
        Require(mode == "policy_before" || mode == "policy_exact" || mode == "policy_longest" ||
                mode == "policy_bypass", "unknown admission case");
        add(1, "5", 1);
        for (int i = 2; i <= 12; ++i) add(i, "0", mode == "policy_bypass" ? 2 : 1, 1);
        scan(mode == "policy_before" ? 4999 : mode == "policy_longest" ? 5002 : 5000, 1, 1);
        Require(admitted == (mode == "policy_before" ? Orders{2} : Orders{1}), "waiting threshold or age ignored");
    }
    json11::Json::array selected, checked;
    for (auto id : admitted) selected.emplace_back(int(id));
    for (auto id : inspected) checked.emplace_back(int(id));
    report["admitted"] = selected;
    report["last_inspected"] = checked;
}

/**
 * 用真实 TP2 规约检查关闭期间的提交边界。Rank 0 提交后，Rank 1 只在入口关闭后加入。
 * @param options 正式 Worker 路径及指定的 NCCL 或共享显存规约配置。
 * @param report 逐卡记录 FP32[257] 的输出、误差与进程回收证据。
 */
void RunCollectiveStop(ProcessGroupOptions options, json11::Json::object &report) {
    using namespace std::chrono_literals;
    const char *dir = std::getenv("WEAVEINFER_TEST_DRAIN_DIR");
    Require(dir && *dir && !options.controlOnly && options.devices.size() == 2, "shutdown probe needs TP2");
    const auto root = std::filesystem::path(dir);
    Require(!std::filesystem::exists(root / "submitted") && !std::filesystem::exists(root / "closing"),
            "stale shutdown gate");
    options.operationTimeoutMs = 20000;
    options.shutdownTimeoutMs = 10000;
    options.heartbeatIntervalMs = 60000;
    const auto baseline = OpenFdCount();
    ProcessGroup group;
    group.Start(options);
    const auto workers = group.Workers();
    Require(workers.size() == 2, "missing shutdown participants");
    json11::Json::array members;
    for (const auto &worker : workers)
        members.push_back(json11::Json::object{{"rank", worker.rank}, {"device", worker.device}, {"pid", worker.pid}});
    report["workers"] = members;
    report["shape"] = "TP2 FP32[257] SUM during Stop";
    Require(group.CheckAllReduce(257, 0).size() == 514, "missing warmup output");

    auto result = std::async(std::launch::async, [&group] { return group.CheckAllReduce(257, 17); });
    const auto deadline = std::chrono::steady_clock::now() + 8s;
    while (!std::filesystem::exists(root / "submitted")) {
        Require(result.wait_for(1ms) != std::future_status::ready && std::chrono::steady_clock::now() < deadline,
                "no in-flight collective");
    }
    auto queued = group.PingAsync();
    auto stop = std::async(std::launch::async, [&group] { group.Stop(); });
    Require(queued.wait_for(2s) == std::future_status::ready, "queued call still waiting");
    std::string reason;
    try { queued.get(); } catch (const std::runtime_error &e) { reason = e.what(); }
    Require(reason == "process TP group closed before dispatch" && group.State() == ProcessGroupState::Stopping,
            "queued call not cancelled by Stop");
    bool refused = false;
    try { group.PingAsync(); } catch (const std::runtime_error &) { refused = true; }
    Require(refused && result.wait_for(0ms) != std::future_status::ready &&
            stop.wait_for(0ms) != std::future_status::ready, "unsafe stop boundary");
    report["inflight_verified"] = true;
    Require(std::filesystem::create_directory(root / "closing"), "cannot open shutdown gate");

    auto values = result.get();
    stop.get();
    RequireReaped(workers);
    Require(group.State() == ProcessGroupState::Stopped && group.Workers().empty() && group.LastError().empty() &&
            OpenFdCount() == baseline, "shutdown failed: " + group.LastError());
    report["workers_reaped"] = true;
    Require(values.size() == 514, "incomplete SUM");
    double maximum = 0, sum = 0;
    int failed = 0;
    json11::Json::array actual;
    for (size_t i = 0; i < values.size(); ++i) {
        const double expected = 3.0 * (1.0 + (i % 257) * 0.125 + 17 * 0.25);
        Require(std::isfinite(values[i]), "non-finite SUM");
        actual.push_back(double(values[i]));
        const double error = std::abs(values[i] - expected);
        maximum = std::max(maximum, error);
        sum += error;
        failed += error != 0;
    }
    report["actual"] = actual;
    report["max_abs_error"] = maximum;
    report["mean_abs_error"] = sum / values.size();
    report["failed_elements"] = failed;
    report["numeric_status"] = failed ? "WARNING" : "PASS";
}

/**
 * 通过公开 ProcessGroup 接口验证结果及生命周期，不加载模型。
 * @param options 与正式进程底座共用的启动参数。
 * @param caseName 正常运行、重启或故障注入场景名。
 * @param report 保存实际返回值、误差和实际 worker 元数据，异常时保留部分结果。
 */
void Run(ProcessGroupOptions options, const std::string &caseName, json11::Json::object &report) {
    if (caseName == "collective_stop") {
        RunCollectiveStop(options, report);
        return;
    }
    if (caseName.rfind("ahead_", 0) == 0) {
        Require(options.controlOnly, "ahead checks require control-only");
        const int baseline = OpenFdCount();
        report["shape"] = "TP1 batch window and ordered receipts; no tensor output";
        ahead_check::Run(caseName, report);
        Require(OpenFdCount() == baseline, "continuation leaked descriptors");
        report["ahead_verified"] = true;
        report["reaped"] = true;
        return;
    }
    if (caseName.rfind("kv_progress_", 0) == 0) {
        Require(options.controlOnly, "KV progress checks require control-only");
        const int baseline = OpenFdCount();
        report["shape"] = "per-rank KV occupancy and one input position; no tensor output";
        preemption_check::CheckProgress(caseName.substr(std::string("kv_progress_").size()), report);
        Require(OpenFdCount() == baseline, "KV progress check leaked descriptors");
        report["reaped"] = true;
        return;
    }
    if (caseName.rfind("kv_preempt_", 0) == 0) {
        Require(options.controlOnly, "preemption checks require control-only");
        const int baseline = OpenFdCount();
        report["shape"] = "KV pool deficits or TP4 host receipts; no tensor output";
        const auto mode = caseName.substr(std::string("kv_preempt_").size());
        if (mode.rfind("flow_", 0) == 0) preemption_check::CheckFlow(mode, report, ReplicaControl);
        else preemption_check::CheckPlan(mode, report);
        Require(OpenFdCount() == baseline, "preemption check leaked descriptors");
        report["reaped"] = true;
        return;
    }
    if (caseName.rfind("tp_retry_", 0) == 0) {
        Require(options.controlOnly, "retry checks require control-only");
        const int baseline = OpenFdCount();
        report["shape"] = "TP4 prefix retry after independent batch; no tensor output";
        CheckRestoreWait(caseName, report);
        Require(OpenFdCount() == baseline, "prefix retry leaked descriptors");
        report["reaped"] = true;
        return;
    }
    if (caseName.rfind("tp_recompute_", 0) == 0) {
        Require(options.controlOnly, "recompute checks require control-only");
        const int baseline = OpenFdCount();
        report["shape"] = "TP4 recompute from zero with delayed rank 2; no tensor output";
        if (caseName.rfind("tp_recompute_guard_", 0) == 0) CheckRecomputeGuard(caseName, report);
        else CheckRestoreWait(caseName, report);
        Require(OpenFdCount() == baseline, "recompute check leaked descriptors");
        report["reaped"] = true;
        return;
    }
    if (caseName.rfind("deadline_", 0) == 0) {
        Require(options.controlOnly, "deadline checks require control-only");
        const int baseline = OpenFdCount();
        report["shape"] = "host monotonic deadline and worker receipts; no tensor output";
        if (caseName.rfind("deadline_restore_", 0) == 0) CheckRestoreWait(caseName, report);
        else CheckDeadline(caseName, report);
        Require(OpenFdCount() == baseline, "deadline check leaked descriptors");
        report["deadline_verified"] = true;
        report["reaped"] = true;
        return;
    }
    if (caseName.rfind("wake_", 0) == 0) {
        Require(options.controlOnly, "scheduler checks require control-only");
        const int baseline = OpenFdCount();
        report["shape"] = "session events and host receipts; no tensor output";
        if (caseName == "wake_preempt_cancel" || caseName == "wake_failed_release") RunRoundCase(caseName, report);
        else CheckWake(caseName, report);
        Require(OpenFdCount() == baseline, "scheduler leaked descriptors");
        report["wake_verified"] = true;
        report["reaped"] = true;
        return;
    }
    if (caseName.rfind("budget_", 0) == 0) {
        Require(options.controlOnly, "budget checks require control-only");
        if (caseName.rfind("budget_next_", 0) == 0) {
            const auto scenario = caseName.substr(12);
            static const std::set<std::string> allowed = {
                "rotation", "mix", "join", "cancel", "eos", "bad_position", "recompute", "trace", "serial", "prepare"
            };
            Require(allowed.count(scenario), "unknown candidate scenario");
            RunRoundCase("round_" + scenario, report, true);
            report["continuation_verified"] = true;
        } else budget_check::Run(caseName, report);
        report["budget_verified"] = true;
        report["reaped"] = true;
        return;
    }
    if (caseName.rfind("policy_", 0) == 0) {
        Require(options.controlOnly, "admission checks require control-only");
        if (caseName == "policy_preempt" || caseName == "policy_tie") RunRoundCase(caseName, report);
        else CheckAdmission(caseName, report);
        report["policy_verified"] = true;
        report["reaped"] = true;
        return;
    }
    if (caseName.rfind("replica2_", 0) == 0 || caseName.rfind("replica4_", 0) == 0) {
        Require(options.controlOnly, "replica checks require control-only");
        const auto world = caseName[7] - '0';
        const auto scenario = caseName.substr(9);
        const std::set<std::string> rounds{"round_mix", "round_trace", "round_recompute", "round_end_failure",
                                           "round_requeue_cancel", "wake_preempt_cancel", "round_cancel"};
        if (rounds.count(scenario)) RunRoundCase(scenario, report, false, world);
        else CheckReplicaControl(scenario, world, report);
        report["shape"] = "host TP control and per-worker receipts; no tensor output";
        report["ranks"] = world;
        report["replica_verified"] = true;
        report["reaped"] = true;
        return;
    }
    if (caseName.rfind("handoff_", 0) == 0) {
        Require(options.controlOnly, "handoff checks require control-only");
        if (caseName == "handoff_input" || caseName == "handoff_result")
            CheckPrefillEvidence(caseName, report);
        else
            CheckRequestHandoff(caseName, report);
        return;
    }
    if (caseName.rfind("round_", 0) == 0) {
        Require(options.controlOnly, "round checks require control-only");
        RunRoundCase(caseName, report);
        report["round_verified"] = true;
        report["reaped"] = true;
        return;
    }
    if (caseName.rfind("resident_", 0) == 0) {
        Require(options.controlOnly, "capacity checks require control-only");
        RunResidentCase(caseName, report);
        return;
    }
    if (caseName.rfind("queue_", 0) == 0) {
        Require(options.controlOnly, "queue checks require control-only");
        RunQueueCase(caseName, report);
        return;
    }
    if (caseName.rfind("session_", 0) == 0) {
        Require(options.controlOnly, "session checks require control-only");
        RunSessionCase(caseName, report);
        return;
    }
    if (caseName.rfind("frame_", 0) == 0) {
        Require(options.controlOnly, "frame checks require control-only");
        CheckWorkerFrame(caseName, report);
        return;
    }
    if (caseName.rfind("io_", 0) == 0) {
        RunIoCase(options, caseName, report);
        return;
    }
    if (caseName.rfind("rebuild_", 0) == 0) {
        RunRebuildCase(options, caseName, report);
        return;
    }
    if (caseName.rfind("monitor_", 0) == 0) {
        RunMonitorCase(options, caseName, report);
        return;
    }
    if (caseName.rfind("watch_", 0) == 0) {
        RunWatchCase(options, caseName, report);
        return;
    }
    ProcessGroup group;
    if (caseName == "invalid_devices") {
        options.devices = {0, 0};
        bool rejected = false;
        try {
            group.Start(options);
        } catch (const std::invalid_argument &) {
            rejected = true;
        }
        Require(rejected && group.State() == ProcessGroupState::Stopped && group.Workers().empty(),
                "duplicate devices were not rejected before spawn");
        return;
    }
    if (caseName == "missing_worker" || caseName == "startup_exit" || caseName == "startup_timeout" ||
        caseName == "protocol_version" || caseName == "protocol_session") {
        const int baselineFds = OpenFdCount();
        if (caseName == "missing_worker") {
            options.workerPath += ".does-not-exist";
        } else if (caseName == "startup_exit") {
            options.workerPath = "/bin/false";
        }
        bool rejected = false;
        try {
            group.Start(options);
        } catch (const std::exception &e) {
            rejected = true;
            report["observed_error"] = e.what();
        }
        Require(rejected && group.State() == ProcessGroupState::Failed && group.Workers().empty(),
                "startup failure did not clean up the group");
        if (caseName == "startup_timeout") {
            Require(group.LastError().find("timeout") != std::string::npos,
                    "startup_timeout did not reach the deadline path");
        }
        if (caseName == "protocol_version" || caseName == "protocol_session") {
            std::string expected = caseName == "protocol_version" ? "magic/version" : "session/sequence";
            Require(group.LastError().find(expected) != std::string::npos,
                    "wrong protocol rejection reason: " + group.LastError());
        }
        group.Stop();
        report["fd_count_before"] = baselineFds;
        report["fd_count_after"] = OpenFdCount();
        Require(report["fd_count_after"].int_value() == baselineFds, "startup failure leaked monitor handles");
        return;
    }
    if (caseName == "custom_invalid_world") {
        options.customAllReduce = true;
        options.devices.resize(1);
        bool rejected = false;
        try { group.Start(options); } catch (const std::invalid_argument &) { rejected = true; }
        Require(rejected && group.Workers().empty(), "custom AllReduce accepted TP=1");
        return;
    }
    Require(caseName == "smoke" || caseName == "pid1" || caseName == "restart" || caseName == "crash" ||
            caseName == "stall" || caseName == "hold" || caseName == "allreduce_boundaries" ||
            caseName == "collective_crash", "unknown case: " + caseName);
    if (caseName == "pid1") {
        Require(getpid() == 1, "pid1 case must run as the PID namespace init process");
    }

    int repeats = caseName == "restart" ? 3 : 1;
    for (int iteration = 0; iteration < repeats; iteration++) {
        // 启动线程退出后 worker 必须仍存活，避免误用基于线程死亡的 PDEATHSIG。
        std::exception_ptr startError;
        std::thread starter([&]() {
            try { group.Start(options); } catch (...) { startError = std::current_exception(); }
        });
        starter.join();
        if (startError) {
            std::rethrow_exception(startError);
        }
        auto workers = group.Workers();
        Require(workers.size() == options.devices.size(), "wrong worker count");
        json11::Json::array workerReport;
        for (const auto &worker : workers) {
            workerReport.push_back(json11::Json::object{
                {"rank", worker.rank}, {"device", worker.device}, {"pid", worker.pid},
                {"gpu", worker.deviceName}, {"cuda_runtime_version", worker.cudaRuntimeVersion},
                {"nccl_version", worker.ncclVersion}});
        }
        report["workers"] = workerReport;
        group.Ping();

        if (caseName == "hold") {
            std::cout << json11::Json(report).dump() << std::endl;
            while (group.State() == ProcessGroupState::Ready) {
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
            }
            throw std::runtime_error("hold group failed: " + group.LastError());
        }
        if (caseName == "collective_crash") {
            Require(!options.controlOnly, "collective_crash needs CUDA");
            Require(kill(workers.back().pid, SIGKILL) == 0, "could not kill peer");
            bool rejected = false;
            try { group.CheckAllReduce(4096, 3); } catch (const std::exception &) { rejected = true; }
            Require(rejected && group.State() == ProcessGroupState::Failed,
                    "collective failure did not isolate group");
            report["observed_error"] = group.LastError();
            group.StopForRebuild();
            Require(group.Workers().empty(), "collective failure left peers spinning");
            RequireReaped(workers);
        } else if (caseName == "crash" || caseName == "stall") {
            Require(kill(workers.back().pid, caseName == "crash" ? SIGKILL : SIGSTOP) == 0,
                    "could not inject worker failure");
            auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(
                options.operationTimeoutMs + options.heartbeatIntervalMs + options.shutdownTimeoutMs + 2000);
            while ((group.State() == ProcessGroupState::Ready || !group.Workers().empty()) &&
                   std::chrono::steady_clock::now() < deadline) {
                std::this_thread::sleep_for(std::chrono::milliseconds(20));
            }
            Require(group.State() == ProcessGroupState::Failed && group.Workers().empty(),
                    "monitor did not fail and reap the entire group");
            Require(!group.LastError().empty(), "failure has no diagnostic");
            report["observed_error"] = group.LastError();
            bool rejected = false;
            try { group.Ping(); } catch (const std::exception &) { rejected = true; }
            Require(rejected, "failed group accepted a command");
        } else if (caseName == "allreduce_boundaries") {
            Require(!options.controlOnly, "AllReduce boundaries need CUDA");
            double maximum = 0, sum = 0;
            long long elements = 0, failures = 0;
            uint64_t custom = 0, nccl = 0;
            json11::Json::array checks;
            for (uint32_t salt : {1U, 19U, 2U}) {
                for (uint32_t count : {1U, 31U, 255U, 256U, 4095U, 4096U, 65535U, 65536U, 65537U}) {
                    auto actual = group.CheckAllReduce(count, salt);
                    Require(actual.size() == workers.size() * count, "wrong AllReduce result shape");
                    double localMax = 0, localSum = 0;
                    long long localFailed = 0;
                    for (size_t i = 0; i < actual.size(); ++i) {
                        double expected = workers.size() * (workers.size() + 1) / 2.0 *
                                          (1.0 + ((i % count) % 257) * 0.125 + salt * 0.25);
                        double error = std::isfinite(actual[i]) ? std::abs(actual[i] - expected) : expected + 1;
                        localMax = std::max(localMax, error);
                        localSum += error;
                        localFailed += error != 0;
                    }
                    maximum = std::max(maximum, localMax);
                    sum += localSum;
                    failures += localFailed;
                    elements += actual.size();
                    bool selected = options.customAllReduce && count <= 65536;
                    selected ? ++custom : ++nccl;
                    checks.push_back(json11::Json::object{{"elements", int(count)}, {"salt", int(salt)},
                        {"path", selected ? "cuda_ipc_fp32_tp2" : "nccl"}, {"max_abs_error", localMax},
                        {"mean_abs_error", localSum / actual.size()}, {"failed_elements", localFailed}});
                    report["checks"] = checks;
                    report["max_abs_error"] = maximum;
                    report["mean_abs_error"] = sum / elements;
                    report["failed_elements"] = failures;
                    Require(!localFailed, "AllReduce output mismatch at count=" + std::to_string(count));
                    auto states = group.Qwen3Requests();
                    report["custom_calls"] = static_cast<long long>(states.front().allReduce.customCalls);
                    report["nccl_calls"] = static_cast<long long>(states.front().allReduce.ncclCalls);
                    for (const auto &state : states) {
                        Require(state.allReduce.customCalls == custom && state.allReduce.ncclCalls == nccl,
                                "AllReduce path mismatch at count=" + std::to_string(count));
                    }
                }
            }
            for (auto count : {0U, 131073U}) {
                bool rejected = false;
                try { group.CheckAllReduce(count); } catch (const std::invalid_argument &) { rejected = true; }
                Require(rejected && group.State() == ProcessGroupState::Ready, "invalid shape poisoned group");
            }
            report["shape"] = "FP32[count], 27 varying-message collectives, including 65536 boundary";
            report["graph"] = GraphState(group);
        } else if (!options.controlOnly) {
            auto values = group.CheckAllReduce();
            double expected = double(workers.size()) * (workers.size() + 1) / 2;
            double maximum = 0, sum = 0;
            int failed = 0;
            json11::Json::array actual;
            for (float value : values) {
                actual.push_back(double(value));
                double error = std::isfinite(value) ? std::abs(value - expected) : expected + 1;
                maximum = std::max(maximum, error);
                sum += error;
                failed += !std::isfinite(value) || error != 0;
            }
            report["actual"] = actual;
            report["expected"] = expected;
            report["max_abs_error"] = maximum;
            report["mean_abs_error"] = sum / values.size();
            report["failed_elements"] = failed;
            Require(values.size() == workers.size() && failed == 0, "NCCL SUM output mismatch");
        }
        group.Stop();
        Require(group.State() == ProcessGroupState::Stopped && group.Workers().empty(), "Stop left workers");
        if (caseName != "crash" && caseName != "stall" && caseName != "collective_crash") {
            Require(group.LastError().empty(), "graceful shutdown failed: " + group.LastError());
        }
        group.Stop();
    }
}
} // namespace

int main(int argc, char **argv) {
    ProcessGroupOptions options;
    options.heartbeatIntervalMs = 100;
    std::string caseName = "smoke";
    json11::Json::object report{{"status", "FAIL"}, {"coordinator_pid", int(getpid())}, {"max_abs_error", nullptr},
        {"mean_abs_error", nullptr}, {"failed_elements", nullptr}, {"shape", "one FP32 scalar per rank"}};
    try {
        for (int i = 1; i < argc; i++) {
            std::string key = argv[i];
            if (key == "--control-only") {
                options.controlOnly = true;
                continue;
            }
            Require(i + 1 < argc, "missing argument for " + key);
            std::string value = argv[++i];
            if (key == "--worker") {
                options.workerPath = value;
            } else if (key == "--devices") {
                Require(!value.empty() && value.back() != ',', "invalid device list");
                std::istringstream input(value);
                std::string item;
                while (std::getline(input, item, ',')) {
                    options.devices.push_back(ParseInt(item));
                }
            } else if (key == "--case") {
                caseName = value;
            } else if (key == "--startup-timeout-ms") {
                options.startupTimeoutMs = ParseInt(value);
            } else if (key == "--operation-timeout-ms") {
                options.operationTimeoutMs = ParseInt(value);
            } else if (key == "--custom-allreduce") {
                options.customAllReduce = ParseCustomAllReduce(value);
            } else {
                throw std::runtime_error("unknown argument: " + key);
            }
        }
        report["case"] = caseName;
        report["backend"] = options.controlOnly ? "process/control-only" :
            options.customAllReduce ? "process/custom-ipc+NCCL-large" : "process/NCCL";
        Run(options, caseName, report);
        report["status"] = "PASS";
    } catch (const std::exception &e) {
        report["reason"] = e.what();
    }
    std::cout << json11::Json(report).dump() << std::endl;
    return report.at("status").string_value() == "PASS" ? 0 : 1;
}

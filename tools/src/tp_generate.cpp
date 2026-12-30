#include "distributed/mtp.h"
#include "distributed/qwen3_generation.h"
#include "distributed/startup_schedule.h"
#include "distributed/worker_recovery.h"
#include "json11.hpp"
#include "tp_graph_report.h"
#include "tp_generation_queue.h"
#include "tp_session_json.h"
#include "tp_context.h"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cerrno>
#include <arpa/inet.h>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <numeric>
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>
#include <utility>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>

using namespace weaveinfer::distributed;
using namespace weaveinfer::distributed::session;
using json11::Json;
namespace fs = std::filesystem;
namespace {
/**
 * 向协调器诊断日志输出故障会话每一张卡的终止证据。只在回收后读取，不向服务协议添加字段。
 * @param group 尚未再次启动的进程组，正常退出没有强制回收记录。
 * @param reported 本进程上次逐卡输出的记录。重建探针失败后，最终收尾可能再次读到同一批退出记录。
 *                 不重复输出完全相同的证据。不同会话或超时后补齐的退出状态仍须上报。
 */
void ReportWorkerStops(const ProcessGroup &group, std::map<int, std::string> &reported) {
    for (const auto &stop : group.ForcedStops()) {
        Json::object item{{"session", std::to_string(stop.session)}, {"rank", stop.rank},
                          {"device", stop.device}, {"pid", stop.pid}, {"reaped", stop.reaped},
                          {"timed_out", stop.timedOut}};
        if (stop.signalError) item["signal_errno"] = *stop.signalError;
        if (stop.waitStatus) {
            const auto status = *stop.waitStatus;
            if (WIFEXITED(status)) item["exit_code"] = WEXITSTATUS(status);
            if (WIFSIGNALED(status)) item["signal"] = WTERMSIG(status);
        }
        // 诊断读取方按行关联 PID 和会话。仅去掉 json11 的排版空白，保留字符串内的转义。
        auto record = Json(item).dump();
        record.erase(std::remove_if(record.begin(), record.end(), [](char c) {
            return c == '\n' || c == '\r' || c == '\t';
        }), record.end());
        auto &previous = reported[stop.rank];
        if (previous == record) continue;
        std::cerr << ("WEAVEINFER_WORKER_STOP " + record + "\n");
        previous = std::move(record);
    }
}

/**
 * 从实际采样的完整 FP32 词表生成有界候选证据，不修改 logits 或随机状态。
 *
 * Top5 按分数降序、同分 Token ID 升序选择；全词表使用 FP64 补偿求和
 * 计算稳定 log-softmax 的归一化项。每步返回五项、实际采样 Token 及归一化证据，
 * 不保留完整词表历史；非法形状或非有限分数直接失败。
 * @param logits 当前自由生成步骤使用的完整一维 FP32 词表。
 * @param token 已由正式采样器选中的 Token；额外记录其分数，不进行二次采样。
 * @return 原始候选分数、最大值与 log(sum(exp(logit-max)))，供两侧统一比较。
 */
Json Top5Evidence(const std::vector<float> &logits, uint32_t token) {
    if (logits.size() < 5 || logits.size() > std::numeric_limits<uint32_t>::max() || token >= logits.size())
        throw std::runtime_error("invalid Top5 vocabulary size");
    for (float value : logits)
        if (!std::isfinite(value)) throw std::runtime_error("nonfinite Top5 logits");

    std::vector<uint32_t> order(logits.size());
    std::iota(order.begin(), order.end(), uint32_t(0));
    std::partial_sort(order.begin(), order.begin() + 5, order.end(), [&](uint32_t a, uint32_t b) {
        return logits[a] == logits[b] ? a < b : logits[a] > logits[b];
    });
    const double maximum = logits[order[0]];
    double sum = 0, correction = 0;
    for (float value : logits) {
        const double adjusted = std::exp(double(value) - maximum) - correction;
        const double next = sum + adjusted;
        correction = (next - sum) - adjusted;
        sum = next;
    }
    Json::array candidates;
    for (size_t i = 0; i < 5; ++i)
        candidates.push_back(Json::object{{"token_id", static_cast<long long>(order[i])},
                                         {"logit", double(logits[order[i]])}});
    return Json::object{{"format", "native_top5_v1"}, {"vocab_size", static_cast<long long>(logits.size())},
                        {"logits_max", maximum}, {"log_sum_exp", std::log(sum)},
                        {"candidates", std::move(candidates)},
                        {"sampled_token", Json::object{{"token_id", static_cast<long long>(token)},
                                                       {"logit", double(logits[token])}}}};
}

/** 核对公共会话的回收确认。兼容协议直接复用各卡收尾回执，避免额外全组查询。 */
Json::array EmptyCache(const ProcessGeneration &executor, Qwen3GenerationAdapter *legacy) {
    executor.RequireIdle();
    if (!legacy) return UnallocatedCache(executor.Participants());
    Json::array states;
    for (const auto &info : legacy->States()) {
        if (info.active || info.tokens || info.capacity || info.positionBegin || info.deviceBytes ||
            info.graph.active || info.graph.workspaceBytes) {
            throw std::runtime_error("generation leaked request KV");
        }
        states.push_back(Json::object{{"active", info.active}, {"tokens", int(info.tokens)},
            {"capacity", int(info.capacity)}, {"device_bytes", double(info.deviceBytes)}});
    }
    return states;
}

/**
 * 单独附带请求归还失败的证据，保留原始错误和已锁定的结束原因。
 * @param executor 已隔离的会话保留故障，未触发收尾故障时不写字段。
 * @param report 当前请求或退出报告。资源代次使用十进制字符串以保留完整精度。
 */
void ReportCleanup(const ProcessGeneration &executor, Json::object &report) {
    if (const auto failure = executor.CleanupFailure()) {
        report["request_cleanup"] = Json::object{
            {"uuid", failure->uuid}, {"generation", std::to_string(failure->generation)},
            {"finish_reason", failure->finishReason}, {"error", failure->error}};
    }
}

/**
 * 记录本请求已经接受的采样结果，流式发送与最终结果共用同一份顺序。
 * @param steps 本次请求已经交付的步骤数组。
 * @param recorded 该请求已记录的 FP32 词表元素数量。
 * @param token 采样输出的全局 ID。
 * @param logits 诊断模式下的一行连续 FP32 词表，普通生成时为空。
 * @param traceTop5 是否生成有界候选证据。
 * @param trace 是否保存完整分数，超过上限时终止本请求。
 */
void RecordStep(Json::array &steps, uint64_t &recorded, uint32_t token, const std::vector<float> &logits,
                bool traceTop5, bool trace) {
    Json::object step{{"token_id", static_cast<long long>(token)}};
    if (traceTop5) step["top5"] = Top5Evidence(logits, token);
    if (trace) {
        if (logits.size() > 8388608ULL - recorded) {
            throw std::runtime_error("generation trace exceeds 8M logit elements");
        }
        Json::array values;
        values.reserve(logits.size());
        for (auto value : logits) values.push_back(value);
        step["logits"] = std::move(values);
        recorded += logits.size();
    }
    steps.push_back(std::move(step));
}

/** 单个连接序号对应的流式输出。仅控制线程写入，最终应答入队后销毁。 */
struct SessionOutput {
    uint32_t loadSequence{}; ///< 下一条负载序号，计入已发出的运行中事件，最后一条留给结束确认。
    std::chrono::steady_clock::time_point lastLoad{}; ///< 最近一次负载反馈时刻，首次发送前不参与节流。
    Json::array steps;   ///< 本请求的逐步 Token 及可选诊断，抢占重算期间保留。
    uint64_t recorded{}; ///< 已保留的完整词表元素数，各请求分别限额。
};

/** 单个服务连接在组切换期间保管的主机记录，由调度线程独占。禁止移交旧组的通信对象和设备句柄。 */
struct SessionHandoff {
    std::map<uint32_t, Json> frames; ///< 原始生成消息，按连接内单调编号保留至最终响应。
    std::map<uint32_t, SessionOutput> outputs; ///< 已交付的步骤与负载事件序号，恢复后不能重新从零发送。
    std::unique_ptr<ProcessGeneration> previous; ///< 旧组隔离后的请求记录，仅在完整重建成功后转交一次。
};

/**
 * 在旧组退出后交付等待请求的取消或超时。只读取冻结的旧组身份，不访问正在写入的新组报告。
 * @param socket 原会话，仍处于隔离期，不能据此重新接单。
 * @param handoff 原始提交和已发出的服务事件，成功入队后移除。
 * @param report 启动本次重建之前的会话报告，返回的回调只捕获需要的不可变元数据。
 * @return 供控制线程在重试间隔和装载期间交接事件的回调。
 */
GenerationEvents RecoveryStops(ServiceIO &socket, SessionHandoff &handoff, const Json::object &report) {
    GenerationEvents events;
    events.cancelled = [&](uint32_t id) { return socket.Cancelled(id); };
    events.done = [&, workers = report.at("workers"), epoch = report.at("worker_epoch"),
                   backend = report.at("backend"), execution = report.at("execution")]
                  (uint32_t id, const GenerationResult &result, const std::string &error) {
        const auto &frame = handoff.frames.at(id);
        const auto output = handoff.outputs.find(id);
        const bool cancelled = result.finishReason == "cancelled";
        if ((!cancelled && result.finishReason != "timeout") || !result.tokenIds.empty() ||
            (output != handoff.outputs.end() && !output->second.steps.empty()))
            throw std::logic_error("unexpected delivery during worker recovery");
        Json::object response{{"event", "result"}, {"id", frame["id"]}, {"uuid", frame["uuid"]},
            {"backend", backend}, {"workers", workers}, {"execution", execution}, {"request", frame["request"]},
            {"steps", Json::array{}}, {"reusable", true}, {"admitted", result.admitted}, {"error", error},
            {"status", "FAIL"}, {"cancelled", cancelled}, {"finish_reason", result.finishReason},
            {"worker_recovery", Json::object{{"kind", "stopped"}, {"worker_epoch", epoch}, {"old_group_reaped", true}}},
            {"cache_after_error", UnallocatedCache(workers.array_items().size())}};
        if (!cancelled) response["deadline_ns"] = frame["deadline_ns"];
        socket.Write(std::move(response));
        handoff.outputs.erase(id);
        handoff.frames.erase(id);
    };
    return events;
}

/**
 * 为重建最终失败的组级应答附上原提交的逐项证据。只通知客户端，不把失联当成资源归还。
 * @param executor 尚未交接到新组的旧执行记录。
 * @param handoff 控制线程保存的提交与已确认输出，按原序号核实交付进度。
 * @return 只包含已登记且未交付的请求。尚在通信队列中的提交由服务读者报告未确认。
 */
Json::array RecoveryFailures(const ProcessGeneration &executor, const SessionHandoff &handoff) {
    Json::array failures;
    if (!executor.Interrupted()) return failures;
    for (const auto &item : executor.RecoveryRequests()) {
        const auto &frame = handoff.frames.at(item.sequence);
        const auto output = handoff.outputs.find(item.sequence);
        const size_t count = output == handoff.outputs.end() ? 0 : output->second.steps.size();
        if (count != item.generated) throw std::logic_error("inconsistent recovery output history");
        failures.emplace_back(Json::object{{"id", frame["id"]}, {"uuid", frame["uuid"]},
            {"generation", std::to_string(item.generation)}, {"kind", item.kind},
            {"admitted", item.admitted}, {"step_count", static_cast<long long>(count)},
            {"finish_reason", item.finishReason}});
    }
    return failures;
}

/**
 * 通过正式生成接口处理单个请求；单次命令与常驻会话共用采样和 KV 生命周期。
 * @param executor 已加载模型的公共生成会话。
 * @param legacy 旧控制协议的诊断快照来源，公共二进制协议传空。
 * @param uuid 服务分配的请求标识，独立命令留空。
 * @param request JSON 对象，token_ids 为一维无符号整数数组。
 * @param trace 是否记录有界 FP32 [vocab] logits。
 * @param report 写入实际输出和缓存状态，失败时保留已完成步骤。
 * @param cancelled 可选取消探针，沿用正式生成接口的同步边界和 KV 清理。
 * @param onToken 可选同步 Token 通知，仅发送已采样的 ID；异常沿用 KV 清理路径。
 * @param cancelFd 独立的请求取消通道，-1 表示只在生成边界检查。
 * @param sequence 已经校验并入队的提交序号，0 表示独立命令或兼容协议直接调用。
 * @param collect 排队入口在计算步之间交接新请求与取消事件。
 * @return 正常返回表示生成及 KV 释放成功；非法输入或执行失败抛异常。
 */
void Generate(ProcessGeneration &executor, Qwen3GenerationAdapter *legacy, const std::string &uuid,
              const Json &request, bool trace, Json::object &report,
              const std::function<bool()> &cancelled = nullptr,
              const std::function<void(uint32_t)> &onToken = nullptr, int cancelFd = -1,
              uint32_t sequence = 0, const std::function<void()> &collect = nullptr) {
    const bool traceTop5 = TraceTop5(request);
    std::vector<uint32_t> prompt;
    GenerationOptions sampling;
    if (!sequence) ParseGeneration(request, prompt, sampling);
    report["request"] = request;
    report["trace_logits"] = trace;

    Json::array steps;
    uint64_t recorded = 0;
    try {
        auto observe = [&](uint32_t token, const std::vector<float> &logits) {
            RecordStep(steps, recorded, token, logits, traceTop5, trace);
            if (onToken) onToken(token);
        };
        auto result = sequence
            ? executor.GenerateNext(sequence, trace || traceTop5, observe, cancelled, cancelFd, collect)
            : executor.Generate(prompt, sampling, uuid, trace || traceTop5, observe, cancelled, cancelFd);
        Json::array ids;
        for (auto token : result.tokenIds) ids.push_back(static_cast<long long>(token));
        report["token_ids"] = std::move(ids);
        report["finish_reason"] = result.finishReason;
        if (report.count("prefix_cache")) report["restored_tokens"] = int(result.restoredTokens);
        report["cache_after_generate"] = EmptyCache(executor, legacy);
        if (legacy) {
            report["graph"] = GraphState(legacy->States());
            report["gpu_sampling_steps"] = int(legacy->DeviceSteps());
        }
    } catch (...) {
        report["steps"] = std::move(steps);
        ReportCleanup(executor, report);
        throw;
    }
    report["steps"] = std::move(steps);
}

/** 汇总各worker最紧张页池的计数；计算步外仅读CPU状态，不触发GPU同步。 */
Json::object LoadState(ProcessGroup &group) {
    Json::array workers;
    double usage = 0;
    auto states = group.Qwen3KVUsages();
    for (size_t rank = 0; rank < states.size(); ++rank) {
        const auto &state = states[rank];
        if (state.totalPages) usage = std::max(usage, 1.0 - double(state.freePages) / state.totalPages);
        workers.push_back(Json::object{{"rank", int(rank)}, {"total_pages", int(state.totalPages)},
                                      {"free_pages", int(state.freePages)}});
    }
    return {{"workers", workers}, {"kv_cache_usage", usage}};
}

/** 将实际 IPC 字节编码为十六进制；仅在内部 JSON 控制流使用。 */
std::string PDHex(const uint8_t *bytes, size_t count) {
    static const char alphabet[] = "0123456789abcdef";
    std::string result;
    for (size_t i = 0; i < count; ++i) {
        result += alphabet[bytes[i] >> 4]; result += alphabet[bytes[i] & 15];
    }
    return result;
}

/**
 * 处理独立 PD 控制请求；计算仍使用正式 Begin/Decode 和同一采样函数。
 * @param request 本地服务已校验的操作；key 使用字符串避免 JSON double 截断。
 * @param generators 每次交接独立的 D 随机状态；本地抢占重算不会重置。
 * @return 存储 region 或单个实际输出 Token；协议或执行失败交由外层终止会话。
 */
Json PDOperation(ProcessGroup &group, const Json &request, std::map<std::string, RequestSamplingStream> &generators) {
    const auto op = request["action"].string_value();
    if (op == "usage") {
        PDCommand initialize;
        initialize.action = PDAction::Initialize;
        initialize.key = 1;
        group.PDStorage(initialize);
        return LoadState(group);
    }
    if (op == "cache") return GraphState(group);
    if (op == "prepared_prefill") {
        const auto key = request["key"].string_value();
        if (key.empty() || key.size() > 16 || key.find_first_not_of("0123456789abcdef") != std::string::npos)
            throw std::runtime_error("invalid PD Prefill key");
        group.PDPrefill(Ids(request["token_ids"]), std::stoull(key, nullptr, 16), request["notify_path"].string_value());
        return Json::object{{"prefill_done", true}};
    }
    if (op == "prefill") {
        group.BeginQwen3Request(Ids(request["token_ids"]), Integer(request["capacity"]));
        return Json::object{{"prefill_done", true}};
    }
    if (op == "end") {
        group.EndQwen3Request();
        return Json::object{{"ended", true}};
    }
    if (op == "step" || op == "sampling_end") {
        const auto context = request["context"].string_value();
        if (context.size() != 32 || context.find_first_not_of("0123456789abcdef") != std::string::npos)
            throw std::runtime_error("invalid PD sampling context");
        if (op == "sampling_end") {
            generators.erase(context);
            return Json::object{{"released", true}};
        }
        const bool traceTop5 = TraceTop5(request);
        const auto &options = request["sampling"];
        GenerationOptions sampling;
        sampling.temperature = Number(options["temperature"]);
        sampling.topK = Integer(options["top_k"]);
        sampling.topP = Number(options["top_p"]);
        if (!ValidSamplingParameters(sampling)) throw std::runtime_error("invalid Qwen3 sampling parameters");
        if (!request["first"].is_bool()) throw std::runtime_error("PD first must be boolean");
        if (request["first"].bool_value()) {
            if (generators.count(context)) throw std::runtime_error("PD sampling context already started");
            generators.try_emplace(context, Integer(options["seed"]));
        }
        auto found = generators.find(context);
        if (found == generators.end()) throw std::runtime_error("PD sampling context is missing");
        auto logits = group.DecodeQwen3(Integer(request["input"]));
        const double uniform = found->second.Draw(found->second.NextStep());
        const auto token = SampleCpuReference(logits, sampling, uniform);
        Json::object result{{"token", static_cast<long long>(token)}};
        if (traceTop5) result["top5"] = Top5Evidence(logits, token);
        return result;
    }
    PDCommand command;
    if (op == "prepare") command.action = PDAction::Prepare;
    else if (op == "export") command.action = PDAction::Export;
    else if (op == "commit") command.action = PDAction::Commit;
    else if (op == "release") command.action = PDAction::Release;
    else if (op == "restore_prefix") command.action = PDAction::RestorePrefix;
    else if (op == "restore_local") {
        command.action = PDAction::RestoreLocal;
        command.tokenIds = Ids(request["token_ids"]);
    }
    else throw std::runtime_error("unknown PD operation");
    const auto key = request["key"].string_value();
    if (key.empty() || key.size() > 16 || key.find_first_not_of("0123456789abcdef") != std::string::npos)
        throw std::runtime_error("invalid PD key");
    command.key = std::stoull(key, nullptr, 16);
    command.tokens = Integer(request["tokens"]);
    command.capacity = Integer(request["capacity"]);
    command.position = Integer(request["position"]);
    auto results = group.PDStorage(command);
    if (op == "restore_local") return Json::object{{"restored_tokens", int(group.Qwen3Requests().front().tokens)}};
    Json::array regions;
    for (size_t rank = 0; rank < results.size(); ++rank) for (const auto &r : results[rank]) {
        regions.push_back(Json::object{{"rank", int(rank)}, {"layer", int(r.layer)},
            {"component", r.component ? "v" : "k"}, {"token_begin", int(r.tokenBegin)}, {"token_end", int(r.tokenEnd)},
            {"head_begin", int(r.headBegin)}, {"head_end", int(r.headEnd)}, {"head_dim", int(r.headDim)},
            {"page_size", int(r.pageSize)}, {"memory_hex", PDHex(r.memory.data(), r.memory.size())},
            {"device", PDHex(r.device.data(), r.device.size())}, {"allocation_bytes", double(r.allocationBytes)},
            {"offset", double(r.offset)}, {"token_stride", double(r.tokenStride)}, {"head_stride", double(r.headStride)}});
    }
    return Json::object{{"regions", regions}};
}

/**
 * 独立服务线程持续收发请求和取消事件，控制线程按轮组织批次或调用兼容入口并交付结果。
 * @param group 已加载模型的进程组；退出时卸载并停止。
 * @param executor 常驻公共生成会话，持有最近一次的资源确认。
 * @param legacy 旧协议的诊断、PD 和负载能力，公共二进制协议传空。
 * @param socket 当前协调器独占的服务通信线程，重建时保留命令序号、收发队列和取消标记。
 * @param trace 是否记录与单请求入口相同的 logits。
 * @param report 会话启动信息与最终清理状态。
 * @param rebuilt 重建后只发送新组就绪事件，不重复初始握手。
 * @param handoff 服务连接持有的跨组交付记录，不持有通信线程的回调。
 * @return 正常返回表示 EOF 或 shutdown 已完成清理；致命错误抛异常并交由 main 回收。
 */
void Serve(ProcessGroup &group, ProcessGeneration &executor, Qwen3GenerationAdapter *legacy,
           ServiceIO &socket, bool trace, Json::object &report, bool rebuilt, SessionHandoff &handoff) {
    group.WatchFailure(socket.NewGroupWatch());
    auto ready = report;
    ready["event"] = rebuilt ? "worker_group_ready" : "ready";
    ready["protocol"] = 1;
    ready["session_multiplex"] = 1;
    ready["status"] = "PASS";
    ready["model_load_count"] = 1;
    ready["cache"] = EmptyCache(executor, legacy);
    if (legacy) ready["graph"] = GraphState(legacy->States());
    ready["cancellation"] = socket.HasCancelChannel() ? "request_id_datagram" : "none";
    ready["token_events"] = true;
    if (const auto limit = executor.ResidentLimit(); limit.pages) {
        if (!legacy) {
            ready["request_deadline"] = "monotonic_ns";
            ready["load_stats"] = 2;
            ready["load"] = ResidentLoad(executor);
        }
        Json::object capacity{{"max_available_pages", static_cast<long long>(limit.pages)},
                              {"page_tokens", static_cast<long long>(limit.pageTokens)}};
        if (rebuilt) {
            // 重建允许实际页数变化。服务读者用新组的逐卡加载上限核对同一事件的空闲快照。
            Json::array pages;
            for (size_t rank = 0; rank < executor.Participants(); ++rank)
                pages.emplace_back(static_cast<long long>(executor.ResidentCapacity(rank)));
            capacity["rank_pages"] = std::move(pages);
        }
        ready["kv_capacity"] = std::move(capacity);
    }
    if (legacy) {
        ready["load_stats"] = 1;
        ready["pd_storage_protocol"] = 1;
        ready["load"] = LoadState(group);
    }
    if (group.State() != ProcessGroupState::Ready)
        throw std::runtime_error("worker group lost before ready: " + group.LastError());
    // 测量开关只影响连续批处理中的常规续算，不改变控制命令、采样参数或资源回收。
    const auto *comparison = std::getenv("WEAVEINFER_BENCH_CONTINUATION");
    const auto continuationMode = ParseContinuationMode(comparison);
    if (comparison) {
        if (legacy || !executor.ResidentLimit().pages)
            throw std::invalid_argument("continuation comparison requires continuous generation");
        ready["continuation_mode"] = comparison;
    }
    socket.Write(ready);
    WaitingSubmissions waiting(socket, executor, report, &handoff.frames);
    auto &outputs = handoff.outputs;
    if (!legacy && executor.ResidentLimit().pages) {
        GenerationEvents events;
        events.continuationMode = continuationMode;
        events.measureContinuation = comparison != nullptr;
        events.groupFailed = [&] { return group.State() == ProcessGroupState::Failed && socket.Connected(); };
        if (report.count("worker_restart_limit")) {
            events.noOutput = [&](uint32_t id) {
                const auto it = outputs.find(id);
                return handoff.frames.count(id) && (it == outputs.end() || it->second.steps.empty());
            };
        }
        events.cancelled = [&](uint32_t id) { return socket.Cancelled(id); };
        events.trace = [&](uint32_t id) { return trace || TraceTop5(waiting.Message(id)["request"]); };
        const auto diagnostics = std::getenv("WEAVEINFER_GENERATION_PROGRESS_TRACE");
        if (diagnostics && std::string(diagnostics) == "1") {
            events.rankProgress = [](const RankBatchProgress &progress) {
                for (const auto &row : progress.rows)
                    std::fprintf(stderr, "WEAVEINFER_RANK_PROGRESS %s %llu %zu %u %u %llu %d\n",
                                 RequestIdText(row.key.uuid).data(), static_cast<unsigned long long>(row.key.generation),
                                 progress.rank, row.start, row.computed,
                                 static_cast<unsigned long long>(row.usage.pages), int(row.skipped));
            };
            events.rankDraining = [](const RequestKey &key, size_t rank) {
                std::fprintf(stderr, "WEAVEINFER_RANK_DRAINING %s %llu %zu\n", RequestIdText(key.uuid).data(),
                             static_cast<unsigned long long>(key.generation), rank);
            };
            events.rankReleased = [](const RequestKey &key, size_t rank) {
                std::fprintf(stderr, "WEAVEINFER_RANK_RELEASED %s %llu %zu\n", RequestIdText(key.uuid).data(),
                             static_cast<unsigned long long>(key.generation), rank);
            };
            events.continuation = [](uint32_t id, const ExecutorCommand &cmd, bool adopted) {
                const auto elapsed = std::chrono::steady_clock::now().time_since_epoch();
                const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(elapsed).count();
                std::fprintf(stderr, "WEAVEINFER_CONTINUATION %s %u %llu %s %u %u %llu %lld\n",
                             adopted ? "adopt" : "draft", id, static_cast<unsigned long long>(cmd.key.generation),
                             cmd.phase == Phase::Prefill ? "prefill" : "decode", cmd.start, cmd.count,
                             static_cast<unsigned long long>(cmd.step), static_cast<long long>(ns));
            };
            events.budget = [](BudgetPoint point, uint32_t id, AdmissionRoom free) {
                const char *stage = "submit";
                switch (point) {
                    case BudgetPoint::Candidate: stage = "candidate"; break;
                    case BudgetPoint::Admitted: stage = "admitted"; break;
                    case BudgetPoint::Planned: stage = "planned"; break;
                    case BudgetPoint::Prediction: stage = "prediction"; break;
                    case BudgetPoint::Withdrawn: stage = "withdrawn"; break;
                    case BudgetPoint::Submit: break;
                }
                std::fprintf(stderr, "WEAVEINFER_GENERATION_BUDGET %s %u %u %u %llu %u\n", stage, id,
                             free.slots, free.tokens, static_cast<unsigned long long>(free.pages), free.stateSlots);
            };
        }
        events.resident = [&](uint32_t id) {
            const auto &frame = waiting.Message(id);
            if (!frame["stream_load"].bool_value()) return;
            auto &out = outputs[id];
            const auto now = std::chrono::steady_clock::now();
            if (out.loadSequence >= 4095 ||
                (out.loadSequence && now - out.lastLoad < std::chrono::milliseconds(100))) return;
            SendResidentLoad(socket, executor, frame, out.loadSequence++, false);
            out.lastLoad = now;
        };
        events.token = [&](uint32_t id, uint32_t token, const std::vector<float> &logits) {
            const auto &frame = waiting.Message(id);
            auto &output = outputs[id];
            RecordStep(output.steps, output.recorded, token, logits, TraceTop5(frame["request"]), trace);
            if (frame["stream_tokens"].bool_value()) {
                socket.Write(Json::object{{"event", "token"}, {"id", frame["id"]}, {"uuid", frame["uuid"]},
                    {"index", static_cast<long long>(output.steps.size() - 1)},
                    {"token_id", static_cast<long long>(token)}});
            }
        };
        events.done = [&](uint32_t id, const GenerationResult &generated, const std::string &error) {
            const auto &frame = waiting.Message(id);
            Json::object response{{"event", "result"}, {"id", frame["id"]}, {"uuid", frame["uuid"]},
                {"backend", report.at("backend")}, {"workers", report.at("workers")},
                {"execution", report.at("execution")}, {"request", frame["request"]}, {"trace_logits", trace},
                {"steps", std::move(outputs[id].steps)}, {"reusable", true}, {"admitted", generated.admitted}};
            if (generated.kvRejection) response["kv_rejection"] = KVRejectionEvidence(*generated.kvRejection);
            if (comparison) {
                const auto &data = generated.continuation;
                response["continuation"] = Json::object{
                    {"queued_ns", std::to_string(data.queuedNs)}, {"drafted", std::to_string(data.drafted)},
                    {"adopted", std::to_string(data.adopted)}, {"ahead", std::to_string(data.ahead)},
                    {"shared_decode", std::to_string(data.sharedDecode)}};
            }
            if (generated.growthOwner) response["kv_growth_rank"] = static_cast<long long>(*generated.growthOwner);
            if (generated.rejectedGeneration) {
                response["worker_recovery"] = Json::object{{"worker_epoch", report.at("worker_epoch")},
                    {"generation", std::to_string(generated.rejectedGeneration)}, {"kind", "capacity"}};
            } else if (generated.interruptedGeneration || generated.cleanupGeneration) {
                const auto gen = generated.interruptedGeneration ? generated.interruptedGeneration : generated.cleanupGeneration;
                response["worker_recovery"] = Json::object{{"worker_epoch", report.at("worker_epoch")},
                    {"generation", std::to_string(gen)}, {"kind", generated.interruptedGeneration ? "interrupted" : "cleanup"}};
            }
            if (frame["stream_load"].bool_value())
                SendResidentLoad(socket, executor, frame, outputs[id].loadSequence, true);
            outputs.erase(id);
            if (!error.empty()) {
                response["status"] = "FAIL";
                response["cancelled"] = generated.finishReason == "cancelled";
                if (generated.finishReason == "cancelled" || generated.finishReason == "timeout" ||
                    generated.finishReason == "error")
                    response["finish_reason"] = generated.finishReason;
                if (generated.finishReason == "timeout")
                    response["deadline_ns"] = frame["deadline_ns"];
                response["error"] = error;
                response["cache_after_error"] = UnallocatedCache(executor.Participants());
            } else {
                Json::array ids;
                for (auto token : generated.tokenIds) ids.push_back(static_cast<long long>(token));
                response["token_ids"] = std::move(ids);
                response["finish_reason"] = generated.finishReason;
                if (report.count("prefix_cache")) response["restored_tokens"] = int(generated.restoredTokens);
                response["cache_after_generate"] = UnallocatedCache(executor.Participants());
                response["status"] = "PASS";
            }
            socket.Write(std::move(response));
        };
        events.cleanupFailed = [&](uint32_t id, const std::string &original) {
            const auto &frame = waiting.Message(id);
            const auto failure = executor.CleanupFailure().value();
            const bool cancelled = failure.finishReason == "cancelled";
            Json::object response{{"event", "result"}, {"id", frame["id"]}, {"uuid", frame["uuid"]},
                {"backend", report.at("backend")}, {"workers", report.at("workers")},
                {"execution", report.at("execution")}, {"request", frame["request"]}, {"trace_logits", trace},
                {"steps", std::move(outputs[id].steps)}, {"reusable", false}, {"admitted", true},
                {"status", "FAIL"}, {"cancelled", cancelled},
                {"error", cancelled ? GenerationCancelled().what() : original.empty() ? failure.error : original}};
            ReportCleanup(executor, response);
            socket.Write(std::move(response));
            socket.Finish();
        };
        waiting.EnableRounds(std::move(events), handoff.previous.get());
        handoff.previous.reset();
    }
    uint32_t shutdownId = 0;
    Json message;
    std::map<std::string, RequestSamplingStream> pdRandom;
    while (legacy ? socket.Read(message) : waiting.Read(message)) {
        if (legacy) ValidateSessionMessage(message, true);
        const uint32_t id = Integer(message["id"]);
        const auto op = message["op"].string_value();
        if (op == "shutdown") { shutdownId = id; break; }
        if (op == "pd") {
            if (!legacy) throw std::invalid_argument("PD unsupported for dense Qwen3.5 executor");
            legacy->Invalidate();
            auto response = PDOperation(group, message["request"], pdRandom);
            socket.Write(Json::object{{"event", "pd_result"}, {"id", static_cast<long long>(id)},
                {"status", "PASS"}, {"result", response}});
            continue;
        }
        if (op == "clear_prefix_cache") {
            executor.Clear();
            Json::object cleared{{"event", "prefix_cache_cleared"}, {"id", static_cast<long long>(id)},
                {"status", "PASS"}, {"execution", report["execution"]}, {"cache", EmptyCache(executor, legacy)}};
            if (legacy) cleared["graph"] = GraphState(legacy->States());
            socket.Write(cleared);
            continue;
        }
        if (op != "generate") throw std::runtime_error("unknown session operation");
        const bool streamTokens = message["stream_tokens"].bool_value();
        const bool streamLoad = message["stream_load"].bool_value();
        uint32_t tokenIndex = 0;
        uint32_t loadSequence = 0;
        auto lastLoad = std::chrono::steady_clock::time_point{};
        auto emitLoad = [&](bool complete) {
            if (!streamLoad) return;
            const auto now = std::chrono::steady_clock::now();
            if (!complete && loadSequence && now - lastLoad < std::chrono::milliseconds(100)) return;
            auto event = LoadState(group);
            event["event"] = "load";
            if (message.object_items().count("uuid")) event["uuid"] = message["uuid"];
            event["id"] = static_cast<long long>(id);
            event["sequence"] = static_cast<long long>(loadSequence++);
            event["phase"] = complete ? "complete" : "running";
            socket.Write(event);
            lastLoad = now;
        };

        Json::object result{{"event", "result"}, {"id", static_cast<long long>(id)},
            {"status", "FAIL"}, {"backend", report["backend"]}, {"workers", report["workers"]},
            {"execution", report["execution"]}};
        if (message.object_items().count("uuid")) result["uuid"] = message["uuid"];
        try {
            Generate(executor, legacy, message["uuid"].string_value(), message["request"], trace, result, [&]() {
                return socket.Cancelled(id);
            }, [&](uint32_t token) {
                emitLoad(false);
                if (streamTokens) {
                    Json::object event{{"event", "token"}, {"id", static_cast<long long>(id)},
                        {"index", static_cast<long long>(tokenIndex++)}, {"token_id", static_cast<long long>(token)}};
                    if (message.object_items().count("uuid")) event["uuid"] = message["uuid"];
                    socket.Write(std::move(event));
                }
            }, socket.Interrupt(), legacy ? 0 : id, [&] { waiting.Collect(); });
            result["status"] = "PASS";
            result["reusable"] = true;
        } catch (const std::exception &error) {
            result["error"] = error.what();
            if (dynamic_cast<const GenerationCancelled*>(&error) ||
                dynamic_cast<const Qwen3GenerationCancelled*>(&error)) {
                result["cancelled"] = true;
                if (legacy) result["error"] = Qwen3GenerationCancelled().what();
            }
            bool reusable = false;
            if (group.State() == ProcessGroupState::Ready && socket.Connected()) {
                try {
                    result["cache_after_error"] = EmptyCache(executor, legacy);
                    if (legacy) result["graph"] = GraphState(legacy->States());
                    reusable = true;
                } catch (...) {}
            }
            result["reusable"] = reusable;
            if (reusable) emitLoad(true);
            socket.Write(result);
            if (!reusable) {
                socket.Finish();
                throw;
            }
            continue;
        }
        emitLoad(true);
        socket.Write(result);
    }

    executor.Unload();
    report["cache_after_unload"] = EmptyCache(executor, legacy);
    if (legacy) report["graph_after_unload"] = GraphState(legacy->States());
    group.Stop();
    if (!group.LastError().empty() || !group.Workers().empty()) {
        throw std::runtime_error("session shutdown failed: " + group.LastError());
    }
    report["shutdown_complete"] = true;
    report["status"] = "PASS";
    if (shutdownId) {
        auto reply = report;
        reply["event"] = "shutdown";
        reply["id"] = static_cast<long long>(shutdownId);
        socket.Write(reply);
    }
    socket.Finish();
}
}

/**
 * 从 token ID 文件或常驻控制通道执行真实生成；文本和聊天模板由 Python 前端负责。
 * @param argc/argv --worker、--model 必填，--request 与 --session-fd 二选一，旧入口 --devices 默认 0,1。
 *                 多卡 MoE 必须显式给出相同的 --attention-dp 和 --ep，--dp-routing 默认 load。
 *                 --model-type qwen3、qwen2_moe、qwen3_5 或 qwen3_5_moe 显式指定 --devices，--chunked-prefill-size 指定分块上限。
 *                 --gpu-memory-utilization 指定各卡引擎显存比例，默认为 0.90。
 *                 --schedule-mode 区分 online 服务与 offline 离线生成，省略时按离线处理。
 *                 --max-batch 和 --max-batched-tokens 限制并发数和每轮计算量，-1 为自动。
 *                 --mtp 为每请求每轮预测上限，零关闭，正数要求所有参与卡确认能力。
 *                 --cuda-graph-padding 0 仅允许精确规格，须在公共模型执行路径开启 Decode 图。
 *                 --trace-logits 1 开启有界诊断，默认不保留词表历史。
 *                 --max-tensor-bytes 指定每个 rank 单张量的读取上限，默认 1 GiB。
 * @return 0 表示生成、KV 释放和 worker 回收均成功；否则 JSON 含错误及部分输出。
 */
int main(int argc, char **argv) {
    ProcessGroup group;
    std::map<int, std::string> reportedStops;
    Json::object report{{"status", "FAIL"}, {"backend", "qwen3_process_generate_cublas_nccl"}};
    std::unique_ptr<Qwen3GenerationAdapter> compatibility;
    std::unique_ptr<ProcessGeneration> resident;
    std::unique_ptr<SessionEndpoint> session;
    std::unique_ptr<SessionEndpoint> cancellation;
    try {
        std::map<std::string, std::string> args;
        for (int i = 1; i < argc; i += 2) {
            std::string key = argv[i];
            if (key == "--max_batch") key = "--max-batch";
            if (key == "--max_context_length") key = "--max-context-length";
            if (key == "--max_batched_tokens") key = "--max-batched-tokens";
            if (i + 1 == argc || (key != "--worker" && key != "--model" && key != "--model-type" && key != "--request" &&
                key != "--attention-dp" && key != "--ep" && key != "--dp-routing" &&
                key != "--devices" && key != "--trace-logits" && key != "--session-fd" &&
                key != "--cancel-fd" && key != "--mtp" && key != "--cuda-graph" && key != "--cuda-graph-padding" &&
                key != "--custom-allreduce" && key != "--prefix-cache" &&
                key != "--prefix-cache-snapshot-interval-tokens" && key != "--prefix-cache-snapshot-interval-pages" &&
                key != "--chunked-prefill-size" && key != "--gpu-memory-utilization" && key != "--schedule-mode" &&
                key != "--max-batch" && key != "--max-batched-tokens" &&
                key != "--worker-restart-limit" && key != "--worker-restart-interval-ms" &&
                key != "--release-retry-limit" && key != "--release-retry-interval-ms" &&
                key != "--scheduling-policy" && key != "--admission-lookahead" && key != "--waiting-protection-ms" &&
                key != "--max-context-length" && key != "--page-size" && key != "--tokens" && key != "--max-tensor-bytes") ||
                !args.emplace(key, argv[i+1]).second) {
                throw std::runtime_error("invalid/duplicate generation argument");
            }
        }

        // 只扩大显式指定的每 rank 单张量读取上限。未设置时沿用 ProcessGroup 的默认值。
        uint64_t maxTensorBytes = 0;
        if (args.count("--max-tensor-bytes")) {
            const auto &value = args.at("--max-tensor-bytes");
            if (value.empty() || value.find_first_not_of("0123456789") != std::string::npos)
                throw std::invalid_argument("--max-tensor-bytes must be a positive uint64");
            try {
                maxTensorBytes = std::stoull(value);
            } catch (const std::out_of_range &) {
                throw std::invalid_argument("--max-tensor-bytes must be a positive uint64");
            }
            if (!maxTensorBytes)
                throw std::invalid_argument("--max-tensor-bytes must be a positive uint64");
            report["max_tensor_bytes"] = std::to_string(maxTensorBytes);
        }

        bool trace = false;
        if (args.count("--trace-logits")) {
            if (args.at("--trace-logits") != "1" && args.at("--trace-logits") != "0") {
                throw std::runtime_error("trace-logits must be 0 or 1");
            }
            trace = args.at("--trace-logits") == "1";
        }
        if (args.count("--request") == args.count("--session-fd")) {
            throw std::runtime_error("specify exactly one of --request or --session-fd");
        }
        if (args.count("--cancel-fd")) {
            if (!args.count("--session-fd")) throw std::runtime_error("cancel-fd requires session-fd");
            cancellation.reset(new SessionEndpoint(args.at("--cancel-fd"), SOCK_DGRAM));
        }
        Json request;
        if (args.count("--session-fd")) {
            session.reset(new SessionEndpoint(args.at("--session-fd"), SOCK_STREAM));
        } else {
            auto path = fs::path(args.at("--request"));
            if (fs::file_size(path) > 1024 * 1024) {
                throw std::runtime_error("generation request exceeds 1 MiB");
            }
            std::ifstream file(path);
            std::string text((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
            if (!file) throw std::runtime_error("cannot read generation JSON");
            request = ParseSessionObject(text);
        }

        const auto model = fs::absolute(args.at("--model")).string();
        ProcessGroupOptions options;
        const auto batch = args.count("--max-batch") ? ParseScheduleLimit("--max_batch", args.at("--max-batch")) : -1;
        const auto tokens = args.count("--max-batched-tokens") ?
            ParseScheduleLimit("--max_batched_tokens", args.at("--max-batched-tokens")) : -1;
        if (!args.count("--model-type") && (args.count("--max-batch") || args.count("--max-batched-tokens")))
            throw std::invalid_argument("schedule limits require the Qwen3.5 process backend");
        if (!session && batch > 1)
            throw std::invalid_argument("single-request generation requires --max_batch=1 or -1");
        if (batch > int32_t(kMaxLocalRequests))
            throw std::invalid_argument("--max_batch exceeds replica request slot capacity");

        auto readLimit = [&](const std::string &key, uint32_t minimum, uint32_t &target) {
            if (!args.count(key)) return;
            const auto &value = args.at(key);
            const auto end = value.data() + value.size();
            const auto parsed = std::from_chars(value.data(), end, target);
            if (parsed.ec != std::errc{} || parsed.ptr != end || target < minimum || target > INT32_MAX)
                throw std::invalid_argument(key + " must be in [" + std::to_string(minimum) + ", 2147483647]");
        };
        uint32_t restartLimit = 0, restartInterval = 0;
        if (args.count("--worker-restart-limit") || args.count("--worker-restart-interval-ms")) {
            if (!session || !args.count("--model-type") || !args.count("--worker-restart-limit") ||
                !args.count("--worker-restart-interval-ms"))
                throw std::invalid_argument("worker restart requires a resident executor and both restart options");
            readLimit("--worker-restart-limit", 1, restartLimit);
            readLimit("--worker-restart-interval-ms", 0, restartInterval);
            report["worker_epoch"] = 0;
            report["worker_restart_limit"] = int(restartLimit);
            report["worker_restart_interval_ms"] = int(restartInterval);
        }

        AdmissionPolicy admission;
        if (args.count("--scheduling-policy") || args.count("--admission-lookahead") || args.count("--waiting-protection-ms")) {
            if (!session || !args.count("--model-type"))
                throw std::invalid_argument("admission policy requires a resident model executor");
            if (args.count("--scheduling-policy")) {
                const auto &name = args.at("--scheduling-policy");
                if (name != "fcfs" && name != "priority") throw std::invalid_argument("invalid --scheduling-policy");
                admission.priority = name == "priority";
            }
            readLimit("--admission-lookahead", 0, admission.lookahead);
            readLimit("--waiting-protection-ms", 1, admission.protectionMs);
        }

        auto scheduleMode = ScheduleMode::Offline;
        if (args.count("--schedule-mode")) {
            const auto &mode = args.at("--schedule-mode");
            if (!args.count("--model-type") || (mode != "online" && mode != "offline") ||
                (mode == "online" && !session))
                throw std::invalid_argument("invalid --schedule-mode for model executor");
            if (mode == "online") scheduleMode = ScheduleMode::Online;
        }
        const uint32_t mtp = args.count("--mtp") ? ParseMtpLimit(args.at("--mtp")) : 0;
        if (mtp && !args.count("--model-type"))
            throw std::invalid_argument("--mtp requires the public GPU executor");
        options.cudaGraph = args.count("--cuda-graph") && ParseCudaGraph(args.at("--cuda-graph"));
        if (args.count("--cuda-graph-padding")) {
            const auto &value = args.at("--cuda-graph-padding");
            if (!options.cudaGraph || !args.count("--model-type") || (value != "0" && value != "1"))
                throw std::invalid_argument("--cuda-graph-padding requires executor graphs and 0 or 1");
            options.graphPadding = value == "1";
        }
        options.customAllReduce = args.count("--custom-allreduce") && ParseCustomAllReduce(args.at("--custom-allreduce"));
        options.prefixCache = args.count("--prefix-cache") && ParsePrefixCache(args.at("--prefix-cache"));
        std::optional<PrefixOptions> prefix;
        const PrefixOptions interval{ParsePagedSize(args, "--prefix-cache-snapshot-interval-tokens"),
                                     ParsePagedSize(args, "--prefix-cache-snapshot-interval-pages")};
        if ((interval.tokens || interval.pages) && (!args.count("--model-type") || !options.prefixCache ||
                                                     !interval.Valid(128)))
            throw std::invalid_argument("snapshot interval requires a compatible prefix cache and aligned pages");
        const uint32_t chunk = ParsePagedSize(args, "--chunked-prefill-size");
        if (chunk && !args.count("--model-type")) throw std::invalid_argument("chunking requires model executor");
        double utilization = kDefaultGpuMemoryUtilization;
        if (args.count("--gpu-memory-utilization")) {
            const auto &text = args.at("--gpu-memory-utilization");
            if (!args.count("--model-type") || text.empty() || text.find_first_not_of("0123456789.+-eE") != std::string::npos)
                throw std::invalid_argument("invalid --gpu-memory-utilization for model executor");
            size_t consumed = 0;
            try {
                utilization = std::stod(text, &consumed);
            } catch (const std::logic_error &) {
                throw std::invalid_argument("invalid --gpu-memory-utilization value");
            }
            if (consumed != text.size() || !ValidGpuMemoryUtilization(utilization))
                throw std::invalid_argument("--gpu-memory-utilization must be in (0, 1]");
        }
        options.pageSize = ParsePagedSize(args, "--page-size");
        options.cacheTokens = ParsePagedSize(args, "--tokens");
        const auto requestedContext = ParsePagedSize(args, "--max-context-length");
        const auto modelContext = ReadModelContext(model);
        auto context = ResolveContextLimit(modelContext, requestedContext, options.cacheTokens);
        if (!args.count("--model-type")) {
            options.legacyContext = context;
            if (!options.cacheTokens) options.cacheTokens = context;
        }
        report["model_context_limit"] = int(modelContext);
        report["context_limit"] = int(context);
        report["execution"] = options.cudaGraph ? "decode_cuda_graph" : "eager";
        options.workerPath = fs::absolute(args.at("--worker")).string();
        options.operationTimeoutMs = options.shutdownTimeoutMs = 30000;
        if (args.count("--release-retry-limit") || args.count("--release-retry-interval-ms")) {
            if (!session || !args.count("--model-type") || !args.count("--release-retry-limit") ||
                !args.count("--release-retry-interval-ms"))
                throw std::invalid_argument("release retry requires a resident executor and both retry options");
            readLimit("--release-retry-limit", 1, options.releaseRetry.retries);
            readLimit("--release-retry-interval-ms", 1, options.releaseRetry.intervalMs);
            if (!options.releaseRetry.Valid(options.operationTimeoutMs))
                throw std::invalid_argument("release retry exceeds control deadline");
            report["release_retry_limit"] = int(options.releaseRetry.retries);
            report["release_retry_interval_ms"] = int(options.releaseRetry.intervalMs);
        }

        auto devices = args.count("--devices") ? args.at("--devices") : "0,1";
        if (devices.empty() || devices.back() == ',') throw std::runtime_error("invalid devices");
        std::istringstream stream(devices);
        for (std::string item; std::getline(stream, item, ',');) {
            if (item.empty() || item.find_first_not_of("0123456789") != std::string::npos) {
                throw std::runtime_error("invalid device index");
            }
            options.devices.push_back(std::stoi(item));
        }
        if (const auto *shortReap = std::getenv("WEAVEINFER_TEST_SHORT_WORKER_REAP")) {
            // 仅独立回收测试缩短真实等待期限。故障检测、发送信号、waitpid 与重建判断均沿用正式流程。
            if (!session || restartLimit != 1 || options.devices.size() != 2 || std::string(shortReap) != "1")
                throw std::invalid_argument("short worker reap test requires a resident two-rank group with one restart");
            options.shutdownTimeoutMs = 1;
        }
        if (args.count("--attention-dp") || args.count("--ep") || args.count("--dp-routing")) {
            const auto world = std::to_string(options.devices.size());
            const auto policy = args.count("--dp-routing") ? args.at("--dp-routing") : "load";
            if (!args.count("--model-type") || args.at("--model-type") != "qwen3_5_moe" ||
                !args.count("--devices") || options.devices.size() < 2 ||
                !args.count("--attention-dp") || args.at("--attention-dp") != world ||
                !args.count("--ep") || args.at("--ep") != world ||
                (policy != "load" && policy != "round_robin"))
                throw std::invalid_argument("expected Qwen3.5 MoE attention-dp=ep=device count > 1 with load or round_robin");
            options.expertParallel = true;
            options.expertRoundRobin = policy == "round_robin";
            report["attention_dp"] = int(options.devices.size());
            report["ep"] = int(options.devices.size());
            report["dp_routing"] = policy;
        }
        if (args.count("--model-type")) {
            const bool dense3 = args.at("--model-type") == "qwen3";
            const bool moe2 = args.at("--model-type") == "qwen2_moe";
            const bool moe = args.at("--model-type") == "qwen3_5_moe";
            if ((dense3 || moe2) && (options.cudaGraph || options.prefixCache || options.expertParallel || mtp ||
                           std::getenv("WEAVEINFER_WORKER_WEIGHT_OFFLOAD")))
                throw std::invalid_argument("scheduled Qwen3 or Qwen2 MoE requires resident Eager TP without prefix cache or MTP");
            if (moe && ((!options.expertParallel && options.devices.size() != 1) ||
                        (options.expertParallel && (options.cudaGraph || mtp))))
                throw std::invalid_argument("Qwen3.5 MoE requires single GPU or Eager EP without MTP");
            if ((!dense3 && !moe2 && !moe && args.at("--model-type") != "qwen3_5") || !args.count("--devices") ||
                options.customAllReduce || maxTensorBytes ||
                (options.pageSize && options.pageSize != 128))
                throw std::invalid_argument("expected a supported FP16 executor with explicit devices, page size 128");
            const char *path = dense3 ? "qwen3_batch_process_tp" : moe2 ? "qwen2_moe_batch_process_tp" :
                               options.expertParallel ? "qwen35_moe_process_ep" :
                               (moe ? "qwen35_moe_process_tp" : "qwen35_process_tp");
            report["backend"] = path +
                                std::to_string(options.devices.size()) +
                                (options.cudaGraph ? "_decode_graph" : "_eager");
            if (options.cudaGraph) report["cuda_graph_padding"] = options.graphPadding;
            report["chunked_prefill_size"] = int(chunk ? chunk : kDefaultProcessChunk);
            if (options.prefixCache) {
                prefix = interval;
                report["prefix_cache"] = Json::object{{"snapshot_tokens", int(interval.tokens)},
                                                      {"snapshot_pages", int(interval.pages)}};
                // 公共执行器由 LoadModel 配置，不能同时启用旧工作进程的专有缓存协议。
                options.prefixCache = false;
            }
            options.reportDeviceMemory = true;
            options.startupModelType = args.at("--model-type");
            options.startupModelDir = model;
        }
        if (const auto *audit = std::getenv("WEAVEINFER_TEST_VERIFY_TP_SAMPLING")) {
            const auto *traffic = std::getenv("WEAVEINFER_SAMPLING_TRAFFIC");
            if (std::string(audit) != "1" || !traffic || std::string(traffic) != "1" || !session ||
                options.startupModelType != "qwen3_5" || options.devices.size() < 2 || options.cudaGraph || prefix || mtp)
                throw std::invalid_argument("sampling verification requires dense TP Eager diagnostic session");
            options.auditSampling = true;
            report["sampling_audit"] = "independent_checked";
        }
        if (const auto *trial = std::getenv("WEAVEINFER_BENCH_TP_SAMPLING")) {
            const auto *profile = std::getenv("WEAVEINFER_SAMPLING_PROFILE");
            const auto *traffic = std::getenv("WEAVEINFER_SAMPLING_TRAFFIC");
            const bool timed = profile && std::string(profile) == "1";
            const bool diagnostic = traffic && std::string(traffic) == "1";
            if (options.auditSampling || !session || options.startupModelType != "qwen3_5" ||
                (options.devices.size() != 2 && options.devices.size() != 4) || options.cudaGraph || prefix || mtp ||
                timed == diagnostic)
                throw std::invalid_argument("sampling comparison requires a dedicated dense TP2/TP4 Eager session");
            if (std::string(trial) == "cpu")
                options.samplingBenchmark = SamplingBenchmark::Cpu;
            else if (std::string(trial) == "independent" && timed)
                options.samplingBenchmark = SamplingBenchmark::Independent;
            else throw std::invalid_argument("invalid TP sampling comparison mode");
            report["sampling_benchmark"] = std::string(trial);
        }
        options.reportCompatFeatures = !args.count("--model-type");
        group.Start(options);
        auto describeWorkers = [&] {
            auto hardware = group.Workers();
            if (hardware.empty() || hardware.size() != options.devices.size())
                throw std::runtime_error("incomplete worker startup profiles");
            Json::array workers;
            for (const auto &worker : hardware) {
                const auto rank = workers.size();
                if (worker.rank != int(rank) || worker.device != options.devices[rank])
                    throw std::runtime_error("unexpected worker startup order");
                Json::object profile{{"rank", worker.rank}, {"device", worker.device}, {"pid", worker.pid},
                    {"gpu", worker.deviceName}, {"cuda_runtime_version", worker.cudaRuntimeVersion}, {"nccl_version", worker.ncclVersion}};
                if (options.reportDeviceMemory && hardware.size() > 1)
                    profile["device_total_bytes"] = std::to_string(worker.deviceTotal);
                workers.push_back(std::move(profile));
            }
            report["workers"] = workers;
            return hardware;
        };
        auto hardware = describeWorkers();
        ScheduleCandidate accepted{};
        uint32_t acceptedChunk = 0;
        if (args.count("--model-type")) {
            const auto original = hardware;
            const auto initial = InitialReplicaSchedule(original, scheduleMode);
            const auto candidate = ApplyScheduleLimits(initial.common, batch, tokens, 1);
            report["startup_candidate"] = Json::object{
                {"mode", scheduleMode == ScheduleMode::Online ? "online" : "offline"},
                {"device_total_bytes", std::to_string(initial.minimumBytes)},
                {"max_batch", int(candidate.maxBatch)}, {"max_batched_tokens", int(candidate.maxBatchedTokens)}};
            const auto maximum = chunk ? chunk : kDefaultProcessChunk;
            Json::array attempts;
            auto load = [&](ScheduleCandidate plan, uint32_t chunkLimit) {
                Json::object attempt{{"max_batch", int(plan.maxBatch)}, {"max_batched_tokens", int(plan.maxBatchedTokens)},
                                     {"context_limit", int(context)}, {"prefill_limit", int(chunkLimit)},
                                     {"worker_pid", hardware.front().pid}};
                if (hardware.size() > 1) {
                    Json::array pids;
                    for (const auto &worker : hardware) pids.push_back(worker.pid);
                    attempt["worker_pids"] = std::move(pids);
                }
                try {
                    resident = std::make_unique<ProcessGeneration>(group, model, args.at("--model-type"),
                                                                   chunkLimit, utilization, plan, admission, prefix, mtp, context, options.cacheTokens);
                } catch (const PrefillBudgetError &error) {
                    attempt["status"] = "prefill_budget";
                    // 可重试的下限一定不超过部署长度，失败报告也保留超出上限的原值。
                    attempt["minimum_prefill_tokens"] = static_cast<long long>(error.minimum);
                    attempt["reason"] = error.what();
                    attempts.push_back(attempt);
                    report["startup_attempts"] = attempts;
                    throw;
                } catch (const WarmupCapacityError &error) {
                    attempt["status"] = error.contextOnly ? "context_capacity" : (error.slotsOnly ? "slot_capacity" : "capacity");
                    attempt["reason"] = error.what();
                    attempts.push_back(attempt);
                    report["startup_attempts"] = attempts;
                    throw;
                }
                acceptedChunk = chunkLimit;
                attempt["status"] = "ready";
                attempts.push_back(attempt);
                report["startup_attempts"] = attempts;
            };
            auto restart = [&] {
                group.StopForRebuild();
                ReportWorkerStops(group, reportedStops);
                group.Start(options);
                hardware = describeWorkers();
                for (size_t rank = 0; rank < original.size(); ++rank) {
                    const auto &gpu = original[rank];
                    if (hardware[rank].deviceName != gpu.deviceName || hardware[rank].deviceTotal != gpu.deviceTotal)
                        throw std::runtime_error("changed GPU during warmup retry at rank " + std::to_string(rank));
                }
            };
            // 先沿用现有单轮预算和并发调整顺序。仅自动上下文可在容量不足时缩小，重新从原始候选预热。
            for (;;) {
                try {
                    accepted = SelectSingleSchedule(candidate, batch, tokens, std::min(maximum, context),
                                                    load, restart, session ? kMaxLocalRequests : 1);
                    break;
                } catch (const WarmupCapacityError &error) {
                    if (requestedContext || error.slotsOnly || context <= kProcessPageTokens) throw;
                    context = std::max(kProcessPageTokens, context / 2);
                    report["context_limit"] = int(context);
                    restart();
                }
            }

            if (mtp) {
                report["mtp"] = static_cast<long long>(mtp);
                report["mtp_limit"] = static_cast<long long>(resident->MtpLimit());
            }
            if (session && resident->ResidentLimit().pages) {
                report["continuous_batching"] = 1;
                report["admission_policy"] = Json::object{{"policy", admission.priority ? "priority" : "fcfs"},
                    {"lookahead", int(admission.lookahead)}, {"protection_ms", int(admission.protectionMs)}};
            }
            // 仅加载成功后向启动方报告本次模型和协调进程身份。单次与常驻入口共用。
            report["model_type"] = args.at("--model-type");
            // JSON 浮点输出会舍入到小数点后 12 位，保留已校验的输入文本供会话精确核对。
            report["gpu_memory_utilization"] = args.count("--gpu-memory-utilization") ?
                args.at("--gpu-memory-utilization") : "0.9";
            report["coordinator_pid"] = static_cast<int>(getpid());
        } else {
            compatibility = std::make_unique<Qwen3GenerationAdapter>(group, maxTensorBytes);
            resident = std::make_unique<ProcessGeneration>(compatibility->Bind(), model, "qwen3",
                context, kDefaultGpuMemoryUtilization, ScheduleCandidate{1, context},
                AdmissionPolicy{}, std::nullopt, 0, context, options.cacheTokens);
        }

        {
            auto featureList = [](const FeatureSet &features) {
                Json::array values;
                for (const auto &name : features) values.emplace_back(name);
                return values;
            };
            Json::array ranks;
            for (const auto &local : resident->RankFeatures()) ranks.emplace_back(featureList(local));
            report["model_features"] = Json::object{{"common", featureList(resident->Features())},
                                                    {"ranks", std::move(ranks)}};
        }
        auto *legacy = compatibility.get();
        if (session) {
            ServiceIO socket(session->Descriptor(), cancellation ? cancellation->Descriptor() : -1);
            WorkerRebuilds recovery(options, restartLimit, restartInterval);
            SessionHandoff handoff;
            if (restartLimit) report["initial_workers"] = report.at("workers");
            for (;;) {
                try {
                    Serve(group, *resident, legacy, socket, trace, report, recovery.Attempts() != 0, handoff);
                    break;
                } catch (const IdleGroupFailure &) {
                    if (!restartLimit || legacy || !socket.Connected() || resident->NextWaiting()) throw;
                    resident->RequireIdle();
                } catch (...) {
                    // 只处理已完成请求分类的故障。协议、交付或本地调度异常不能触发批次重发。
                    if (!restartLimit || legacy || !socket.Connected() || !resident->Interrupted()) throw;
                }

                std::unique_ptr<ProcessGeneration> replacement;
                socket.Write(Json::object{{"event", "worker_group_unavailable"},
                    {"worker_epoch", int(recovery.Attempts())}, {"coordinator_pid", int(getpid())},
                    {"reason", group.LastError()}});
                const auto reload = [&] {
                    const auto next = describeWorkers();
                    for (size_t i = 0; i < hardware.size(); ++i) {
                        const auto &a = hardware[i];
                        const auto &b = next[i];
                        if (a.deviceName != b.deviceName || a.deviceTotal != b.deviceTotal ||
                            a.cudaRuntimeVersion != b.cudaRuntimeVersion || a.ncclVersion != b.ncclVersion)
                            throw std::runtime_error("worker configuration changed at rank " + std::to_string(i));
                    }
                    replacement = std::make_unique<ProcessGeneration>(group, model, args.at("--model-type"),
                        acceptedChunk, utilization, accepted, admission, prefix, mtp, context, options.cacheTokens);
                    replacement->RequireIdle();
                    // 在重建重试范围内完成检查。发布就绪或移交旧队列后才发现不兼容已无法安全重试。
                    if (!replacement->MatchesExecution(*resident))
                        throw std::runtime_error("replacement worker capabilities changed");
                    // 新组可用页数受启动时显存余量影响。逐卡核实最低保障，随后由新会话复查原队列。
                    for (size_t i = 0; i < next.size(); ++i)
                        if (replacement->ResidentCapacity(i) < replacement->ResidentLimit().Required(context))
                            throw std::runtime_error("insufficient replacement KV capacity at rank " + std::to_string(i));
                };
                const auto stops = RecoveryStops(socket, handoff, report);
                const auto poll = [&] { return resident->PollRecovery(stops); };
                const auto wait = [&](auto delay) {
                    if (!resident->Interrupted()) return socket.WaitRebuild(delay);
                    return socket.WaitRecovery(AdmissionTicket::Clock::now() + delay, nullptr, poll);
                };
                const auto run = [&](auto start) {
                    // 记录旧会话，再允许启动线程覆盖逐卡快照。首次及后续失败尝试都经过此处。
                    ReportWorkerStops(group, reportedStops);
                    if (resident->Interrupted() && !handoff.frames.empty())
                        socket.StartDuringRecovery(start, poll);
                    else start();
                };
                try {
                    recovery.Restore(group, wait, reload, [&](uint32_t attempt, const std::string &reason) {
                        std::cerr << "WEAVEINFER_WORKER_REBUILD_FAILED " << attempt << " " << reason << std::endl;
                    }, run);
                } catch (const std::exception &error) {
                    report["worker_rebuild_error"] = error.what();
                    report["worker_attempts"] = int(recovery.Attempts());
                    if (socket.Connected()) {
                        socket.Write(Json::object{{"event", "worker_group_failed"},
                            {"worker_attempts", int(recovery.Attempts())}, {"coordinator_pid", int(getpid())},
                            {"requests", RecoveryFailures(*resident, handoff)}, {"reason", error.what()}});
                        socket.Finish();
                    }
                    throw;
                }
                // 创建或握手失败仍可能重试。只有最后一次装载和组状态检查都成功，才转移请求。
                if (resident->Interrupted()) handoff.previous = std::move(resident);
                resident = std::move(replacement);
                report["worker_epoch"] = int(recovery.Attempts());
            }
        } else {
            auto &executor = *resident;
            Generate(executor, legacy, "", request, trace, report);
            executor.Unload();
            report["cache_after_unload"] = EmptyCache(executor, legacy);
            if (legacy) report["graph_after_unload"] = GraphState(legacy->States());
            group.Stop();
            if (!group.LastError().empty() || !group.Workers().empty()) {
                throw std::runtime_error("generation shutdown failed: " + group.LastError());
            }
            report["shutdown_complete"] = true;
            report["status"] = "PASS";
        }
    } catch (const std::exception &error) {
        report["status"] = "FAIL";
        report["error"] = error.what();
        report["group_failed"] = group.State() == ProcessGroupState::Failed;
        if (resident) ReportCleanup(*resident, report);
        auto previous = group.LastError();
        if (!previous.empty()) report["group_error"] = previous;
        try {
            bool cacheClean = true;
            if (resident && group.State() == ProcessGroupState::Ready) {
                try {
                    report["cache_after_error"] = EmptyCache(*resident, compatibility.get());
                } catch (const std::exception &cleanup) {
                    cacheClean = false;
                    report["request_cleanup_error"] = cleanup.what();
                }
            }
            group.Stop();
            if (!cacheClean || group.State() != ProcessGroupState::Stopped || !group.Workers().empty() || group.LastError() != previous) {
                throw std::runtime_error("generation cleanup failed: " + group.LastError());
            }
            report["shutdown_complete"] = true;
        } catch (const std::exception &cleanup) {
            report["shutdown_complete"] = false;
            report["cleanup_error"] = cleanup.what();
        }
    }
    ReportWorkerStops(group, reportedStops);
    if (!report.count("steps")) report["steps"] = Json::array{};
    std::string response;
    AppendSessionReport(Json(report), response);
    std::cout << response << std::endl;
    return report["status"].string_value() == "PASS" ? 0 : 1;
}

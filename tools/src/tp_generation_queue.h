#pragma once

#include "distributed/process_generation.h"
#include "tp_service_io.h"
#include <algorithm>
#include <charconv>
#include <cmath>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace weaveinfer::distributed::session {
using json11::Json;

/**
 * 入队前拒绝和排队期间复查共用同一份容量证据。
 * @param exceeded 发生拒绝时的实际输入及页池快照。超限时容量乘积小于输入长度。
 * @return 可精确表示的 JSON 整数，供入口复核并交付给原请求。
 */
inline Json KVRejectionEvidence(const KVCapacityExceeded &exceeded) {
    return Json::object{
        {"input_tokens", static_cast<long long>(exceeded.inputTokens)},
        {"required_pages", static_cast<long long>(exceeded.requiredPages)},
        {"max_available_pages", static_cast<long long>(exceeded.limit.pages)},
        {"max_supported_input_tokens", static_cast<long long>(exceeded.limit.pages * exceeded.limit.pageTokens)}};
}

/**
 * 读取同一 Linux 主机上服务入口确定的 CLOCK_MONOTONIC 绝对纳秒时刻。
 * @param message 生成消息外层。只允许规范正整数文本，防止 JSON double 丢失精度。
 * @return 未传时返回最大时刻。非法字段须在请求入队之前拒绝。
 */
inline AdmissionTicket::Clock::time_point RequestDeadline(const Json &message) {
    using Clock = AdmissionTicket::Clock;
    if (!message.object_items().count("deadline_ns")) return Clock::time_point::max();
    const auto &text = message["deadline_ns"].string_value();
    int64_t ns = 0;
    const auto end = text.data() + text.size();
    const auto parsed = std::from_chars(text.data(), end, ns);
    if (parsed.ec != std::errc{} || parsed.ptr != end || ns <= 0 || ns == INT64_MAX || text.front() == '0')
        throw std::invalid_argument("invalid request deadline");
    return Clock::time_point(std::chrono::duration_cast<Clock::duration>(std::chrono::nanoseconds(ns)));
}

/** 将 JSON 字段读取为 uint32；拒绝隐式类型转换和截断。 */
inline uint32_t Integer(const Json &value) {
    double x = value.number_value();
    if (!value.is_number() || !std::isfinite(x) || x < 0 || x > 4294967295.0 || x != std::floor(x)) {
        throw std::runtime_error("generation field must be uint32");
    }
    return uint32_t(x);
}

/** 读取有限浮点采样参数；范围由公开采样接口统一验证。 */
inline double Number(const Json &value) {
    if (!value.is_number() || !std::isfinite(value.number_value())) {
        throw std::runtime_error("generation field must be finite number");
    }
    return value.number_value();
}

/** 读取 token ID 数组；只负责 JSON 类型，词表范围由模型接口检查。 */
inline std::vector<uint32_t> Ids(const Json &value) {
    if (!value.is_array()) {
        throw std::runtime_error("generation IDs must be array");
    }
    std::vector<uint32_t> ids;
    for (const auto &item : value.array_items()) {
        ids.push_back(Integer(item));
    }
    return ids;
}

/**
 * 读取内部候选观测开关；默认关闭，非法类型在执行模型前拒绝。
 * @param request 本地生成或 PD step 请求；trace_top5 仅接受布尔值。
 * @return 是否导出同一步实际采样使用的 Top5，不影响采样参数。
 */
inline bool TraceTop5(const Json &request) {
    if (!request.object_items().count("trace_top5")) return false;
    if (!request["trace_top5"].is_bool()) throw std::runtime_error("trace_top5 must be boolean");
    return request["trace_top5"].bool_value();
}

/**
 * 为从未分配或已完成全组归还的请求构造逐卡回执，不代表其他请求空闲。
 * @param ranks 当前副本的参与卡数，单卡兼容调用默认为 1。
 * @return 与 Worker 顺序一致的空占用记录。
 */
inline Json::array UnallocatedCache(size_t ranks = 1) {
    return Json::array(ranks, Json::object{{"active", false}, {"tokens", 0}, {"capacity", 0}, {"device_bytes", 0}});
}

/**
 * 在服务控制线程上解析一次固定输入。模型能力及词表范围由正式生成入口校验。
 * @param request 原始生成请求对象，未知字段或非法数值抛异常。
 * @param prompt 解析后的一维 Token ID 数组。
 * @param sampling 使用默认值初始化的采样参数。
 */
inline void ParseGeneration(const Json &request, std::vector<uint32_t> &prompt, GenerationOptions &sampling) {
    if (!request.is_object()) throw std::runtime_error("generation request must be object");
    const std::set<std::string> fields{"token_ids", "max_new_tokens", "temperature", "top_k", "top_p", "seed",
                                       "eos_token_ids", "stop_token_ids", "repeat_penalty", "trace_top5"};
    for (const auto &item : request.object_items()) {
        if (!fields.count(item.first)) throw std::runtime_error("unknown generation field: " + item.first);
    }
    prompt = Ids(request["token_ids"]);
    const auto &object = request.object_items();
    if (object.count("max_new_tokens")) sampling.maxNewTokens = Integer(request["max_new_tokens"]);
    if (object.count("temperature")) sampling.temperature = Number(request["temperature"]);
    if (object.count("top_k")) sampling.topK = Integer(request["top_k"]);
    if (object.count("top_p")) sampling.topP = Number(request["top_p"]);
    if (object.count("seed")) sampling.seed = Integer(request["seed"]);
    if (object.count("repeat_penalty")) sampling.repeatPenalty = Number(request["repeat_penalty"]);
    if (object.count("eos_token_ids")) sampling.eosTokenIds = Ids(request["eos_token_ids"]);
    if (object.count("stop_token_ids")) sampling.stopTokenIds = Ids(request["stop_token_ids"]);
}

/** 核对控制消息外层字段，生成内容的校验错误只反馈给所属请求。 */
inline void ValidateSessionMessage(const Json &message, bool legacy) {
    const auto &op = message["op"].string_value();
    std::set<std::string> fields = op == "generate" ?
        std::set<std::string>{"id", "op", "request", "stream_tokens", "stream_load"} :
        op == "pd" ? std::set<std::string>{"id", "op", "request"} : std::set<std::string>{"id", "op"};
    if (op == "generate" && (!legacy || message.object_items().count("uuid"))) {
        if (!legacy) {
            fields.insert("priority");
            fields.insert("deadline_ns");
        }
        fields.insert("uuid");
        if (!message["uuid"].is_string() || message["uuid"].string_value().empty())
            throw std::invalid_argument("missing internal UUID");
    }
    for (const auto &item : message.object_items()) {
        if (!fields.count(item.first)) throw std::runtime_error("unknown session field");
    }
    if (op != "generate") return;
    if (message.object_items().count("stream_tokens") && !message["stream_tokens"].is_bool()) {
        throw std::runtime_error("stream_tokens must be boolean");
    }
    if (message.object_items().count("stream_load") && !message["stream_load"].is_bool())
        throw std::runtime_error("stream_load must be boolean");
}

/**
 * 按各卡常驻单池的有效上限和本轮已确认的活动页构造负载。分母不跨卡求和。
 * @param executor 常驻副本的控制线程独占，调用期间不发送查询或等待设备。
 * @return 逐卡可用页数和最高占用比例。版本 2 的可用页包含无活动引用的可回收页。
 */
inline Json::object ResidentLoad(const ProcessGeneration &executor) {
    Json::array workers;
    double pressure = 0;
    for (size_t rank = 0; rank < executor.Participants(); ++rank) {
        const auto total = executor.ResidentCapacity(rank);
        const auto used = executor.WorkerPages(rank);
        if (!total || total > std::numeric_limits<int>::max() || used > total)
            throw std::logic_error("invalid resident KV pool");
        workers.push_back(Json::object{{"rank", int(rank)}, {"total_pages", int(total)},
                                       {"free_pages", int(total - used)}});
        pressure = std::max(pressure, double(used) / double(total));
    }
    return {{"workers", workers}, {"kv_cache_usage", pressure}};
}

/**
 * 下发某次提交在副本负载序列中的采样点，按消息编号和 UUID 共同关联。
 * @param socket 仅负责将响应排入已有的非阻塞写队列。
 * @param executor 提供已核对的页数，不触发 Worker 通信。
 * @param frame 原生成消息，仅调用期间借用。
 * @param sequence 该次提交从零开始的负载事件序号。
 * @param complete 该请求已交付或无需分配，其他请求仍可占用页面。
 */
inline void SendResidentLoad(ServiceIO &socket, const ProcessGeneration &executor, const Json &frame,
                             uint32_t sequence, bool complete) {
    auto load = ResidentLoad(executor);
    load["event"] = "load";
    load["id"] = frame["id"];
    load["uuid"] = frame["uuid"];
    load["sequence"] = static_cast<long long>(sequence);
    load["phase"] = complete ? "complete" : "running";
    socket.Write(std::move(load));
}

/**
 * 控制线程上的生成消息交接。生成会话持有等待顺序和生命周期，本对象只保留响应所需的原消息。
 * 管理命令仍在首次提交顺序中执行，未准入即结束的消息可先于在途请求应答。
 */
class WaitingSubmissions {
    ServiceIO &socket;                  ///< 借用外层会话的非阻塞通信线程，析构前不关闭连接。
    ProcessGeneration &executor;        ///< 持有请求及其输入，只有正式准入时才申请设备资源。
    const Json::object &report;         ///< 启动时确认的后端和 Worker 身份，响应时逐项复制。
    std::map<uint32_t, Json> local; ///< 单次服务或控制检查使用的原始消息。
    std::map<uint32_t, Json> &envelopes; ///< 有重建能力时借用协调器保存的原始消息，最终交付后才移除。
    GenerationEvents events; ///< 仅连续批处理使用。回调借用外层服务的逐请求输出对象。

    /** 本请求从未提交给 Worker，无需查询或回收正在执行的其他请求。 */
    void Reject(const Json &message, const std::string &reason, bool cancelled,
                const KVCapacityExceeded *exceeded = nullptr) {
        Json::object result{{"event", "result"}, {"id", message["id"]}, {"uuid", message["uuid"]},
            {"backend", report.at("backend")}, {"workers", report.at("workers")}, {"execution", report.at("execution")},
            {"status", "FAIL"}, {"reusable", true}, {"admitted", false}, {"cancelled", cancelled},
            {"steps", Json::array{}}, {"cache_after_error", UnallocatedCache(executor.Participants())}, {"error", reason}};
        if (exceeded) result["kv_rejection"] = KVRejectionEvidence(*exceeded);
        if (events.done && message["stream_load"].bool_value())
            SendResidentLoad(socket, executor, message, 0, true);
        socket.Write(std::move(result));
    }

    /** 运行中的取消保留给本请求的取消探针，迟到或重复事件不再次交付。 */
    void Cancel(uint32_t id) {
        if (events.done) {
            executor.CancelWaiting(id, &events);
            return;
        }

        // 单项入口也在销毁原对象前移交取消通知，保持原有应答字段。
        GenerationEvents single;
        single.done = [this](uint32_t sequence, const GenerationResult &, const std::string &error) {
            Reject(envelopes.at(sequence), error, true);
            envelopes.erase(sequence);
        };
        executor.CancelWaiting(id, &single);
    }

public:
    WaitingSubmissions(ServiceIO &io, ProcessGeneration &generation, const Json::object &metadata,
                       std::map<uint32_t, Json> *pending = nullptr)
        : socket(io), executor(generation), report(metadata), envelopes(pending ? *pending : local) {}

    /** 借用尚未交付最终响应的消息，禁止在跨轮计算中保存引用。 */
    const Json &Message(uint32_t id) const { return envelopes.at(id); }

    /** 由服务入口提供逐请求输出处理。收尾成功后才解除原消息的持有关系。 */
    void EnableRounds(GenerationEvents handlers, ProcessGeneration *previous = nullptr) {
        if (!handlers.done) throw std::logic_error("missing round delivery");
        events = std::move(handlers);
        events.wake = socket.Signal();
        events.wait = [this](const WorkerReceipt &receipt, AdmissionTicket::Clock::time_point deadline) {
            if (socket.WaitWorker(receipt, deadline)) return true;
            Collect();
            return false;
        };
        events.done = [this, done = std::move(events.done)](uint32_t id, const GenerationResult &result,
                                                            const std::string &error) {
            done(id, result, error);
            envelopes.erase(id);
        };
        if (previous) executor.RecoverFrom(*previous, events);
    }

    /** 仅在控制线程处理完整生成帧。校验失败不影响已有队首，也不消耗设备资源。 */
    void Enroll(Json message) {
        const auto id = Integer(message["id"]);
        try {
            ValidateSessionMessage(message, false);
            const auto &request = message["request"];
            std::vector<uint32_t> prompt;
            GenerationOptions options;
            TraceTop5(request);
            ParseGeneration(request, prompt, options);
            // 仅服务侧已校验的有符号十进制整数，不能经 JSON 浮点数中转或进入模型输入。
            RequestPriority priority(message.object_items().count("priority") ? message["priority"].string_value() : "0");
            if (!events.done && message["stream_load"].bool_value())
                throw std::invalid_argument("load telemetry unsupported");
            if (!events.done && message.object_items().count("deadline_ns"))
                throw std::invalid_argument("request deadline unsupported");
            executor.Enqueue(id, message["uuid"].string_value(), std::move(prompt), std::move(options),
                             std::move(priority), RequestDeadline(message));
        } catch (const KVCapacityExceeded &error) {
            Reject(message, error.what(), false, &error);
            return;
        } catch (const std::invalid_argument &error) {
            Reject(message, error.what(), false);
            return;
        } catch (const std::runtime_error &error) {
            Reject(message, error.what(), false);
            return;
        }

        envelopes.emplace(id, std::move(message));
        // 管理命令后的取消可能已在更早的计算步被交接，仍须核对持久标记。
        if (socket.Cancelled(id)) Cancel(id);
    }

    /** 不等待网络，只接收当前已完整到达且未跨过管理命令的生成消息。 */
    void Collect() {
        std::vector<Json> requests;
        std::set<uint32_t> cancelled;
        socket.TakeReady(requests, cancelled);
        for (auto &request : requests) Enroll(std::move(request));
        for (auto id : cancelled) Cancel(id);
    }

    /** 连续批处理在每轮之间交接事件，直至管理命令或结束。单项模式仍交付队首供同步调用。 */
    bool Read(Json &message) {
        for (;;) {
            if (executor.NextWaiting() || executor.RunningCount()) {
                Collect();
                if (events.done) {
                    if (executor.NextWaiting() || executor.RunningCount()) executor.Advance(events);
                    continue;
                }
                const auto id = executor.NextWaiting();
                if (!id) continue;
                message = std::move(envelopes.at(id));
                envelopes.erase(id);
                return true;
            }
            if (!socket.Read(message)) return false;
            if (message["op"].string_value() != "generate") {
                ValidateSessionMessage(message, false);
                return true;
            }
            Enroll(std::move(message));
        }
    }
};

} // namespace weaveinfer::distributed::session

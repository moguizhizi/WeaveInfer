#pragma once
#include "distributed/executor_command.h"
#include "distributed/startup_schedule.h"
#include "process_protocol.h"
#include <algorithm>
#include <cmath>
#include <cstring>

namespace weaveinfer::distributed::protocol {

/** 有界小端解码器。只在当前消息处理期间借用帧，不允许未消费的尾部。 */
class BodyReader {
    const std::vector<uint8_t> &data; ///< 已由控制帧限制为 1 MiB 以内。
    size_t offset{};                  ///< 下一字段的字节起点。
public:
    explicit BodyReader(const std::vector<uint8_t> &bytes) : data(bytes) {}
    uint32_t U32() { auto n = Get32(data, offset); offset += 4; return n; }
    uint64_t U64() { auto n = Get64(data, offset); offset += 8; return n; }
    /** 读取有长度前缀的非空字符串，拒绝路径中的内嵌零。 */
    std::string Text() {
        auto n = U32();
        if (!n || n > data.size() - offset) throw std::runtime_error("invalid model string length");
        std::string text(data.begin() + offset, data.begin() + offset + n);
        if (text.find('\0') != std::string::npos) throw std::runtime_error("embedded model string NUL");
        offset += n;
        return text;
    }
    /** 读取固定 16 字节 UUID 和 64 位资源代次。 */
    RequestKey Key() {
        RequestKey key;
        if (data.size() - offset < key.uuid.size()) throw std::runtime_error("truncated UUID");
        std::copy_n(data.begin() + offset, key.uuid.size(), key.uuid.begin());
        offset += key.uuid.size();
        key.generation = U64();
        return key;
    }
    bool Empty() const { return offset == data.size(); }
    /** 提取一份有长度前缀的单项应答，禁止越界或空帧。 */
    std::vector<uint8_t> ReplyFrame() {
        const auto size = U32();
        if (!size || size > data.size() - offset) throw std::runtime_error("truncated batch reply");
        const auto begin = data.begin() + offset;
        offset += size;
        return {begin, begin + size};
    }
    void Finish() const {
        if (offset != data.size()) throw std::runtime_error("unexpected executor message suffix");
    }
};

/** 将 UUID 按原字节序写入，代次按小端写入。 */
inline void PutKey(std::vector<uint8_t> &out, const RequestKey &key) {
    out.insert(out.end(), key.uuid.begin(), key.uuid.end());
    Put64(out, key.generation);
}

/** 单项和多项批次复用同一字段顺序，不传入 Worker 的本地槽位编号。 */
inline void PutPlan(std::vector<uint8_t> &out, const ExecutorCommand &cmd) {
    PutKey(out, cmd.key);
    Put32(out, uint32_t(cmd.phase));
    Put32(out, cmd.start);
    Put32(out, cmd.count);
    Put64(out, cmd.step);
    Put32(out, cmd.trace);
}

/** 读取一条有明确请求代次的执行计划。 */
inline ExecutorCommand ReadPlan(BodyReader &in) {
    ExecutorCommand cmd{ExecutorOp::ExecuteBatch};
    cmd.key = in.Key();
    cmd.phase = Phase(in.U32());
    cmd.start = in.U32();
    cmd.count = in.U32();
    cmd.step = in.U64();
    auto trace = in.U32();
    if (cmd.phase > Phase::Decode || !cmd.count || uint64_t(cmd.start) + cmd.count > 2048 ||
        trace > 1 || (trace && !cmd.step)) throw std::runtime_error("invalid executor plan");
    cmd.trace = trace != 0;
    if (!cmd.key.generation || cmd.key.uuid == RequestId{}) throw std::runtime_error("missing batch identity");
    return cmd;
}

/** 空计算列表只允许携带完整的独立释放记录，普通批次及其应答均不带此标记。 */
inline constexpr uint32_t kReleaseAllocation = 0x314c4552; // REL1
/** 加载时在请求槽位数后携带自定义显存比例，默认配置不追加此扩展。 */
inline constexpr uint32_t kGpuMemoryUtilization = 0x31554d47; // GMU1
/** 单请求 Prefill 块长扩展位于可选显存比例之后，不能跟随计算指令。 */
inline constexpr uint32_t kPrefillLimit = 0x31574650; // PFW1
/** 可选的本卡资源查询扩展，原查询不带标记或额外应答字段。 */
inline constexpr uint32_t kMemoryStats = 0x314d454d; // MEM1
/** 加载回执尾部的本卡逻辑页容量，旧版回执没有该段。 */
inline constexpr uint32_t kKVCapacity = 0x3150564b; // KVP1

/** 将抢占进度同时用于指令和应答，禁止将空批次或普通计算应答解释为归还确认。 */
inline void PutReleasePoint(std::vector<uint8_t> &out, const ReleasePoint &point) {
    if (point.computed > 2048 || point.accepted > 2048)
        throw std::invalid_argument("invalid allocation release progress");
    Put32(out, kReleaseAllocation);
    Put32(out, point.computed);
    Put64(out, point.accepted);
}

/** 校验标记及单卡位置范围。重建历史期间两类进度互相独立。 */
inline ReleasePoint ReadReleasePoint(BodyReader &in) {
    if (in.U32() != kReleaseAllocation) throw std::runtime_error("missing allocation release marker");
    const ReleasePoint point{in.U32(), in.U64()};
    if (point.computed > 2048 || point.accepted > 2048)
        throw std::runtime_error("invalid allocation release progress");
    return point;
}

/** 仅传输当前命令需要的数据，不在 Decode 重发输入序列或设备地址。 */
inline std::vector<uint8_t> EncodeCommand(const ExecutorCommand &cmd) {
    std::vector<uint8_t> out;
    Put32(out, uint32_t(cmd.op));
    const bool customMemory = cmd.gpuMemoryUtilization != kDefaultGpuMemoryUtilization;
    if (cmd.prefillLimit && (cmd.op != ExecutorOp::LoadModel || cmd.prefillLimit > 2048))
        throw std::invalid_argument("invalid load Prefill limit");
    if (customMemory && (cmd.op != ExecutorOp::LoadModel || !ValidGpuMemoryUtilization(cmd.gpuMemoryUtilization)))
        throw std::invalid_argument("invalid GPU memory utilization command");
    if (cmd.memoryStats && (cmd.op != ExecutorOp::QueryState || !(cmd.key == RequestKey{})))
        throw std::invalid_argument("memory statistics require a worker query");
    if (cmd.release) {
        if (cmd.op != ExecutorOp::ExecuteBatch || !cmd.key.generation || cmd.key.uuid == RequestId{} ||
            cmd.start || cmd.count || cmd.step || cmd.trace || cmd.phase != Phase::Prefill ||
            !cmd.prompt.empty() || cmd.capacity || cmd.reason != FinishReason::NONE)
            throw std::invalid_argument("invalid standalone allocation release");
        Put32(out, 0);
        PutKey(out, cmd.key);
        PutReleasePoint(out, *cmd.release);
        return out;
    }
    switch (cmd.op) {
        case ExecutorOp::LoadModel:
            for (const auto *text : {&cmd.modelType, &cmd.modelDir}) {
                if (text->empty() || text->find('\0') != std::string::npos ||
                    out.size() + 4 > kMaxPayload || text->size() > kMaxPayload - 4 - out.size())
                    throw std::invalid_argument("invalid executor model string");
                Put32(out, uint32_t(text->size()));
                out.insert(out.end(), text->begin(), text->end());
            }
            if (!cmd.requestSlots || cmd.requestSlots > kMaxLocalRequests)
                throw std::invalid_argument("invalid request slots");
            if (cmd.requestSlots > 1 || customMemory || cmd.prefillLimit) {
                if (out.size() + 4 + (customMemory ? 12 : 0) + (cmd.prefillLimit ? 8 : 0) > kMaxPayload)
                    throw std::invalid_argument("oversized load command");
                Put32(out, cmd.requestSlots);
            }
            if (customMemory) {
                uint64_t bits;
                static_assert(sizeof(bits) == sizeof(cmd.gpuMemoryUtilization));
                std::memcpy(&bits, &cmd.gpuMemoryUtilization, sizeof(bits));
                Put32(out, kGpuMemoryUtilization);
                Put64(out, bits);
            }
            if (cmd.prefillLimit) {
                Put32(out, kPrefillLimit);
                Put32(out, cmd.prefillLimit);
            }
            break;
        case ExecutorOp::BeginRequest:
            PutKey(out, cmd.key);
            Put32(out, cmd.capacity);
            if (cmd.prompt.empty() || cmd.prompt.size() > cmd.capacity || cmd.capacity > 2048 ||
                cmd.step >= cmd.prompt.size() || (cmd.step && cmd.key.generation <= 1))
                throw std::invalid_argument("invalid prompt or accepted output count");
            Put32(out, uint32_t(cmd.prompt.size()));
            for (auto token : cmd.prompt) Put32(out, token);
            // 仅重算已生成的输出时追加步数。首轮及未产生输出的重入保留原帧。
            if (cmd.step) Put64(out, cmd.step);
            break;
        case ExecutorOp::ExecuteBatch:
            Put32(out, 1);
            PutPlan(out, cmd);
            break;
        case ExecutorOp::EndRequest:
            PutKey(out, cmd.key);
            Put32(out, uint32_t(cmd.reason));
            break;
        case ExecutorOp::QueryState:
            if ((cmd.key.uuid == RequestId{} && cmd.key.generation) || cmd.trace || cmd.step)
                throw std::invalid_argument("invalid query identity or sampling fields");
            PutKey(out, cmd.key);
            if (cmd.memoryStats) Put32(out, kMemoryStats);
            break;
        case ExecutorOp::ClearCache:
        case ExecutorOp::UnloadModel: break;
        default: throw std::invalid_argument("unknown executor operation");
    }
    return out;
}

/** 对称解码，在分配请求缓存或提交设备操作前完成整帧校验。 */
inline ExecutorCommand DecodeCommand(const std::vector<uint8_t> &data) {
    BodyReader in(data);
    ExecutorCommand cmd{ExecutorOp(in.U32())};
    switch (cmd.op) {
        case ExecutorOp::LoadModel:
            cmd.modelType = in.Text();
            cmd.modelDir = in.Text();
            if (!in.Empty()) {
                cmd.requestSlots = in.U32();
                if (!cmd.requestSlots || cmd.requestSlots > kMaxLocalRequests || (cmd.requestSlots == 1 && in.Empty()))
                    throw std::runtime_error("invalid request slots");
                while (!in.Empty()) {
                    const auto tag = in.U32();
                    if (tag == kGpuMemoryUtilization && !cmd.prefillLimit &&
                        cmd.gpuMemoryUtilization == kDefaultGpuMemoryUtilization) {
                        const auto bits = in.U64();
                        std::memcpy(&cmd.gpuMemoryUtilization, &bits, sizeof(bits));
                        if (!ValidGpuMemoryUtilization(cmd.gpuMemoryUtilization) ||
                            cmd.gpuMemoryUtilization == kDefaultGpuMemoryUtilization)
                            throw std::runtime_error("invalid GPU memory utilization");
                    } else if (tag == kPrefillLimit && !cmd.prefillLimit) {
                        cmd.prefillLimit = in.U32();
                        if (!cmd.prefillLimit || cmd.prefillLimit > 2048)
                            throw std::runtime_error("invalid load Prefill limit");
                    } else {
                        throw std::runtime_error("invalid load extension");
                    }
                }
            }
            break;
        case ExecutorOp::BeginRequest: {
            cmd.key = in.Key();
            cmd.capacity = in.U32();
            auto n = in.U32();
            if (!n || n > cmd.capacity || cmd.capacity > 2048) throw std::runtime_error("invalid prompt length");
            while (n--) cmd.prompt.push_back(in.U32());
            if (!in.Empty()) {
                cmd.step = in.U64();
                if (cmd.key.generation <= 1 || !cmd.step || cmd.step >= cmd.prompt.size())
                    throw std::runtime_error("invalid replay output count");
            }
            break;
        }
        case ExecutorOp::ExecuteBatch: {
            const auto count = in.U32();
            if (!count) {
                cmd.key = in.Key();
                cmd.release = ReadReleasePoint(in);
            } else {
                if (count != 1) throw std::runtime_error("unsupported batch size");
                cmd = ReadPlan(in);
            }
            break;
        }
        case ExecutorOp::EndRequest:
            cmd.key = in.Key();
            cmd.reason = FinishReason(in.U32());
            if (cmd.reason == FinishReason::NONE || cmd.reason > FinishReason::ERROR)
                throw std::runtime_error("invalid finish reason");
            break;
        case ExecutorOp::QueryState:
            cmd.key = in.Key();
            if (cmd.key.uuid == RequestId{} && cmd.key.generation)
                throw std::runtime_error("missing query UUID");
            if (!in.Empty()) {
                if (!(cmd.key == RequestKey{}) || in.U32() != kMemoryStats)
                    throw std::runtime_error("invalid worker query extension");
                cmd.memoryStats = true;
            }
            break;
        case ExecutorOp::ClearCache:
        case ExecutorOp::UnloadModel: break;
        default: throw std::runtime_error("unknown executor command");
    }
    if ((cmd.op == ExecutorOp::BeginRequest || cmd.op == ExecutorOp::ExecuteBatch ||
         cmd.op == ExecutorOp::EndRequest) && (!cmd.key.generation || cmd.key.uuid == RequestId{}))
        throw std::runtime_error("missing executor request identity");
    in.Finish();
    return cmd;
}

// WMC1 与正常应答首字段的操作码互斥。外层仍核对本次会话和指令序号。
inline constexpr uint32_t kWarmupCapacity = 0x31434d57;
inline constexpr uint32_t kBatchCapacity = 0x32434d57; ///< WMC2 多槽预热容量不足，回显实际槽数。
inline constexpr uint32_t kSlotCapacity = 0x32534d57;  ///< WMS2 固定状态容量不足，不缩小预热块。

/**
 * 编码预检或预热确认的容量不足，诊断文本仅供报告。
 * @param cmd 同一 Worker 实际执行的加载指令。
 * @param reason 非空原始原因，最多 4096 字节。
 * @param slotsOnly 多槽固定占用超限时置真，禁止通过解析错误文本区分。
 * @return 仅供加载失败使用的帧，不含权重回执或可用资源。
 */
inline std::vector<uint8_t> EncodeWarmupCapacity(const ExecutorCommand &cmd, const std::string &reason,
                                                  bool slotsOnly = false) {
    if (cmd.op != ExecutorOp::LoadModel || !cmd.requestSlots || cmd.requestSlots > kMaxLocalRequests ||
        (slotsOnly && cmd.requestSlots == 1) || !cmd.prefillLimit ||
        cmd.prefillLimit > 2048 || reason.empty() || reason.size() > 4096 || reason.find('\0') != std::string::npos)
        throw std::invalid_argument("invalid warmup capacity report");
    std::vector<uint8_t> out;
    Put32(out, cmd.requestSlots == 1 ? kWarmupCapacity : (slotsOnly ? kSlotCapacity : kBatchCapacity));
    if (cmd.requestSlots > 1) Put32(out, cmd.requestSlots);
    Put32(out, cmd.prefillLimit);
    Put32(out, uint32_t(reason.size()));
    out.insert(out.end(), reason.begin(), reason.end());
    return out;
}

/**
 * 对已关联会话与序号的本卡回执区分预热失败和普通应答。
 * @param cmd 本次加载指令，标记与块长都必须匹配。
 * @param data 本卡回执。完整的容量不足帧抛出专用异常，畸形帧按协议错误终止。
 */
inline void CheckWarmupCapacity(const ExecutorCommand &cmd, const std::vector<uint8_t> &data) {
    BodyReader in(data);
    const auto tag = in.U32();
    const bool multi = tag == kBatchCapacity || tag == kSlotCapacity;
    if (!multi && tag != kWarmupCapacity) return;
    if (cmd.op != ExecutorOp::LoadModel || !cmd.prefillLimit || !cmd.requestSlots ||
        cmd.requestSlots > kMaxLocalRequests || multi != (cmd.requestSlots > 1) ||
        (multi && in.U32() != cmd.requestSlots) || cmd.prefillLimit > 2048 ||
        in.U32() != cmd.prefillLimit || data.size() > 4096 + (multi ? 16 : 12))
        throw std::runtime_error("unexpected warmup capacity report");
    const auto reason = in.Text();
    in.Finish();
    throw WarmupCapacityError(reason, tag == kSlotCapacity);
}

// QER1 与正常词表大小互斥。错误应答只回显原查询身份，不携带进度、采样或占用字段。
inline constexpr uint32_t kQueryError = 0x31524551;

/**
 * 仅编码本卡已交叉核实的两种只读查询错误。线上编号独立于内部枚举顺序。
 * @param cmd 已解码的单请求查询。
 * @param code 目标不存在或指定代次不匹配。
 * @return 原操作、请求键和步号之后写入错误标记与编号。其他错误不得降级为查询未命中。
 */
inline std::vector<uint8_t> EncodeQueryError(const ExecutorCommand &cmd, ExecutorCode code) {
    if (cmd.op != ExecutorOp::QueryState || cmd.key.uuid == RequestId{} || cmd.memoryStats || cmd.trace || cmd.step ||
        (code != ExecutorCode::REQUEST_NOT_FOUND && (code != ExecutorCode::GENERATION_MISMATCH || !cmd.key.generation)))
        throw std::invalid_argument("invalid query error");
    std::vector<uint8_t> out;
    Put32(out, uint32_t(cmd.op));
    PutKey(out, cmd.key);
    Put64(out, cmd.step);
    Put32(out, kQueryError);
    Put32(out, code == ExecutorCode::REQUEST_NOT_FOUND ? 1u : 2u);
    return out;
}

/** 进度和资源占用随应答返回，正常请求结束无需额外全组查询。 */
inline std::vector<uint8_t> EncodeReply(const ExecutorCommand &cmd, const ExecutorReply &reply) {
    std::vector<uint8_t> out;
    Put32(out, uint32_t(cmd.op));
    PutKey(out, cmd.key);
    Put64(out, cmd.step);
    Put32(out, reply.vocab);
    Put32(out, reply.computed);
    Put32(out, reply.token);
    Put64(out, reply.usage.pages);
    Put64(out, reply.usage.slots);
    Put64(out, reply.usage.bytes);
    Put32(out, uint32_t(reply.logits.size()));
    for (float value : reply.logits) {
        uint32_t bits;
        std::memcpy(&bits, &value, sizeof(bits));
        Put32(out, bits);
    }
    if (cmd.op == ExecutorOp::LoadModel) {
        if (reply.weights.size() > kMaxPayload / 37)
            throw std::invalid_argument("too many weight slices");
        Put32(out, uint32_t(reply.weights.size()));
        for (const auto &slice : reply.weights) {
            const auto &name = slice.source;
            if (name.empty() || name.find('\0') != std::string::npos || out.size() + 36 > kMaxPayload ||
                name.size() > kMaxPayload - 36 - out.size())
                throw std::invalid_argument("invalid or oversized weight receipt");
            Put32(out, uint32_t(name.size()));
            out.insert(out.end(), name.begin(), name.end());
            Put64(out, slice.rowBegin);
            Put64(out, slice.rowEnd);
            Put64(out, slice.columnBegin);
            Put64(out, slice.columnEnd);
        }
        if (reply.kvPages) {
            if (reply.kvPages < 16 || reply.kvPages > INT32_MAX / 128 || out.size() > kMaxPayload - 12)
                throw std::invalid_argument("invalid loaded KV capacity");
            Put32(out, kKVCapacity);
            Put64(out, reply.kvPages);
        }
    } else if (!reply.weights.empty() || reply.kvPages) {
        throw std::invalid_argument("weight receipt outside model load");
    }
    if (cmd.release) PutReleasePoint(out, *cmd.release);
    if (cmd.memoryStats != reply.memory.has_value())
        throw std::invalid_argument("unexpected memory statistics");
    if (reply.memory) {
        const auto &m = *reply.memory;
        if (!m.Valid()) throw std::invalid_argument("invalid memory statistics");
        Put32(out, kMemoryStats);
        for (auto bytes : {m.deviceTotal, m.deviceFree, m.managed, m.remaining, m.storage.kvPool,
                           m.storage.convolution, m.storage.recurrent})
            Put64(out, bytes);
    }
    return out;
}

/** 对照原提交信息检查结果归属、进度和可选诊断列。 */
inline ExecutorReply DecodeReply(const ExecutorCommand &cmd, const std::vector<uint8_t> &data) {
    BodyReader in(data);
    if (in.U32() != uint32_t(cmd.op) || !(in.Key() == cmd.key) || in.U64() != cmd.step)
        throw std::runtime_error("executor reply identity mismatch");
    ExecutorReply reply;
    reply.vocab = in.U32();
    if (reply.vocab == kQueryError) {
        const auto code = in.U32();
        in.Finish();
        if (cmd.op != ExecutorOp::QueryState || cmd.key.uuid == RequestId{} || cmd.memoryStats || cmd.trace ||
            cmd.step || (code != 1 && (code != 2 || !cmd.key.generation)))
            throw std::runtime_error("unexpected query error");
        throw RequestQueryError(cmd.key, code == 1 ? ExecutorCode::REQUEST_NOT_FOUND :
                                                     ExecutorCode::GENERATION_MISMATCH);
    }
    reply.computed = in.U32();
    reply.token = in.U32();
    reply.usage = {in.U64(), in.U64(), in.U64()};
    auto count = in.U32();
    const bool aggregate = (cmd.op == ExecutorOp::QueryState && cmd.key.uuid == RequestId{}) ||
                           cmd.op == ExecutorOp::ClearCache;
    if (!reply.vocab || reply.vocab > 250000 || count != (cmd.trace ? reply.vocab : 0u) ||
        (cmd.op == ExecutorOp::QueryState && (reply.token || (!aggregate && reply.usage.slots != 1))) ||
        reply.computed > 2048 || reply.usage.slots > (aggregate ? kMaxLocalRequests : 1u) ||
        reply.usage.pages > (aggregate ? reply.usage.slots * 16 : 16) ||
        (cmd.op == ExecutorOp::ExecuteBatch && !cmd.release && (reply.computed != uint64_t(cmd.start) + cmd.count ||
         reply.usage.slots != 1 || (cmd.step ? reply.token >= reply.vocab : reply.token != 0))) ||
        (cmd.release && (cmd.op != ExecutorOp::ExecuteBatch || reply.token || count)) ||
        (cmd.op == ExecutorOp::BeginRequest && (reply.computed || reply.usage.slots != 1)) ||
        ((cmd.release || cmd.op == ExecutorOp::EndRequest || cmd.op == ExecutorOp::UnloadModel ||
          cmd.op == ExecutorOp::LoadModel) && (reply.computed || reply.usage.pages ||
          reply.usage.slots || reply.usage.bytes)))
        throw std::runtime_error("invalid executor progress or usage");
    reply.logits.resize(count);
    for (auto &value : reply.logits) {
        auto bits = in.U32();
        std::memcpy(&value, &bits, sizeof(bits));
        if (!std::isfinite(value)) throw std::runtime_error("nonfinite executor score");
    }
    if (cmd.op == ExecutorOp::LoadModel) {
        // 每段至少有 4 字节长度、1 字节名称和 4 个 uint64_t 边界。坏帧不得放大分配。
        const auto slices = in.U32();
        if (data.size() > kMaxPayload || slices > data.size() / 37)
            throw std::runtime_error("invalid weight receipt length");
        reply.weights.reserve(slices);
        for (uint32_t i = 0; i < slices; ++i)
            reply.weights.push_back({in.Text(), in.U64(), in.U64(), in.U64(), in.U64()});
        if (!in.Empty()) {
            if (in.U32() != kKVCapacity) throw std::runtime_error("unknown load reply extension");
            reply.kvPages = in.U64();
            if (reply.kvPages < 16 || reply.kvPages > INT32_MAX / 128)
                throw std::runtime_error("invalid loaded KV capacity");
        }
    }
    if (cmd.release && !(ReadReleasePoint(in) == *cmd.release))
        throw std::runtime_error("allocation release progress mismatch");
    if (cmd.memoryStats) {
        if (cmd.op != ExecutorOp::QueryState || !(cmd.key == RequestKey{}) || in.U32() != kMemoryStats)
            throw std::runtime_error("missing memory statistics");
        WorkerMemoryStats m{in.U64(), in.U64(), in.U64(), in.U64(), {in.U64(), in.U64(), in.U64()}};
        if (!m.Valid()) throw std::runtime_error("invalid worker memory statistics");
        reply.memory = m;
    }
    in.Finish();
    return reply;
}

/**
 * 先检查整批身份、指令及诊断模式，再定位请求自身的非法计算参数。
 * 身份有歧义时拒绝整批，不能因首项参数错误而误报可隔离的单请求故障。
 * @param plans 按本轮执行顺序排列的计算指令。多项应答仅回传采样 ID，避免整行词表超过帧上限。
 */
inline void ValidatePlans(const std::vector<ExecutorCommand> &plans) {
    if (plans.empty() || plans.size() > kMaxLocalRequests) throw std::invalid_argument("invalid batch size");
    for (auto it = plans.begin(); it != plans.end(); ++it) {
        if (it->op != ExecutorOp::ExecuteBatch || it->release || it->memoryStats || it->prefillLimit ||
            it->gpuMemoryUtilization != kDefaultGpuMemoryUtilization ||
            it->key.uuid == RequestId{} || !it->key.generation ||
            (it->trace && (plans.size() != 1 || !it->step)) ||
            std::any_of(plans.begin(), it, [&](const auto &p) { return p.key.uuid == it->key.uuid; }))
            throw std::invalid_argument("invalid or duplicate batch item");
    }
    const ExecutorCommand *invalid = nullptr;
    for (const auto &item : plans) {
        if (item.phase > Phase::Decode || !item.count || uint64_t(item.start) + item.count > 2048) {
            if (invalid) throw std::invalid_argument("multiple invalid request plans");
            invalid = &item;
        }
    }
    if (invalid) throw RequestPlanError(invalid->key);
}

/** 按批内顺序编码，单项时与原有 ExecuteBatch 完全相同。 */
inline std::vector<uint8_t> EncodePlans(const std::vector<ExecutorCommand> &plans) {
    ValidatePlans(plans);
    std::vector<uint8_t> out;
    Put32(out, uint32_t(ExecutorOp::ExecuteBatch));
    Put32(out, uint32_t(plans.size()));
    for (const auto &cmd : plans) PutPlan(out, cmd);
    return out;
}

/** 完整读取并检查执行批次，任意成员非法时不提交整批。 */
inline std::vector<ExecutorCommand> DecodePlans(const std::vector<uint8_t> &payload) {
    BodyReader in(payload);
    if (in.U32() != uint32_t(ExecutorOp::ExecuteBatch)) throw std::runtime_error("expected execution plan");
    const auto count = in.U32();
    if (!count || count > kMaxLocalRequests) throw std::runtime_error("invalid batch size");
    std::vector<ExecutorCommand> plans;
    plans.reserve(count);
    while (plans.size() < count) plans.push_back(ReadPlan(in));
    in.Finish();
    ValidatePlans(plans);
    return plans;
}

/** 多项应答按提交顺序逐项封装，单项沿用原帧。 */
inline std::vector<uint8_t> EncodePlanReplies(const std::vector<ExecutorCommand> &plans,
                                             const std::vector<ExecutorReply> &replies) {
    if (plans.empty() || replies.size() != plans.size()) throw std::invalid_argument("invalid batch results");
    if (plans.size() == 1) return EncodeReply(plans.front(), replies.front());
    std::vector<uint8_t> out;
    Put32(out, uint32_t(plans.size()));
    for (size_t i = 0; i < plans.size(); ++i) {
        const auto frame = EncodeReply(plans[i], replies[i]);
        if (out.size() + 4 + frame.size() > kMaxPayload) throw std::invalid_argument("oversized batch reply");
        Put32(out, uint32_t(frame.size()));
        out.insert(out.end(), frame.begin(), frame.end());
    }
    return out;
}

/** 按原计划逐项检查 UUID、代次、步号和已计算位置，拒绝缺失、重排和多余应答。 */
inline std::vector<ExecutorReply> DecodePlanReplies(const std::vector<ExecutorCommand> &plans,
                                                    const std::vector<uint8_t> &payload) {
    if (plans.size() == 1) return {DecodeReply(plans.front(), payload)};
    BodyReader in(payload);
    if (plans.empty() || in.U32() != plans.size()) throw std::runtime_error("batch reply count mismatch");
    std::vector<ExecutorReply> replies;
    for (const auto &cmd : plans) {
        auto reply = DecodeReply(cmd, in.ReplyFrame());
        if (!replies.empty() && reply.vocab != replies.front().vocab)
            throw std::runtime_error("inconsistent batch vocabulary");
        replies.push_back(std::move(reply));
    }
    in.Finish();
    return replies;
}
}

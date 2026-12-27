#pragma once
#include "distributed/executor_command.h"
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
    void Finish() const {
        if (offset != data.size()) throw std::runtime_error("unexpected executor message suffix");
    }
};

/** 将 UUID 按原字节序写入，代次按小端写入。 */
inline void PutKey(std::vector<uint8_t> &out, const RequestKey &key) {
    out.insert(out.end(), key.uuid.begin(), key.uuid.end());
    Put64(out, key.generation);
}

/** 仅传输当前命令需要的数据，不在 Decode 重发输入序列或设备地址。 */
inline std::vector<uint8_t> EncodeCommand(const ExecutorCommand &cmd) {
    std::vector<uint8_t> out;
    Put32(out, uint32_t(cmd.op));
    switch (cmd.op) {
        case ExecutorOp::LoadModel:
            for (const auto *text : {&cmd.modelType, &cmd.modelDir}) {
                if (text->empty() || text->find('\0') != std::string::npos ||
                    out.size() + 4 > kMaxPayload || text->size() > kMaxPayload - 4 - out.size())
                    throw std::invalid_argument("invalid executor model string");
                Put32(out, uint32_t(text->size()));
                out.insert(out.end(), text->begin(), text->end());
            }
            break;
        case ExecutorOp::BeginRequest:
            PutKey(out, cmd.key);
            Put32(out, cmd.capacity);
            if (cmd.prompt.empty() || cmd.prompt.size() > 2048) throw std::invalid_argument("invalid prompt");
            Put32(out, uint32_t(cmd.prompt.size()));
            for (auto token : cmd.prompt) Put32(out, token);
            break;
        case ExecutorOp::ExecuteBatch:
            Put32(out, 1);
            PutKey(out, cmd.key);
            Put32(out, uint32_t(cmd.phase));
            Put32(out, cmd.start);
            Put32(out, cmd.count);
            Put64(out, cmd.step);
            Put32(out, cmd.trace);
            break;
        case ExecutorOp::EndRequest:
            PutKey(out, cmd.key);
            Put32(out, uint32_t(cmd.reason));
            break;
        case ExecutorOp::QueryState: PutKey(out, cmd.key); break;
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
            break;
        case ExecutorOp::BeginRequest: {
            cmd.key = in.Key();
            cmd.capacity = in.U32();
            auto n = in.U32();
            if (!n || n > cmd.capacity || cmd.capacity > 2048) throw std::runtime_error("invalid prompt length");
            while (n--) cmd.prompt.push_back(in.U32());
            break;
        }
        case ExecutorOp::ExecuteBatch: {
            if (in.U32() != 1) throw std::runtime_error("unsupported batch size");
            cmd.key = in.Key();
            cmd.phase = Phase(in.U32());
            cmd.start = in.U32();
            cmd.count = in.U32();
            cmd.step = in.U64();
            auto trace = in.U32();
            if (cmd.phase > Phase::Decode || !cmd.count || uint64_t(cmd.start) + cmd.count > 2048 ||
                trace > 1 || (trace && !cmd.step)) throw std::runtime_error("invalid executor plan");
            cmd.trace = trace != 0;
            break;
        }
        case ExecutorOp::EndRequest:
            cmd.key = in.Key();
            cmd.reason = FinishReason(in.U32());
            if (cmd.reason == FinishReason::NONE || cmd.reason > FinishReason::ERROR)
                throw std::runtime_error("invalid finish reason");
            break;
        case ExecutorOp::QueryState: cmd.key = in.Key(); break;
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
    } else if (!reply.weights.empty()) {
        throw std::invalid_argument("weight receipt outside model load");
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
    reply.computed = in.U32();
    reply.token = in.U32();
    reply.usage = {in.U64(), in.U64(), in.U64()};
    auto count = in.U32();
    if (!reply.vocab || reply.vocab > 250000 || count != (cmd.trace ? reply.vocab : 0u) ||
        reply.computed > 2048 || reply.usage.slots > 1 || reply.usage.pages > 16 ||
        (cmd.op == ExecutorOp::ExecuteBatch && (reply.computed != uint64_t(cmd.start) + cmd.count ||
         reply.usage.slots != 1 || (cmd.step && reply.token >= reply.vocab))) ||
        (cmd.op == ExecutorOp::BeginRequest && (reply.computed || reply.usage.slots != 1)) ||
        ((cmd.op == ExecutorOp::EndRequest || cmd.op == ExecutorOp::UnloadModel ||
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
    }
    in.Finish();
    return reply;
}
}

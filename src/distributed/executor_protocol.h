#pragma once
#include "decode_graph_plan.h"
#include "distributed/kv_page_demand.h"
#include "distributed/startup_schedule.h"
#include "distributed/scheduler_wake.h"
#include <type_traits>
#include "process_protocol.h"
#include <algorithm>
#include <cmath>
#include <cstring>

namespace weaveinfer::distributed::protocol {

/** 复用普通初始化和批次帧。每条连接先确认本地初始化，再下发不依赖共同前缀的行，两帧的序号连续且不同。 */
RestoreBatchReply ExchangeRestoreBatch(WaitContext watch, uint64_t &sequence, std::chrono::milliseconds timeout,
                                       const ExecutorCommand &begin, const std::vector<ExecutorCommand> &plans,
                                       DecodeGraphs graphs = DecodeGraphs(), WorkerReceipt *progress = nullptr);

/** 有界小端解码器。只在当前消息处理期间借用帧，不允许未消费的尾部。 */
class BodyReader {
    const std::vector<uint8_t> &data; ///< 已由控制帧限制为 1 MiB 以内。
    size_t offset{};                  ///< 下一字段的字节起点。
public:
    explicit BodyReader(const std::vector<uint8_t> &bytes) : data(bytes) {}
    uint32_t U32() { auto n = Get32(data, offset); offset += 4; return n; }
    uint64_t U64() { auto n = Get64(data, offset); offset += 8; return n; }
    /** 读取有长度前缀的非空字符串，拒绝路径中的内嵌零。 */
    std::string Text(size_t limit = kMaxPayload) {
        auto n = U32();
        if (!n || n > limit || n > data.size() - offset) throw std::runtime_error("invalid model string length");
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
    /** 尚未解码的负载字节数。读取变长 Token 向量前核对边界。 */
    size_t Remaining() const { return data.size() - offset; }
    bool Empty() const { return offset == data.size(); }
    /** 可选扩展前先确认剩余空间足以读取四字节标记，短尾部交给 Finish 拒绝。 */
    bool HasTag() const { return data.size() - offset >= 4; }
    /** 只查看下一扩展标记，截断时由有界读取报错。 */
    bool NextIs(uint32_t tag) const { return !Empty() && Get32(data, offset) == tag; }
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

/**
 * 检查普通计算行与兼容首批共用的元数据，提示词和容量由对应帧另行核对。
 * @param cmd 单个计算项。归还指令、采样参数和协调器选卡条件均不能写入计算行。
 * @param multi 多请求批次不能回传单请求诊断分数。
 * @return 仅检查字段归属和必需身份。调用方确认全批身份无歧义后再定位范围错误。
 */
inline bool ValidPlanMetadata(const ExecutorCommand &cmd, bool multi) {
    return cmd.op == ExecutorOp::ExecuteBatch && !cmd.release && !cmd.guard && cmd.sampling.IsDefault() &&
           !cmd.memoryStats && !cmd.mtp && !cmd.prefillLimit && !cmd.prefix && !cmd.restoreLimit &&
           !cmd.restorePages && !cmd.retryPrefix && cmd.gpuMemoryUtilization == kDefaultGpuMemoryUtilization &&
           cmd.modelDir.empty() && cmd.modelType.empty() &&
           cmd.requestSlots == 1 && cmd.reason == FinishReason::NONE && cmd.expertEligible.empty() &&
           cmd.key.uuid != RequestId{} && cmd.key.generation && (!cmd.trace || (!multi && cmd.step));
}

/** 独立初始化后的标准计算行不允许重复携带提示词和请求容量。 */
inline bool ValidPlanFields(const ExecutorCommand &cmd, bool multi) {
    return ValidPlanMetadata(cmd, multi) && cmd.prompt.empty() && !cmd.capacity;
}

/**
 * 核对真实计算范围。首个采样结果由末块 Prefill 产生，Decode 必须引用上一生成步。
 * @param cmd 已恢复可选 MTP 候选数的执行行，普通解码的候选数为零。
 * @return 可在本代执行的静态范围。当前进度、已接受步数与设备槽另由 Worker 校验。
 */
inline bool ValidPlanRange(const ExecutorCommand &cmd) {
    if (!cmd.count || uint64_t(cmd.start) + cmd.count > kMaxProcessPositions) return false;
    if (cmd.phase == Phase::Prefill) return !cmd.draftCount;
    return cmd.phase == Phase::Decode && cmd.start && cmd.step >= 2 &&
           uint64_t(cmd.draftCount) + 1 == cmd.count;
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
    if (cmd.phase > Phase::Decode || !cmd.count || uint64_t(cmd.start) + cmd.count > kMaxProcessPositions ||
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
inline constexpr uint32_t kContextLimits = 0x31585443; // CTX1，加载时同时约定单请求和本卡池容量。
inline constexpr uint32_t kPrefillLimit = 0x31574650; // PFW1
/** 仅在显式开启 MTP 时追加，位于可选分块上限之后、前缀配置之前。 */
inline constexpr uint32_t kMtpLimit = 0x3150544d; // MTP1
inline constexpr uint32_t kMtpReady = 0x3144524d; // MRD1，当前请求下一轮可用的本卡预测额度。
inline constexpr uint32_t kMtpResult = 0x31524d56; // VMR1，前缀恢复后回传的验证范围与接受数。
/** 可选的本卡资源查询扩展，原查询不带标记或额外应答字段。 */
inline constexpr uint32_t kMemoryStats = 0x314d454d; // MEM1
/** 加载回执尾部的本卡逻辑页容量，旧版回执没有该段。 */
inline constexpr uint32_t kKVCapacity = 0x3150564b; // KVP1
inline constexpr uint32_t kKVLayerPages = 0x314c504b; // KPL1，每层按层号和 K、V 页数排列。
inline constexpr uint32_t kKVSizedLayers = 0x324c504b; // KPL2，每层另带 K、V 每个物理页的 Token 数。
inline constexpr size_t kKVLayerBytes = 4 + 8 + 8;
inline constexpr size_t kKVSizedLayerBytes = kKVLayerBytes + 4 + 4;

/**
 * 核对物理池可寻址的位置范围。显式页长的合法性和逻辑页换算由整份报告另行检查。
 * @param pair 本层 K 和 V 的独立物理上限。
 * @return 两个池的最大位置都能用当前进程的有符号索引表示时为真。
 */
inline bool AddressableKVPools(const KVLayerPages &pair) {
    const auto k = pair.keyPageTokens ? pair.keyPageTokens : 128u;
    const auto v = pair.valuePageTokens ? pair.valuePageTokens : 128u;
    return pair.keys <= INT32_MAX / k && pair.values <= INT32_MAX / v;
}

inline constexpr uint32_t kPrefillRules = 0x31524650; // PFR1

inline constexpr uint32_t kModelFeatures = 0x31504143; // CAP1

/** 限制每卡加载应答的能力数量和名称长度。允许新增可选名称，禁止重复或包含控制字符。 */
inline bool ValidFeatures(const FeatureSet &features) {
    if (features.empty() || features.size() > 64) return false;
    for (auto it = features.begin(); it != features.end(); ++it) {
        const auto &name = *it;
        if (name.empty() || name.size() > 64 || name.front() < 'a' || name.front() > 'z' ||
            name.find_first_not_of("abcdefghijklmnopqrstuvwxyz0123456789_") != std::string::npos ||
            std::find(features.begin(), it, name) != it) return false;
    }
    return true;
}

/**
 * 在模型加载应答尾部追加公共能力段。名称和数目同时受限，空集合由允许缺省的调用方省略。
 * @param out 本卡加载消息体，编码失败时不得发送。
 * @param features 本次实际启用的能力，保留原始顺序。
 */
inline void PutModelFeatures(std::vector<uint8_t> &out, const FeatureSet &features) {
    if (!ValidFeatures(features)) throw std::invalid_argument("invalid model features");
    Put32(out, kModelFeatures);
    Put32(out, uint32_t(features.size()));
    for (const auto &name : features) {
        Put32(out, uint32_t(name.size()));
        out.insert(out.end(), name.begin(), name.end());
    }
    if (out.size() > kMaxPayload) throw std::invalid_argument("oversized feature report");
}

/**
 * 读取单份能力段，拒绝无标记、空集、重复项、非法名称和越界字段。
 * @param in 已定位到能力段标记的本卡回执，调用方负责核对结尾。
 * @return 本次加载的有序能力副本，不借用原消息内存。
 */
inline FeatureSet ReadModelFeatures(BodyReader &in) {
    if (in.U32() != kModelFeatures) throw std::runtime_error("missing model feature report");
    const auto count = in.U32();
    if (!count || count > 64) throw std::runtime_error("invalid model feature count");
    FeatureSet features;
    for (uint32_t i = 0; i < count; ++i) features.push_back(in.Text(64));
    if (!ValidFeatures(features)) throw std::runtime_error("invalid model features");
    return features;
}

/**
 * 核对普通 TP 兼容生成的加载回执。固定头仍由调用方检查权重数量和字节数。
 * 旧兼容组可仅回传本地分数。设备采样要求请求身份和随机采样能力同时就绪。
 * @param data 旧权重头和已协商的公共能力段。
 * @param graph 本组是否为逐请求解码启用图路径，实际捕获与回放由运行计数另行验证。
 * @param prefix 本组是否允许复用完整前缀。
 * @return 已核对的本卡能力。报告不完整或配置矛盾时抛异常。
 */
inline FeatureSet ReadCompatFeatures(const std::vector<uint8_t> &data, bool graph, bool prefix) {
    BodyReader in(data);
    in.U32();
    in.U64();
    in.U64();
    auto features = ReadModelFeatures(in);
    in.Finish();

    FeatureSet expected{"text", "single_request", "host_logits"};
    if (graph) expected.emplace_back("legacy_decode_graph");
    if (prefix) expected.emplace_back("prefix_cache");
    const bool moe = std::find(features.begin(), features.end(), "moe") != features.end();
    if (moe) expected.emplace_back("moe");
    if (std::find(features.begin(), features.end(), "gpu_sampling") != features.end()) {
        expected.emplace_back("request_identity");
        expected.emplace_back("gpu_sampling");
        expected.emplace_back("random_sampling");
    } else if (!moe && std::find(features.begin(), features.end(), "request_identity") != features.end()) {
        expected.emplace_back("request_identity");
    }
    if (features.size() != expected.size() || !std::is_permutation(features.begin(), features.end(), expected.begin()))
        throw std::runtime_error("inconsistent compatibility features");
    return features;
}

/** 将抢占进度同时用于指令和应答，禁止将空批次或普通计算应答解释为归还确认。 */
inline void PutReleasePoint(std::vector<uint8_t> &out, const ReleasePoint &point) {
    if (point.computed > kMaxProcessPositions || point.accepted > kMaxProcessPositions)
        throw std::invalid_argument("invalid allocation release progress");
    Put32(out, kReleaseAllocation);
    Put32(out, point.computed);
    Put64(out, point.accepted);
}

/** 校验标记及单卡位置范围。重建历史期间两类进度互相独立。 */
inline ReleasePoint ReadReleasePoint(BodyReader &in) {
    if (in.U32() != kReleaseAllocation) throw std::runtime_error("missing allocation release marker");
    const ReleasePoint point{in.U32(), in.U64()};
    if (point.computed > kMaxProcessPositions || point.accepted > kMaxProcessPositions)
        throw std::runtime_error("invalid allocation release progress");
    return point;
}

/** 仅在支持提前续算的初始化帧中使用，位于已接受步数之后。 */
inline constexpr uint32_t kContinuationGuard = 0x31445247; // GRD1
/** 固定采样参数位于步数和可选停止条件之后，标签及载荷共 28 字节。 */
inline constexpr uint32_t kSamplingParameters = 0x31504d53; // SMP1
/** 非默认重复惩罚专用版本。固定四项之后追加 FP64 系数，旧帧长度及旧诊断不变。 */
inline constexpr uint32_t kPenaltySampling = 0x32504d53; // SMP2
inline constexpr uint32_t kPrefixOptions = 0x31584650; // PFX1，加载时声明快照间隔。
inline constexpr uint32_t kReadyPages = 0x3152564b; // KVR1，批末或归还后可直接领取的本卡页数。
inline constexpr uint32_t kPageRoom = 0x3252564b; // KVR2，空闲页和回收后总量同帧，不允许截断为旧回执。

/** 写入本卡的单次观测。整组汇总仅留在协调器，不能反向编码为本卡回执。 */
inline void PutPageRoom(std::vector<uint8_t> &out, const ExecutorReply &reply) {
    if (!reply.ValidPageRoom() || !reply.rankReadyPages.empty() || !reply.rankSafePages.empty())
        throw std::invalid_argument("invalid local KV page evidence");
    if (!reply.readyPages) return;
    if (out.size() > kMaxPayload - (reply.safePages ? 12 : 8))
        throw std::invalid_argument("KV page evidence exceeds payload");
    Put32(out, reply.safePages ? kPageRoom : kReadyPages);
    Put32(out, *reply.readyPages);
    if (reply.safePages) Put32(out, *reply.safePages);
}

/** 解码本卡旧版空闲量或新版双指标。缺字段、倒置和越界均按协议故障处理。 */
inline void ReadPageRoom(BodyReader &in, ExecutorReply &reply) {
    if (!in.NextIs(kReadyPages) && !in.NextIs(kPageRoom)) return;
    const bool both = in.U32() == kPageRoom;
    reply.readyPages = in.U32();
    if (both) reply.safePages = in.U32();
    if (!reply.ValidPageRoom()) throw std::runtime_error("invalid available KV pages");
}

inline constexpr uint32_t kSharedPages = 0x31524853; // SHR1，仅报告本次增减的共享页数。
inline constexpr uint32_t kSharedSource = 0x32524853; // SHR2，初始化共享时另附本卡活动请求键。
inline constexpr uint32_t kRetryPrefix = 0x32545352; // RST2，撤销一次已确认失效的恢复，沿用原请求输入。
inline constexpr uint32_t kDeclinedPrefix = 0x314c4344; // DCL1，领取前确认该位置失效，不代表设备故障。
inline constexpr uint32_t kRestoreLimit = 0x31545352; // RST1，初始化时声明整页恢复上限。
/** 普通 TP 提前一轮的 ExecuteBatch 扩展，后接原有批次大小及逐项计划。 */
inline constexpr uint32_t kAheadBatch = 0x31444841; // AHD1

/** 按原始 FP64 位模式发送，避免温度和 Top-P 在协议传递中舍入。 */
inline void PutSamplingDouble(std::vector<uint8_t> &out, double value) {
    uint64_t bits;
    static_assert(sizeof(bits) == sizeof(value));
    std::memcpy(&bits, &value, sizeof(bits));
    Put64(out, bits);
}

/** 读取原始 FP64 位模式，待参数齐全后再统一校验取值。 */
inline double ReadSamplingDouble(BodyReader &in) {
    const auto bits = in.U64();
    double value;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

/**
 * 按固定顺序写入四项参数，供初始化协议与显式诊断共用，不包括各自的消息头。
 * @param out 本次消息或本地诊断记录，追加 24 字节。
 * @param sampling 调用方已验证的请求参数。
 */
inline void PutSamplingValues(std::vector<uint8_t> &out, const SamplingParameters &sampling) {
    PutSamplingDouble(out, sampling.temperature);
    Put32(out, sampling.topK);
    PutSamplingDouble(out, sampling.topP);
    Put32(out, sampling.seed);
}

/** 仅传输当前命令需要的数据，不在 Decode 重发输入序列或设备地址。 */
inline std::vector<uint8_t> EncodeCommand(const ExecutorCommand &cmd) {
    std::vector<uint8_t> out;
    Put32(out, uint32_t(cmd.op));
    const bool customMemory = cmd.gpuMemoryUtilization != kDefaultGpuMemoryUtilization;
    const bool withSampling = !cmd.sampling.IsDefault();
    const bool withPenalty = cmd.sampling.repeatPenalty != 1;
    if (cmd.draftCount) throw std::invalid_argument("mtp verification requires batch submission");
    if (cmd.mtp && cmd.op != ExecutorOp::LoadModel)
        throw std::invalid_argument("mtp limit requires model load");
    if (cmd.prefix && (cmd.op != ExecutorOp::LoadModel || !cmd.prefix->Valid(128)))
        throw std::invalid_argument("invalid prefix cache options");
    if (cmd.retryPrefix && (cmd.op != ExecutorOp::BeginRequest || cmd.retryPrefix >= kMaxProcessPositions ||
        cmd.key.uuid == RequestId{} || !cmd.key.generation || cmd.requestSlots != 1 || cmd.phase != Phase::Prefill ||
        !cmd.modelType.empty() || !cmd.modelDir.empty() ||
        cmd.retryPrefix % 128 || cmd.restoreLimit != cmd.retryPrefix - 128 || cmd.capacity || !cmd.prompt.empty() ||
        cmd.step || cmd.guard || withSampling || cmd.trace || cmd.count || cmd.start || cmd.reason != FinishReason::NONE))
        throw std::invalid_argument("invalid prefix retry");
    if (cmd.restorePages > cmd.restoreLimit / 128 || (cmd.restoreLimit && (cmd.op != ExecutorOp::BeginRequest ||
        cmd.restoreLimit % 128 || (!cmd.retryPrefix && cmd.restoreLimit >= cmd.prompt.size()))))
        throw std::invalid_argument("invalid prefix restore limit");
    if (withSampling && (cmd.op != ExecutorOp::BeginRequest || !cmd.sampling.Valid()))
        throw std::invalid_argument("invalid request sampling parameters");
    if (cmd.guard && cmd.op != ExecutorOp::BeginRequest)
        throw std::invalid_argument("unexpected continuation guard");
    const bool customContext = cmd.contextLimit != kLegacyContext || cmd.cacheTokens;
    if (customContext && (cmd.op != ExecutorOp::LoadModel || !cmd.contextLimit ||
        cmd.contextLimit > kMaxProcessPositions || cmd.prefillLimit > cmd.contextLimit ||
        cmd.cacheTokens > INT32_MAX || (cmd.cacheTokens && cmd.cacheTokens < cmd.contextLimit)))
        throw std::invalid_argument("invalid load context limits");
    if (cmd.prefillLimit && (cmd.op != ExecutorOp::LoadModel || cmd.prefillLimit > cmd.contextLimit))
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
            if (cmd.requestSlots > 1 || customContext || customMemory || cmd.prefillLimit || cmd.mtp || cmd.prefix) {
                if (out.size() + 4 + (customContext ? 12 : 0) + (customMemory ? 12 : 0) + (cmd.prefillLimit ? 8 : 0) +
                    (cmd.mtp ? 8 : 0) + (cmd.prefix ? 12 : 0) > kMaxPayload)
                    throw std::invalid_argument("oversized load command");
                Put32(out, cmd.requestSlots);
            }
            if (customContext) {
                Put32(out, kContextLimits);
                Put32(out, cmd.contextLimit);
                Put32(out, cmd.cacheTokens);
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
            if (cmd.mtp) {
                Put32(out, kMtpLimit);
                Put32(out, cmd.mtp);
            }
            if (cmd.prefix) {
                Put32(out, kPrefixOptions);
                Put32(out, cmd.prefix->tokens);
                Put32(out, cmd.prefix->pages);
            }
            break;
        case ExecutorOp::BeginRequest:
            PutKey(out, cmd.key);
            if (cmd.retryPrefix) {
                Put32(out, kRetryPrefix); // 与首帧合法的容量范围互斥，不重传 Prompt 和采样参数。
                Put32(out, cmd.retryPrefix);
                Put32(out, cmd.restorePages);
                break;
            }
            Put32(out, cmd.capacity);
            if (cmd.prompt.empty() || cmd.prompt.size() > kMaxInlinePromptTokens || cmd.prompt.size() > cmd.capacity || cmd.capacity > kMaxProcessPositions ||
                cmd.step >= cmd.prompt.size() || (cmd.step && cmd.key.generation <= 1))
                throw std::invalid_argument("invalid prompt or accepted output count");
            Put32(out, uint32_t(cmd.prompt.size()));
            for (auto token : cmd.prompt) Put32(out, token);
            if (cmd.step || cmd.guard || withSampling || cmd.restoreLimit) Put64(out, cmd.step);
            if (cmd.restoreLimit) {
                Put32(out, kRestoreLimit);
                Put32(out, cmd.restoreLimit);
                Put32(out, cmd.restorePages);
            }
            if (cmd.guard) {
                if (cmd.guard->eos.size() > (kMaxPayload - out.size() - 16 - (withPenalty ? 36 : withSampling ? 28 : 0)) / 4)
                    throw std::invalid_argument("oversized continuation guard");
                Put32(out, kContinuationGuard);
                Put64(out, cmd.guard->deadlineNs);
                Put32(out, uint32_t(cmd.guard->eos.size()));
                for (auto token : cmd.guard->eos) Put32(out, token);
            }
            if (withSampling) {
                Put32(out, withPenalty ? kPenaltySampling : kSamplingParameters);
                PutSamplingValues(out, cmd.sampling);
                if (withPenalty) PutSamplingDouble(out, cmd.sampling.repeatPenalty);
            }
            break;
        case ExecutorOp::ExecuteBatch:
            if (!ValidPlanFields(cmd, false)) throw std::invalid_argument("invalid or duplicate batch item");
            if (!ValidPlanRange(cmd)) throw RequestPlanError(cmd.key);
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
        case ExecutorOp::ClearCache: break;
        case ExecutorOp::UnloadModel:
            if (!(cmd.key == RequestKey{}) || !cmd.modelType.empty() || !cmd.modelDir.empty() ||
                !cmd.prompt.empty() || cmd.capacity || cmd.start || cmd.count || cmd.phase != Phase::Prefill ||
                cmd.step || cmd.trace || cmd.reason != FinishReason::NONE || cmd.requestSlots != 1)
                throw std::invalid_argument("unload accepts no parameters");
            break;
        default: throw std::invalid_argument("unknown executor operation");
    }
    return out;
}

/**
 * 封装组内下发帧。公共卸载的操作号只占用帧头，不发送模型名、策略或额外的操作字。
 * @param command 已经由本地控制编码器校验的命令，非执行器消息原样返回。
 * @return 可直接提交给各卡的消息，卸载携带多余字节时拒绝下发。
 */
inline Message WireCommand(Message command) {
    if (command.kind == Kind::ExecutorCommand && Get32(command.payload, 0) == uint32_t(ExecutorOp::UnloadModel)) {
        if (command.payload.size() != 4) throw std::invalid_argument("unexpected unload body");
        command.kind = Kind::ExecutorUnload;
        command.payload.clear();
    }
    return command;
}

/** 本卡检查独立卸载帧，再转成执行器的本地操作号，复用既有权限检查和执行入口。 */
inline void ExpandUnload(Message &command) {
    if (command.kind != Kind::ExecutorUnload) return;
    if (!command.payload.empty()) throw std::runtime_error("unexpected unload body");
    command.kind = Kind::ExecutorCommand;
    Put32(command.payload, uint32_t(ExecutorOp::UnloadModel));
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
                    if (tag == kContextLimits && cmd.contextLimit == kLegacyContext && !cmd.cacheTokens &&
                        !cmd.prefillLimit && !cmd.mtp && cmd.gpuMemoryUtilization == kDefaultGpuMemoryUtilization) {
                        cmd.contextLimit = in.U32();
                        cmd.cacheTokens = in.U32();
                        if (!cmd.contextLimit || cmd.contextLimit > kMaxProcessPositions ||
                            (!cmd.cacheTokens && cmd.contextLimit == kLegacyContext) ||
                            cmd.cacheTokens > INT32_MAX || (cmd.cacheTokens && cmd.cacheTokens < cmd.contextLimit))
                            throw std::runtime_error("invalid load context limits");
                    } else if (tag == kPrefixOptions) {
                        cmd.prefix = PrefixOptions{in.U32(), in.U32()};
                        if (!cmd.prefix->Valid(128)) throw std::runtime_error("invalid prefix cache interval");
                        break; // 加载帧最后一段。Finish 拒绝重复及乱序。
                    } else if (tag == kGpuMemoryUtilization && !cmd.prefillLimit && !cmd.mtp &&
                        cmd.gpuMemoryUtilization == kDefaultGpuMemoryUtilization) {
                        const auto bits = in.U64();
                        std::memcpy(&cmd.gpuMemoryUtilization, &bits, sizeof(bits));
                        if (!ValidGpuMemoryUtilization(cmd.gpuMemoryUtilization) ||
                            cmd.gpuMemoryUtilization == kDefaultGpuMemoryUtilization)
                            throw std::runtime_error("invalid GPU memory utilization");
                    } else if (tag == kPrefillLimit && !cmd.prefillLimit && !cmd.mtp) {
                        cmd.prefillLimit = in.U32();
                        if (!cmd.prefillLimit || cmd.prefillLimit > cmd.contextLimit)
                            throw std::runtime_error("invalid load Prefill limit");
                    } else if (tag == kMtpLimit && !cmd.mtp) {
                        cmd.mtp = in.U32();
                        if (!cmd.mtp) throw std::runtime_error("invalid mtp limit");
                    } else {
                        throw std::runtime_error("invalid load extension");
                    }
                }
            }
            break;
        case ExecutorOp::BeginRequest: {
            cmd.key = in.Key();
            cmd.capacity = in.U32();
            if (cmd.capacity == kRetryPrefix) {
                cmd.capacity = 0;
                cmd.retryPrefix = in.U32();
                cmd.restorePages = in.U32();
                if (!cmd.retryPrefix || cmd.retryPrefix >= kMaxProcessPositions || cmd.retryPrefix % 128 ||
                    cmd.restorePages >= cmd.retryPrefix / 128)
                    throw std::runtime_error("invalid prefix retry");
                cmd.restoreLimit = cmd.retryPrefix - 128;
                break;
            }
            auto n = in.U32();
            if (!n || n > in.Remaining() / 4 || n > kMaxInlinePromptTokens ||
                n > cmd.capacity || cmd.capacity > kMaxProcessPositions)
                throw std::runtime_error("invalid prompt length");
            cmd.prompt.reserve(n);
            while (n--) cmd.prompt.push_back(in.U32());
            if (!in.Empty()) {
                cmd.step = in.U64();
                if ((cmd.step && cmd.key.generation <= 1) || (!cmd.step && in.Empty()) || cmd.step >= cmd.prompt.size())
                    throw std::runtime_error("invalid replay output count");
                while (!in.Empty()) {
                    const auto tag = in.U32();
                    if (tag == kRestoreLimit && !cmd.guard && !cmd.restoreLimit) {
                        cmd.restoreLimit = in.U32();
                        cmd.restorePages = in.U32();
                        if (!cmd.restoreLimit || cmd.restoreLimit % 128 || cmd.restoreLimit >= cmd.prompt.size() ||
                            cmd.restorePages > cmd.restoreLimit / 128)
                            throw std::runtime_error("invalid prefix restore limit");
                        continue;
                    }
                    if (tag == kSamplingParameters || tag == kPenaltySampling) {
                        cmd.sampling = {ReadSamplingDouble(in), in.U32(), ReadSamplingDouble(in), in.U32()};
                        if (tag == kPenaltySampling) {
                            cmd.sampling.repeatPenalty = ReadSamplingDouble(in);
                            if (cmd.sampling.repeatPenalty == 1) throw std::runtime_error("redundant sampling penalty");
                        }
                        if (!cmd.sampling.Valid() || cmd.sampling.IsDefault())
                            throw std::runtime_error("invalid sampling extension");
                        break; // 采样参数必须是最后一段，Finish 拒绝重复段或尾部残留。
                    }
                    if (tag != kContinuationGuard || cmd.guard)
                        throw std::runtime_error("invalid continuation guard");
                    auto &guard = cmd.guard.emplace();
                    guard.deadlineNs = in.U64();
                    auto count = in.U32();
                    if (count > kMaxPayload / 4) throw std::runtime_error("invalid EOS count");
                    while (count--) guard.eos.push_back(in.U32());
                }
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
                if (!ValidPlanRange(cmd)) throw std::runtime_error("invalid executor plan");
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
inline constexpr uint32_t kContextCapacity = 0x33434d57; ///< WMC3 基础 KV 容量不足，必须核对本轮上下文。
inline constexpr uint32_t kSlotCapacity = 0x32534d57;  ///< WMS2 固定状态容量不足，不缩小预热块。

/**
 * 编码预检或预热确认的容量不足，诊断文本仅供报告。
 * @param cmd 同一 Worker 实际执行的加载指令。
 * @param reason 非空原始原因，最多 4096 字节。
 * @param slotsOnly 多槽固定占用超限时置真，禁止通过解析错误文本区分。
 * @param contextOnly 单请求历史不足时反馈上下文，不能通过减少分块补救。
 * @return 仅供加载失败使用的帧，不含权重回执或可用资源。
 */
inline std::vector<uint8_t> EncodeWarmupCapacity(const ExecutorCommand &cmd, const std::string &reason,
                                                  bool slotsOnly = false, bool contextOnly = false) {
    if (cmd.op != ExecutorOp::LoadModel || !cmd.requestSlots || cmd.requestSlots > kMaxLocalRequests ||
        (slotsOnly && (cmd.requestSlots == 1 || contextOnly)) || !cmd.prefillLimit ||
        cmd.prefillLimit > cmd.contextLimit || reason.empty() || reason.size() > 4096 || reason.find('\0') != std::string::npos)
        throw std::invalid_argument("invalid warmup capacity report");
    std::vector<uint8_t> out;
    if (contextOnly) {
        Put32(out, kContextCapacity);
        Put32(out, cmd.contextLimit);
    } else {
        Put32(out, cmd.requestSlots == 1 ? kWarmupCapacity : (slotsOnly ? kSlotCapacity : kBatchCapacity));
    }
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
    const bool context = tag == kContextCapacity;
    const bool multi = context ? cmd.requestSlots > 1 : tag == kBatchCapacity || tag == kSlotCapacity;
    if (!multi && !context && tag != kWarmupCapacity) return;
    if (context && in.U32() != cmd.contextLimit) throw std::runtime_error("wrong warmup context");
    if (cmd.op != ExecutorOp::LoadModel || !cmd.prefillLimit || !cmd.requestSlots ||
        cmd.requestSlots > kMaxLocalRequests || multi != (cmd.requestSlots > 1) ||
        (multi && in.U32() != cmd.requestSlots) || cmd.prefillLimit > cmd.contextLimit ||
        in.U32() != cmd.prefillLimit || data.size() > 4096 + (multi ? 16 : 12) + (context ? 4 : 0))
        throw std::runtime_error("unexpected warmup capacity report");
    const auto reason = in.Text();
    in.Finish();
    throw WarmupCapacityError(reason, tag == kSlotCapacity, context);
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

/**
 * 编码本卡回执。普通执行批次的非根卡省去 ID 和诊断行长度两个字段，避免与合法 ID 零混淆。
 * @param cmd 原指令，释放及其他控制操作保持原帧。
 * @param reply 本卡已确认的结果，剔除通信字段不影响本卡续算。
 * @param rank 发送 Worker 的组内编号，单卡为零。
 * @return 不含外层控制头的消息体。
 */
inline std::vector<uint8_t> EncodeReply(const ExecutorCommand &cmd, const ExecutorReply &reply, size_t rank = 0) {
    if (!reply.ValidVerification(cmd)) throw std::invalid_argument("invalid local mtp result");
    if (reply.failedSample || reply.missingState || !reply.rejectedInput.empty())
        throw std::invalid_argument("unexpected single execution failure");
    const bool progressOnly = rank && cmd.op == ExecutorOp::ExecuteBatch && !cmd.release;
    std::vector<uint8_t> out;
    Put32(out, uint32_t(cmd.op));
    PutKey(out, cmd.key);
    Put64(out, cmd.step);
    Put32(out, reply.vocab);
    Put32(out, reply.computed);
    if (!progressOnly) Put32(out, reply.token);
    Put64(out, reply.usage.pages);
    Put64(out, reply.usage.slots);
    Put64(out, reply.usage.bytes);
    if (!progressOnly) {
        Put32(out, uint32_t(reply.logits.size()));
        for (float value : reply.logits) {
            uint32_t bits;
            std::memcpy(&bits, &value, sizeof(bits));
            Put32(out, bits);
        }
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
            if (reply.kvPages > INT32_MAX / 128 || out.size() > kMaxPayload - 12)
                throw std::invalid_argument("invalid loaded KV capacity");
            Put32(out, kKVCapacity);
            Put64(out, reply.kvPages);
        }
        if (!reply.rankKVPools.empty()) {
            const auto &pools = reply.rankKVPools.front();
            const bool sized = !pools.empty() && pools.front().keyPageTokens;
            const auto stride = sized ? kKVSizedLayerBytes : kKVLayerBytes;
            if (reply.rankKVPools.size() != 1 || !ValidKVPoolReport(pools, reply.kvPages) ||
                out.size() > kMaxPayload - 8 || pools.size() > (kMaxPayload - 8 - out.size()) / stride)
                throw std::invalid_argument("invalid loaded KV pools");
            Put32(out, sized ? kKVSizedLayers : kKVLayerPages);
            Put32(out, uint32_t(pools.size()));
            for (const auto &pair : pools) {
                if (!AddressableKVPools(pair))
                    throw std::invalid_argument("oversized loaded KV pool");
                Put32(out, pair.layer);
                Put64(out, pair.keys);
                Put64(out, pair.values);
                if (sized) {
                    Put32(out, pair.keyPageTokens);
                    Put32(out, pair.valuePageTokens);
                }
            }
        }
        if (reply.prefill) {
            if (!reply.kvPages || !reply.prefill->Valid() || out.size() > kMaxPayload - 16)
                throw std::invalid_argument("invalid loaded Prefill limits");
            Put32(out, kPrefillRules);
            Put32(out, reply.prefill->minimum);
            Put32(out, reply.prefill->alignment);
            Put32(out, reply.prefill->tailMinimum);
        }
        if (!reply.enabled.empty()) PutModelFeatures(out, reply.enabled);
    } else if (!reply.weights.empty() || reply.kvPages || !reply.rankKVPools.empty() ||
               reply.prefill || !reply.enabled.empty()) {
        throw std::invalid_argument("weight receipt outside model load");
    }
    if (reply.verified) {
        Put32(out, kMtpResult);
        Put32(out, cmd.start);
        Put32(out, cmd.draftCount);
        Put32(out, reply.verified->accepted);
        if (!rank) for (auto id : reply.verified->prefix) Put32(out, id);
    }
    if (reply.nextDraftLimit) {
        Put32(out, kMtpReady);
        Put32(out, reply.nextDraftLimit);
    }
    if (cmd.release) PutReleasePoint(out, *cmd.release);
    if (reply.declinedPrefix) {
        if (cmd.op != ExecutorOp::BeginRequest || reply.declinedPrefix > cmd.restoreLimit ||
            reply.declinedPrefix % 128 || reply.computed || reply.usage.pages || reply.usage.slots != 1 ||
            reply.usage.bytes || reply.sharedPages || !reply.sharedWith.empty())
            throw std::invalid_argument("invalid declined prefix");
        Put32(out, kDeclinedPrefix);
        Put32(out, reply.declinedPrefix);
    } else if (!reply.sharedWith.empty()) {
        const auto &source = reply.sharedWith.front();
        if (cmd.op != ExecutorOp::BeginRequest || !cmd.restoreLimit || !reply.sharedPages ||
            reply.sharedWith.size() != 1 || !source.generation || source.uuid == RequestId{} ||
            source.uuid == cmd.key.uuid) throw std::invalid_argument("invalid shared prefix source");
        Put32(out, kSharedSource);
        Put32(out, reply.sharedPages);
        PutKey(out, source);
    } else if (cmd.restoreLimit || reply.sharedPages) {
        if (cmd.op != ExecutorOp::BeginRequest && cmd.op != ExecutorOp::EndRequest && !cmd.release)
            throw std::invalid_argument("unexpected shared page receipt");
        Put32(out, kSharedPages);
        Put32(out, reply.sharedPages);
    }
    if (reply.readyPages) {
        const bool restore = cmd.CanReportRestoreRoom() && !reply.declinedPrefix;
        if (!restore && cmd.op != ExecutorOp::ExecuteBatch && cmd.op != ExecutorOp::EndRequest)
            throw std::invalid_argument("invalid available KV pages");
    }
    PutPageRoom(out, reply);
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

/**
 * 对照原提交信息及连接角色检查结果归属、进度和可选诊断列。
 * @param cmd 已提交的指令。
 * @param data 仅当前请求的帧体，缺失或多余字段均拒绝。
 * @param rank 由连接确定的组内编号，禁止依据帧长度选择角色。
 * @param compatPageTokens 普通 TP 兼容计算的实际页长，该路径只占 KV 页。零沿用混合模型的 128 及状态槽校验。
 * @return 本卡回执，普通批次非根卡仅供核对进度和占用。
 */
inline ExecutorReply DecodeReply(const ExecutorCommand &cmd, const std::vector<uint8_t> &data, size_t rank = 0,
                                 uint32_t compatPageTokens = 0) {
    if (compatPageTokens && (cmd.op != ExecutorOp::ExecuteBatch || cmd.release || cmd.draftCount))
        throw std::invalid_argument("invalid compatibility execution");
    const uint32_t pageTokens = compatPageTokens ? compatPageTokens : 128;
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
    const bool executing = cmd.op == ExecutorOp::ExecuteBatch && !cmd.release;
    const bool progressOnly = rank && executing;
    if (!progressOnly) reply.token = in.U32();
    reply.usage = {in.U64(), in.U64(), in.U64()};
    const auto count = progressOnly ? 0u : in.U32();
    const bool aggregate = (cmd.op == ExecutorOp::QueryState && cmd.key.uuid == RequestId{}) ||
                           cmd.op == ExecutorOp::ClearCache;
    // 按本卡进度核对总页数，防止全组一致少报。候选验证按最终保留位置核对，兼容协议自行核对实际页长。
    const bool invalidAppend = executing && !cmd.draftCount &&
        (reply.computed != uint64_t(cmd.start) + cmd.count ||
         (!compatPageTokens && reply.usage.pages != ResidentKVLimit{0, pageTokens}.Required(reply.computed)));
    if (!reply.vocab || reply.vocab > 250000 || count != (cmd.trace && !progressOnly ? reply.vocab : 0u) ||
        (cmd.op != ExecutorOp::ExecuteBatch && reply.token) ||
        (cmd.op == ExecutorOp::QueryState && !aggregate && reply.usage.slots != 1) ||
        reply.computed > kMaxProcessPositions || reply.usage.slots > (aggregate ? kMaxLocalRequests : 1u) ||
        reply.usage.pages > (aggregate ? reply.usage.slots * ContextPages(kMaxProcessPositions) : 1 + (kMaxProcessPositions - 1) / pageTokens) ||
        invalidAppend || (executing && (reply.usage.slots != (compatPageTokens ? 0u : 1u) ||
            (!progressOnly && (cmd.step ? reply.token >= reply.vocab : reply.token != 0)))) ||
        (cmd.release && (cmd.op != ExecutorOp::ExecuteBatch || reply.token || count)) ||
        (cmd.op == ExecutorOp::BeginRequest && (reply.computed > cmd.restoreLimit || reply.computed % 128 ||
            (reply.computed && !cmd.retryPrefix && reply.computed >= cmd.prompt.size()) ||
            reply.usage.pages != reply.computed / 128 || reply.usage.slots != 1)) ||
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
        if (!in.Empty() && !in.NextIs(kModelFeatures)) {
            if (in.U32() != kKVCapacity) throw std::runtime_error("unknown load reply extension");
            reply.kvPages = in.U64();
            if (reply.kvPages < ContextPages(cmd.contextLimit) || reply.kvPages > INT32_MAX / 128 ||
                (cmd.cacheTokens && reply.kvPages > ContextPages(cmd.cacheTokens)))
                throw std::runtime_error("invalid loaded KV capacity");
            if (in.HasTag() && (in.NextIs(kKVLayerPages) || in.NextIs(kKVSizedLayers))) {
                const bool sized = in.U32() == kKVSizedLayers;
                const auto stride = sized ? kKVSizedLayerBytes : kKVLayerBytes;
                const auto count = in.U32();
                if (!count || count > data.size() / stride)
                    throw std::runtime_error("invalid loaded KV pool count");
                auto &pools = reply.rankKVPools.emplace_back();
                for (uint32_t i = 0; i < count; ++i) {
                    KVLayerPages pair{in.U32(), in.U64(), in.U64()};
                    if (sized) {
                        pair.keyPageTokens = in.U32();
                        pair.valuePageTokens = in.U32();
                        if (!pair.keyPageTokens || !pair.valuePageTokens)
                            throw std::runtime_error("missing KV physical page length");
                    }
                    if (!AddressableKVPools(pair))
                        throw std::runtime_error("oversized loaded KV pool");
                    pools.push_back(pair);
                }
                if (!ValidKVPoolReport(pools, reply.kvPages))
                    throw std::runtime_error("invalid loaded KV pools");
            }
            if (!in.Empty() && !in.NextIs(kModelFeatures)) {
                if (in.U32() != kPrefillRules) throw std::runtime_error("unknown load reply extension");
                reply.prefill = PrefillLimits{in.U32(), in.U32(), in.U32()};
                if (!reply.prefill->Valid()) throw std::runtime_error("invalid loaded Prefill limits");
            }
        }
        if (in.HasTag() && in.NextIs(kModelFeatures)) reply.enabled = ReadModelFeatures(in);
    }
    if (cmd.draftCount) {
        if (in.U32() != kMtpResult || in.U32() != cmd.start || in.U32() != cmd.draftCount ||
            reply.computed <= cmd.start || reply.computed > uint64_t(cmd.start) + cmd.count)
            throw std::runtime_error("unexpected mtp result range");
        auto &output = reply.verified.emplace();
        output.accepted = in.U32();
        if (!rank) {
            for (uint32_t pos = cmd.start + 1; pos < reply.computed; ++pos) output.prefix.push_back(in.U32());
        }
        if (!reply.ValidVerification(cmd, rank != 0)) throw std::runtime_error("invalid mtp result");
    }
    if (cmd.op == ExecutorOp::ExecuteBatch && !cmd.release && cmd.step && in.HasTag() && in.NextIs(kMtpReady)) {
        in.U32();
        reply.nextDraftLimit = in.U32();
        if (!reply.nextDraftLimit) throw std::runtime_error("invalid next mtp limit");
    }
    if (cmd.release && !(ReadReleasePoint(in) == *cmd.release))
        throw std::runtime_error("allocation release progress mismatch");
    if (cmd.restoreLimit || ((cmd.op == ExecutorOp::EndRequest || cmd.release) && !in.Empty() &&
                             !in.NextIs(kReadyPages) && !in.NextIs(kPageRoom))) {
        const auto tag = in.U32();
        if (tag == kDeclinedPrefix) {
            reply.declinedPrefix = in.U32();
            if (cmd.op != ExecutorOp::BeginRequest || !reply.declinedPrefix ||
                reply.declinedPrefix > cmd.restoreLimit || reply.declinedPrefix % 128 ||
                reply.computed || reply.usage.bytes)
                throw std::runtime_error("invalid declined prefix");
            in.Finish();
            return reply;
        }
        if (tag != kSharedPages && tag != kSharedSource) throw std::runtime_error("missing shared page receipt");
        reply.sharedPages = in.U32();
        if (reply.sharedPages > ContextPages(kMaxProcessPositions) || (!cmd.restoreLimit && !reply.sharedPages) ||
            (cmd.restoreLimit && (reply.sharedPages > reply.usage.pages ||
                                  reply.usage.pages - reply.sharedPages > cmd.restorePages)))
            throw std::runtime_error("invalid shared page receipt");
        if (tag == kSharedSource) {
            const auto source = in.Key();
            if (cmd.op != ExecutorOp::BeginRequest || !cmd.restoreLimit || !reply.sharedPages ||
                !source.generation || source.uuid == RequestId{} || source.uuid == cmd.key.uuid)
                throw std::runtime_error("invalid shared prefix source");
            reply.sharedWith.push_back(source);
        }
    }
    if (cmd.op == ExecutorOp::EndRequest || cmd.op == ExecutorOp::ExecuteBatch || cmd.CanReportRestoreRoom())
        ReadPageRoom(in, reply);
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
 * 汇总按需查询的逐卡证据。允许只在部分卡发现残留，不能以首卡结果代替全组。
 * @param key 原始目标，要求指定完整代次。
 * @param messages 按已验证的连接编号存放，外层接收器负责去重。
 * @param session 本组当前通信会话。
 * @param sequence 本次只读事务的指令序号。
 * @param world 本副本参与查询的卡数。
 * @return 每卡一条结论。只接受明确的未找到或代次不同，其他异常一律交给组故障处理。
 */
inline std::vector<RequestReference> DecodeRequestReferences(const RequestKey &key, const std::vector<Message> &messages,
                                                             uint64_t session, uint64_t sequence, size_t world) {
    if (key.uuid == RequestId{} || !key.generation || !world || messages.size() != world)
        throw std::runtime_error("invalid request reference query");
    const ExecutorCommand cmd{ExecutorOp::QueryState, key};
    std::vector<RequestReference> result;
    result.reserve(world);
    for (size_t rank = 0; rank < world; ++rank) {
        const auto &message = messages[rank];
        Validate(message, Kind::ExecutorReply, session, sequence);
        try {
            const auto reply = DecodeReply(cmd, message.payload, rank);
            result.push_back({key, rank, RequestPresence::Held, reply.computed, reply.usage});
        } catch (const RequestQueryError &error) {
            if (!(error.key == key) || (error.code != ExecutorCode::REQUEST_NOT_FOUND &&
                                       error.code != ExecutorCode::GENERATION_MISMATCH)) throw;
            const auto presence = error.code == ExecutorCode::REQUEST_NOT_FOUND ?
                                  RequestPresence::Absent : RequestPresence::DifferentGeneration;
            result.push_back({key, rank, presence});
        }
    }
    return result;
}

/**
 * 在已按连接确定顺序的组内收齐本次空闲量。各卡可以不同，禁止混用带证据与无证据的回执。
 * @param result 首卡结果，逐步写入各卡实测余量和共同下限。
 * @param peer 后续卡的本次应答。缺少扩展仅用于兼容全组旧帧。
 */
inline void MergeReadyPages(ExecutorReply &result, const ExecutorReply &peer) {
    if (!result.ValidPageRoom() || !peer.ValidPageRoom() ||
        result.safePages.has_value() != peer.safePages.has_value() ||
        result.readyPages.has_value() != peer.readyPages.has_value())
        throw std::runtime_error("incomplete TP available KV pages");
    if (!peer.readyPages) return;
    if (result.rankReadyPages.empty()) result.rankReadyPages.push_back(*result.readyPages);
    result.rankReadyPages.push_back(*peer.readyPages);
    result.readyPages = std::min(*result.readyPages, *peer.readyPages);
    if (peer.safePages) {
        if (result.rankSafePages.empty()) result.rankSafePages.push_back(*result.safePages);
        result.rankSafePages.push_back(*peer.safePages);
        result.safePages = std::min(*result.safePages, *peer.safePages);
    }
}

/** 组内控制回执的校验错误。异常持有按原卡号定位的原因，不归因于最后到达的连接。 */
class GroupControlError final : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

/**
 * 逐卡核对请求初始化、独立归还、结束、清缓存或卸载的回执。按需查询不走组操作。
 * @param cmd 原指令，抢占归还必须携带已确认的输入进度及生成步。
 * @param messages 通信线程按连接编号收齐并检查会话与指令序号后的结果。
 * @param world 参与本次操作的组内卡数。
 * @param allowDeclined 仅恢复事务内部允许接收失效回执。先核实所有卡均选择了同一位置。
 * @return 完整汇总或仅含词表和待撤销位置的内部结果。未确认的占用不得用于准入。
 */
inline ExecutorReply DecodeGroupControlReply(const ExecutorCommand &cmd, const std::vector<Message> &messages,
                                              size_t world, bool allowDeclined = false) {
    if (cmd.op != ExecutorOp::BeginRequest && cmd.op != ExecutorOp::EndRequest &&
        cmd.op != ExecutorOp::ClearCache && cmd.op != ExecutorOp::UnloadModel &&
        !(cmd.op == ExecutorOp::ExecuteBatch && cmd.release))
        throw std::invalid_argument("expected group control command");
    if (!world || messages.size() != world) throw std::runtime_error("incomplete TP control replies");
    ExecutorReply result;
    uint32_t selected = 0;
    bool declined = false, restored = false;
    for (size_t rank = 0; rank < world; ++rank) {
        try {
            auto peer = DecodeReply(cmd, messages[rank].payload, rank);
            const auto position = peer.declinedPrefix ? peer.declinedPrefix : peer.computed;
            if (rank && (peer.vocab != result.vocab || position != selected))
                throw std::runtime_error("inconsistent TP control progress");
            selected = position;
            if (peer.declinedPrefix) {
                if (!allowDeclined) throw std::runtime_error("unresolved prefix claim");
                declined = true;
                result.vocab = peer.vocab;
                continue;
            }

            if (!restored) {
                result = std::move(peer);
                restored = true;
                if (world > 1) result.rankUsage.push_back(result.usage);
                continue;
            }
            if (peer.sharedPages != result.sharedPages || peer.sharedWith.empty() != result.sharedWith.empty())
                throw std::runtime_error("inconsistent TP control progress");
            MergeReadyPages(result, peer);
            result.rankUsage.push_back(peer.usage);
            if (!peer.sharedWith.empty()) result.sharedWith.push_back(peer.sharedWith.front());
        } catch (const std::exception &error) {
            throw GroupControlError("rank=" + std::to_string(rank) + " " + error.what());
        }
    }
    if (declined) {
        ExecutorReply rejected;
        rejected.vocab = result.vocab;
        rejected.declinedPrefix = selected;
        return rejected;
    }
    if (!result.HasUsageFrom(world)) throw std::runtime_error("inconsistent TP control usage");
    return result;
}

/**
 * 仅在组内一致选中位置且至少一张卡确认快照失效或恢复分配已撤销时缩短恢复范围。
 * @param begin 本次初始化命令，已知其输入和原始物理页预算。
 * @param result 已按连接核验的组内控制回执。
 * @param exchange 发送新序号的撤销指令并收齐全部响应，沿用原截止时间，任何异常直接上抛。
 * @return 最终共同恢复结果。每轮上限至少减少一页，零上限仅清理，不再查询快照。
 */
template<class Exchange>
ExecutorReply CompletePrefixRestore(const ExecutorCommand &begin, ExecutorReply result, Exchange exchange) {
    if (result.declinedPrefix && (begin.op != ExecutorOp::BeginRequest ||
        result.declinedPrefix > begin.restoreLimit || result.declinedPrefix % 128))
        throw std::runtime_error("invalid initial prefix rejection");
    while (result.declinedPrefix) {
        ExecutorCommand next{ExecutorOp::BeginRequest};
        next.key = begin.key;
        next.retryPrefix = result.declinedPrefix;
        next.restoreLimit = next.retryPrefix - 128;
        next.restorePages = std::min(begin.restorePages, next.restoreLimit / 128);

        auto reduced = exchange(next);
        if (result.vocab != reduced.vocab || reduced.declinedPrefix > next.restoreLimit || reduced.declinedPrefix % 128 ||
            reduced.computed > next.restoreLimit)
            throw std::runtime_error("inconsistent prefix retry");
        result = std::move(reduced);
    }
    return result;
}

/**
 * 先检查整批身份、指令及诊断模式，再定位请求自身的非法计算参数。
 * 身份有歧义时拒绝整批，不能因首项参数错误而误报可隔离的单请求故障。
 * @param plans 按本轮执行顺序排列的计算指令。多项应答仅回传采样 ID，避免整行词表超过帧上限。
 * @param received 已经从控制连接收到的计划只能报告协议错误，不得尝试隔离后继续执行。
 */
inline void ValidatePlans(const std::vector<ExecutorCommand> &plans, bool received = false) {
    if (plans.empty() || plans.size() > kMaxLocalRequests) throw std::invalid_argument("invalid batch size");
    for (auto it = plans.begin(); it != plans.end(); ++it) {
        if (it->draftCount && (it->phase != Phase::Decode || it->trace || !it->start || it->step < 2 ||
                               uint64_t(it->draftCount) + 1 != it->count))
            throw std::invalid_argument("invalid mtp verification plan");
        if (!ValidPlanFields(*it, plans.size() > 1) ||
            std::any_of(plans.begin(), it, [&](const auto &p) { return p.key.uuid == it->key.uuid; }))
            throw std::invalid_argument("invalid or duplicate batch item");
    }
    const ExecutorCommand *invalid = nullptr;
    for (const auto &item : plans) {
        if (!ValidPlanRange(item)) {
            if (received) {
                // 缺少 MTP 扩展时不能把多位置验证段当成普通 Decode。
                if (item.phase == Phase::Decode && uint64_t(item.draftCount) + 1 != item.count)
                    throw std::runtime_error("inconsistent decode verification count");
                throw std::runtime_error("invalid executor plan");
            }
            if (invalid) throw std::invalid_argument("multiple invalid request plans");
            invalid = &item;
        }
    }
    if (invalid) throw RequestPlanError(invalid->key);
}

/** 混排批次按真实行顺序附带 K，普通行填零，纯普通批次保持原帧。 */
inline constexpr uint32_t kMtpVerification = 0x3152564d; // MVR1

/**
 * 核对批次对加载能力的要求，避免部分卡先执行超出其他卡上限的计划。
 * @param plans 本轮真实请求行。
 * @param limit 本次加载的共同预测上限。不允许预测的路径传零。
 * @return 有任一预测行时返回真，缺失扩展或超出共同上限时拒绝。
 */
inline bool CheckMtpPlans(const std::vector<ExecutorCommand> &plans, uint32_t limit) {
    bool required = false;
    for (const auto &cmd : plans) {
        if (cmd.draftCount > limit) throw std::invalid_argument("mtp prediction limit exceeded");
        if (cmd.phase == Phase::Decode && uint64_t(cmd.draftCount) + 1 != cmd.count)
            throw std::invalid_argument("inconsistent decode verification count");
        required = required || cmd.draftCount;
    }
    return required;
}

/** 提前续算固定为普通单步 Decode。禁止未绑定上一步结果的计划和越界撤销。 */
inline void ValidateAhead(const std::vector<ExecutorCommand> &plans, uint32_t revoked) {
    if (plans.empty() || plans.size() > kMaxLocalRequests || (revoked >> plans.size()))
        throw std::invalid_argument("invalid initial revocation");
    for (const auto &cmd : plans)
        if (cmd.trace || cmd.phase != Phase::Decode || cmd.step < 2 || cmd.count != 1)
            throw std::invalid_argument("invalid ahead decode");
}

/**
 * 普通单项与原有 ExecuteBatch 完全相同。提前批次在计划前携带初始撤销位。
 * @param plans 按实际输入顺序排列的本轮指令。
 * @param ahead 是否仅依赖上一轮本卡结果。
 * @param revoked 发送前已撤销的原位置集合，只适用于提前批次。
 * @return 不含设备地址的完整帧体，非法计划抛异常。
 */
inline std::vector<uint8_t> EncodePlans(const std::vector<ExecutorCommand> &plans, bool ahead = false,
                                        uint32_t revoked = 0) {
    ValidatePlans(plans);
    std::vector<uint8_t> out;
    Put32(out, uint32_t(ExecutorOp::ExecuteBatch));
    if (ahead) {
        ValidateAhead(plans, revoked);
        Put32(out, kAheadBatch);
    } else if (revoked) {
        throw std::invalid_argument("unexpected initial revocation");
    }
    Put32(out, uint32_t(plans.size()));
    if (ahead) Put32(out, revoked);
    for (const auto &cmd : plans) PutPlan(out, cmd);
    if (std::any_of(plans.begin(), plans.end(), [](const auto &cmd) { return cmd.draftCount != 0; })) {
        Put32(out, kMtpVerification);
        for (const auto &cmd : plans) Put32(out, cmd.draftCount);
    }
    return out;
}

/** DGR1 仅跟在普通批次的全部真实行之后。缺少扩展时固定执行 Eager。 */
inline constexpr uint32_t kDecodeGraphRows = 0x31524744;
/** MVG1 只跟在 MVR1 后。请求数沿用批次头，显式携带每个请求的验证长度。 */
inline constexpr uint32_t kMtpGraphWidth = 0x3147564d;

/**
 * 在唯一通信线程按当前模型的共同规格下发同一份前向计划。
 * @param plans 仅包含真实请求，补齐槽为末尾连续区间 [plans.size(), rows)。
 * @param graphs 已确认可用的共同图。续算尾批可能在设备执行前撤销部分行，不使用此入口。
 * @return 可直接发送的批次。首版 Eager 不增加控制帧字节。
 */
inline std::vector<uint8_t> EncodeScheduledPlans(const std::vector<ExecutorCommand> &plans, const DecodeGraphs &graphs) {
    auto payload = EncodePlans(plans);
    if (auto rows = graphs.Select(plans)) {
        Put32(payload, kDecodeGraphRows);
        Put32(payload, rows);
    } else if (const auto width = graphs.SelectVerification(plans)) {
        Put32(payload, kMtpGraphWidth);
        Put32(payload, width);
    }
    return payload;
}

/**
 * 完整读取并检查执行批次，任意成员非法时不提交整批。
 * @param payload 普通或提前计算帧。
 * @param ahead 提前续算只接受原始行和撤销位。
 * @param graphRows 执行方接收统一规格。异常归属核对只读原始行时可省略。
 * @return 已校验的真实行。非法尺寸、混排选图和未知扩展均抛异常。
 */
inline std::vector<ExecutorCommand> DecodePlans(const std::vector<uint8_t> &payload, bool ahead = false,
                                                uint32_t *graphRows = nullptr) {
    BodyReader in(payload);
    if (in.U32() != uint32_t(ExecutorOp::ExecuteBatch)) throw std::runtime_error("expected execution plan");
    if (ahead && in.U32() != kAheadBatch) throw std::runtime_error("expected continuation");
    const auto count = in.U32();
    if (!count || count > kMaxLocalRequests) throw std::runtime_error("invalid batch size");
    std::vector<ExecutorCommand> plans;
    const auto revoked = ahead ? in.U32() : 0u;
    plans.reserve(count);
    while (plans.size() < count) plans.push_back(ReadPlan(in));
    uint32_t rows = 0;
    if (!ahead && in.NextIs(kMtpVerification)) {
        in.U32();
        for (auto &cmd : plans) cmd.draftCount = in.U32();
        if (!CheckMtpPlans(plans, UINT32_MAX)) throw std::runtime_error("empty mtp verification extension");
        if (in.NextIs(kMtpGraphWidth)) {
            in.U32();
            const auto width = in.U32();
            if (!width || width != DecodeGraphs::VerificationWidth(plans))
                throw std::runtime_error("invalid mtp graph plan");
            rows = count;
        }
    } else if (!ahead && in.NextIs(kDecodeGraphRows)) {
        in.U32();
        rows = in.U32();
        if (rows < count || rows > kMaxLocalRequests ||
            !std::all_of(plans.begin(), plans.end(), DecodeGraphs::Eligible))
            throw std::runtime_error("invalid decode graph plan");
    }
    in.Finish();
    ValidatePlans(plans, true);
    if (ahead) ValidateAhead(plans, revoked);
    if (graphRows) *graphRows = rows;
    return plans;
}

/** BRI1 固定表示单卡多请求批次中的请求级 INVALID_ARGUMENT，不能与成功行混用字段。 */
inline constexpr uint32_t kRejectedInput = 0x31495242;
/** BRS1 沿用单项拒绝布局，专指原占用可证实的请求级 INVALID_STATE，禁止按错误文本推断。 */
inline constexpr uint32_t kMissingState = 0x31535242;

/**
 * 仅编码已确认未写入的单项拒绝。原始计划作为身份与位置证据，不传虚假的采样结果。
 * @param cmd 被拒绝的原始行。
 * @param reply 已核实原进度与资源占用的本卡报告。
 * @param rank 本卡在组内的编号。
 * @return 单项载荷。上层另行编码长度，禁止跨卡或不完整的拒绝回执。
 */
inline std::vector<uint8_t> EncodeRejectedInput(const ExecutorCommand &cmd, const ExecutorReply &reply, size_t rank) {
    if (rank || !reply.ValidInputRejection(cmd) || reply.usage.pages != (uint64_t(cmd.start) + 127) / 128)
        throw std::invalid_argument("invalid input rejection");
    std::vector<uint8_t> out;
    Put32(out, reply.missingState ? kMissingState : kRejectedInput);
    PutPlan(out, cmd);
    Put32(out, reply.vocab);
    Put64(out, reply.usage.pages);
    Put64(out, reply.usage.slots);
    Put64(out, reply.usage.bytes);
    Put32(out, uint32_t(reply.rejectedInput.size()));
    out.insert(out.end(), reply.rejectedInput.begin(), reply.rejectedInput.end());
    PutPageRoom(out, reply);
    return out;
}

/**
 * 对照提交快照还原单卡拒绝记录。任何字段错配均使整批失效。
 * @param cmd 原计划，必须与回执逐项对应。
 * @param frame 已从普通多请求批次取出的完整单项。
 * @return 保持原位置的失败项，末项可携带整个批次结束时的可用页数。
 */
inline ExecutorReply DecodeRejectedInput(const ExecutorCommand &cmd, const std::vector<uint8_t> &frame) {
    BodyReader in(frame);
    const auto tag = in.U32();
    if (tag != kRejectedInput && tag != kMissingState) throw std::runtime_error("missing input rejection marker");
    const auto row = ReadPlan(in);
    if (!(row.key == cmd.key) || row.start != cmd.start || row.count != cmd.count || row.step != cmd.step ||
        row.phase != cmd.phase || row.trace != cmd.trace)
        throw std::runtime_error("mismatched rejected plan");

    ExecutorReply reply;
    reply.computed = row.start;
    reply.vocab = in.U32();
    reply.usage = {in.U64(), in.U64(), in.U64()};
    reply.rejectedInput = in.Text(4096);
    reply.missingState = tag == kMissingState;
    ReadPageRoom(in, reply);
    in.Finish();
    // 本版普通协议沿用初始化帧的 128 Token 页长，拒绝项保留原尾页。
    if (!reply.ValidInputRejection(cmd) || reply.usage.pages != (row.start + 127) / 128)
        throw std::runtime_error("invalid input rejection");
    return reply;
}

/** BSF1 只用于无共享前缀、未提前续算的普通多请求批次。原有成功帧保持不变。 */
inline constexpr uint32_t kFailedSampleBatch = 0x31465342;

/**
 * 将非有限分数导致的整批失败单独编码，帧内不存在 Token 或分数行。
 * @param plans 原始计划，保留未采样的中间 Prefill 行。
 * @param replies 所有请求已确认的前向位置、占用和同一个失败行号。
 * @param rank 本卡编号，接收时再次与连接核对。
 * @return 包含原始计划的整批故障证据，禁止单项、错行和部分成功。
 */
inline std::vector<uint8_t> EncodeFailedSampleBatch(const std::vector<ExecutorCommand> &plans,
                                                     const std::vector<ExecutorReply> &replies, size_t rank) {
    ValidatePlans(plans);
    if (rank > UINT32_MAX || plans.size() < 2 || replies.size() != plans.size())
        throw std::invalid_argument("invalid failed sample batch");
    const auto failed = replies.front().failedSample;
    if (!failed || failed > plans.size() || !plans[failed - 1].step)
        throw std::invalid_argument("invalid failed sample position");
    std::vector<uint8_t> out;
    Put32(out, kFailedSampleBatch);
    Put32(out, uint32_t(rank));
    Put32(out, uint32_t(plans.size()));
    Put32(out, failed);
    Put32(out, replies.front().vocab);
    for (size_t i = 0; i < plans.size(); ++i) {
        const auto &reply = replies[i];
        if (reply.failedSample != failed || reply.vocab != replies.front().vocab ||
            !reply.ValidFailedSample(plans[i], 1))
            throw std::invalid_argument("inconsistent failed sample batch");
        PutPlan(out, plans[i]);
        Put32(out, reply.computed);
        Put64(out, reply.usage.pages);
        Put64(out, reply.usage.slots);
        Put64(out, reply.usage.bytes);
    }
    return out;
}

/**
 * 逐卡核实批次的执行范围与失败位置。任何一张卡返回成功或未经确认的状态均拒绝整组结果。
 * @param plans 按原顺序保存的计划，外层已核对会话和指令序号。
 * @param messages 每张卡恰好一个回执，按连接编号保存。
 * @return 各行无输出的占用凭据，仅能用于收尾。
 */
inline std::vector<ExecutorReply> DecodeFailedSampleBatch(const std::vector<ExecutorCommand> &plans,
                                                          const std::vector<Message> &messages) {
    ValidatePlans(plans);
    if (plans.size() < 2 || messages.empty()) throw std::runtime_error("invalid failed batch size");
    std::vector<ExecutorReply> results(plans.size());
    for (size_t rank = 0; rank < messages.size(); ++rank) {
        BodyReader in(messages[rank].payload);
        if (in.U32() != kFailedSampleBatch || in.U32() != rank || in.U32() != plans.size())
            throw std::runtime_error("invalid failed batch origin");
        const auto failed = in.U32(), vocab = in.U32();
        if (!failed || failed > plans.size() || !plans[failed - 1].step ||
            (rank && (failed != results.front().failedSample || vocab != results.front().vocab)))
            throw std::runtime_error("inconsistent failed sample position");
        for (size_t i = 0; i < plans.size(); ++i) {
            const auto &cmd = plans[i];
            const auto row = ReadPlan(in);
            if (!(row.key == cmd.key) || row.start != cmd.start || row.count != cmd.count || row.step != cmd.step ||
                row.phase != cmd.phase || row.trace != cmd.trace)
                throw std::runtime_error("mismatched failed sample plan");
            ExecutorReply reply{vocab};
            reply.failedSample = failed;
            reply.computed = in.U32();
            reply.usage = {in.U64(), in.U64(), in.U64()};
            if (!reply.ValidFailedSample(cmd, 1))
                throw std::runtime_error("invalid failed sample usage");
            const auto usage = reply.usage;
            if (!rank) results[i] = std::move(reply);
            if (messages.size() > 1) results[i].rankUsage.push_back(usage);
        }
        in.Finish();
    }
    return results;
}

/**
 * 按提交顺序封装批次回执，单项无需长度前缀。
 * @param plans 实际执行的请求计划。
 * @param replies 本卡已提交的进度和采样结果，与计划逐项对应。
 * @param rank 发送连接的组内编号，仅零号发送采样值及诊断行。
 * @return 执行批次消息体。行数不匹配或多项帧过大时抛异常。
 */
inline std::vector<uint8_t> EncodePlanReplies(const std::vector<ExecutorCommand> &plans,
                                             const std::vector<ExecutorReply> &replies, size_t rank = 0) {
    if (plans.empty() || replies.size() != plans.size()) throw std::invalid_argument("invalid batch results");
    if (replies.front().failedSample) return EncodeFailedSampleBatch(plans, replies, rank);
    if (plans.size() == 1) return EncodeReply(plans.front(), replies.front(), rank);
    std::vector<uint8_t> out;
    Put32(out, uint32_t(plans.size()));
    for (size_t i = 0; i < plans.size(); ++i) {
        if (replies[i].readyPages && i + 1 != plans.size())
            throw std::invalid_argument("KV pages before end of batch");
        const auto frame = replies[i].rejectedInput.empty() ? EncodeReply(plans[i], replies[i], rank) :
                                                               EncodeRejectedInput(plans[i], replies[i], rank);
        if (out.size() + 4 + frame.size() > kMaxPayload) throw std::invalid_argument("oversized batch reply");
        Put32(out, uint32_t(frame.size()));
        out.insert(out.end(), frame.begin(), frame.end());
    }
    return out;
}

/**
 * 按原计划逐项检查 UUID、代次、步号和已计算位置，拒绝缺失、重排和多余应答。
 * @param plans 原请求计划。
 * @param payload 单个 Worker 返回的完整消息体。
 * @param rank 源连接组内编号，单卡为零。
 * @param allowInputRejection 仅普通单卡批次允许拒绝个别未提交行。
 * @return 逐项回执。单项直接移动，避免复制可选诊断行。
 */
inline std::vector<ExecutorReply> DecodePlanReplies(const std::vector<ExecutorCommand> &plans,
                                                    const std::vector<uint8_t> &payload, size_t rank = 0,
                                                    bool allowInputRejection = false) {
    std::vector<ExecutorReply> replies;
    if (plans.size() == 1) {
        replies.push_back(DecodeReply(plans.front(), payload, rank));
        return replies;
    }
    BodyReader in(payload);
    if (plans.empty() || in.U32() != plans.size()) throw std::runtime_error("batch reply count mismatch");
    replies.reserve(plans.size());
    for (const auto &cmd : plans) {
        auto frame = in.ReplyFrame();
        const auto tag = Get32(frame, 0);
        const bool rejected = tag == kRejectedInput || tag == kMissingState;
        if (rejected && (rank || !allowInputRejection)) throw std::runtime_error("unexpected batch input rejection");
        auto reply = rejected ? DecodeRejectedInput(cmd, frame) : DecodeReply(cmd, frame, rank);
        if (reply.readyPages && replies.size() + 1 != plans.size())
            throw std::runtime_error("KV pages before end of batch");
        if (!replies.empty() && reply.vocab != replies.front().vocab)
            throw std::runtime_error("inconsistent batch vocabulary");
        replies.push_back(std::move(reply));
    }
    in.Finish();
    return replies;
}

/**
 * 核对同一计划行的非根卡进度，仅归并资源，不覆盖根卡输出。
 * @param result 根卡回执，依组内编号依次追加本地用量。
 * @param item 已按非根卡协议核实的本卡回执。
 * @param rank 连接所属的非零组内编号。缺卡、重复或进度冲突时抛出异常。
 */
inline void MergePlanProgress(ExecutorReply &result, const ExecutorReply &item, size_t rank) {
    if (!rank || result.rankUsage.size() != rank)
        throw std::runtime_error("out of order TP progress");
    if (item.vocab != result.vocab || item.computed != result.computed ||
        (result.verified && (!item.verified || item.verified->accepted != result.verified->accepted)) ||
        item.usage.pages != result.usage.pages || item.usage.slots != result.usage.slots)
        throw std::runtime_error("inconsistent TP batch progress at rank " + std::to_string(rank));
    result.nextDraftLimit = std::min(result.nextDraftLimit, item.nextDraftLimit);
    MergeReadyPages(result, item);
    result.rankUsage.push_back(item.usage);
}

inline std::vector<std::optional<ExecutorReply>> DecodeAheadReplies(
        const std::vector<ExecutorCommand> &plans, const std::vector<uint8_t> &payload, size_t rank);

/**
 * 通信线程独占一次批次事务的早到回执。完整解码后立即交接本卡进度，
 * 原始结果保留在通信线程，收齐后按 Rank 移入汇总，避免重复解析及复制诊断分数。
 * 普通批次每行必须执行，提前续算的空行表示本卡已确认跳过。
 */
template<class Row>
class RankBatchReplies {
    const std::vector<ExecutorCommand> &plans; ///< 借用本帧不可变计划，生命周期覆盖接收和汇总。
    size_t world;                              ///< 本事务固定的组内连接数量。
    size_t received{};                         ///< 已完成信封核对的卡数，末卡直接走整组解码。
    std::vector<std::vector<Row>> early;       ///< 仅多卡异步事务按需分配。空槽表示尚无可复用的解码结果。

public:
    RankBatchReplies(const std::vector<ExecutorCommand> &commands, size_t ranks) : plans(commands), world(ranks) {}

    /**
     * 在原帧所属连接的会话、指令序号及类型正确后处理单卡消息体。
     * @param rank 当前连接的卡号。
     * @param message 已经完整接收的帧。整批采样失败只能在全组校验。
     * @param sink 当前仍待完成的控制线程凭据，为空时沿用整组路径。
     */
    void Observe(size_t rank, const Message &message, WorkerReceipt *sink) {
        if (!sink || world < 2) return;
        if (rank >= world || received >= world || message.kind != Kind::ExecutorReply)
            throw std::runtime_error("unexpected worker batch progress");
        if (!early.empty() && !early[rank].empty())
            throw std::runtime_error("duplicate worker batch progress");
        if (++received == world || Get32(message.payload, 0) == kFailedSampleBatch) return;

        if (early.empty()) early.resize(world);
        auto &rows = early[rank];
        if constexpr (std::is_same_v<Row, ExecutorReply>)
            rows = DecodePlanReplies(plans, message.payload, rank);
        else
            rows = DecodeAheadReplies(plans, message.payload, rank);

        RankBatchProgress progress{rank};
        progress.rows.reserve(rows.size());
        for (size_t i = 0; i < rows.size(); ++i) {
            const auto &cmd = plans[i];
            const ExecutorReply *row = nullptr;
            if constexpr (std::is_same_v<Row, ExecutorReply>) row = &rows[i];
            else if (rows[i]) row = &*rows[i];
            if (row) progress.vocab = row->vocab;
            progress.rows.push_back({cmd.key, cmd.start, row ? row->computed : cmd.start,
                                     row ? row->usage : ResourceUsage{}, !row});
        }
        sink->PublishBatch(std::move(progress));
    }

    /**
     * 汇总时按卡号移出已解析行，只允许原事务取用。
     * @param commands 接收期间借用的同一份计划。
     * @param ranks 实际参与卡总数。
     * @param rank 按连接编号选取的卡号。
     * @return 该卡已解析的结果。空向量表示仍须解析该卡原帧。
     */
    std::vector<Row> Take(const std::vector<ExecutorCommand> &commands, size_t ranks, size_t rank) {
        if (&commands != &plans || world != ranks || (received && received != world))
            throw std::logic_error("foreign or incomplete worker progress");
        if (early.empty()) return {};
        return std::move(early.at(rank));
    }
};

/**
 * 汇总普通 TP 批次。通信线程已验证外层会话与序号，回执按连接索引存放，与就绪顺序无关。
 * @param plans 已下发的非空执行计划，各卡顺序相同。
 * @param messages 当前指令已收齐的控制帧，索引即组内编号。
 * @param world 提交时参与执行的 Worker 数量。
 * @param standalone 只在独立执行时允许单卡输入拒绝或全组一致的整批采样失败。
 * @param arrivals 仅复用本次多卡接收已核实的回执。
 * @return 仅发布根卡的采样结果。逻辑进度或页数不一致时整批失败，不发布部分结果。
 */
inline std::vector<ExecutorReply> DecodeGroupPlanReplies(const std::vector<ExecutorCommand> &plans,
                                                        const std::vector<Message> &messages, size_t world,
                                                        bool standalone = false,
                                                        RankBatchReplies<ExecutorReply> *arrivals = nullptr) {
    if (!world || messages.size() != world) throw std::runtime_error("incomplete TP batch replies");
    if (standalone && Get32(messages.front().payload, 0) == kFailedSampleBatch)
        return DecodeFailedSampleBatch(plans, messages);
    auto take = [&](size_t rank) {
        if (arrivals) {
            auto rows = arrivals->Take(plans, world, rank);
            if (!rows.empty()) return rows;
        }
        return DecodePlanReplies(plans, messages[rank].payload, rank, world == 1 && standalone);
    };
    auto results = take(0);
    if (world == 1) return results;

    for (auto &result : results) {
        result.rankUsage.reserve(world);
        result.rankUsage.push_back(result.usage);
    }
    for (size_t rank = 1; rank < world; ++rank) {
        const auto peer = take(rank);
        for (size_t i = 0; i < results.size(); ++i) {
            auto &result = results[i];
            const auto &item = peer[i];
            MergePlanProgress(result, item, rank);
        }
    }
    return results;
}

/** 识别公共批次中的单轮续算标记，不对其他指令的参数作推断。 */
inline bool IsAhead(const std::vector<uint8_t> &payload) {
    return payload.size() >= 8 && Get32(payload, 0) == uint32_t(ExecutorOp::ExecuteBatch) &&
           Get32(payload, 4) == kAheadBatch;
}

/** 检查当前提前批次的撤销通知。每个位置至多通知一次。 */
inline uint32_t ReadRevocation(const Message &message, uint64_t session, uint64_t sequence,
                               uint32_t count, uint32_t previous) {
    Validate(message, Kind::CancelAhead, session, sequence);
    const auto delta = Get32(message.payload, 0);
    if (message.payload.size() != 4 || !count || count > kMaxLocalRequests || !delta ||
        (delta >> count) || (delta & previous))
        throw std::runtime_error("invalid continuation revocation");
    return previous | delta;
}

/**
 * 按原始位置封装实际执行的紧凑批次。撤销位置也回显身份、起点和生成步。
 * @param plans 原始计划，最多 16 项。
 * @param skipped 执行前跳过的位置掩码。
 * @param replies 未跳过项按原顺序返回的真实结果。
 * @param rank 本卡组内编号，非根卡只回报本地进度和资源。
 * @return 完整的提前批次应答，拒绝多余或缺失的回执。
 */
inline std::vector<uint8_t> EncodeAheadReplies(const std::vector<ExecutorCommand> &plans, uint32_t skipped,
                                               const std::vector<ExecutorReply> &replies, size_t rank = 0) {
    ValidatePlans(plans);
    if (skipped >> plans.size()) throw std::runtime_error("invalid skipped positions");
    std::vector<uint8_t> out;
    Put32(out, kAheadBatch);
    Put32(out, uint32_t(plans.size()));
    Put32(out, skipped);
    size_t executed = 0;
    for (size_t i = 0; i < plans.size(); ++i) {
        const auto &cmd = plans[i];
        if (skipped & (1u << i)) {
            PutPlan(out, cmd);
        } else {
            const auto &reply = replies.at(executed++);
            if (reply.readyPages && executed != replies.size())
                throw std::runtime_error("KV pages before end of continuation");
            auto frame = EncodeReply(cmd, reply, rank);
            Put32(out, uint32_t(frame.size()));
            out.insert(out.end(), frame.begin(), frame.end());
        }
    }
    if (executed != replies.size() || out.size() > kMaxPayload)
        throw std::runtime_error("invalid continuation results");
    return out;
}

/**
 * 按提交顺序核对所有续算身份。空项仅表示 Worker 已跳过，控制线程仍须验证停止原因。
 * @param plans 已发送的续算计划。
 * @param payload 独立的第二帧应答。
 * @param rank 由本卡连接确定，非根卡只核对进度，不能传回采样值。
 * @return 与原计划一一对应的实际结果，帧损坏时抛异常。
 */
inline std::vector<std::optional<ExecutorReply>> DecodeAheadReplies(
        const std::vector<ExecutorCommand> &plans, const std::vector<uint8_t> &payload, size_t rank = 0) {
    BodyReader in(payload);
    if (plans.empty() || plans.size() > kMaxLocalRequests || in.U32() != kAheadBatch || in.U32() != plans.size())
        throw std::runtime_error("invalid continuation count");
    const auto skipped = in.U32();
    if (skipped >> plans.size()) throw std::runtime_error("invalid continuation mask");
    std::vector<std::optional<ExecutorReply>> replies(plans.size());
    bool receivedPages = false;
    uint32_t vocab = 0;
    for (size_t i = 0; i < plans.size(); ++i) {
        const auto &cmd = plans[i];
        if (skipped & (1u << i)) {
            const auto row = ReadPlan(in);
            if (!(row.key == cmd.key) || row.start != cmd.start || row.count != cmd.count ||
                row.phase != cmd.phase || row.step != cmd.step || row.trace != cmd.trace)
                throw std::runtime_error("skipped continuation identity mismatch");
        } else {
            if (receivedPages) throw std::runtime_error("KV pages before end of continuation");
            replies[i] = DecodeReply(cmd, in.ReplyFrame(), rank);
            if (vocab && vocab != replies[i]->vocab)
                throw std::runtime_error("inconsistent continuation vocabulary");
            vocab = replies[i]->vocab;
            receivedPages = replies[i]->readyPages.has_value();
        }
    }
    in.Finish();
    return replies;
}

/**
 * 按原始行号合并提前续算结果。收到全部回执后才能发布，空行必须在所有卡上同时跳过。
 * @param plans 实际下发的续算计划，顺序在整个窗口内不变。
 * @param messages 已按指令号核实的逐卡回执，以连接编号为下标。
 * @param world 该副本的参与卡数，至少一张卡。
 * @param arrivals 本次提前续算已核实的逐卡回执，不能混用首帧记录。
 * @return 含逐卡用量和根卡输出的原始行数组，缺失、掩码分歧或进度差异均抛异常。
 */
inline std::vector<std::optional<ExecutorReply>> DecodeGroupAheadReplies(
        const std::vector<ExecutorCommand> &plans, const std::vector<Message> &messages, size_t world,
        RankBatchReplies<std::optional<ExecutorReply>> *arrivals = nullptr) {
    if (!world || messages.size() != world) throw std::runtime_error("incomplete TP continuation replies");
    auto take = [&](size_t rank) {
        if (arrivals) {
            auto rows = arrivals->Take(plans, world, rank);
            if (!rows.empty()) return rows;
        }
        return DecodeAheadReplies(plans, messages[rank].payload, rank);
    };
    auto results = take(0);
    if (world == 1) return results;

    for (auto &result : results) {
        if (!result) continue;
        result->rankUsage.reserve(world);
        result->rankUsage.push_back(result->usage);
    }
    for (size_t rank = 1; rank < world; ++rank) {
        const auto peer = take(rank);
        for (size_t i = 0; i < results.size(); ++i) {
            if (bool(peer[i]) != bool(results[i])) throw std::runtime_error("inconsistent TP continuation mask");
            if (results[i]) MergePlanProgress(*results[i], *peer[i], rank);
        }
    }
    return results;
}
}

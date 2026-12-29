#pragma once

#include "distributed/process_group.h"
#include "distributed/qwen3_limits.h"
#include "executor_protocol.h"

namespace weaveinfer::distributed::protocol {

// 兼容加载回执尾部追加版本和本卡完整词表长度，位于可选专家配置之后。
inline constexpr uint32_t kMoeRoundDeviceV1 = 0x31445045; // EPD1
inline constexpr uint32_t kMoeRoundDeviceV2 = 0x32445045; // EPD2，允许随结果返回分页与图状态。
inline constexpr uint32_t kMoeWithState = 2; // 轮次标志的低位仍为 Graph。
inline constexpr uint32_t kMoeStateTag = 0x31535045; // EPS1
inline constexpr size_t kMoeStateTail = 12; // 结果字节数、完整状态字节数、标记。

/** 各卡完整词表必须相同。超出设备采样范围但旧帧可容纳的词表保留主机兼容路径。 */
inline uint32_t ConfirmMoeSampling(const std::vector<uint8_t> &bytes, size_t offset, uint32_t expected) {
    if (offset > bytes.size() || bytes.size() - offset != 8 ||
        (Get32(bytes, offset) != kMoeRoundDeviceV1 && Get32(bytes, offset) != kMoeRoundDeviceV2))
        throw std::runtime_error("missing MoE sampling capability");
    const auto vocab = Get32(bytes, offset + 4);
    if (!vocab || vocab > (kMaxPayload - 20) / 4 || (expected && expected != vocab))
        throw std::runtime_error("invalid MoE sampling vocabulary");
    return vocab;
}

// 次高位声明设备采样扩展。旧 Worker 将未知动作视为协议错误，不能静默改走主机采样。
inline constexpr uint32_t kMoeStepSample = 0x40000000u;

/**
 * 验证一张卡的联合轮次动作。普通设备续算只带步号，教师强制输入必须显式声明。
 * @param step 反序列化后、补入设备槽对应历史 ID 之前的动作。
 * @param graph 整组的图回放选择，禁止夹带首次 Prefill。
 */
inline void ValidateMoeStep(const QwenMoeStep &step, bool graph) {
    const bool begin = step.action == QwenMoeAction::Begin;
    const bool decode = step.action == QwenMoeAction::Decode;
    const bool prepared = step.action == QwenMoeAction::Prepared;
    if (step.uuid != RequestId{}) CheckMoeIdentityField(step);
    if (step.sampleStep) {
        if (step.uuid == RequestId{} || (!begin && !decode) || begin != (step.sampleStep == 1) ||
            step.sampleStep > kQwen3MaxContextTokens || (begin && step.forced) ||
            !step.sampling.Valid() || (decode && !step.sampling.IsDefault()))
            throw std::invalid_argument("invalid MoE device sampling step");
    } else if (step.forced || step.trace || !step.sampling.IsDefault()) {
        throw std::invalid_argument("unexpected MoE sampling fields");
    }

    const size_t decodeCount = step.sampleStep && !step.forced ? 0 : 1;
    if (uint32_t(step.action) > 5 || step.tokenIds.size() > kQwen3MaxPromptTokens ||
        (begin && (graph || step.tokenIds.empty() || !step.capacity || step.capacity > kQwen3MaxContextTokens ||
                   step.tokenIds.size() > step.capacity || step.positionBegin > 1048576 ||
                   step.capacity - 1 > 1048576 - step.positionBegin)) ||
        (decode && step.tokenIds.size() != decodeCount) || (!begin && !decode && !prepared && !step.tokenIds.empty()) ||
        (!begin && (step.capacity || step.positionBegin)) ||
        (prepared && (graph || step.tokenIds.empty() || !step.transferKey || step.notifyPath.empty() ||
                      step.notifyPath.size() > 107)) || (!prepared && (step.transferKey || !step.notifyPath.empty())))
        throw std::invalid_argument("invalid joint MoE rank operation");
}

/** 追加设备采样步、诊断位及首步的固定参数。旧动作完全沿用原布局。 */
inline void PutMoeSampling(std::vector<uint8_t> &out, const QwenMoeStep &step) {
    if (!step.sampleStep) return;
    Put32(out, step.sampleStep);
    Put32(out, uint32_t(step.trace) | (uint32_t(step.forced) << 1));
    if (step.action == QwenMoeAction::Begin) {
        PutSamplingValues(out, step.sampling);
        PutSamplingDouble(out, step.sampling.repeatPenalty);
    }
}

/** 读取带设备标记的固定长度扩展，不得吞掉下一卡的数据。动作组合另由双方统一校验。 */
inline void ReadMoeSampling(const std::vector<uint8_t> &bytes, size_t &offset, QwenMoeStep &step) {
    const size_t size = step.action == QwenMoeAction::Begin ? 40 : 8;
    if (offset > bytes.size() || size > bytes.size() - offset)
        throw std::runtime_error("truncated MoE sampling fields");
    const std::vector<uint8_t> fields(bytes.begin() + offset, bytes.begin() + offset + size);
    BodyReader reader(fields);
    step.sampleStep = reader.U32();
    const auto flags = reader.U32();
    if (!step.sampleStep || flags > 3) throw std::runtime_error("invalid MoE sampling flags");
    step.trace = flags & 1;
    step.forced = flags & 2;
    if (step.action == QwenMoeAction::Begin)
        step.sampling = {ReadSamplingDouble(reader), reader.U32(), ReadSamplingDouble(reader),
                         reader.U32(), ReadSamplingDouble(reader)};
    reader.Finish();
    offset += size;
}

/** 编码单卡结果，常规生成只传分数行长度零、步号、词表宽度、Token 及 UUID。 */
inline std::vector<uint8_t> EncodeMoeResult(const QwenMoeStep &step, const QwenMoeResult &result) {
    std::vector<uint8_t> out;
    Put32(out, result.logits.size());
    for (float value : result.logits) {
        uint32_t bits;
        std::memcpy(&bits, &value, sizeof(bits));
        Put32(out, bits);
    }
    if (step.sampleStep) {
        Put32(out, step.sampleStep);
        Put32(out, result.vocab);
        Put32(out, result.token.value());
    }
    if (step.uuid != RequestId{}) out.insert(out.end(), step.uuid.begin(), step.uuid.end());
    return out;
}

/**
 * 对照下发动作验证结果。普通生成禁止回传整行，诊断和兼容计算必须返回完整有限的 FP32 行。
 * @param step 本卡原始动作，包含请求身份和采样步号。
 * @param bytes 当前轮次对应的 Worker 应答体。
 * @return 验证过的本卡结果，错位或长度异常时直接抛出。
 */
inline QwenMoeResult DecodeMoeResult(const QwenMoeStep &step, const std::vector<uint8_t> &bytes) {
    const bool active = step.action == QwenMoeAction::Begin || step.action == QwenMoeAction::Decode ||
                        step.action == QwenMoeAction::Prepared;
    const auto count = Get32(bytes, 0);
    const size_t suffix = step.uuid == RequestId{} ? 0 : step.uuid.size();
    const size_t header = step.sampleStep ? 16 : 4;
    if (bool(count) != (active && (!step.sampleStep || step.trace)) ||
        count > (kMaxPayload - header - suffix) / 4 || bytes.size() != header + 4ULL * count + suffix)
        throw std::runtime_error("invalid MoE logits response");
    if (suffix && !std::equal(step.uuid.begin(), step.uuid.end(), bytes.end() - suffix))
        throw std::runtime_error("MoE worker reply UUID mismatch");

    QwenMoeResult result;
    result.vocab = count;
    if (step.sampleStep) {
        const size_t offset = 4 + count * 4;
        result.vocab = Get32(bytes, offset + 4);
        result.token = Get32(bytes, offset + 8);
        if (Get32(bytes, offset) != step.sampleStep || result.vocab > 250000 ||
            *result.token >= result.vocab || (count && count != result.vocab))
            throw std::runtime_error("invalid MoE device sample reply");
    }
    result.logits.resize(count);
    for (size_t i = 0; i < count; ++i) {
        const uint32_t bits = Get32(bytes, 4 + i * 4);
        std::memcpy(&result.logits[i], &bits, sizeof(bits));
        if (!std::isfinite(result.logits[i])) throw std::runtime_error("nonfinite joint MoE logits");
    }
    return result;
}

/**
 * 将同一动作完成后的本卡状态附在原生成结果之后。两者合计超出控制帧时仅附长度证明，
 * 由协调器在下轮开始前查询已完成的状态，不得重发前向指令或截断前缀目录。
 * @param row 本卡旧格式的完整结果帧，原地追加。
 * @param state 本卡只读状态查询的完整编码。
 */
inline void AppendMoeState(std::vector<uint8_t> &row, const std::vector<uint8_t> &state) {
    if (row.size() < 4 || row.size() > kMaxPayload - kMoeStateTail ||
        state.size() < 184 || state.size() > kMaxPayload)
        throw std::runtime_error("invalid MoE state or result length");

    const size_t length = row.size();
    if (length + state.size() + kMoeStateTail <= kMaxPayload)
        row.insert(row.end(), state.begin(), state.end());
    Put32(row, uint32_t(length));
    Put32(row, uint32_t(state.size()));
    Put32(row, kMoeStateTag);
}

/**
 * 拆出逐卡状态，原结果继续由带 UUID 和步号的采样协议核实。
 * @param row 本次轮次的完整应答，成功后只保留原结果。
 * @param state 接收状态的完整字节，只有确实超帧时才为空。
 * @return 声明的状态长度，超帧后须和补查结果一致。缺失、截断或非法退回时抛出。
 */
inline uint32_t TakeMoeState(std::vector<uint8_t> &row, std::vector<uint8_t> &state) {
    if (row.size() < kMoeStateTail + 4 || row.size() > kMaxPayload ||
        Get32(row, row.size() - 4) != kMoeStateTag)
        throw std::runtime_error("missing MoE state trailer");
    const auto tail = row.size() - kMoeStateTail;
    const auto length = Get32(row, tail);
    const auto expected = Get32(row, tail + 4);
    if (length < 4 || length > tail || expected < 184 || expected > kMaxPayload)
        throw std::runtime_error("invalid MoE state boundary");
    const bool fits = expected <= kMaxPayload - kMoeStateTail - length;
    if (tail - length != (fits ? expected : 0u))
        throw std::runtime_error("truncated or unexpected MoE state");
    state.assign(row.begin() + length, row.begin() + tail);
    row.resize(length);
    return expected;
}

/**
 * 核对普通生成的动作和本卡实际 KV 游标，避免旧状态或相邻卡的进度被当成本轮结果。
 * @param step 该卡本轮操作。P/D 继续使用独立协议。
 * @param before 上一轮已确认的本卡状态，首次生成使用空状态。
 * @param after 本轮按连接核实的完整状态。
 */
inline void CheckMoeProgress(const QwenMoeStep &step, const Qwen3RequestInfo &before,
                             const Qwen3RequestInfo &after) {
    const bool begin = step.action == QwenMoeAction::Begin;
    const bool decode = step.action == QwenMoeAction::Decode;
    if (after.active != (begin || decode) ||
        (begin && (before.active || after.tokens != step.tokenIds.size() ||
                   after.capacity != step.capacity || after.positionBegin != step.positionBegin)) ||
        (decode && (!before.active || after.tokens != uint64_t(before.tokens) + 1 ||
                    after.capacity != before.capacity || after.positionBegin != before.positionBegin)) ||
        (step.action == QwenMoeAction::Idle && before.active))
        throw std::runtime_error("MoE round state disagrees with request progress");
}
} // namespace weaveinfer::distributed::protocol

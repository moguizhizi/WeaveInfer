#include "distributed/moe_round_protocol.h"
#include "distributed/process_group.h"
#include "distributed/qwen3_shard_loader.h"
#include "distributed/weight_validation.h"
#include <algorithm>
#include <iostream>

using namespace weaveinfer::distributed;

namespace {
/**
 * 使用两卡真实分片索引和协调器协议检查加载确认。只改最后一张卡的回执，不能让组内交集掩盖错误。
 * @param directory 合成 safetensors 权重所在的目录。
 * @param type 正式入口的模型类型。
 * @param mode 原始帧或一种故障。全组已加载时拒绝必须触发且仅触发一次卸载。
 */
void CheckLoad(const std::string &directory, const std::string &type, const std::string &mode) {
    if (type != "qwen3" && type != "qwen2_moe") throw std::invalid_argument("unknown model");
    const bool moe = type == "qwen2_moe";
    ExecutorCommand cmd{ExecutorOp::LoadModel};
    cmd.modelType = type;
    cmd.modelDir = directory;
    cmd.requestSlots = 2;
    cmd.prefillLimit = 16;
    std::vector<protocol::Message> messages;
    std::string expected;

    for (int rank = 0; rank < 2; ++rank) {
        Qwen3ShardLoader reader(directory, rank, 2, moe ? ShardModel::Qwen2MoeTP : ShardModel::DenseQwen3);
        const auto &plan = reader.Plan();
        ExecutorReply reply{uint32_t(plan.vocabSize)};
        reply.enabled = {"text", "greedy", "gpu_sampling", "random_sampling", "chunked_prefill", "preempt_release"};
        if (moe) reply.enabled.push_back("moe");
        reply.kvPages = 18 - rank;
        reply.prefill = PrefillLimits{};
        auto &pools = reply.rankKVPools.emplace_back();
        for (uint32_t i = 0; i < plan.layerCount; ++i)
            pools.push_back({i, reply.kvPages, reply.kvPages, 128, 128});
        for (const auto &tensor : plan.tensors)
            reply.weights.insert(reply.weights.end(), tensor.slices.begin(), tensor.slices.end());

        if (rank && mode != "valid") {
            if (mode == "weight") {
                const auto found = std::find_if(reply.weights.begin(), reply.weights.end(), [moe](const auto &w) {
                    return w.source.find(moe ? ".mlp.experts." : ".self_attn.q_proj.") != std::string::npos;
                });
                if (found == reply.weights.end()) throw std::logic_error("missing projection");
                ++found->rowEnd;
                expected = "TP weight mismatch";
            } else if (mode == "pool") {
                ++pools.back().keys;
                expected = "scheduled TP pool mismatch";
            } else if (mode == "identity") {
                ++reply.vocab;
                expected = "scheduled TP model mismatch";
            } else if (mode == "feature") {
                if (moe) reply.enabled.pop_back();
                else reply.enabled.push_back("moe");
                expected = "inconsistent scheduled TP capabilities";
            } else {
                throw std::invalid_argument("unknown fault");
            }
        }
        messages.push_back({protocol::Kind::ExecutorReply, 1, 1, protocol::EncodeReply(cmd, reply)});
    }

    unsigned unloads = 0;
    try {
        const auto reply = ConfirmWeightLoad(cmd, {3, 2}, messages, [&] { ++unloads; });
        if (unloads || !expected.empty() || reply.kvPages != 17 || reply.rankFeatures.size() != 2 ||
            reply.rankKVPools.size() != 2 || reply.rankKVPages.at(0) != 18 || reply.rankKVPages.at(1) != 17)
            throw std::logic_error("unexpected confirmation");
    } catch (const std::runtime_error &e) {
        if (unloads != 1 || expected.empty() || std::string(e.what()).find("rank=1 gpu=2 " + expected) == std::string::npos)
            throw;
        std::cerr << e.what() << '\n';
    }
}
/**
 * 在主机上复用 EP 设备采样动作和应答编码。每次只注入一种错误。
 * @param mode 检查首步、设备续算、诊断输入或指定的坏帧。
 */
void CheckDeviceRound(const std::string &mode) {
    if (mode == "ep_gpu_load" || mode == "ep_gpu_vocab") {
        std::vector<uint8_t> load(20);
        protocol::Put32(load, protocol::kMoeRoundDeviceV1);
        protocol::Put32(load, 151936);
        const auto vocab = protocol::ConfirmMoeSampling(load, 20, 0);
        if (vocab != 151936) throw std::logic_error("incorrect loaded vocabulary");
        if (mode == "ep_gpu_load") return;
        try {
            protocol::ConfirmMoeSampling(load, 20, vocab - 1);
        } catch (const std::runtime_error &) {
            return;
        }
        throw std::logic_error("accepted mismatched EP vocabularies");
    }

    QwenMoeStep step;
    step.action = QwenMoeAction::Begin;
    step.uuid = ParseRequestUuid("1234567812344abc80121234567890ab");
    step.capacity = 9;
    step.tokenIds = {2, 3};
    step.sampleStep = 1;
    step.sampling = {0.8, 8, 0.75, 471, 1.2};
    protocol::ValidateMoeStep(step, false);
    std::vector<uint8_t> fields;
    protocol::PutMoeSampling(fields, step);
    auto received = step;
    received.sampling = {};
    received.sampleStep = 0;
    size_t offset = 0;
    protocol::ReadMoeSampling(fields, offset, received);
    const auto &s = received.sampling;
    if (offset != fields.size() || received.sampleStep != 1 || s.temperature != 0.8 || s.topK != 8 ||
        s.topP != 0.75 || s.seed != 471 || s.repeatPenalty != 1.2)
        throw std::logic_error("incomplete MoE sampling parameters");
    if (mode == "ep_gpu_begin") return;

    step.action = QwenMoeAction::Decode;
    step.capacity = 0;
    step.tokenIds.clear();
    step.sampleStep = 2;
    step.sampling = {};
    if (mode == "ep_gpu_forced") {
        step.forced = true;
        step.trace = true;
        step.tokenIds = {1};
    }
    protocol::ValidateMoeStep(step, true);
    QwenMoeResult result;
    result.vocab = 3;
    result.token = 0;
    if (step.trace) result.logits = {1.0f, 0.0f, -1.0f};
    auto reply = protocol::EncodeMoeResult(step, result);
    if (mode == "ep_gpu_slot" || mode == "ep_gpu_forced") {
        auto row = protocol::DecodeMoeResult(step, reply);
        if (row.token != result.token || row.vocab != result.vocab || row.logits != result.logits ||
            reply.size() != 32 + result.logits.size() * 4)
            throw std::logic_error("incorrect MoE device sample");
        return;
    }

    try {
        if (mode == "ep_gpu_host_input") {
            step.tokenIds = {1};
            protocol::ValidateMoeStep(step, true);
        } else if (mode == "ep_gpu_truncated") {
            fields.pop_back();
            received.action = QwenMoeAction::Begin;
            offset = 0;
            protocol::ReadMoeSampling(fields, offset, received);
        } else {
            if (mode == "ep_gpu_late") ++step.sampleStep;
            else if (mode == "ep_gpu_token") reply[12] = 3;
            else if (mode == "ep_gpu_missing_trace") step.trace = true;
            else if (mode == "ep_gpu_wrong_id") reply.back() ^= 1;
            else throw std::logic_error("unknown MoE sample case");
            protocol::DecodeMoeResult(step, reply);
        }
    } catch (const std::invalid_argument &) {
        if (mode != "ep_gpu_host_input") throw;
        return;
    } catch (const std::runtime_error &) {
        if (mode == "ep_gpu_host_input") throw;
        return;
    }
    throw std::logic_error("accepted bad MoE sampling frame");
}

/**
 * 核对联合轮次状态与结果的拆分边界，或向动作校验注入一项无效的本卡进度。
 * @param mode 每次进程只检查一个协议或状态用例，失败抛出异常交给主入口。
 */
void CheckRoundState(const std::string &mode) {
    QwenMoeStep step;
    step.uuid = ParseRequestUuid("1234567812344abc80121234567890ab");
    step.action = QwenMoeAction::Decode;
    step.sampleStep = 2;
    Qwen3RequestInfo before{true, 3, 5, 7}, after{true, 4, 5, 7};
    if (mode == "ep_state_stale" || mode == "ep_state_end" || mode == "ep_state_capacity") {
        if (mode == "ep_state_stale") --after.tokens;
        if (mode == "ep_state_end") {
            step.action = QwenMoeAction::End;
            step.sampleStep = 0;
        }
        if (mode == "ep_state_capacity") ++after.capacity;
        try {
            protocol::CheckMoeProgress(step, before, after);
        } catch (const std::runtime_error &) {
            return;
        }
        throw std::logic_error("accepted wrong MoE cursor");
    }

    std::vector<uint8_t> capability;
    protocol::Put32(capability, protocol::kMoeRoundDeviceV2);
    protocol::Put32(capability, 13);
    QwenMoeResult result;
    result.vocab = protocol::ConfirmMoeSampling(capability, 0, 13);
    result.token = 0;
    auto row = protocol::EncodeMoeResult(step, result);
    const auto limit = protocol::kMaxPayload - protocol::kMoeStateTail - row.size();
    const bool split = mode == "ep_state_split";
    const bool exact = mode == "ep_state_limit";
    std::vector<uint8_t> state(split || exact ? limit + size_t(split) : 256, 0x5a);
    protocol::AppendMoeState(row, state);
    if (row.size() > protocol::kMaxPayload || (exact && row.size() != protocol::kMaxPayload))
        throw std::logic_error("incorrect MoE frame limit");
    std::vector<uint8_t> extracted;
    if (mode == "ep_state_short" || mode == "ep_state_omitted") {
        if (mode == "ep_state_short") row.pop_back();
        else row.erase(row.end() - protocol::kMoeStateTail - state.size(), row.end() - protocol::kMoeStateTail);
        try {
            protocol::TakeMoeState(row, extracted);
        } catch (const std::runtime_error &) {
            return;
        }
        throw std::logic_error("accepted incomplete state");
    }
    if (!split && !exact && mode != "ep_state_inline") throw std::invalid_argument("unknown MoE state case");
    if (protocol::TakeMoeState(row, extracted) != state.size() ||
        (split ? !extracted.empty() : extracted != state) ||
        protocol::DecodeMoeResult(step, row).token != result.token)
        throw std::logic_error("incorrect MoE state split");
    protocol::CheckMoeProgress(step, before, after);
}

/**
 * 使用正式联合轮次的请求绑定检查，验证无标识旧帧、合法连续动作及跨请求误用。
 * @param mode 只执行一个独立主机用例，意外接受或拒绝均以非零状态退出。
 */
void CheckRound(const std::string &mode) {
    if (mode.rfind("ep_gpu_", 0) == 0) return CheckDeviceRound(mode);
    if (mode.rfind("ep_state_", 0) == 0) return CheckRoundState(mode);
    const auto a = ParseRequestUuid("1234567812344abc80121234567890ab");
    const auto b = ParseRequestUuid("1234567812344abc80121234567890ac");
    QwenMoeStep step;
    step.action = QwenMoeAction::Begin;
    if (mode == "ep_legacy") {
        if (NextMoeIdentity({}, step) != RequestId{}) throw std::logic_error("legacy UUID");
        return;
    }
    step.uuid = a;
    const auto key = NextMoeIdentity({}, step);
    if (key != a) throw std::logic_error("missing bound request");
    step.action = QwenMoeAction::Decode;
    if (mode == "ep_reuse") {
        if (NextMoeIdentity(key, step) != a) throw std::logic_error("lost request during decode");
        step.action = QwenMoeAction::End;
        const auto released = NextMoeIdentity(key, step);
        step.action = QwenMoeAction::Begin;
        step.uuid = b;
        if (released != RequestId{} || NextMoeIdentity(released, step) != b)
            throw std::logic_error("incorrect release and reuse");
        return;
    }
    if (mode == "ep_missing") step.uuid = {};
    else if (mode == "ep_swap") step.uuid = b;
    else if (mode == "ep_end") {
        step.uuid = b;
        step.action = QwenMoeAction::End;
    } else throw std::invalid_argument("unknown EP identity case");

    try {
        NextMoeIdentity(key, step);
    } catch (const std::invalid_argument &) {
        return;
    }
    throw std::logic_error("accepted mismatched EP identity");
}
} // namespace

int main(int argc, char **argv) {
    try {
        if (argc != 4) throw std::invalid_argument("expected directory, model and fault");
        if (std::string(argv[2]) == "qwen2_moe" && std::string(argv[3]).rfind("ep_", 0) == 0)
            CheckRound(argv[3]);
        else
            CheckLoad(argv[1], argv[2], argv[3]);
        std::cout << "PASS " << argv[3] << '\n';
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}

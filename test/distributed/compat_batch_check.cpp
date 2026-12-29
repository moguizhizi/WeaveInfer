#include "distributed/executor_protocol.h"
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
 * 使用正式联合轮次的请求绑定检查，验证无标识旧帧、合法连续动作及跨请求误用。
 * @param mode 只执行一个独立主机用例，意外接受或拒绝均以非零状态退出。
 */
void CheckRound(const std::string &mode) {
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

#include "distributed/executor_protocol.h"
#include "distributed/qwen35_moe_shard_loader.h"
#include "distributed/weight_validation.h"

#include <algorithm>
#include <iostream>

using namespace weaveinfer::distributed;

namespace {
/** 通过真实消息编解码和协调器校验，检查错误诊断以及每次拒绝恰好只发起一次卸载。 */
void Check(const std::string &directory, const std::string &mode) {
    ExecutorCommand cmd{ExecutorOp::LoadModel};
    cmd.modelType = "qwen3_5_moe";
    cmd.modelDir = directory;
    cmd.prefillLimit = 2;
    cmd.requestSlots = 2;
    Qwen35MoeShardLoader loader(directory, 0, 1);
    ExecutorReply reply{loader.Plan().vocab};
    reply.enabled = {"text", "greedy", "chunked_prefill", "preempt_release", "gpu_sampling"};
    reply.kvPages = 16;
    if (mode == "valid") reply.rankKVPools = {{{1, 16, 16}}};
    reply.prefill = PrefillLimits{};
    reply.weights = loader.WeightReport();
    const auto first = std::find_if(reply.weights.begin(), reply.weights.end(), [](const auto &slice) {
        return slice.source.find(".mlp.experts.") != std::string::npos;
    });
    if (first == reply.weights.end()) throw std::runtime_error("missing expert receipt");

    std::string expected;
    if (mode == "range" || mode == "column" || mode == "source") {
        if (mode == "range") --first->rowEnd;
        if (mode == "column") ++first->columnEnd;
        if (mode == "source") first->source += ".x";
        expected = "MoE weight expected=";
    } else if (mode == "missing") {
        reply.weights.pop_back();
        expected = "missing MoE weight";
    } else if (mode == "duplicate") {
        auto extra = *first;
        reply.weights.push_back(std::move(extra));
        expected = "unexpected MoE weight";
    } else if (mode == "vocabulary") {
        reply.vocab += 1;
        expected = "MoE vocabulary expected=";
    } else if (mode == "capacity") {
        reply.kvPages = 33;
        expected = "invalid MoE cache";
    } else if (mode == "prefill") {
        reply.prefill.reset();
        expected = "invalid MoE cache";
    } else if (mode != "valid") {
        throw std::invalid_argument("unknown case");
    }

    auto frame = protocol::EncodeReply(cmd, reply);
    const std::vector<protocol::Message> messages{{protocol::Kind::ExecutorReply, 1, 1, std::move(frame)}};
    unsigned unloads = 0;
    try {
        auto result = ConfirmWeightLoad(cmd, {3}, messages, [&] { ++unloads; });
        if (!expected.empty() || unloads || result.vocab != reply.vocab || result.kvPages != 16 ||
            result.rankFeatures.size() != 1 || result.weights.size() != reply.weights.size() ||
            result.rankKVPools.size() != 1 || !ValidKVPoolReport(result.rankKVPools.front(), 16))
            throw std::logic_error("unexpected successful MoE confirmation");
        for (const auto &s : result.weights)
            std::cout << s.source << " " << s.rowBegin << " " << s.rowEnd << " "
                      << s.columnBegin << " " << s.columnEnd << "\n";
    } catch (const std::runtime_error &e) {
        const std::string reason = e.what();
        if (expected.empty() || unloads != 1 || reason.find("rank=0 gpu=3 " + expected) == std::string::npos)
            throw;
        std::cerr << reason << "\n";
        std::cout << "REJECTED " << mode << " " << unloads << "\n";
    }
}

/**
 * 通过真实加载回执协议核验 EP 组归属。不同卡可用页数不同，部分预热失败不能掩盖其他卡的坏回执。
 * @param directory 本轮合成的单一模型目录。
 * @param mode 损坏类型或 valid，故障注入只作用于最后一个 Rank。
 * @param world 专家并行组大小，设备号按降序绑定以区分物理卡和组内编号。
 */
void CheckExpertGroup(const std::string &directory, const std::string &mode, int world) {
    if (world < 2 || world > 8) throw std::invalid_argument("test EP size");
    ExecutorCommand cmd{ExecutorOp::LoadModel};
    cmd.modelType = "qwen3_5_moe";
    cmd.modelDir = directory;
    cmd.prefillLimit = 2;
    cmd.requestSlots = 2;
    const bool shortage = mode == "shortage" || mode == "both" || mode == "pool_partial";
    const bool detailed = mode == "valid" || mode.rfind("pool_", 0) == 0;
    std::vector<int> devices;
    std::vector<protocol::Message> messages;
    std::vector<uint64_t> pages;
    std::string expected;
    for (int rank = 0; rank < world; ++rank) {
        Qwen35MoeShardLoader loader(directory, rank, world);
        ExecutorReply reply{loader.Plan().vocab};
        reply.enabled = {"text", "greedy", "chunked_prefill", "preempt_release", "gpu_sampling", "expert_parallel"};
        reply.kvPages = 16 + world - rank;
        reply.prefill = PrefillLimits{};
        reply.weights = loader.WeightReport();
        devices.push_back(world - rank);
        pages.push_back(reply.kvPages);
        if (detailed) reply.rankKVPools = {{{1, reply.kvPages, reply.kvPages + 1}}};
        if (rank + 1 == world && mode != "valid" && mode != "shortage") {
            expected = "MoE weight expected=";
            if (mode == "pool_absent") {
                reply.rankKVPools.clear();
                expected = "incomplete TP KV pool reports";
            } else if (mode == "pool_linear" || mode == "pool_partial") {
                reply.rankKVPools.front().front().layer = 0;
                expected = "invalid MoE KV layer=0";
            } else if (mode == "pool_extra") {
                reply.rankKVPools.front().push_back({2, 20, 20});
                expected = "unexpected MoE KV pool count";
            } else if (mode == "pool_k" || mode == "pool_v") {
                auto &pair = reply.rankKVPools.front().front();
                pair.keys = mode == "pool_k" ? 33 : reply.kvPages;
                pair.values = mode == "pool_v" ? 33 : reply.kvPages;
                expected = "oversized MoE KV pool";
            } else if (mode == "capability") {
                reply.enabled.pop_back();
                expected = "inconsistent MoE expert parallel capability";
            } else if (mode == "foreign" || mode == "both") {
                reply.weights = Qwen35MoeShardLoader(directory, 0, world).WeightReport();
            } else if (mode == "copy") {
                ++reply.weights.front().columnEnd;
            } else if (mode == "missing") {
                reply.weights.pop_back();
                expected = "missing MoE weight";
            } else if (mode == "expert") {
                auto it = std::find_if(reply.weights.begin(), reply.weights.end(), [](const auto &s) {
                    return s.source.find(".mlp.experts.") != std::string::npos;
                });
                if (it == reply.weights.end()) throw std::logic_error("missing test expert");
                ++it->rowEnd;
            } else throw std::invalid_argument("unknown EP test");
        }
        auto frame = !rank && shortage ? protocol::EncodeWarmupCapacity(cmd, "warmup", false) :
                                         protocol::EncodeReply(cmd, reply);
        messages.push_back({protocol::Kind::ExecutorReply, 1, 1, std::move(frame)});
    }

    unsigned unloads = 0;
    try {
        const auto result = ConfirmWeightLoad(cmd, devices, messages, [&] { ++unloads; });
        if (mode != "valid" || unloads || result.rankKVPages != pages || result.kvPages != 17 ||
            result.rankFeatures.size() != devices.size() || result.rankKVPools.size() != devices.size())
            throw std::logic_error("unexpected EP result");
        for (int rank = 0; rank < world; ++rank) {
            const auto &local = result.rankKVPools.at(rank);
            if (local.size() != 1 || local.front().layer != 1 || local.front().keys != pages[rank] ||
                local.front().values != pages[rank] + 1)
                throw std::logic_error("wrong per-owner KV limits");
            const auto reply = protocol::DecodeReply(cmd, messages[rank].payload);
            for (const auto &s : reply.weights)
                std::cout << rank << " " << s.source << " " << s.rowBegin << " " << s.rowEnd << " "
                          << s.columnBegin << " " << s.columnEnd << "\n";
        }
    } catch (const WarmupCapacityError &e) {
        if (mode != "shortage" || unloads || e.slotsOnly ||
            e.what() != "rank=0 gpu=" + std::to_string(world) + " warmup") throw;
        std::cout << "CAPACITY 0\n";
    } catch (const std::runtime_error &e) {
        const auto where = "rank=" + std::to_string(world - 1) + " gpu=1 ";
        if (expected.empty() || unloads != unsigned(!shortage) ||
            std::string(e.what()).find(where + expected) == std::string::npos) throw;
        std::cerr << e.what() << "\n";
        std::cout << "REJECTED " << mode << " " << unloads << "\n";
    }
}
} // namespace

int main(int argc, char **argv) {
    try {
        if (argc == 4) CheckExpertGroup(argv[1], argv[2], std::stoi(argv[3]));
        else if (argc == 3) Check(argv[1], argv[2]);
        else throw std::invalid_argument("expected model directory, mode and optional EP size");
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << "\n";
        return 1;
    }
}

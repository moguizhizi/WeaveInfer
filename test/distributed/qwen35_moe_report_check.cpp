#include "distributed/executor_protocol.h"
#include "distributed/process_generation.h"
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
    if (mode.rfind("mtp_", 0) == 0 || mode == "split_mtp") cmd.mtp = 7;
    if (mode == "mtp_prefix") cmd.prefix = PrefixOptions{128, 0};
    if (mode == "mtp_bad_shape" || mode == "mtp_no_gate" || mode == "mtp_conflict") {
        const std::string expected = mode == "mtp_conflict" ? "conflicting MoE parameter: mtp_num_hidden_layers" :
            mode == "mtp_no_gate" ? "missing MoE tensor: mtp.layers.0.mlp.gate.weight" :
                                    "unexpected MoE shape: mtp.fc.weight";
        try {
            Qwen35MoeShardLoader invalid(directory, 0, 1, cmd.mtp);
        } catch (const std::runtime_error &error) {
            if (std::string(error.what()).find(expected) == std::string::npos) throw;
            std::cout << "REJECTED " << mode << " 0\n";
            return;
        }
        throw std::logic_error("malformed prediction weights accepted");
    }
    Qwen35MoeShardLoader loader(directory, 0, 1, cmd.mtp);
    ExecutorReply reply{loader.Plan().vocab};
    reply.enabled = {"text", "greedy", "chunked_prefill", "preempt_release", "gpu_sampling"};
    if (cmd.prefix) reply.enabled.push_back("prefix_cache");
    if (cmd.mtp) {
        reply.enabled.push_back("mtp");
        reply.enabled.push_back(mode == "mtp_wrong_limit" ? "mtp_max_7" : "mtp_max_4");
    }
    reply.kvPages = 16;
    if (mode == "valid" || cmd.mtp) reply.rankKVPools = {{{1, 16, 16}}};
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
    } else if (mode == "physical_pages") {
        reply.rankKVPools = {{{1, 16, 32, 128, 64}}};
        expected = "unexpected MoE KV page length";
    } else if (mode == "capacity") {
        reply.kvPages = 33;
        expected = "invalid MoE cache";
    } else if (mode == "prefill") {
        reply.prefill.reset();
        expected = "invalid MoE cache";
    } else if (mode == "mtp_wrong_limit") {
        expected = "unexpected MoE prediction limit";
    } else if (mode != "valid" && mode != "mtp_packed" && mode != "split_mtp" && mode != "mtp_prefix") {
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
 * 检查 EP 组交集对直接初始化、重新准入和等待队列的约束，不实际分配设备资源。
 * @param load 已通过权重和容量校验的整组加载回执。
 * @param supported 所有卡均能采样时为真。否则同一请求改用贪心后应仍取得首个序号。
 */
void CheckSamplingAdmission(const ExecutorReply &load, bool supported) {
    SamplingCapability capability(load.enabled);
    auto check = [&](auto submit) {
        try {
            submit();
        } catch (const std::invalid_argument &error) {
            if (supported || std::string(error.what()) != "unsupported model feature: random_sampling") throw;
            return;
        }
        if (!supported) throw std::logic_error("unsupported EP sampling accepted");
    };
    ExecutorCommand begin{ExecutorOp::BeginRequest, {{1}, 1}};
    begin.sampling.temperature = 0.5;
    check([&] { capability.CheckBegin(begin); });
    begin.key.generation = 2;
    check([&] { capability.CheckBegin(begin); });
    begin.sampling.temperature = 0;
    capability.CheckBegin(begin);

    GenerationBackend backend;
    backend.ranks = 1;
    backend.expertWorld = load.rankFeatures.size();
    backend.residentPageTokens = 128;
    backend.validate = [](const auto &, const auto &options, uint32_t) {
        if (!ValidSamplingParameters(options)) throw std::logic_error("invalid test parameters");
    };
    backend.submit = [&](const ExecutorCommand &cmd, const GenerationInput &) {
        if (cmd.op == ExecutorOp::LoadModel) return load;
        if (cmd.op != ExecutorOp::UnloadModel) throw std::logic_error("unexpected EP allocation");
        ExecutorReply reply{load.vocab};
        reply.rankUsage.resize(load.rankFeatures.size());
        return reply;
    };

    ProcessGeneration session(std::move(backend), "host", "qwen3_5_moe", 2, 0.9, {1, 2});
    GenerationOptions options;
    options.temperature = 0.5;
    options.maxNewTokens = 1;
    auto enqueue = [&] {
        if (session.Enqueue(1, "10112233445546778899aabbccddeeff", {1}, options) != 1)
            throw std::logic_error("EP rejection consumed queue order");
    };
    check(enqueue);
    if (!supported) {
        options.temperature = 0;
        enqueue();
    }
    if (!session.CancelWaiting(1)) throw std::logic_error("EP request not queued");
    session.Unload();
    if (!session.Features().empty() || !session.RankFeatures().empty())
        throw std::logic_error("stale EP features");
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
    const bool sampling = mode == "sample_all" || mode == "sample_none" ||
                          mode == "sample_no_first" || mode == "sample_no_last";
    const bool detailed = mode == "valid" || sampling || mode.rfind("pool_", 0) == 0;
    std::vector<int> devices;
    std::vector<protocol::Message> messages;
    std::vector<uint64_t> pages;
    std::string expected;
    for (int rank = 0; rank < world; ++rank) {
        Qwen35MoeShardLoader loader(directory, rank, world);
        ExecutorReply reply{loader.Plan().vocab};
        reply.enabled = {"text", "greedy", "chunked_prefill", "preempt_release", "gpu_sampling", "expert_parallel"};
        if (mode == "sample_all" || (mode == "sample_no_first" && rank) ||
            (mode == "sample_no_last" && rank + 1 < world))
            reply.enabled.push_back("random_sampling");
        reply.kvPages = 16 + world - rank;
        reply.prefill = PrefillLimits{};
        reply.weights = loader.WeightReport();
        devices.push_back(world - rank);
        pages.push_back(reply.kvPages);
        if (detailed) reply.rankKVPools = {{{1, reply.kvPages, reply.kvPages + 1}}};
        if (!sampling && rank + 1 == world && mode != "valid" && mode != "shortage") {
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
        if ((!sampling && mode != "valid") || unloads || result.rankKVPages != pages || result.kvPages != 17 ||
            result.rankFeatures.size() != devices.size() || result.rankKVPools.size() != devices.size())
            throw std::logic_error("unexpected EP result");
        if (sampling) {
            CheckSamplingAdmission(result, mode == "sample_all");
            std::cout << "ADMISSION " << mode << (mode == "sample_all" ? " random" : " rejected_then_greedy")
                      << " order=1 cancelled unloaded\n";
        }
        for (int rank = 0; rank < world; ++rank) {
            const auto &local = result.rankKVPools.at(rank);
            if (local.size() != 1 || local.front().layer != 1 || local.front().keys != pages[rank] ||
                local.front().values != pages[rank] + 1)
                throw std::logic_error("wrong per-owner KV limits");
            const auto reply = protocol::DecodeReply(cmd, messages[rank].payload);
            if (reply.enabled != result.rankFeatures.at(rank)) throw std::logic_error("lost EP capability");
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

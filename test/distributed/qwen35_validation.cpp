// 主机模式核对真实分片读取、回执编解码和拒绝路径。设备模式只对无效文件启动正式 TP1 Worker。
#include "distributed/executor_protocol.h"
#include "distributed/generation_budget.h"
#include "distributed/process_group.h"
#include "distributed/qwen35_checkpoint.h"
#include "distributed/weight_validation.h"

#include <algorithm>
#include <iostream>
#include <stdexcept>

namespace {
using namespace weaveinfer::distributed;

/** 要求异常包含全部上下文，防止其他故障被误判成预期拒绝。 */
void Rejected(const std::function<void()> &run, const std::vector<std::string> &expected) {
    try {
        run();
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        for (const auto &text : expected)
            if (std::string(e.what()).find(text) == std::string::npos)
                throw std::runtime_error("missing diagnostic: " + text);
        return;
    }
    throw std::runtime_error("expected rejection");
}

/** 由已构建的进程组执行文件拒绝用例，确认失败后不能继续提交、全部子进程均已回收。 */
void WorkerFailure(const ExecutorCommand &cmd, const std::string &worker, int device,
                   std::vector<std::string> reason) {
    ProcessGroup group;
    ProcessGroupOptions options;
    options.workerPath = worker;
    options.devices = {device};
    options.pageSize = 128;
    options.cacheTokens = 2048;
    group.Start(options);
    reason.insert(reason.end(), {"LOAD_FAILED", "scope=Worker", "gpu=" + std::to_string(device), "rank=0"});
    Rejected([&] { group.ExecuteModel(cmd); }, reason);
    if (group.State() != ProcessGroupState::Failed || !group.Workers().empty())
        throw std::runtime_error("failed group still active");
    Rejected([&] { group.ExecuteModel(cmd); }, {"requires a ready GPU group"});
    group.Stop();
}

/** 读取真实文件，写入时只核对暂存字节，不进行设备转换。失败不得覆盖上次已确认的回执。 */
ExecutorReply Read(const ExecutorCommand &cmd, const ParallelConfig &tp, const std::string &mode) {
    qwen35::DenseLayout layout;
    auto info = qwen35::ReadPlan({cmd.modelDir, cmd.modelType, tp}, layout);
    ExecutorReply reply{info.vocabSize};
    reply.weights.push_back({"previous"});
    const bool fail = mode == "writer_failure";
    if (mode == "swap_gate" || mode == "precision") {
        for (auto &target : layout.targets) {
            if (target.name.find("gateup_proj.weight") == std::string::npos) continue;
            if (mode == "swap_gate") std::swap(target.parts.at(0), target.parts.at(1));
            else target.fp32 = true;
            break;
        }
    } else if (mode == "local_conv") {
        for (auto &target : layout.targets) {
            if (target.name.find("conv1d.weight") == std::string::npos) continue;
            auto &slices = target.parts.at(0).slices;
            std::swap(slices.at(0), slices.at(1));
        }
    }

    try {
        qwen35::LoadDense(layout, 3, 1 << 20,
            [&](size_t, uint64_t, const ShardTensorPlan &part, const LoadedShardTensor &data) {
                if (part.bytes != data.data.size()) throw std::runtime_error("wrong payload size");
                if (fail && part.name.find("conv1d.weight") != std::string::npos)
                    throw std::runtime_error("injected writer failure");
            }, &reply.weights);
    } catch (...) {
        if (reply.weights.size() != 1 || reply.weights.front().source != "previous")
            throw std::runtime_error("partial receipt published");
        throw;
    }
    return reply;
}

/** 将加载回执中指定投影的第一段交给故障注入逻辑，缺少目标权重时测试失败。 */
ShardSlice &Find(ExecutorReply &reply, const std::string &key) {
    for (auto &s : reply.weights) if (s.source.find(key) != std::string::npos) return s;
    throw std::runtime_error("missing fixture slice: " + key);
}

/**
 * 检查协调器保留各卡上限，并按本次请求的实际需求决定准入。
 * @param result 正式加载汇总结果，TP1 输入为旧版无容量帧。
 * @param world 提交时的卡数。
 * @param mode 常规核对，或设计中的四卡异构需求及容量边界。
 */
void VerifyCapacity(const ExecutorReply &result, uint32_t world, const std::string &mode) {
    if (result.weights.empty()) throw std::runtime_error("missing confirmed report");
    if (world == 1) {
        if (result.kvPages || !result.rankKVPages.empty()) throw std::runtime_error("invented single capacity");
        return;
    }
    const std::vector<uint64_t> expected = world == 2 ? std::vector<uint64_t>{1000, 980} :
                                                     std::vector<uint64_t>{1000, 980, 960, 1000};
    if (result.rankKVPages != expected || result.kvPages != (world == 2 ? 980u : 960u))
        throw std::runtime_error("lost per-rank capacity");
    ResidentKVPools pools(world, {result.kvPages, 128}, result.rankKVPages);
    if (mode == "valid") {
        if (!result.prefill || result.prefill->minimum != 8 || result.prefill->alignment != 192 ||
            result.prefill->tailMinimum != 2)
            throw std::runtime_error("incorrect TP Prefill limits");
        return;
    }

    std::vector<uint64_t> needs(world, mode == "kv_above" ? 961 : 960);
    if (mode == "kv_per_rank") needs = {990, 970, 950, 990};
    const auto blocked = pools.FirstExceeded([&](size_t rank) { return needs.at(rank); });
    if (mode == "kv_above" ? blocked != 2u : blocked.has_value())
        throw std::runtime_error("wrong capacity decision");
}

/** 从各卡读取结果编码真实应答，在指定的 Rank 注入错误，记录整组清理回调次数。 */
void Reports(const ExecutorCommand &cmd, uint32_t world, const std::string &mode) {
    std::vector<int> devices;
    std::vector<protocol::Message> messages;
    std::vector<std::string> reason;
    const bool mixed = mode == "kv_slots" || mode == "kv_conflict";
    for (uint32_t rank = 0; rank < world; ++rank) {
        devices.push_back(3 + int(rank));
        auto reply = Read(cmd, {devices.back(), rank, world}, mode);
        const bool last = rank + 1 == world;
        if (world > 1) reply.kvPages = rank == 1 ? 980 : rank == 2 ? 960 : 1000;
        if ((mixed && !rank) || (mode == "kv_slots" && rank == 2) ||
            (last && (mode == "kv_peer_short" || mode == "kv_bad_frame"))) {
            const bool slots = mode == "kv_slots" && rank == 2;
            auto frame = protocol::EncodeWarmupCapacity(cmd, slots ? "slots" : "warmup", slots);
            if (mode == "kv_bad_frame") {
                frame[4] ^= 1;
                reason = {"unexpected warmup capacity report"};
            }
            messages.push_back({protocol::Kind::ExecutorReply, 1, 1, std::move(frame)});
            continue;
        }
        auto &gate = Find(reply, "layers.0.mlp.gate_proj.weight");
        if (gate.rowBegin != rank * (12 / world) || gate.rowEnd != (rank + 1) * (12 / world))
            throw std::runtime_error("wrong MLP fixture range");
        if (last && mode == "kv_missing") {
            reply.kvPages = 0;
            reason = {"missing loaded KV capacity"};
        } else if (last && (mode == "duplicate" || mode == "rollback_failure" || mode == "kv_conflict")) {
            gate.rowBegin = 0;
            gate.rowEnd = 12 / world;
            reason = {"gate_proj.weight", "expected=rows=[" + std::to_string(12 - 12 / world) + ",12)",
                      "actual=rows=[0," + std::to_string(12 / world) + ")"};
        } else if (last && mode == "column") {
            Find(reply, "layers.0.mlp.down_proj.weight").columnEnd = 13;
            reason = {"down_proj.weight", "cols=[6,12)", "cols=[6,13)"};
        } else if (last && mode == "missing") {
            reply.weights.pop_back();
            reason = {"actual=missing"};
        } else if (last && mode == "extra") {
            reply.weights.push_back(gate);
            reason = {"gate_proj.weight", "expected=none"};
        } else if (last && mode == "vocab") {
            ++reply.vocab;
            reason = {"vocabulary mismatch"};
        }
        // 合法回执同时核对各卡约束交集。尾部破坏用例先写完扩展，区别于截断场景。
        if (mode == "trailing") reply.kvPages = 16;
        if ((mode == "valid" && world > 1) || mode == "trailing")
            reply.prefill = rank ? PrefillLimits{8, 96, 1} : PrefillLimits{4, 64, 2};
        auto frame = protocol::EncodeReply(cmd, reply);
        if (last && mode == "truncated") {
            frame.pop_back();
            reason = {"truncated process TP integer"};
        } else if (last && mode == "trailing") {
            frame.push_back(0);
            reason = {"unexpected executor"};
        }
        messages.push_back({protocol::Kind::ExecutorReply, 1, 1, std::move(frame)});
    }

    size_t rollbacks = 0;
    auto confirm = [&] {
        auto result = ConfirmWeightLoad(cmd, devices, messages, [&] {
            ++rollbacks;
            if (mode == "rollback_failure") throw std::runtime_error("cleanup timeout");
        });
        VerifyCapacity(result, world, mode);
    };
    if (mode == "kv_peer_short" || mode == "kv_slots") {
        try {
            confirm();
            throw std::runtime_error("missed capacity failure");
        } catch (const WarmupCapacityError &error) {
            const bool slots = mode == "kv_slots";
            const std::string expected = slots ? "rank=2 gpu=5 slots" : "rank=1 gpu=4 warmup";
            if (error.slotsOnly != slots || error.what() != expected)
                throw std::runtime_error("wrong capacity failure");
        }
    } else if (reason.empty()) {
        if (mode != "valid" && mode != "kv_per_rank" && mode != "kv_equal" && mode != "kv_above")
            throw std::runtime_error("unknown receipt test");
        confirm();
    } else {
        reason.insert(reason.end(), {"scope=Group", "rank=" + std::to_string(world - 1),
                                     "gpu=" + std::to_string(devices.back())});
        if (mode == "rollback_failure") reason.emplace_back("unload unconfirmed: cleanup timeout");
        Rejected(confirm, reason);
    }
    const bool rollback = !reason.empty() && !mixed && mode != "kv_bad_frame";
    if (rollbacks != size_t(rollback)) throw std::runtime_error("wrong unload count");
}
} // namespace

int main(int argc, char **argv) {
    try {
        if (argc != 4 && argc != 6) throw std::invalid_argument("expected directory world mode [worker device]");
        const auto world = uint32_t(std::stoul(argv[2]));
        if (world != 1 && world != 2 && world != 4) throw std::invalid_argument("invalid world");
        const std::string mode = argv[3];
        ExecutorCommand cmd{ExecutorOp::LoadModel};
        cmd.modelType = "qwen3_5";
        cmd.modelDir = argv[1];
        if (mode.rfind("kv_", 0) == 0) {
            cmd.requestSlots = 4;
            cmd.prefillLimit = 128;
        }
        const std::map<std::string, std::vector<std::string>> rejected{
            {"missing_file", {"part2.safetensors"}}, {"truncated_file", {"tensor size/offset mismatch"}},
            {"offset", {"tensor size/offset mismatch", "expected_bytes=", "payload_bytes="}},
            {"dtype", {"unsupported dtype I16", "embed_tokens.weight"}},
            {"full", {"missing tensor:", "self_attn.k_proj.weight"}},
            {"linear", {"conv1d.weight", "expected=[16,1,4]", "actual=[16,4,1]"}},
            {"mlp", {"mlp.gate_proj.weight", "expected=[12,8]", "actual=[8,12]"}},
            {"writer_failure", {"injected writer failure"}},
            {"swap_gate", {"weight binding mismatch", "gate_proj.weight", "up_proj.weight"}},
            {"precision", {"gateup_proj.weight", "expected=F16 actual=F32"}},
            {"local_conv", {"weight slice mismatch", "conv1d.weight"}}
        };
        if (argc == 6) {
            WorkerFailure(cmd, argv[4], std::stoi(argv[5]), rejected.at(mode));
        } else if (rejected.count(mode)) {
            Rejected([&] { Read(cmd, {0, 0, world}, mode); }, rejected.at(mode));
        } else if (mode == "capacity_exact") {
            checkpoint::CheckWeightCapacity("Qwen3.5", 4096, 4096, 8192);
        } else if (mode == "capacity_short") {
            Rejected([] { checkpoint::CheckWeightCapacity("Qwen3.5", 4097, 4096, 8192); },
                     {"required_bytes=4097", "free_bytes=4096", "total_bytes=8192"});
        } else {
            Reports(cmd, world, mode);
        }
        std::cout << "{\"status\":\"PASS\",\"backend\":\"process/"
                  << (argc == 6 ? "worker-rejection" : "host-validation") << "\"}\n";
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}

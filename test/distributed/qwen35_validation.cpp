// 主机模式核对真实分片读取、回执编解码和拒绝路径。设备模式只对无效文件启动正式 TP1 Worker。
#include "distributed/executor_protocol.h"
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
    Rejected([&] { group.ExecuteModel(cmd); }, {"requires a ready TP1"});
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

/** 从各卡读取结果编码真实应答，仅在指定的 Rank 注入错误，记录整组清理回调次数。 */
void Reports(const ExecutorCommand &cmd, uint32_t world, const std::string &mode) {
    std::vector<int> devices;
    std::vector<protocol::Message> messages;
    std::vector<std::string> reason;
    for (uint32_t rank = 0; rank < world; ++rank) {
        devices.push_back(3 + int(rank));
        auto reply = Read(cmd, {devices.back(), rank, world}, mode);
        const bool last = rank + 1 == world;
        auto &gate = Find(reply, "layers.0.mlp.gate_proj.weight");
        if (gate.rowBegin != rank * (12 / world) || gate.rowEnd != (rank + 1) * (12 / world))
            throw std::runtime_error("wrong MLP fixture range");
        if (last && (mode == "duplicate" || mode == "rollback_failure")) {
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
        auto replies = ConfirmWeightLoad(cmd, devices, messages, [&] {
            ++rollbacks;
            if (mode == "rollback_failure") throw std::runtime_error("cleanup timeout");
        });
        if (replies.size() != world || replies.back().weights.empty())
            throw std::runtime_error("missing confirmed report");
    };
    if (reason.empty()) {
        if (mode != "valid") throw std::runtime_error("unknown receipt test");
        confirm();
    } else {
        reason.insert(reason.end(), {"scope=Group", "rank=" + std::to_string(world - 1),
                                     "gpu=" + std::to_string(devices.back())});
        if (mode == "rollback_failure") reason.emplace_back("unload unconfirmed: cleanup timeout");
        Rejected(confirm, reason);
    }
    if (rollbacks != (reason.empty() ? 0u : 1u)) throw std::runtime_error("wrong unload count");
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

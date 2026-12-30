// 主机模式核对真实分片读取、回执编解码和拒绝路径。设备模式只对无效文件启动正式 TP1 Worker。
#include "distributed/executor_protocol.h"
#include "distributed/generation_budget.h"
#include "distributed/process_group.h"
#include "distributed/process_generation.h"
#include "distributed/prefix_positions.h"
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

/**
 * 核对加载协议、上下文与分块的独立边界。仅使用正式主机协调器和编解码接口，不启动设备。
 */
void CheckProcessContext() {
    if (ResolveContextLimit(32768, 0, 8193) != 8193 || ResolveContextLimit(32768, 8192, 0) != 8192 ||
        ResolveContextLimit(1024, 0, 4096) != 1024 || ContextPages(8193) != 65 || ContextPages(8192) != 64)
        throw std::runtime_error("incorrect model or cache capacity");
    Rejected([] { ResolveContextLimit(8192, 8193, 0); }, {"max_context_length"});
    Rejected([] { ResolveContextLimit(8192, 8192, 8191); }, {"max_context_length"});

    PrefixPositions<uint32_t, 0> candidates(ContextPages(8193));
    const uint32_t early = 2048, late = 8192;
    candidates.Add(16, early);
    candidates.Add(64, late);
    if (candidates.Select([](auto &) {}) != &late ||
        candidates.Select([](auto &flags) { flags.at(63) = 0; }) != &early)
        throw std::runtime_error("incorrect common prefix beyond 16 pages");

    GenerationBackend backend;
    backend.ranks = 1;
    backend.residentPageTokens = 128;
    backend.validate = [](const auto &, const auto &, uint32_t) {};
    std::vector<uint32_t> chunks;
    uint32_t processed = 0;
    backend.submit = [&](const ExecutorCommand &cmd, const GenerationInput &) {
        ExecutorReply reply{13};
        if (cmd.op == ExecutorOp::UnloadModel || cmd.op == ExecutorOp::EndRequest) return reply;
        if (cmd.op == ExecutorOp::BeginRequest) {
            const auto wire = protocol::DecodeCommand(protocol::EncodeCommand(cmd));
            if (wire.prompt.size() != 8192 || wire.capacity != 8193)
                throw std::runtime_error("long prompt truncated");
            reply.usage.slots = 1;
            return reply;
        }
        if (cmd.op == ExecutorOp::ExecuteBatch) {
            if (cmd.start != processed || chunks.size() >= 5) throw std::runtime_error("incorrect chunk progress");
            chunks.push_back(cmd.count);
            processed += cmd.count;
            reply.computed = processed;
            reply.usage = {ContextPages(processed), 1, 0};
            if (cmd.step) reply.token = 8 + cmd.step;
            return reply;
        }
        if (cmd.op != ExecutorOp::LoadModel) throw std::runtime_error("unexpected worker operation");
        const auto wire = protocol::DecodeCommand(protocol::EncodeCommand(cmd));
        if (wire.contextLimit != 8193 || wire.cacheTokens != 16384 || wire.prefillLimit != 2048)
            throw std::runtime_error("context and chunk limits were mixed");
        for (const bool context : {false, true}) {
            auto shortage = protocol::EncodeWarmupCapacity(wire, "KV capacity", false, context);
            bool caught = false;
            try {
                protocol::CheckWarmupCapacity(wire, shortage);
            } catch (const WarmupCapacityError &error) {
                caught = error.contextOnly == context && !error.slotsOnly;
            }
            if (!caught) throw std::runtime_error("lost capacity report");
            if (context) {
                shortage[4] ^= 1;
                Rejected([&] { protocol::CheckWarmupCapacity(wire, shortage); }, {"wrong warmup context"});
            }
        }
        reply.kvPages = 128;
        return reply;
    };
    ProcessGeneration session(std::move(backend), "host", "qwen3_5", 2048, 0.9, {1, 2048}, {}, {}, 0, 8193, 16384);
    const std::vector<uint32_t> prompt(8192, 1);
    auto enqueue = [&](uint32_t output) {
        GenerationOptions options;
        options.maxNewTokens = output;
        return session.Enqueue(1, "10112233445546778899aabbccddeeff", prompt, options);
    };
    Rejected([&] { enqueue(3); }, {"context_limit=8193"});
    if (enqueue(2) != 1 || !session.CancelWaiting(1)) throw std::runtime_error("long admission failed");
    GenerationOptions options;
    options.maxNewTokens = 2;
    const auto result = session.Generate(prompt, options, "20112233445546778899aabbccddeeff", false, {}, {});
    if (chunks != std::vector<uint32_t>{2048, 2048, 2048, 2048, 1} ||
        result.tokenIds != std::vector<uint32_t>{9, 10} || result.finishReason != "length")
        throw std::runtime_error("incorrect long Prefill or Decode");
    session.Unload();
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

    // 通信线程已公布失败。再次提交应在入队前被拒绝，并保留原始加载诊断。
    reason.push_back("process TP group not ready:");
    Rejected([&] { group.ExecuteModel(cmd); }, reason);
    if (group.State() != ProcessGroupState::Failed || !group.Workers().empty())
        throw std::runtime_error("resubmission revived a failed group");
    group.Stop();
}

/** 读取真实文件，写入时只核对暂存字节，不进行设备转换。失败不得覆盖上次已确认的回执。 */
ExecutorReply Read(const ExecutorCommand &cmd, const ParallelConfig &tp, const std::string &mode) {
    qwen35::DenseLayout layout;
    auto info = qwen35::ReadPlan({cmd.modelDir, cmd.modelType, tp}, layout);
    ExecutorReply reply{info.vocabSize};
    reply.enabled = info.enabled;
    reply.enabled.insert(reply.enabled.end(), {"preempt_release", "gpu_sampling", "random_sampling"});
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

/**
 * 复用单卡真实汇总回执驱动协调器准入，拒绝时不能占用排队位置或创建上下文。
 * @param load 已校验的单卡加载结果。
 * @param random 是否启用了随机采样。
 */
void CheckAdmission(const ExecutorReply &load, bool random) {
    GenerationBackend backend;
    backend.ranks = 1;
    backend.validate = [](const auto &, const auto &, uint32_t) {};
    backend.submit = [&](const ExecutorCommand &cmd, const GenerationInput &) {
        if (cmd.op == ExecutorOp::LoadModel) return load;
        if (cmd.op != ExecutorOp::UnloadModel) throw std::runtime_error("unexpected allocation");
        return ExecutorReply{};
    };

    ProcessGeneration session(std::move(backend), "host", "qwen3_5", 128, 0.9, {1, 128});
    if (session.Features() != load.enabled || session.RankFeatures() != load.rankFeatures)
        throw std::runtime_error("lost features");
    GenerationOptions options;
    options.temperature = 0.7;
    const auto submit = [&] {
        return session.Enqueue(1, "10112233445546778899aabbccddeeff", {1}, options);
    };
    if (!random) {
        Rejected(submit, {"unsupported model feature: random_sampling"});
        options.temperature = 0;
    }
    if (submit() != 1 || !session.CancelWaiting(1)) throw std::runtime_error("incorrect request admission");
    session.Unload();
    if (!session.Features().empty() || !session.RankFeatures().empty())
        throw std::runtime_error("features outlived model");
}

/**
 * 注入最后一张卡的回执错误，区分字段损坏和缺少必要能力。
 * @param mode 受测能力场景。
 * @param names 当前卡将要上报的能力。
 * @param reason 预期的错误信息片段，正常路径保持为空。
 */
void AlterFeatures(const std::string &mode, FeatureSet &names, FeatureSet &reason) {
    auto remove = [&](const std::string &key) {
        const auto found = std::find(names.begin(), names.end(), key);
        if (found == names.end()) throw std::runtime_error("missing test feature");
        names.erase(found);
    };
    if (mode == "caps_missing") {
        names.clear();
        reason = {"missing model feature report"};
    } else if (mode == "caps_required" || mode == "caps_chunk" || mode == "caps_preempt") {
        const std::string key = mode == "caps_required" ? "gpu_sampling" :
                                mode == "caps_chunk" ? "chunked_prefill" : "preempt_release";
        remove(key);
        reason = {"unsupported model feature: " + key};
    } else if (mode == "caps_expert") {
        names.emplace_back("expert_parallel");
        reason = {"unexpected expert parallel capability on dense model"};
    } else if (mode == "caps_unasked") {
        names.emplace_back("prefix_cache");
        reason = {"inconsistent model feature: prefix_cache"};
    } else if (mode == "caps_disk_without_host") {
        names.emplace_back("disk_prefix");
        reason = {"disk_prefix requires host_prefix"};
    } else if (mode == "caps_disk_partial" || mode == "caps_disk_shortage") {
        remove("disk_prefix");
        reason = {"inconsistent model feature: disk_prefix"};
    } else if (mode == "caps_mixed" || mode == "caps_host_shortage") {
        names.emplace_back("host_prefix");
        reason = {"inconsistent model feature: host_prefix"};
    } else if (mode == "caps_optional" || mode == "caps_greedy") {
        remove("random_sampling");
    } else if (mode == "caps_duplicate") {
        names.emplace_back("test");
    } else if (mode == "caps_zero" || mode == "caps_count" || mode == "caps_overlong") {
        names.clear();
    }
}

/**
 * 构造逐卡独立的 K、V 容量，只有最后一张卡的指定页池正好为 16 页。
 * @param cmd 本次模型加载命令。
 * @param reply 从实际权重文件取得的回执副本。
 * @param mode 容量边界或畸形扩展场景。
 * @param last 当前是否为最后一张卡。
 * @param reason 检查器必须在整组拒绝诊断中找到的原因。
 * @return 完整加载消息体。仅错误场景修改编码后的字段。
 */
std::vector<uint8_t> PoolFrame(const ExecutorCommand &cmd, ExecutorReply reply, const std::string &mode,
                               bool last, std::vector<std::string> &reason) {
    reply.kvPages = last ? 16 : 21;
    auto names = std::move(reply.enabled);
    reply.enabled.clear();
    const auto offset = protocol::EncodeReply(cmd, reply).size();
    reply.enabled = std::move(names);
    reply.prefill = PrefillLimits{};
    const auto pages = reply.kvPages;
    KVPoolReport report{{1, pages + 2, pages}};
    if (mode == "pool_keys") std::swap(report.front().keys, report.front().values);
    if (last && mode == "pool_sized_dense") {
        reply.rankKVPools = {{{1, 2 * pages, pages, 64, 128}}};
        reason = {"unexpected dense KV page length at layer=1"};
        return protocol::EncodeReply(cmd, reply);
    }
    if (last && mode == "pool_linear") {
        report.front().layer = 0;
        reason = {"missing KV pools for layer=1"};
    } else if (last && (mode == "pool_extra" || mode == "pool_repeat")) {
        report.push_back({2, pages, pages});
        reason = {mode == "pool_extra" ? "unexpected KV pool layer" : "invalid loaded KV pools"};
    }
    if (last && mode == "pool_mixed") reason = {"incomplete TP KV pool reports"};
    else reply.rankKVPools.push_back(std::move(report));
    auto frame = protocol::EncodeReply(cmd, reply);
    if (!last || mode == "pool_mixed") return frame;
    if (protocol::Get32(frame, offset) != protocol::kKVLayerPages)
        throw std::runtime_error("missing layer extension");
    if (mode == "pool_repeat") {
        frame.at(offset + 8 + protocol::kKVLayerBytes) = 1;
    } else if (mode == "pool_empty" || mode == "pool_count") {
        frame.at(offset + 4) = mode == "pool_empty" ? 0 : 255;
        if (mode == "pool_count") frame.at(offset + 7) = 127;
        reason = {"invalid loaded KV pool count"};
    } else if (mode == "pool_short") {
        frame.resize(offset + 8 + protocol::kKVLayerBytes - 1);
        reason = {"truncated process TP integer"};
    } else if (mode == "pool_min") {
        frame.at(offset + 20) = 15;
        reason = {"invalid loaded KV pools"};
    } else if (mode == "pool_huge") {
        frame.at(offset + 19) = 1;
        reason = {"oversized loaded KV pool"};
    }
    return frame;
}

/**
 * 将公共加载快照交给正式调度器，核对拒绝和入队边界，禁止为已知上限额外发起查询。
 * @param load 已校验的逐卡容量快照。
 * @param world 参与卡数。
 */
void CheckAdmissionLimit(const ExecutorReply &load, uint32_t world) {
    GenerationBackend backend;
    backend.ranks = world;
    backend.residentPageTokens = 128;
    backend.validate = [](const auto &, const auto &, uint32_t) {};
    backend.submit = [&](const ExecutorCommand &cmd, const GenerationInput &) {
        if (cmd.op == ExecutorOp::LoadModel) return load;
        if (cmd.op != ExecutorOp::UnloadModel) throw std::runtime_error("unexpected context or query");
        ExecutorReply unloaded{};
        if (world > 1) unloaded.rankUsage.resize(world);
        return unloaded;
    };
    ProcessGeneration session(std::move(backend), "host", "qwen3_5", 128, 0.9, {1, 128});
    auto enqueue = [&](size_t length) {
        GenerationOptions options;
        options.maxNewTokens = 1;
        return session.Enqueue(1, "10112233445546778899aabbccddeeff", std::vector<uint32_t>(length, 1), options);
    };
    try {
        enqueue(2049);
        throw std::runtime_error("KV overcommit");
    } catch (const KVCapacityExceeded &e) {
        if (e.inputTokens != 2049 || e.requiredPages != 17 || e.limit.pages != 16 || e.limit.pageTokens != 128)
            throw std::runtime_error("wrong rejection evidence");
    }
    if (enqueue(2048) != 1 || !session.CancelWaiting(1)) throw std::runtime_error("wrong queue boundary");
    session.Unload();
    if (session.ResidentLimit().pages) throw std::runtime_error("stale capacity");
}

/**
 * 将逐层加载结果交给正式调度器。超限请求不得进入等待队列，等于最小池时必须能入队。
 * @param load 完整校验后的逐卡加载结果。
 * @param world 本次 TP 组规模。
 * @param key K 池为瓶颈时为真，其他用例验证 V 池。
 */
void CheckPoolAdmission(const ExecutorReply &load, uint32_t world, bool key) {
    if (load.kvPages != 16 || load.rankKVPools.size() != world)
        throw std::runtime_error("lost KV pool reports");
    for (size_t rank = 0; rank < world; ++rank) {
        const auto &layer = load.rankKVPools.at(rank).at(0);
        const uint64_t pages = rank + 1 == world ? 16 : 21;
        if (layer.layer != 1 || layer.keys != pages + (key ? 0 : 2) ||
            layer.values != pages + (key ? 2 : 0) || load.rankKVPools[rank].size() != 1)
            throw std::runtime_error("wrong KV pool order");
    }
    CheckAdmissionLimit(load, world);
}

/**
 * 通过正式加载帧与调度器检查每卡不同的 K、V 页长。此处只模拟模型的加载回执，
 * 不把异构页长声明为当前 Qwen3.5 的前向能力。旧帧与新帧可分别来自同组不同卡。
 * @param cmd 加载指令，用于生成应答头。
 * @param world 组内卡数，最后一张卡的瓶颈固定为 2048 个位置。
 * @param mode 物理池边界或单字段损坏场景。
 */
void SizedPools(const ExecutorCommand &cmd, uint32_t world, const std::string &mode) {
    ExecutorReply load{32};
    load.kvPages = 16;
    for (uint32_t rank = 0; rank < world; ++rank) {
        const bool last = rank + 1 == world;
        const uint64_t pages = last ? 16 : 21;
        ExecutorReply local{32};
        local.kvPages = pages;
        const auto offset = protocol::EncodeReply(cmd, local).size();
        KVPoolReport report{{1, pages * 4 + 1, pages * 2 + 1, 32, 64},
                            {3, pages * 2, pages + 1, 64, 128}};
        if (!last) report.front() = {1, pages * 8, pages * 4, 16, 32};
        if (mode == "sized_values") report.back() = {3, pages + 1, pages * 8, 128, 16};
        if (!last && mode == "sized_legacy") report = {{1, pages, pages + 1}, {3, pages + 2, pages}};
        if (last && mode == "sized_partial") {
            report.front().keyPageTokens = 0;
            local.rankKVPools.push_back(report);
            Rejected([&] { protocol::EncodeReply(cmd, local); }, {"invalid loaded KV pools"});
            return;
        }
        local.rankKVPools.push_back(report);
        auto data = protocol::EncodeReply(cmd, local);
        const bool sized = report.front().keyPageTokens != 0;
        if (protocol::Get32(data, offset) != (sized ? protocol::kKVSizedLayers : protocol::kKVLayerPages))
            throw std::runtime_error("wrong physical KV format");

        if (last) {
            const auto first = offset + 8;
            const auto second = first + protocol::kKVSizedLayerBytes;
            std::string why = "invalid loaded KV pools";
            if (mode == "sized_zero") {
                data.at(first + 24) = 0;
                why = "missing KV physical page length";
            } else if (mode == "sized_odd") data.at(first + 20) = 3;
            else if (mode == "sized_oversize") data.at(first + 21) = 1;
            else if (mode == "sized_short") {
                data.pop_back();
                why = "truncated process TP integer";
            } else if (mode == "sized_count") {
                data.at(offset + 4) = 255;
                why = "invalid loaded KV pool count";
            } else if (mode == "sized_repeat") data.at(second) = 1;
            else if (mode == "sized_overflow") {
                data.at(first + 11) = 1;
                why = "oversized loaded KV pool";
            } else if (mode == "sized_inexact") ++data.at(second + 4);
            else if (mode == "sized_shortage") data.at(first + 12) -= 2;
            else if (mode == "sized_keys" || mode == "sized_values" || mode == "sized_legacy") why.clear();
            else throw std::runtime_error("unknown KV geometry case");
            if (!why.empty()) {
                Rejected([&] { protocol::DecodeReply(cmd, data); }, {why});
                return;
            }
        }

        auto decoded = protocol::DecodeReply(cmd, data);
        if (decoded.rankKVPools.size() != 1 || decoded.rankKVPools[0].size() != report.size() ||
            decoded.kvPages != pages || protocol::EncodeReply(cmd, decoded) != data)
            throw std::runtime_error("lost physical KV geometry");
        load.rankKVPools.push_back(std::move(decoded.rankKVPools.front()));
        if (world > 1) load.rankKVPages.push_back(pages);
    }

    const ResidentKVPools pools(world, {16, 128}, load.rankKVPages, load.rankKVPools);
    if (!pools.FitsInput(2048, false) || pools.FitsInput(2049, false) ||
        pools.FitsInput(2049, true) != (world > 1) || pools.FitsInput(UINT64_MAX, true) ||
        pools.CheckNext(2047, 16) != KVStepAvailability::Writable ||
        pools.CheckNext(2048, 16) != KVStepAvailability::Exceeded ||
        pools.CheckNext(1920, 16) != KVStepAvailability::Busy ||
        (world > 1 && pools.CheckNext(2048, 16, 1, 0) != KVStepAvailability::Writable))
        throw std::runtime_error("incorrect TP or EP pool boundary");
    CheckAdmissionLimit(load, world);
}

/** 从各卡读取结果编码真实应答，在指定的 Rank 注入错误，记录整组清理回调次数。 */
void Reports(const ExecutorCommand &cmd, uint32_t world, const std::string &mode) {
    std::vector<int> devices;
    std::vector<protocol::Message> messages;
    std::vector<std::string> reason;
    std::vector<FeatureSet> expected;
    const bool caps = mode.rfind("caps_", 0) == 0;
    const bool mixed = mode == "kv_slots" || mode == "kv_conflict" ||
                       mode == "caps_host_shortage" || mode == "caps_disk_shortage";
    for (uint32_t rank = 0; rank < world; ++rank) {
        devices.push_back(3 + int(rank));
        auto reply = Read(cmd, {devices.back(), rank, world}, mode);
        const bool last = rank + 1 == world;
        if (mode.rfind("pool_", 0) == 0) {
            messages.push_back({protocol::Kind::ExecutorReply, 1, 1, PoolFrame(cmd, reply, mode, last, reason)});
            continue;
        }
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
        if (mode == "truncated") reply.enabled.clear();
        if (caps) {
            if (cmd.prefix) reply.enabled.emplace_back("prefix_cache");
            if (mode == "caps_disk" || mode == "caps_disk_partial" || mode == "caps_disk_shortage") {
                reply.enabled.emplace_back("host_prefix");
                reply.enabled.emplace_back("disk_prefix");
            }
            if (mode == "caps_common") {
                reply.enabled.emplace_back("decode_graph_4");
                if (rank == 0) reply.enabled.emplace_back("decode_graph_pad_4");
            }
            if (world > 1 && rank == 0) reply.enabled.emplace_back("optional_on_root");
            if (rank) std::reverse(reply.enabled.begin(), reply.enabled.end());
            if (last) AlterFeatures(mode, reply.enabled, reason);
            expected.push_back(reply.enabled);
        }
        auto frame = protocol::EncodeReply(cmd, reply);
        if (last && (mode == "caps_count" || mode == "caps_zero" || mode == "caps_overlong")) {
            protocol::Put32(frame, protocol::kModelFeatures);
            if (mode == "caps_overlong") {
                protocol::Put32(frame, 1);
                protocol::Put32(frame, 65);
                frame.insert(frame.end(), 65, 'a');
                reason = {"invalid model string length"};
            } else {
                protocol::Put32(frame, mode == "caps_zero" ? 0 : 65);
                reason = {"invalid model feature count"};
            }
        } else if (last && mode == "caps_short") {
            frame.pop_back();
            reason = {"invalid model string length"};
        } else if (last && (mode == "caps_duplicate" || mode == "caps_name")) {
            if (mode == "caps_duplicate") std::copy_n("text", 4, frame.end() - 4);
            else frame.back() = 'A';
            reason = {"invalid model features"};
        } else if (last && mode == "truncated") {
            frame.pop_back();
            reason = {"truncated process TP integer"};
        } else if (last && (mode == "trailing" || mode == "caps_trailing")) {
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
        if (mode.rfind("pool_", 0) == 0) CheckPoolAdmission(result, world, mode == "pool_keys");
        else VerifyCapacity(result, world, mode);
        if (caps) {
            auto common = expected.front();
            if (world > 1) common.pop_back();
            if (mode == "caps_optional") common.pop_back();
            if (mode == "caps_common") {
                common.pop_back(); // 仅根卡可以隔离补齐行。
                const auto graphs = DecodeGraphs::Read(result.enabled, cmd.requestSlots);
                if (!graphs.Supports(4, 4) || graphs.Supports(3, 4))
                    throw std::runtime_error("lost exact graph or accepted partial padding");
            }
            if (result.enabled != common || result.rankFeatures != expected)
                throw std::runtime_error("wrong rank order or feature intersection");
            if (mode == "caps_greedy" || mode == "caps_sample")
                CheckAdmission(result, mode == "caps_sample");
        }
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
        if (mode != "pool_keys" && mode != "pool_values" &&
            mode != "valid" && mode != "kv_per_rank" && mode != "kv_equal" && mode != "kv_above" &&
            mode != "caps_single" && mode != "caps_common" && mode != "caps_optional" &&
            mode != "caps_prefix" && mode != "caps_disk" && mode != "caps_greedy" && mode != "caps_sample")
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
        CheckProcessContext();
        const auto world = uint32_t(std::stoul(argv[2]));
        if (world != 1 && world != 2 && world != 4) throw std::invalid_argument("invalid world");
        const std::string mode = argv[3];
        ExecutorCommand cmd{ExecutorOp::LoadModel};
        cmd.modelType = "qwen3_5";
        cmd.modelDir = argv[1];
        if (mode == "caps_prefix" || mode == "caps_mixed" || mode == "caps_host_shortage" ||
            mode.rfind("caps_disk", 0) == 0)
            cmd.prefix = PrefixOptions{};
        if (mode.rfind("kv_", 0) == 0 || mode.rfind("caps_", 0) == 0) {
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
        } else if (mode.rfind("sized_", 0) == 0) {
            SizedPools(cmd, world, mode);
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

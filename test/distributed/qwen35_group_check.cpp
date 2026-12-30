#include "distributed/process_group.h"
#include "distributed/process_sampling.h"
#include "json11.hpp"

#include <algorithm>
#include <iostream>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {
using namespace weaveinfer::distributed;
using json11::Json;

/** 任一真实设备证据不符合预期时抛出具体原因，由主程序报告失败。 */
void Check(bool ok, const char *reason) {
    if (!ok) throw std::runtime_error(reason);
}

/** 预期本次操作在发送前被拒绝。其他异常仍判失败。 */
template<class F>
void Invalid(F fn) {
    try {
        fn();
    } catch (const std::invalid_argument &) {
        return;
    }
    throw std::runtime_error("unexpectedly accepted invalid group command");
}

/** 指定请求的只读查询应返回精确原因，不能使进程组失效。 */
void Miss(ProcessGroup &group, size_t rank, RequestKey key, ExecutorCode code) {
    try {
        group.QueryWorker(rank, {ExecutorOp::QueryState, key});
    } catch (const RequestQueryError &error) {
        Check(error.key == key && error.code == code && group.State() == ProcessGroupState::Ready,
              "unexpected query error or group state");
        return;
    }
    throw std::runtime_error("expected a request query miss");
}

/**
 * 通过正式进程组加载并交错执行两个请求。A 先完成首块，B 加入混合批次后单独续算。
 * @param group 当前已启动的独立副本。
 * @param model 本地权重目录。
 * @param world 参与该副本的卡数，按 Worker 启动顺序检查。
 * @param report 保存真实词表、逐卡查询、采样及资源归还证据。
 * @param extended 启用七指令同组检查。原显存预算对照保留小分块的工作区配置。
 * @param type 从本地模型配置读取的普通 TP 执行器注册键。
 */
void Exercise(ProcessGroup &group, const std::string &model, size_t world, Json::object &report, bool extended,
              const std::string &type) {
    const bool moe = type == "qwen3_5_moe";
    ExecutorCommand load{ExecutorOp::LoadModel};
    load.modelType = type;
    if (moe) load.prefix = PrefixOptions{128, 0};
    load.modelDir = model;
    load.requestSlots = 2;
    load.prefillLimit = extended ? 512 : 8;
    const auto loaded = group.ExecuteModel(load);
    Check(loaded.rankKVPages.size() == (world > 1 ? world : 0) && loaded.vocab > (moe ? 6u : 1003u) && loaded.kvPages >= 16,
          "missing TP model or capacity");
    std::set<std::string> required{"text", "greedy", "chunked_prefill", "preempt_release",
                                   "gpu_sampling", "random_sampling"};
    if (type == "qwen2_moe") required.insert("moe");
    if (moe) required.insert("prefix_cache");
    report["model_type"] = type;
    Check(loaded.rankFeatures.size() == world &&
          std::set<std::string>(loaded.enabled.begin(), loaded.enabled.end()) == required,
          "unexpected TP features");
    Json::array ranks;
    for (const auto &names : loaded.rankFeatures) {
        Check(std::set<std::string>(names.begin(), names.end()) == required, "unexpected worker features");
        ranks.emplace_back(Json::array(names.begin(), names.end()));
    }
    report["rank_features"] = std::move(ranks);
    report["vocab"] = int(loaded.vocab);
    Json::array capacity;
    if (world == 1) capacity.push_back(int(loaded.kvPages));
    for (auto pages : loaded.rankKVPages) capacity.push_back(int(pages));
    report["capacity"] = capacity;

    const RequestKey a{{1}, 1}, b{{2}, 1};
    const auto begin = [&](RequestKey key, std::vector<uint32_t> ids) {
        ExecutorCommand cmd{ExecutorOp::BeginRequest, key};
        cmd.capacity = uint32_t(ids.size()) + 1;
        cmd.prompt = std::move(ids);
        const auto init = group.ExecuteModel(cmd);
        Check(init.HasUsageFrom(world) && init.usage.slots == 1 && !init.usage.pages, "invalid begin");
    };
    const auto end = [&](RequestKey key) {
        ExecutorCommand cmd{ExecutorOp::EndRequest, key};
        cmd.reason = FinishReason::LENGTH;
        const auto done = group.ExecuteModel(cmd);
        Check(done.HasUsageFrom(world) && !done.usage.slots && !done.usage.pages, "incomplete release");
    };
    const auto plan = [](RequestKey key, uint32_t start, uint32_t count, bool trace) {
        ExecutorCommand cmd{ExecutorOp::ExecuteBatch, key};
        cmd.phase = start ? Phase::Decode : Phase::Prefill;
        cmd.start = start;
        cmd.count = count;
        cmd.step = start ? 2 : 1;
        cmd.trace = trace;
        return cmd;
    };
    const auto sample = [&](const ExecutorReply &reply, uint32_t computed, bool trace) {
        Check(reply.HasUsageFrom(world) && reply.vocab == loaded.vocab && reply.token < reply.vocab &&
              reply.computed == computed && reply.usage.slots == 1 && reply.usage.pages == 1 &&
              reply.logits.size() == (trace ? reply.vocab : 0u), "wrong TP step or result");
        if (trace)
            Check(reply.token == SampleCpuRow(reply.logits, SamplingParameters{}, 0.0), "wrong global argmax");
        return int(reply.token);
    };

    Invalid([&] { group.QueryWorker(world, {ExecutorOp::QueryState}); });
    Invalid([&] { group.QueryWorker(0, {ExecutorOp::ClearCache}); });
    if (world > 1) Invalid([&] { group.ExecuteModel({ExecutorOp::QueryState}); });
    const uint32_t token = moe ? 3 : 1000;
    begin(a, {token, token + 1});
    const int a1 = sample(group.ExecuteModel(plan(a, 0, 2, true)), 2, true);
    Miss(group, world - 1, {a.uuid, 2}, ExecutorCode::GENERATION_MISMATCH);
    // 兼容组批未启用前缀，清理应返回操作级拒绝。随后 B 加入，A 仍能按原位置续算。
    if (type == "qwen3" || type == "qwen2_moe") {
        try {
            group.ExecuteModel({ExecutorOp::ClearCache});
            throw std::runtime_error("disabled cache clear succeeded");
        } catch (const CacheClearRejected &failure) {
            Check(failure.confirmedRanks == world && failure.detail.code == ExecutorCode::UNSUPPORTED && failure.detail.scope == ErrorScope::Operation &&
                  failure.origin && failure.origin->op == ExecutorOp::ClearCache,
                  "unexpected clear failure");
            report["clear_rejection"] = failure.detail.message;
            Check(group.State() == ProcessGroupState::Ready, "unsupported clear terminated the group");
        }
        for (size_t rank = 0; rank < world; ++rank) {
            const auto current = group.QueryWorker(rank, {ExecutorOp::QueryState, a});
            Check(current.computed == 2 && current.usage.pages == 1 && current.usage.slots == 1,
                  "unsupported clear changed active request");
        }
    }
    begin(b, {token + 1, token + 2, token + 3});
    const auto mixed = group.ExecuteModelBatch({plan(a, 2, 1, false), plan(b, 0, 3, false)});
    Check(mixed.size() == 2, "invalid mixed batch");
    const int a2 = sample(mixed[0], 3, false), b1 = sample(mixed[1], 3, false);

    Json::array states, budgets;
    for (size_t rank = 0; rank < world; ++rank) {
        auto progressResult = group.QueryWorkerAsync(rank, {ExecutorOp::QueryState, b});
        ExecutorCommand usage{ExecutorOp::QueryState};
        usage.memoryStats = true;
        auto resourceResult = group.QueryWorkerAsync(rank, usage);
        const auto resources = resourceResult.get();
        const auto progress = progressResult.get();
        Check(progress.computed == 3 && progress.usage.pages == 1 && progress.usage.slots == 1 &&
              resources.usage.slots == 2 && resources.usage.pages == 2 && resources.memory &&
              resources.memory->storage.kvPool, "wrong per-worker progress or usage");
        // 复用已有逐卡查询，用十进制字符串保留完整 64 位字节数。
        const auto &stats = *resources.memory;
        budgets.push_back(Json::array{int(rank), std::to_string(stats.deviceTotal), std::to_string(stats.managed),
                                      std::to_string(stats.remaining), std::to_string(stats.storage.kvPool),
                                      std::to_string(stats.storage.convolution), std::to_string(stats.storage.recurrent)});
        states.push_back(Json::array{int(rank), int(progress.computed), int(resources.usage.pages),
                                    int(resources.usage.slots)});
    }
    report["states"] = states;
    report["worker_budgets"] = std::move(budgets);
    end(a);
    Miss(group, 0, a, ExecutorCode::REQUEST_NOT_FOUND);
    const int b2 = sample(group.ExecuteModel(plan(b, 3, 1, true)), 4, true);
    report["samples"] = Json::array{a1, a2, b1, b2};
    end(b);

    if (extended) {
        // 让第二个请求留下一个未计算位置，验证大分块不会提前采样或串用第一行的结果。
        const RequestKey c{{3}, 1}, d{{4}, 1};
        begin(c, {1000, 1001});
        Check(sample(group.ExecuteModel(plan(c, 0, 2, true)), 2, true) == a1, "changed first sample");
        begin(d, std::vector<uint32_t>(513, 1002));
        auto chunk = plan(d, 0, 512, false);
        chunk.step = 0;
        const auto rows = group.ExecuteModelBatch({plan(c, 2, 1, false), chunk});
        Check(rows.size() == 2 && rows[1].HasUsageFrom(world) && rows[1].computed == 512 &&
              rows[1].usage.pages == 4 && rows[1].logits.empty(), "wrong mixed chunk progress");
        const auto decoded = sample(rows[0], 3, false);
        Json::array progress;
        for (size_t rank = 0; rank < world; ++rank) {
            const auto first = group.QueryWorker(rank, {ExecutorOp::QueryState, c});
            const auto second = group.QueryWorker(rank, {ExecutorOp::QueryState, d});
            progress.emplace_back(Json::array{int(rank), int(first.computed), int(first.usage.pages),
                                               int(second.computed), int(second.usage.pages)});
        }
        end(c);
        chunk.start = 512;
        chunk.step = 1;
        chunk.count = 1;
        chunk.trace = true;
        const auto last = group.ExecuteModel(chunk);
        Check(last.HasUsageFrom(world) && last.computed == 513 && last.usage.pages == 5 &&
              last.logits.size() == loaded.vocab && last.token == SampleCpuRow(last.logits, SamplingParameters{}, 0.0),
              "bad suffix after mixed chunk");
        end(d);
        report["chunk_progress"] = std::move(progress);
        report["chunk_samples"] = Json::array{decoded, int(last.token)};
    }
    // 实际清理只适用于已接入的执行器，操作级拒绝单独记录。
    if (extended || moe) {
        const auto cleared = group.ExecuteModel({ExecutorOp::ClearCache});
        Check(cleared.HasUsageFrom(world) && !cleared.usage.pages && !cleared.usage.slots, "incomplete clear");
        report["cleared"] = true;
    }
    for (size_t rank = 0; rank < world; ++rank) {
        const auto idle = group.QueryWorker(rank, {ExecutorOp::QueryState});
        Check(!idle.usage.slots && !idle.usage.pages && !idle.usage.bytes, "resource still held");
    }
    Check(group.ExecuteModel({ExecutorOp::UnloadModel}).HasUsageFrom(world), "unconfirmed unload");
}

/**
 * 用同一进程组的两次真实加载核对非排队请求的采样准入。第一轮仅根卡不分配随机采样工作区。
 * @param group 已经握手的真实 TP2 或 EP2 进程组，测试前后都不替换 Worker。
 * @param model 两轮使用同一份模型权重。
 * @param ep 为真时检查自动选卡，否则检查普通初始化和抢占后的重算提交。
 * @param report 保存两轮结果。首轮拒绝前后的探测帧序号由 Python 根据每卡实收记录复核。
 */
void SamplingAdmission(ProcessGroup &group, const std::string &model, bool ep, Json::object &report) {
    ExecutorCommand load{ExecutorOp::LoadModel};
    load.modelType = ep ? "qwen3_5_moe" : "qwen3_5";
    load.modelDir = model;
    load.requestSlots = 2;
    load.prefillLimit = 4;
    const auto supports = [](const FeatureSet &features) {
        return std::find(features.begin(), features.end(), "random_sampling") != features.end();
    };
    const auto submit = [&](const ExecutorCommand &cmd) {
        return ep ? group.ExecuteExpertControlAsync(std::nullopt, cmd).get() : group.ExecuteModel(cmd);
    };
    const auto refuse = [&](auto call) {
        try {
            call();
        } catch (const std::invalid_argument &error) {
            Check(std::string(error.what()) == "unsupported model feature: random_sampling",
                  "wrong sampling rejection");
            return;
        }
        throw std::runtime_error("missing sampling rejection");
    };

    Json::array samples;
    for (int pass = 0; pass < 2; ++pass) {
        const auto loaded = group.ExecuteModel(load);
        Check(loaded.rankFeatures.size() == 2 && supports(loaded.rankFeatures[0]) == bool(pass) &&
              supports(loaded.rankFeatures[1]) && supports(loaded.enabled) == bool(pass),
              "wrong sampling capability after load");

        ExecutorCommand begin{ExecutorOp::BeginRequest, {{uint8_t(30 + pass)}, 1}};
        begin.capacity = 8;
        begin.prompt = {2, 5, 7};
        begin.sampling.temperature = 1;
        begin.sampling.topK = 1;
        ExecutorCommand plan{ExecutorOp::ExecuteBatch, begin.key};
        plan.phase = Phase::Prefill;
        plan.count = 3;
        plan.step = 1;
        if (!pass) {
            group.Ping();
            refuse([&] { submit(begin); });
            group.Ping();
            if (!ep) {
                auto restore = begin;
                restore.key.generation = 2;
                auto first = plan;
                first.key = restore.key;
                Check(IsRecomputeStart(restore, first), "invalid restore case");
                refuse([&] { group.ExecuteRestoreBatchAsync(restore, {first}, nullptr).get(); });
                group.Ping();
            }
            for (size_t rank = 0; rank < 2; ++rank) {
                const auto usage = group.QueryWorker(rank, {ExecutorOp::QueryState}).usage;
                Check(!usage.slots && !usage.pages, "rejected request occupied GPU");
                Miss(group, rank, begin.key, ExecutorCode::REQUEST_NOT_FOUND);
            }
            begin.sampling = {};
        }

        const auto started = submit(begin);
        Check(started.usage.slots == 1 && !started.usage.pages && !started.computed &&
              (!ep || started.expertOwner == 0), "wrong greedy admission or expert owner");
        const auto batch = ep ? group.ExecuteRoutedBatchAsync({plan}).get() : group.ExecuteModelBatch({plan});
        Check(batch.size() == 1 && batch.front().computed == 3 && batch.front().token < loaded.vocab &&
              batch.front().usage.pages == 1 && (!ep || batch.front().expertOwner == started.expertOwner),
              "unexpected result after admission");
        samples.push_back(int(batch.front().token));
        ExecutorCommand end{ExecutorOp::EndRequest, begin.key};
        end.reason = FinishReason::LENGTH;
        const auto released = submit(end);
        Check(!released.usage.slots && !released.usage.pages, "request leaked");
        Check(group.ExecuteModel({ExecutorOp::UnloadModel}).HasUsageFrom(2), "admission unload failed");
    }
    report["samples"] = std::move(samples);
    report["model_type"] = load.modelType;
}

} // namespace

int main(int argc, char **argv) {
    Json::object report{{"status", "FAIL"}, {"backend", "process/qwen35-group"}};
    try {
        const std::string last = argv[argc - 1];
        const bool admission = last.rfind("--sampling=", 0) == 0;
        const bool contract = admission || last.rfind("--contract=", 0) == 0;
        const auto type = contract ? last.substr(11) : "qwen3_5";
        Check(type == "qwen3_5" || type == "qwen3_5_moe" || type == "qwen3" || type == "qwen2_moe",
              "unsupported contract model");
        const bool extended = last == "--long-mixed" || (contract && type == "qwen3_5");
        const int end = argc - int(extended || contract);
        Check((contract && end == 4) || end == 5 || end == 7, "expected worker model and TP devices");
        if (contract) report["backend"] = "process/model-contract";
        ProcessGroupOptions options;
        options.workerPath = argv[1];
        if (admission) {
            Check(end == 5 && (type == "qwen3_5" || type == "qwen3_5_moe"), "expected two admission devices");
            options.expertParallel = type == "qwen3_5_moe";
            options.expertRoundRobin = options.expertParallel;
            options.heartbeatIntervalMs = 120000;
        }
        if (contract) {
            options.startupModelType = type;
            options.startupModelDir = argv[2];
        }
        for (int i = 3; i < end; ++i) options.devices.push_back(std::stoi(argv[i]));
        options.operationTimeoutMs = 30000;
        options.shutdownTimeoutMs = 30000;
        // 仅本项设备验证启用设计中的评估参数，检查正常执行、未命中和收尾均可使用同一协议。
        options.releaseRetry = {10000, 2};
        options.queryRetry = {10000, 2};
        options.pageSize = 128;
        options.cacheTokens = 2048;
        ProcessGroup group;
        group.Start(options);
        const auto workers = group.Workers();
        Check(workers.size() == options.devices.size(), "invalid worker count");
        Json::array devices;
        for (const auto &worker : workers) devices.push_back(worker.device);
        report["devices"] = devices;
        if (admission) SamplingAdmission(group, argv[2], options.expertParallel, report);
        else Exercise(group, argv[2], workers.size(), report, extended, type);
        group.Stop();
        Check(group.Workers().empty() && group.State() == ProcessGroupState::Stopped && group.LastError().empty(),
              "group shutdown failed");
        report["shutdown"] = true;
        report["status"] = "PASS";
    } catch (const std::exception &error) {
        report["reason"] = error.what();
    }
    std::cout << Json(report).dump() << std::endl;
    return report.at("status").string_value() == "PASS" ? 0 : 1;
}

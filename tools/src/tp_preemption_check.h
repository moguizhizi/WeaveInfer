#pragma once

#include "distributed/kv_preemption.h"
#include "distributed/process_generation.h"
#include "../../src/distributed/executor_protocol.h"
#include "json11.hpp"

namespace weaveinfer::distributed::preemption_check {

/** 任一账目不一致都让当前主机用例失败，保留错误原因。 */
inline void Require(bool valid, const std::string &reason) {
    if (!valid) throw std::runtime_error(reason);
}

/**
 * 用 TP4 小容量回执驱动同步生成。尾页最后一个位置可用，超限前必须收尾并允许会话复用。
 * @param mode 关闭前缀缓存、只上报立即可用页，或同时上报安全余量。
 * @param report 保存实际交付、增长失败原因及两次请求的执行和归还次数。
 */
inline void CheckDirectGrowth(const std::string &mode, json11::Json::object &report) {
    const bool safe = mode == "direct_safe";
    Require(safe || mode == "direct_plain" || mode == "direct_ready", "unknown direct growth check");
    std::optional<PrefixOptions> cache;
    if (mode != "direct_plain") cache = PrefixOptions{128};
    constexpr size_t world = 4;
    const std::vector<uint32_t> prompt(127, 5);
    int batches = 0, releases = 0;
    GenerationBackend backend;
    backend.ranks = world;
    backend.residentPageTokens = 128;
    backend.validate = [](const auto &, const auto &, uint32_t) {};
    backend.submit = [&](const ExecutorCommand &cmd, const GenerationInput &) {
        ExecutorReply row{32};
        if (cmd.op == ExecutorOp::LoadModel) {
            row.kvPages = 1;
            row.rankKVPages = {8, 7, 1, 6};
            return row;
        }
        const bool compute = cmd.op == ExecutorOp::ExecuteBatch;
        if (compute) {
            const bool first = batches % 2 == 0;
            Require(batches < 2 * (releases + 1) && cmd.step == (first ? 1u : 2u) &&
                    cmd.start == (first ? 0 : prompt.size()) && cmd.count == (first ? prompt.size() : 1),
                    "unexpected KV growth submitted");
            ++batches;
            row.computed = cmd.start + cmd.count;
            row.token = 8 + uint32_t(cmd.step);
            row.usage = {1, 1, 0};
        } else if (cmd.op == ExecutorOp::BeginRequest) {
            row.usage.slots = 1;
        } else if (cmd.op == ExecutorOp::EndRequest) {
            Require(cmd.reason == (releases ? FinishReason::LENGTH : FinishReason::ERROR) &&
                    batches == 2 * (releases + 1), "unexpected direct request cleanup");
            ++releases;
        } else Require(cmd.op == ExecutorOp::UnloadModel, "unexpected growth operation");

        if (cache && (compute || cmd.op == ExecutorOp::EndRequest)) {
            row.readyPages = compute ? 0 : 1;
            if (safe) row.safePages = row.readyPages;
        }
        std::vector<protocol::Message> messages(world);
        for (size_t rank = 0; rank < world; ++rank)
            messages[rank].payload = protocol::EncodeReply(cmd, row, rank);
        if (compute) return protocol::DecodeGroupPlanReplies({cmd}, messages, world).front();
        return protocol::DecodeGroupControlReply(cmd, messages, world);
    };

    ProcessGeneration session(std::move(backend), "host", "growth", 2048, 0.9, {1, 2048}, {}, cache);
    GenerationOptions options;
    options.maxNewTokens = 3;
    std::vector<int> delivered;
    std::string failure;
    try {
        session.Generate(prompt, options, "10112233445546778899aabbccddeeff", false,
                         [&](uint32_t token, const std::vector<float> &) { delivered.push_back(int(token)); }, {});
    } catch (const std::runtime_error &error) {
        failure = error.what();
    }
    session.RequireIdle();
    Require(failure == "next generation step exceeds resident KV capacity" && releases == 1 &&
            delivered == std::vector<int>{9, 10}, "incorrect direct growth boundary");

    options.maxNewTokens = 2;
    const auto next = session.Generate(prompt, options, "20112233445546778899aabbccddeeff", false, {}, {});
    Require(next.finishReason == "length" && next.tokenIds == std::vector<uint32_t>{9, 10} &&
            releases == 2, "failed to reuse direct session");
    session.Unload();
    report["failure"] = failure;
    report["delivered"] = delivered;
    report["next"] = std::vector<int>(next.tokenIds.begin(), next.tokenIds.end());
    report["batches"] = batches;
    report["releases"] = releases;
}

/**
 * 检查当前物理占用和单请求下一位置的差别，卡内池规格一致。场景输入由主机固定提供。
 * @param mode 尾页、跨页、单池上限或账目异常。
 * @param report 保存实际判定和本次采用的位置、占用，不记录虚构的设备结果。
 */
inline void CheckProgress(const std::string &mode, json11::Json::object &report) {
    if (mode.rfind("direct_", 0) == 0) return CheckDirectGrowth(mode, report);
    ResidentKVPools pools(4, {4, 128}, {8, 4, 7, 5});
    uint32_t computed = 384;
    uint64_t occupied = 4;
    if (mode == "tail") computed = 511;
    else if (mode == "fits") occupied = 3;
    else if (mode == "full") computed = 512;
    else if (mode == "bad_total") occupied = 5;
    else if (mode == "bad_held") occupied = 2;
    else if (mode == "unconfirmed") pools = {};
    else if (mode == "max_position") {
        pools = ResidentKVPools(1, {UINT32_MAX, 1}, {});
        occupied = computed = UINT32_MAX;
    } else if (mode != "busy") throw std::invalid_argument("unknown KV progress check");

    report["computed"] = static_cast<long long>(computed);
    report["occupied"] = static_cast<long long>(occupied);
    try {
        const auto result = pools.CheckNext(computed, occupied);
        report["verdict"] = result == KVStepAvailability::Writable ? "writable" :
                            result == KVStepAvailability::Busy ? "busy" : "exceeded";
    } catch (const std::logic_error &error) {
        report["verdict"] = error.what();
    }
}

/**
 * 直接向公共试算函数提供不同页池和共享来源。每项都核实返回顺序、原始引用及容量。
 * @param mode 本次独立缺口、持有者或非法输入场景。
 * @param report 记录实际名单，非法输入场景仅记录拒绝原因。
 */
inline void CheckPlan(const std::string &mode, json11::Json::object &report) {
    std::vector<KVPreemptionRow> rows;
    std::vector<uint64_t> free{0, 0};
    std::vector<std::vector<uint64_t>> held{{12, 12}, {12, 12}, {8, 8}, {4, 4}};
    for (uint8_t id = 1; id <= 4; ++id)
        rows.push_back({id, {{id}, 1}, id, RequestPriority{}, true, {1, 1}});
    std::vector<uint64_t> expected{4};
    std::string rejection;
    PrefixReferences refs;
    const bool shared = mode == "shared" || mode == "shared_last" || mode == "shared_outside";
    if (shared) {
        // D 的四页来自 C，C 的前四页还可能由名单外的 A 持有。
        refs.Attach(rows[2].key, 2, 8, 0, {});
        refs.Attach(rows[3].key, 2, 4, 4, {rows[2].key, rows[2].key});
        refs.Attach(rows[0].key, 2, 12, mode == "shared_outside" ? 4 : 0,
                    mode == "shared_outside" ? std::vector<RequestKey>(2, rows[2].key) : std::vector<RequestKey>{});
        refs.Attach(rows[1].key, 2, 12, 0, {});
        expected = {3};
        if (mode != "shared") {
            for (auto &row : rows) row.need = {8, 8};
            expected = mode == "shared_last" ? std::vector<uint64_t>{3, 4} : std::vector<uint64_t>{3, 2};
        }
    } else if (mode == "two") {
        for (auto &row : rows) row.need = {10, 10};
        expected = {4, 3};
    } else if (mode == "one_survivor") {
        for (auto &row : rows) row.need = {13, 13};
        expected = {4, 3, 2};
    } else if (mode == "split") {
        rows[0].need = {1, 5};
        rows[1].need = {5, 1};
        rows[2].need = {5, 5};
        expected = {4, 3};
    } else if (mode == "unhelpful") {
        free = {0, 1};
        held[3] = {0, 4};
        expected = {3};
    } else if (mode == "priority") {
        rows[1].priority = RequestPriority("18446744073709551616");
        expected = {2};
    } else if (mode == "readmitted") {
        rows[0].admission = 5;
        expected = {1};
    } else if (mode == "tie") {
        rows[1].priority = rows[2].priority = RequestPriority("5");
        expected = {3};
    } else if (mode == "unsafe") {
        rows[3].recoverable = false;
        expected = {3};
    } else if (mode == "no_fit") {
        for (auto &row : rows) row.need = {25, 25};
        expected.clear();
    } else if (mode == "already_free") {
        free = {1, 1};
        expected.clear();
    } else if (mode == "last") {
        rows.erase(rows.begin() + 1, rows.end());
        expected.clear();
    } else if (mode == "missing_pool" || mode == "duplicate") {
        if (mode == "missing_pool") rows[3].need.pop_back();
        else rows[3].key.uuid = rows[0].key.uuid;
        rejection = "invalid KV preemption snapshot";
    } else if (mode == "overflow") {
        free[1] = UINT64_MAX;
        rejection = "KV preemption credit overflow";
    } else if (mode != "one") throw std::invalid_argument("unknown preemption check");

    const auto before = free;
    auto reclaim = [&](const KVPreemptionRow &row, size_t pool, const std::set<RequestId> &excluded) {
        const auto stillHeld = shared ? refs.Shared(row.key, pool, excluded) : 0;
        return held.at(row.order - 1).at(pool) - stillHeld;
    };
    std::vector<uint64_t> plan;
    try {
        plan = PlanKVPreemption(rows, free, reclaim);
    } catch (const std::exception &error) {
        Require(!rejection.empty() && rejection == error.what(), error.what());
        report["rejected"] = rejection;
        return;
    }
    json11::Json::array ids;
    for (const auto order : plan) ids.emplace_back(int(order));
    report["victims"] = std::move(ids);
    Require(rejection.empty() && expected == plan && before == free, "wrong KV preemption proposal");
    if (shared) Require(refs.Shared(rows[3].key, 1) == 4, "trial released a live reference");
}

/**
 * 以小容量主机回执驱动正式连续组批入口。TP4 第 2 卡限制共同容量，其他卡的余量不得抵扣。
 * @param mode 共享前缀下按顺序或优先级抢占、末卡归还错误、单请求无解。
 * @param report 保存实际交付 Token、抢占对象、成功重入次数或故障边界。
 * @param control 检查器现有的逐卡控制消息编解码，只有加载使用直接注入的小容量。
 */
template<class Control>
void CheckFlow(const std::string &mode, json11::Json::object &report, Control control) {
    const bool priority = mode == "flow_priority";
    const bool broken = mode == "flow_incomplete";
    const bool alone = mode == "flow_alone";
    Require(priority || broken || alone || mode == "flow_fcfs", "unknown preemption flow");
    constexpr size_t world = 4;
    const uint32_t victim = priority ? 1 : 2;
    uint32_t releases = 0, resumes = 0, batches = 0;
    std::map<uint32_t, RequestKey> live;
    std::map<uint32_t, std::vector<uint32_t>> tokens;
    std::set<uint32_t> finished;
    auto number = [](const RequestKey &key) { return uint32_t(key.uuid[0] >> 4); };
    GenerationBackend backend;
    backend.ranks = world;
    backend.residentPageTokens = 128;
    backend.validate = [](const auto &, const auto &, uint32_t) {};
    backend.submit = [&](const ExecutorCommand &cmd, const GenerationInput &) {
        ExecutorReply reply{32};
        const auto id = number(cmd.key);
        if (cmd.op == ExecutorOp::LoadModel) {
            reply.kvPages = alone ? 1 : 4;
            reply.rankKVPages = {8, 7, reply.kvPages, 6};
            return reply;
        }
        if (cmd.op == ExecutorOp::BeginRequest) {
            Require(live.emplace(id, cmd.key).second, "duplicate allocation");
            reply.usage.slots = 1;
            if (cmd.key.generation > 1) {
                Require(id == victim && cmd.key.generation == 2 && releases == 1 && !resumes &&
                        cmd.step == tokens[id].size() && cmd.prompt.size() == 384 + cmd.step &&
                        std::equal(tokens[id].begin(), tokens[id].end(), cmd.prompt.begin() + 384),
                        "incorrect recompute history");
                ++resumes;
            } else if (id == 2) {
                Require(batches == 1 && live.count(1), "missing first prefix holder");
                reply.computed = 128;
                reply.usage.pages = reply.sharedPages = 1;
                reply.sharedWith = {live.at(1)};
            }
        } else if (cmd.release || cmd.op == ExecutorOp::EndRequest) {
            Require(live.at(id) == cmd.key, "wrong cleanup generation");
            if (cmd.release) {
                Require(!alone && batches == 3 && live.size() == 2 && id == victim && !releases,
                        "wrong victim or release before capacity exhaustion");
                ++releases;
                report["victim"] = int(id);
                reply.sharedPages = 1;
            }
            live.erase(id);
        } else Require(cmd.op == ExecutorOp::UnloadModel && live.empty(), "unexpected control operation");
        return control(cmd, reply, world, broken && cmd.release ? "occupied" : "");
    };
    backend.batch = [&](const std::vector<ExecutorCommand> &plans) {
        ++batches;
        std::vector<ExecutorReply> replies;
        for (const auto &cmd : plans) {
            const auto id = number(cmd.key);
            Require(live.at(id) == cmd.key && (!broken || !releases), "used unconfirmed allocation");
            if (batches == 2 && id == 2) Require(cmd.start == 128, "shared prefix recomputed");
            ExecutorReply reply{32};
            reply.computed = cmd.start + cmd.count;
            reply.usage = {(reply.computed + 127) / 128, 1, 0};
            if (cmd.step) reply.token = uint32_t(id * 8 + cmd.step);
            replies.push_back(reply);
        }
        std::vector<protocol::Message> messages;
        for (size_t rank = 0; rank < world; ++rank)
            messages.push_back({protocol::Kind::ExecutorReply, 11, 9, protocol::EncodePlanReplies(plans, replies, rank)});
        return protocol::DecodeGroupPlanReplies(plans, messages, world);
    };

    ProcessGeneration session(std::move(backend), "host", "preemption", 128, 0.9,
                              {alone ? 1u : 2u, 256}, {priority}, PrefixOptions{128});
    GenerationOptions options;
    options.maxNewTokens = 2;
    GenerationEvents events;
    events.token = [&](uint32_t id, uint32_t token, const auto &) { tokens[id].push_back(token); };
    events.done = [&](uint32_t id, const GenerationResult &result, const std::string &error) {
        Require(!live.count(id) && finished.insert(id).second && result.tokenIds == tokens[id],
                "incorrect delivery after KV exhaustion");
        if (alone && id == 1) {
            Require(result.admitted && result.finishReason == "error" &&
                    error == "next generation step exceeds resident KV capacity", "wrong growth diagnosis");
            report["failure"] = error;
        } else Require(error.empty() && result.finishReason == "length", "unexpected request error");
    };
    session.Enqueue(1, "10112233445546778899aabbccddeeff", std::vector<uint32_t>(alone ? 128 : 384, 6),
                    options, RequestPriority(priority ? "7" : "0"));
    session.Advance(events);
    if (alone) {
        options.maxNewTokens = 1;
        session.Enqueue(3, "30112233445546778899aabbccddeeff", {6}, options);
        session.Advance(events);
        Require(!session.RunningCount() && session.NextWaiting() == 3 && finished.count(1) &&
                live.empty() && batches == 1 && !releases && tokens[1] == std::vector<uint32_t>{9},
                "infeasible plan preempted or lost the admitted request");
        session.Advance(events);
        Require(finished.size() == 2 && tokens[3] == std::vector<uint32_t>{25}, "capacity failure leaked to peer");
    } else {
        session.Enqueue(2, "20112233445546778899aabbccddeeff", std::vector<uint32_t>(384, 6), options);
        session.Advance(events);
        session.Advance(events);
        if (broken) {
            std::string failure;
            try { session.Advance(events); } catch (const std::runtime_error &error) { failure = error.what(); }
            Require(failure == "rank=3 invalid executor progress or usage" && batches == 3 && releases == 1 &&
                    finished.empty() && !resumes, "scheduled after incomplete release");
            report["failure"] = failure;
            return;
        }
        for (int i = 0; i < 12 && finished.size() != 2; ++i) session.Advance(events);
        Require(finished.size() == 2 && resumes == 1 && tokens[1] == std::vector<uint32_t>{9, 10} &&
                tokens[2] == std::vector<uint32_t>{17, 18}, "missing or duplicated recompute output");
        report["resumes"] = int(resumes);
    }
    session.RequireIdle();
    session.Unload();
    for (const auto &entry : tokens) {
        json11::Json::array values;
        for (auto token : entry.second) values.emplace_back(int(token));
        report["tokens_" + std::to_string(entry.first)] = std::move(values);
    }
}

} // namespace weaveinfer::distributed::preemption_check

#include "distributed/process_generation.h"
#include "distributed/executor_failure.h"
#include <algorithm>
#include <iomanip>
#include <iostream>

using namespace weaveinfer::distributed;
using namespace weaveinfer::distributed::protocol;

namespace {
void Check(bool ok, const char *why) {
    if (!ok) throw std::runtime_error(why);
}

/** 检查本卡输入非法时未误交给设备。 */
template<class F> void Refused(F call) {
    try {
        call();
    } catch (const std::logic_error &) {
        return;
    } catch (const std::runtime_error &) {
        return;
    }
    throw std::runtime_error("expected expert protocol rejection");
}

/**
 * 用两份不等大的主机容量回执驱动正式调度器。首项用尽卡 0，次项只能分配到卡 1。
 * @param misroute 为真时模拟错误的归属回执，必须在向设备提交批次前终止。
 */
void CheckAdmission(bool misroute) {
    GenerationBackend backend;
    backend.ranks = 1;
    backend.expertWorld = 2;
    backend.residentPageTokens = 128;
    backend.validate = [](const auto &, const auto &, uint32_t) {};
    size_t opened = 0, closed = 0, batches = 0, delivered = 0;
    backend.submit = [&](const ExecutorCommand &cmd, const GenerationInput &) {
        ExecutorReply reply{16};
        if (cmd.op == ExecutorOp::LoadModel) {
            reply.kvPages = 2;
            reply.rankKVPages = {2, 3};
            reply.rankKVPools = {{{1, 2, 4}}, {{1, 4, 3}}};
            reply.rankFeatures.resize(2);
        } else if (cmd.op == ExecutorOp::BeginRequest) {
            Check(opened < 2 && cmd.expertEligible == std::vector<bool>{opened == 0, true}, "bad EP mask");
            reply.expertOwner = misroute ? 0 : opened;
            reply.usage.slots = 1;
            ++opened;
        } else if (cmd.op == ExecutorOp::EndRequest) {
            Check(cmd.reason == FinishReason::LENGTH, "wrong finish");
            ++closed;
        } else {
            Check(cmd.op == ExecutorOp::UnloadModel && closed == 2, "unexpected EP control");
            reply.rankUsage.resize(2);
        }
        return reply;
    };
    backend.batch = [&](const std::vector<ExecutorCommand> &plans) {
        ++batches;
        Check(plans.size() == 2 && batches <= 2, "split an admissible expert batch");
        std::vector<ExecutorReply> rows;
        for (const auto &plan : plans) {
            Check(plan.start == (batches == 1 ? 0u : 160u) && plan.count == (batches == 1 ? 160u : 1u),
                  "incorrect EP range");
            ExecutorReply reply{16};
            reply.computed = plan.start + plan.count;
            reply.usage.pages = 2;
            reply.usage.slots = 1;
            reply.token = plan.key.uuid[0] >> 4;
            if (plan.trace) reply.logits.resize(16);
            rows.push_back(std::move(reply));
        }
        return rows;
    };

    ProcessGeneration generation(std::move(backend), "host", "qwen3_5_moe", 512, 0.9, {2, 1024});
    Check(generation.ResidentCapacity(0) == 2 && generation.ResidentCapacity(1) == 3,
          "collapsed EP owner capacities");
    GenerationEvents events;
    events.done = [&](uint32_t id, const GenerationResult &result, const std::string &error) {
        Check(error.empty() && result.tokenIds == std::vector<uint32_t>{id, id} && result.finishReason == "length",
              "wrong expert output");
        ++delivered;
    };
    GenerationOptions options;
    options.maxNewTokens = 2;
    for (uint32_t id = 1; id <= 2; ++id)
        generation.Enqueue(id, std::to_string(id) + "0112233445546778899aabbccddeeff",
                           std::vector<uint32_t>(160, id), options);

    if (misroute) {
        Refused([&] { generation.Advance(events); });
        Check(opened == 2 && !batches && !delivered, "misrouted EP execution");
        return;
    }
    generation.Advance(events);
    Check(batches == 1 && generation.WorkerPages(0) == 2 && generation.WorkerPages(1) == 2,
          "incorrect activity per rank");
    generation.Advance(events);
    Check(batches == 2 && delivered == 2 && !generation.WorkerPages(0) && !generation.WorkerPages(1),
          "unreleased expert pages");
    generation.Unload();
}

/**
 * 在主机按卡验证续算、增长保护及撤回边界。每次只创建一轮独立的调度预算。
 * @param mode 用例名称，未知值直接失败。
 */
void BudgetCase(const std::string &mode) {
    GenerationBudget room({2, 128}, 4, 1024, 4, 512, 0, std::nullopt, {}, std::nullopt, {2, 4});
    if (mode == "budget_independent") {
        room.Debit(0, 256, 256, true, 256, 0);
        room.Debit(0, 512, 512, true, 512, 1);
        const auto left = room.Available();
        Check(!left.pages && left.slots == 2 && left.stateSlots == 2 && left.tokens == 256, "bad shared limits");
    } else if (mode == "budget_growth" || mode == "budget_withdraw") {
        room.Hold(127, 0);
        room.Debit(127, 1, 130, false, 0, 0);
        Check(room.Eligible(1) == std::vector<bool>{false, true} && room.Continuation(128, 0, 0, 0) == 128,
              "growth must protect only from newcomers");
        if (mode == "budget_withdraw") {
            room.Withdraw(127, 1, 130, 0, 0, 0);
            Check(room.Available().tokens == 1024 && room.Available().slots == 3 &&
                  room.Eligible(1) == std::vector<bool>{true, true}, "incorrect growth withdrawal");
        }
    } else if (mode == "budget_tail") {
        room.Hold(129, 0);
        Check(room.Continuation(129, 400, 0, 0) == 127, "unused tail lost");
    } else if (mode == "budget_depleted") {
        room.Hold(256, 0);
        Check(room.Continuation(256, 0, 0, 0) == 0, "cross-rank continuation");
        Refused([&] { room.Debit(256, 1, 300, false, 0, 0); });
    } else if (mode == "budget_planned") {
        room.HoldPlanned(128, 129, 0);
        Check(room.Eligible(1) == std::vector<bool>{false, true}, "lost planned range");
    } else if (mode == "budget_missing") {
        Refused([&] { room.Hold(128); });
    } else if (mode == "budget_rank") {
        Refused([&] { room.Debit(0, 1, 1, true, 1, 2); });
    } else if (mode == "budget_capacity") {
        Refused([] { GenerationBudget bad({2, 128}, 2, 512, 2, 512, 0, {}, {}, {}, {3, 4}); });
    } else if (mode == "budget_ready") {
        Refused([&] { room.RefreshReady(1); });
    } else if (mode == "budget_shrink") {
        room.Hold(128, 0);
        Check(room.Allowance(0, room.Available(), 400, 0, true) == 128, "oversized first chunk");
        room.Debit(0, 128, 400, true, 400, 0);
        room.Withdraw(0, 128, 400, 400, 0, 0);
        Check(room.Eligible(1) == std::vector<bool>{true, true} && room.Available().slots == 2,
              "withdrawal returned held slot");
    } else if (mode == "budget_owner" || mode == "budget_owner_full" || mode == "budget_owner_busy") {
        ResidentKVPools limits(2, {2, 128}, {2, 3}, {{{1, 2, 4}}, {{1, 4, 3}}});
        const size_t owner = mode == "budget_owner_full" ? 0 : 1;
        const auto occupied = mode == "budget_owner_busy" ? 3u : 2u;
        const auto expected = !owner ? KVStepAvailability::Exceeded :
            occupied == 3 ? KVStepAvailability::Busy : KVStepAvailability::Writable;
        Check(limits.CheckNext(256, occupied, 1, owner) == expected, "wrong owner KV status");
    } else if (mode == "budget_generation" || mode == "budget_misroute") {
        CheckAdmission(mode == "budget_misroute");
    } else {
        throw std::invalid_argument("unknown budget case");
    }
}

/** 不访问 GPU，使用正式编解码器检查本卡与空闲卡的独立身份。 */
void Host(const std::string &mode) {
    if (mode.rfind("budget_", 0) == 0) {
        BudgetCase(mode);
        std::cout << "HOST " << mode << " OK\n";
        return;
    }

    ExecutorCommand a{ExecutorOp::ExecuteBatch, {{1}, 1}};
    a.count = 3;
    a.step = 1;
    ExecutorCommand b{ExecutorOp::ExecuteBatch, {{2}, 1}};
    b.phase = Phase::Decode;
    b.start = 3;
    b.count = 1;
    b.step = 2;
    const std::vector<ExecutorCommand> pair{a, b};
    const ExpertLayout idle{0, 2, 4}, active{1, 2, 4};
    const std::vector<ExecutorReply> data{{16, 3, 0, {1, 1, 0}}, {16, 4, 9, {1, 1, 0}}};
    auto plan = EncodeExpertBatch(active, pair);
    auto reply = EncodeExpertReplies(active, pair, data);
    if (mode == "mixed") {
        const auto decoded = DecodeExpertBatch(plan);
        const auto rows = DecodeExpertReplies(active, decoded.plans, reply);
        Check(ExpertRows({{}, pair}) == 4 && decoded.layout.rank == 1 && rows.size() == 2 &&
              !rows[0].token && rows[1].token == 9 && rows[1].computed == 4, "wrong EP output");
    } else if (mode == "idle") {
        const auto local = DecodeExpertBatch(EncodeExpertBatch(idle, {}));
        Check(local.plans.empty() && local.layout.rows == 4 &&
              DecodeExpertReplies(idle, {}, EncodeExpertReplies(idle, {}, {})).empty(), "idle rows");
    } else if (mode == "all_idle") {
        Refused([] { ExpertRows({{}, {}}); });
    } else if (mode == "duplicate") {
        auto conflict = a;
        ++conflict.key.generation;
        Refused([&] { ExpertRows({pair, {conflict}}); });
    } else if (mode == "small") {
        plan[16] = 3;
        Refused([&] { DecodeExpertBatch(plan); });
    } else if (mode == "wrong_rank") {
        Refused([&] { DecodeExpertReplies(idle, pair, reply); });
    } else if (mode == "wrong_width") {
        Refused([&] { DecodeExpertReplies({1, 2, 5}, pair, reply); });
    } else if (mode == "truncated") {
        reply.pop_back();
        Refused([&] { DecodeExpertReplies(active, pair, reply); });
    } else if (mode == "idle_tail") {
        auto extra = EncodeExpertReplies(idle, {}, {});
        extra.push_back(0);
        Refused([&] { DecodeExpertReplies(idle, {}, extra); });
    } else if (mode == "ordinary") {
        Refused([&] { DecodeExpertBatch(EncodePlans(pair)); });
    } else if (mode == "stale") {
        ++a.key.generation;
        Refused([&] { DecodeExpertReplies(active, {a, b}, reply); });
    } else if (mode == "remote_reject") {
        a.op = ExecutorOp::BeginRequest;
        const auto frame = EncodeBeginRejection(BeginRejected(a.key, ExecutorCode::BUSY, "busy"), {11, 13, 1, a.op});
        Check(ConfirmBeginRejection(a, {frame}, 11, 13, 1, 1).Confirmed(a.key, 1), "bad targeted rejection");
        Refused([&] { ConfirmBeginRejection(a, {frame}, 11, 13, 1, 0); });
    } else {
        throw std::invalid_argument("unknown host case");
    }
    std::cout << "HOST " << mode << " OK\n";
}

/**
 * 通过协调进程的公共入口启动 EP，各卡独立生成两个 Token，第二步按奇偶交错。
 * @param worker 已构建的进程后端可执行文件。
 * @param model 当前用例创建的极小权重目录。
 * @param world 使用前两个或四个可见设备。
 */
void Device(const std::string &worker, const std::string &model, uint32_t world) {
    Check(world == 2 || world == 4, "invalid EP group size");
    ProcessGroupOptions options;
    options.workerPath = worker;
    options.expertParallel = true;
    options.expertRoundRobin = world == 4;
    options.startupModelType = "qwen3_5_moe";
    options.startupModelDir = model;
    options.operationTimeoutMs = options.shutdownTimeoutMs = 30000;
    options.releaseRetry = {10000, 2};
    for (uint32_t i = 0; i < world; ++i) options.devices.push_back(int(i));
    ProcessGroup group;
    group.Start(options);
    ExecutorCommand load{ExecutorOp::LoadModel};
    load.modelDir = model;
    load.modelType = options.startupModelType;
    load.prefillLimit = 4;
    load.requestSlots = 2;
    const auto info = group.ExecuteModel(load);
    Check(info.vocab == 16 && info.rankKVPages.size() == world && info.rankFeatures.size() == world &&
          std::find(info.enabled.begin(), info.enabled.end(), "expert_parallel") != info.enabled.end(), "bad EP load");

    Check(info.rankKVPools.size() == world, "missing EP KV pools");
    for (size_t rank = 0; rank < info.rankKVPools.size(); ++rank) {
        const auto &pools = info.rankKVPools[rank];
        Check(pools.size() == 1 && pools.front().layer == 1 && pools.front().keys == info.rankKVPages[rank] &&
              pools.front().values == info.rankKVPages[rank], "wrong EP KV owner");
    }

    // 显式把请求固定在卡 0，不影响轮转起点。自动准入按负载避开卡 0，纯轮转仍选卡 0。
    Check(group.ExpertParallel(), "missing expert topology");
    for (uint8_t id : {20, 21}) {
        ExecutorCommand begin{ExecutorOp::BeginRequest, {{id}, 1}};
        begin.capacity = 8;
        begin.prompt = {2, 5, 7};
        const auto target = id == 20 ? std::optional<size_t>{0} : std::nullopt;
        const auto reply = group.ExecuteExpertControlAsync(target, begin).get();
        Check(reply.expertOwner == (id == 20 || options.expertRoundRobin ? 0u : 1u), "wrong automatic owner");
    }
    for (uint8_t id : {20, 21}) {
        ExecutorCommand end{ExecutorOp::EndRequest, {{id}, 1}};
        end.reason = FinishReason::CANCELLED;
        const auto reply = group.ExecuteExpertControlAsync(std::nullopt, end).get();
        Check(!reply.usage.slots && !reply.usage.pages, "unreleased automatic owner");
    }

    // 仅有一张卡可接收首块时，轮转和负载策略都必须遵守同一份候选范围。
    ExecutorCommand masked{ExecutorOp::BeginRequest, {{22}, 1}};
    masked.capacity = 8;
    masked.prompt = {3, 5};
    masked.expertEligible.assign(world, false);
    Refused([&] { group.ExecuteExpertControlAsync(std::nullopt, masked).get(); });
    masked.expertEligible.back() = true;
    Check(group.ExecuteExpertControlAsync(std::nullopt, masked).get().expertOwner == world - 1, "bad masked owner");
    ExecutorCommand release{ExecutorOp::EndRequest, masked.key};
    release.reason = FinishReason::CANCELLED;
    Check(!group.ExecuteExpertControlAsync(std::nullopt, release).get().usage.slots, "masked owner leaked");

    std::vector<RequestKey> keys(world);
    for (uint32_t i = 0; i < world; ++i) {
        keys[i] = {{uint8_t(i + 1)}, 1};
        ExecutorCommand begin{ExecutorOp::BeginRequest, keys[i]};
        begin.capacity = 8;
        begin.prompt = {2 + i, 5, 7};
        if (i % 2) begin.prompt.pop_back();
        const auto result = group.ExecuteExpertControlAsync(i, begin).get();
        Check(result.usage.slots == 1 && !result.usage.pages && !result.computed, "bad EP begin");
        Refused([&] { group.ExecuteExpertControlAsync((i + 1) % world, begin).get(); });
    }

    std::cout << std::setprecision(9);
    for (uint32_t round = 0; round < 3; ++round) {
        std::vector<std::vector<ExecutorCommand>> plans(world);
        for (uint32_t i = 0; i < world; ++i) {
            if (round && round != 1 + i % 2) continue;
            ExecutorCommand cmd{ExecutorOp::ExecuteBatch, keys[i]};
            cmd.phase = round ? Phase::Decode : Phase::Prefill;
            cmd.start = round ? 3 - i % 2 : 0;
            cmd.count = round ? 1 : 3 - i % 2;
            cmd.step = round ? 2 : 1;
            cmd.trace = true;
            plans[i].push_back(cmd);
        }
        if (!round) {
            auto wrong = plans;
            std::swap(wrong[0], wrong[1]);
            Refused([&] { group.ExecuteExpertBatchAsync(wrong).get(); });
        }
        std::vector<std::vector<ExecutorReply>> replies(world);
        if (round == 1) {
            replies = group.ExecuteExpertBatchAsync(plans).get();
        } else {
            // 倒序提交，空闲卡没有实际行。用不同提示长度与独立输出确认逆映射。
            std::vector<ExecutorCommand> flat;
            for (auto it = plans.rbegin(); it != plans.rend(); ++it)
                if (!it->empty()) flat.push_back(it->front());
            auto stale = flat;
            ++stale.front().key.generation;
            Refused([&] { group.ExecuteRoutedBatchAsync(stale).get(); });
            auto rows = group.ExecuteRoutedBatchAsync(flat).get();
            Check(rows.size() == flat.size(), "lost routed response");
            size_t index = 0;
            for (uint32_t i = world; i > 0; --i)
                if (!plans[i - 1].empty()) replies[i - 1].push_back(std::move(rows.at(index++)));
        }
        Check(replies.size() == world, "missing expert response");
        for (uint32_t i = 0; i < world; ++i) {
            Check(replies[i].size() == plans[i].size(), "invalid local batch size");
            const auto query = group.QueryWorker(i, {ExecutorOp::QueryState, keys[i]});
            const auto expected = 3 - i % 2 + (round >= 1 + i % 2 ? 1u : 0u);
            Check(query.computed == expected && query.usage.slots == 1 && query.usage.pages == 1, "wrong local progress");
            if (plans[i].empty()) continue;
            const auto &item = replies[i][0];
            Check(item.computed == expected && item.logits.size() == 16 &&
                  size_t(item.token) == size_t(std::max_element(item.logits.begin(), item.logits.end()) -
                                              item.logits.begin()), "incorrect local sample");
            std::cout << "ROW " << i << " " << round << " " << item.computed << " " << item.token;
            for (float score : item.logits) std::cout << " " << score;
            std::cout << "\n";
        }
    }

    for (uint32_t i = 0; i < world; ++i) {
        ExecutorCommand end{ExecutorOp::EndRequest, keys[i]};
        end.reason = FinishReason::LENGTH;
        const auto released = group.ExecuteExpertControlAsync(i, end).get();
        const auto free = group.QueryWorker(i, {ExecutorOp::QueryState});
        Check(!released.usage.pages && !released.usage.slots && !free.usage.pages && !free.usage.slots, "EP leak");
    }
    Check(group.ExecuteModel({ExecutorOp::UnloadModel}).HasUsageFrom(world), "EP unload failed");
    group.Stop();
    Check(group.State() == ProcessGroupState::Stopped && group.LastError().empty() && group.Workers().empty(),
          "EP shutdown failed");
    std::cout << "EP_DONE " << world << " 3 0 0\n";
}
} // namespace

int main(int argc, char **argv) {
    try {
        if (argc == 2) Host(argv[1]);
        else if (argc == 4) Device(argv[1], argv[2], std::stoul(argv[3]));
        else throw std::invalid_argument("expected mode or worker model world");
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << "\n";
        return 1;
    }
}

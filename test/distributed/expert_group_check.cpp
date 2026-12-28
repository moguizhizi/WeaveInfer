#include "distributed/process_group.h"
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
    } catch (const std::invalid_argument &) {
        return;
    } catch (const std::runtime_error &) {
        return;
    }
    throw std::runtime_error("expected expert protocol rejection");
}

/** 不访问 GPU，使用正式编解码器检查本卡与空闲卡的独立身份。 */
void Host(const std::string &mode) {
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

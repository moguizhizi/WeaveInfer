// 常驻调度主机检查。用模拟的逐卡容量和回执驱动公共调度器，不创建 CUDA 上下文。
#include "distributed/process_generation.h"

#include <algorithm>
#include <future>
#include <iostream>
#include <set>

namespace {
using namespace weaveinfer::distributed;

/** 报告首个不符合预期的预算、身份或时序。 */
void Require(bool ok, const char *reason) {
    if (!ok) throw std::runtime_error(reason);
}

/**
 * 在本轮已有两项占用的前提下计算可与归还交错的最小进度。
 * @param mode 每例独立改变一项空闲量、待归还位置或最小分块限制。
 */
void Budget(const std::string &mode) {
    const uint32_t retiring = mode == "full" ? 128 : mode == "none" ? 0 : mode == "partial" ? 129 : 1;
    const uint32_t current = mode == "tail" ? 127 : 128;
    const uint32_t minChunk = mode == "two_pages" || mode == "one_short" ? 129 : 1;
    const bool consumed = mode == "consumed";
    const bool ready = consumed || mode == "one_short" || mode == "ready";
    const auto free = mode == "legacy" ? std::nullopt : std::optional<uint32_t>(ready ? 1 : 0);
    GenerationBudget room({16, 128}, 3, 2048, 3, 512, 0, free, {minChunk, 1, 1});
    room.Hold(retiring);
    room.Hold(current);
    if (consumed) {
        room.Hold(128);
        room.Debit(128, 1, 129, false, 128);
    }

    const auto before = room.Available();
    const auto count = room.Continuation(current, 640, retiring);
    const auto after = room.Available();
    Require(before.slots == after.slots && before.pages == after.pages && before.tokens == after.tokens &&
            before.stateSlots == after.stateSlots, "trial changed budget");
    std::cout << ",\"count\":" << count << ",\"pages\":" << after.pages << ",\"tokens\":" << after.tokens;
}

/**
 * 用真实常驻队列核对 A 归还时 B 的跨页追加、C 的尾页追加及实际交付。
 * @param mode 选择单卡、跨卡、超时、分块、空闲页、整页保留及等待队列缺页路径。
 */
void Run(const std::string &mode) {
    const bool prefill = mode == "flow_prefill";
    const bool third = mode == "flow_peer";
    const bool full = mode == "flow_full";
    const bool badBatch = mode == "flow_batch_over";
    const bool badRelease = mode == "flow_release_over";
    const bool badSafe = mode == "flow_split_unsafe";
    const bool badLast = mode == "flow_split_over" || badSafe;
    const bool mixed = mode == "flow_split_room" || badLast;
    const bool ready = mode == "flow_ready" || mixed;
    const bool timeout = mode == "flow_timeout";
    const bool blocked = mode == "flow_waiting_blocked";
    const bool growth = mode == "flow_waiting_growth";
    const bool twoPages = mode == "flow_waiting_minimum";
    const bool aligned = twoPages || mode == "flow_waiting_short_tail";
    const bool waiting = blocked || growth || aligned || mode == "flow_waiting_evictable";
    const bool paired = full || ready || third || blocked || growth || twoPages;
    const size_t world = mode == "flow_single" ? 1 : 2;
    const size_t rows = third || waiting ? 3 : 2;
    const size_t initial = third ? 3 : 2;
    const uint32_t secondInput = growth ? 127 : waiting ? 1 : 128;
    const uint32_t queuedInput = twoPages ? 129 : 1;
    size_t batches = 0, pairs = 0, failures = 0;
    std::set<uint32_t> done;
    std::vector<size_t> partial;
    RequestKey first{};
    GenerationBackend backend;
    backend.ranks = world;
    backend.residentPageTokens = 128;
    backend.validate = [](const auto &, const auto &, uint32_t) {};
    auto group = [&](ExecutorReply reply, std::optional<uint32_t> available) {
        reply.readyPages = available;
        if (world > 1) {
            reply.rankUsage.assign(world, reply.usage);
            if (available) {
                reply.rankReadyPages = {*available + 1, *available};
                if (waiting || badSafe) {
                    // 第二张卡决定共同余量。可淘汰用例中没有直接空闲页，但仍能准入一个新请求。
                    const uint32_t safe = std::max(*available, uint32_t(!blocked));
                    reply.safePages = safe;
                    reply.rankSafePages = {safe + 1, safe};
                }
            }
        }
        return reply;
    };
    backend.submit = [&](const ExecutorCommand &cmd, const GenerationInput &) {
        ExecutorReply reply{32};
        if (cmd.op == ExecutorOp::LoadModel) {
            reply.kvPages = 16;
            if (aligned) reply.prefill = PrefillLimits{129, 1, 1};
            if (world > 1) reply.rankKVPages.assign(world, 16);
        } else if (cmd.op == ExecutorOp::BeginRequest) {
            if (!first.generation) first = cmd.key;
            if (waiting && cmd.key.uuid[0] == 0x30)
                Require(done.count(1) && pairs == size_t(paired), "queued request used pending release");
            reply.usage.slots = 1;
        } else {
            Require(cmd.op == ExecutorOp::UnloadModel, "unexpected synchronous operation");
        }
        return group(reply, std::nullopt);
    };

    auto compute = [&](const ExecutorCommand &cmd, std::optional<uint32_t> available) {
        ExecutorReply reply{32};
        reply.computed = cmd.start + cmd.count;
        reply.token = cmd.step ? 6 + cmd.step : 0;
        reply.usage = {(reply.computed + 127) / 128, 1, 0};
        return group(reply, available);
    };
    backend.batch = [&](const std::vector<ExecutorCommand> &plans) {
        std::vector<ExecutorReply> results;
        if (++batches == 1) {
            Require(plans.size() == initial && plans.front().key == first && plans[1].count == secondInput,
                    "unexpected first batch");
        } else if (waiting) {
            const bool resumeSecond = !paired || growth;
            Require(batches == 2 && done.count(1) && plans.size() == (resumeSecond ? 2u : 1u) &&
                    plans.back().key.uuid[0] == 0x30 && plans.back().phase == Phase::Prefill &&
                    !plans.back().start && plans.back().count == queuedInput, "queued request not resumed normally");
            if (resumeSecond)
                Require(plans.front().key.uuid[0] == 0x20 && plans.front().phase == Phase::Decode &&
                        plans.front().start == (growth ? 128u : 1u), "unexpected post-release position");
        } else {
            Require(batches == 2 && done.count(1) && !timeout && plans.size() == 1 && plans[0].start == 128 &&
                    plans[0].count == 1 && plans[0].phase == (prefill ? Phase::Prefill : Phase::Decode),
                    "did not recheck after release");
        }
        for (size_t i = 0; i < plans.size(); ++i) {
            const auto free = i + 1 == plans.size() ?
                std::optional<uint32_t>(ready && batches == 1 ? 1 : 0) : std::nullopt;
            results.push_back(compute(plans[i], free));
        }
        // 两个活动请求各占一页。第二张卡报告零页，不能掩盖首卡多报一页。
        if (badBatch) results.back().rankReadyPages[0] = 15;
        return results;
    };
    backend.releaseAsync = [&](const ExecutorCommand &cmd, const std::shared_ptr<WorkerReceipt> &signal) {
        std::promise<ExecutorReply> promise;
        auto future = promise.get_future();
        // 原回执迟到，覆盖单卡最终核实、多卡部分核实及核实期间超时。
        if (cmd.key == first) {
            signal->PublishRelease({cmd.key, 0, 0, RankRelease::Stage::Rechecking});
            if (world > 1) signal->PublishRelease({cmd.key, 1, 0, RankRelease::Stage::Rechecking});
            if (prefill) signal->PublishRelease({cmd.key, 0, 0, RankRelease::Stage::Draining});
        }
        if (world > 1) signal->PublishRelease({cmd.key, 1, 32});
        if (timeout && cmd.key == first) {
            promise.set_exception(std::make_exception_ptr(std::runtime_error("process TP control timeout")));
        } else {
            // 双页准入场景中 A 释放了两页，B 续算仍写原尾页。B 归还后再增加一页，
            // 不能用其他用例的一页固定回执覆盖此前已确认的两页，导致 C 永远无法准入。
            const auto available = twoPages && cmd.key.uuid[0] == 0x20 ? 3u : mode == "flow_empty" ? 0u : 1u;
            auto reply = group(ExecutorReply{32}, available);
            if (badRelease && cmd.key == first) reply.rankReadyPages[0] = 16;
            promise.set_value(std::move(reply));
        }
        signal->Publish();
        return future;
    };
    backend.releaseBatchAsync = [&](const ExecutorCommand &end, const std::vector<ExecutorCommand> &plans,
                                    const std::shared_ptr<ReleaseBatchWindow> &window) {
        Require(paired && ++pairs == 1 && end.key == first && plans.size() == 1 &&
                plans[0].phase == Phase::Decode && plans[0].start == (third ? 1u : secondInput) &&
                (!waiting || plans[0].key.uuid[0] == 0x20),
                "invalid independent continuation");
        window->batch.push_back(compute(plans[0], 0));
        window->batchLast.assign(world, 0);
        window->released = group(ExecutorReply{32}, growth || twoPages ? 2 : 1);
        if (mixed) {
            // A 归还一页，B 从 128 增长到 129。首卡先归还，可先报 15；末卡后归还，最多报 14。
            window->batchLast = {1, 0};
            window->batch.back() = compute(plans[0], 13);
            auto &reply = window->released;
            reply.readyPages = badLast ? 12 : 14;
            reply.rankReadyPages = badLast ? std::vector<uint32_t>{12, badSafe ? 13u : 15u} :
                                             std::vector<uint32_t>{15, 14};
            if (badSafe) {
                reply.safePages = 12;
                reply.rankSafePages = {12, 15};
            }
        }
        const auto early = mixed ? 0u : 1u;
        window->first->PublishRelease({end.key, early, 0, RankRelease::Stage::Rechecking});
        window->Publish(ReleaseBatchWindow::First::Batch);
        window->done->PublishRelease({end.key, early, 32});
        std::promise<void> promise;
        auto future = promise.get_future();
        promise.set_value();
        window->done->Publish();
        return future;
    };

    // 等待用例由 A、B 用完首轮预算。增长用例中 B 续算后刚好写满尾页，
    // 另两例的中间块下限都为 129，但短尾块只需 1 个位置。
    const uint32_t firstInput = full ? 128 : aligned ? 130 : waiting ? 2 : 1;
    const uint32_t tokens = waiting ? firstInput + secondInput : 2048;
    ProcessGeneration engine(std::move(backend), "host", "text", aligned ? 130 : 128, 0.9,
                             {3, tokens}, {}, PrefixOptions{128});
    GenerationOptions options;
    options.maxNewTokens = 1;
    engine.Enqueue(1, "10112233445546778899aabbccddeeff", std::vector<uint32_t>(firstInput, 1), options);
    options.maxNewTokens = prefill ? 1 : growth ? 3 : 2;
    engine.Enqueue(2, "20112233445546778899aabbccddeeff", std::vector<uint32_t>(prefill ? 129 : secondInput, 2), options);
    if (waiting) options.maxNewTokens = 1;
    if (third || waiting) engine.Enqueue(3, "30112233445546778899aabbccddeeff", std::vector<uint32_t>(queuedInput, 3), options);

    GenerationEvents events;
    events.wake = std::make_shared<SchedulerWake>();
    events.wait = [&](const WorkerReceipt &receipt, auto) {
        std::unique_lock<std::mutex> lock(events.wake->mutex);
        Require(receipt.Ready(lock), "fixture omitted receipt");
        return true;
    };
    events.rankReleased = [&](const RequestKey &key, size_t rank) {
        if (key == first) {
            // 独立批次先确认时，跨页 Decode 已增加 B 的一页，A 的旧页此时仍须计入。
            const auto expected = initial + (ready || full || aligned ? 1u : 0u);
            if (waiting) Require(engine.NextWaiting() == 3, "lost queue head during release");
            Require(engine.ActivePages() == expected && done.empty(), "early credit");
            partial.push_back(rank);
        }
    };
    events.cleanupFailed = [&](uint32_t id, const auto &) {
        Require((timeout || badRelease || badLast) && id == 1 && engine.CleanupFailure().has_value(),
                "unexpected cleanup failure");
        ++failures;
    };
    events.done = [&](uint32_t id, const GenerationResult &result, const std::string &error) {
        const bool single = id == 1 || prefill || (waiting && id == 3);
        const auto expected = single ? std::vector<uint32_t>{7} :
                              growth ? std::vector<uint32_t>{7, 8, 9} : std::vector<uint32_t>{7, 8};
        Require(!timeout && id && id <= rows && done.insert(id).second && error.empty() &&
                result.finishReason == "length" && result.tokenIds == expected, "incorrect final output");
    };
    try {
        engine.Advance(events);
        if (done.size() != rows) engine.Advance(events);
        engine.RequireIdle();
        Require(!timeout && !badBatch && !badLast && !badRelease && done.size() == rows && !engine.ActivePages(),
                "incomplete delivery or invalid page room accepted");
    } catch (const std::runtime_error &error) {
        if (badBatch || badRelease || badLast) {
            if (std::string(error.what()) != "worker KV capacity exceeded") throw;
            Require(failures == size_t(!badBatch) && done.empty() && batches == 1 &&
                    pairs == size_t(badLast) && engine.ActivePages() == (badBatch ? 0u : badRelease ? 2u : 3u),
                    "incorrect progress after invalid page room");
        } else {
            if (!timeout || std::string(error.what()) != "process TP control timeout") throw;
            Require(failures == 1 && done.empty() && batches == 1 && engine.ActivePages() == 2, "timeout credited pages");
        }
    }
    std::vector<size_t> expectedPartial;
    if (world > 1 && !badBatch) expectedPartial.push_back(mixed ? 0 : 1);
    Require(partial == expectedPartial, "wrong rank progress");
    std::cout << ",\"batches\":" << batches << ",\"paired\":" << pairs << ",\"done\":" << done.size()
              << ",\"failures\":" << failures << ",\"partial\":" << partial.size();
}
} // namespace

int main(int argc, char **argv) {
    try {
        Require(argc == 2, "missing scenario");
        const std::string mode = argv[1];
        std::cout << "{\"backend\":\"scheduler/kv-release\"";
        if (mode.rfind("flow_", 0) == 0) Run(mode);
        else Budget(mode);
        std::cout << ",\"status\":\"PASS\"}\n";
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        std::cout << ",\"status\":\"FAIL\"}\n";
        return 1;
    }
}

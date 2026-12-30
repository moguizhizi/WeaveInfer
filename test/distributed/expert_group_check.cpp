#include "distributed/process_generation.h"
#include "distributed/executor_failure.h"
#include <algorithm>
#include <chrono>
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
 * @param mode 选择准入归属错误，或在收尾交接时注入错误的物理卡、代次、阶段或重复进度。
 */
void CheckAdmission(const std::string &mode) {
    const bool misroute = mode == "budget_misroute";
    const bool release = mode.rfind("budget_release_", 0) == 0;
    size_t draining = 0;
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

    if (release) {
        backend.releaseAsync = [&](const ExecutorCommand &cmd, std::shared_ptr<WorkerReceipt> receipt) {
            Check(cmd.op == ExecutorOp::EndRequest && cmd.reason == FinishReason::LENGTH, "wrong EP release");
            const size_t owner = (cmd.key.uuid[0] >> 4) - 1;
            auto key = cmd.key;
            if (mode == "budget_release_stale") ++key.generation;
            const size_t rank = mode == "budget_release_other" ? 1 - owner : owner;
            receipt->PublishRelease({key, rank, 0, RankRelease::Stage::Rechecking});
            if (mode == "budget_release_early") receipt->PublishRelease({key, rank, 16});
            receipt->PublishRelease({key, rank, 0, RankRelease::Stage::Draining});
            if (mode == "budget_release_twice")
                receipt->PublishRelease({key, rank, 0, RankRelease::Stage::Draining});

            // 模拟进度与最终回执同时可取，调度器仍须逐条核实排在完成标记前的事件。
            ++closed;
            std::promise<ExecutorReply> result;
            result.set_value(ExecutorReply{16});
            receipt->Publish();
            return result.get_future();
        };
    }

    ProcessGeneration generation(std::move(backend), "host", "qwen3_5_moe", 512, 0.9, {2, 1024});
    Check(generation.ResidentCapacity(0) == 2 && generation.ResidentCapacity(1) == 3,
          "collapsed EP owner capacities");
    GenerationEvents events;
    if (release) {
        events.wake = std::make_shared<SchedulerWake>();
        events.wait = [&](const WorkerReceipt &receipt, auto) {
            std::unique_lock<std::mutex> guard(events.wake->mutex);
            Check(receipt.Ready(guard) && receipt.HasReleases(guard), "lost release events");
            return true;
        };
        events.rankDraining = [&](const RequestKey &key, size_t rank) {
            Check(rank + 1 == size_t(key.uuid[0] >> 4) && generation.WorkerPages(rank) == 2 &&
                  closed == delivered + 1 && draining == delivered, "premature EP release");
            ++draining;
        };
    }
    events.done = [&](uint32_t id, const GenerationResult &result, const std::string &error) {
        if (release) Check(draining == delivered + 1, "missing physical EP progress");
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
    if (release && mode != "budget_release_ok") {
        Refused([&] { generation.Advance(events); });
        const auto failure = generation.CleanupFailure();
        const auto expected = mode == "budget_release_other" ? "incorrect expert release owner" :
                              mode == "budget_release_stale" ? "stale request acknowledgement" :
                              mode == "budget_release_twice" ? "invalid independent release progress" :
                              "invalid independent release receipt";
        Check(failure && failure->error == expected && closed == 1 && !delivered &&
              draining == (mode == "budget_release_twice" ? 1u : 0u), "unsafe EP release confirmation");
        Refused([&] { generation.RequireIdle(); });
        return;
    }
    generation.Advance(events);
    Check(batches == 2 && delivered == 2 && !generation.WorkerPages(0) && !generation.WorkerPages(1),
          "unreleased expert pages");
    generation.Unload();
}

/**
 * 用同一个输入验证专家组前缀生命周期。前两项在卡 0 共享一页，卡 1 从零分块。
 * 每卡仅最后一行给出余量，按物理占用检验调度、续算、归还以及全组清空。
 * @param mode 正常组批、逐行诊断，或在恢复、计算、归还时把其他请求的活动页误计入本卡余量。
 */
void CheckExpertPrefix(const std::string &mode) {
    const bool split = mode == "budget_prefix_split";
    const bool restore = mode == "budget_prefix_restore";
    const bool growth = mode == "budget_prefix_growth";
    const bool release = mode == "budget_prefix_release";
    Check(split || restore || growth || release || mode == "budget_prefix", "unknown expert prefix case");
    uint32_t frames = 0, notices = 0, tokens = 0;
    GenerationBackend backend;
    backend.ranks = 1;
    backend.expertWorld = 2;
    backend.residentPageTokens = 128;
    backend.validate = [](const auto &, const auto &, uint32_t) {};
    RequestKey source{};
    uint32_t opened = 0, closed = 0, delivered = 0, rounds = 0;
    bool cleared = false;
    backend.submit = [&](const ExecutorCommand &cmd, const GenerationInput &) {
        ExecutorReply reply{16};
        const auto id = uint32_t(cmd.key.uuid[0] >> 4);
        if (cmd.op == ExecutorOp::LoadModel) {
            Check(cmd.prefix && cmd.prefix->tokens == 128, "missing expert prefix options");
            reply.kvPages = 3;
            reply.rankKVPages = {3, 4};
            reply.rankFeatures.resize(2);
        } else if (cmd.op == ExecutorOp::BeginRequest) {
            Check(id == ++opened && id <= 3 && cmd.restoreLimit == 128 &&
                  cmd.expertRestorePages == std::vector<uint32_t>{id == 1 ? 1u : 0u, 1u} &&
                  cmd.expertEligible == std::vector<bool>{id != 3, true}, "incorrect local prefix budgets");
            reply.expertOwner = id == 3 ? 1 : 0;
            reply.usage.slots = 1;
            if (id == 1) source = cmd.key;
            if (id == 2) {
                reply.sharedWith.push_back(source);
                reply.sharedPages = 1;
            }
            reply.computed = id == 3 ? 0 : 128;
            reply.usage.pages = reply.computed / 128;
            reply.readyPages = reply.safePages = id == 3 ? 4u : 2u;
            if (restore && id == 2) {
                // 第二项未命中，第一项已恢复的页不能再算作可回收页。
                reply.sharedWith.clear();
                reply.computed = reply.sharedPages = reply.usage.pages = 0;
                reply.safePages = 3;
            }
        } else if (cmd.op == ExecutorOp::EndRequest) {
            Check(cmd.reason == FinishReason::LENGTH && (closed == 2) == (id == 3), "bad prefix release");
            reply.expertOwner = id == 3 ? 1 : 0;
            reply.sharedPages = closed == 0 ? 1 : 0;
            reply.readyPages = reply.safePages = closed == 0 ? 1u : closed == 1 ? 3u : 4u;
            if (release && !closed) reply.safePages = 2;
            ++closed;
        } else {
            Check(closed == 3 && cmd.op == (cleared ? ExecutorOp::UnloadModel : ExecutorOp::ClearCache),
                  "unexpected expert prefix control");
            reply.rankUsage.resize(2);
            cleared = true;
        }
        return reply;
    };
    backend.batch = [&](const std::vector<ExecutorCommand> &plans) {
        if (!split || frames % 3 == 0) ++rounds;
        ++frames;
        Check(plans.size() == (split || rounds >= 3 ? 1u : 3u), "lost expert prefix row");
        std::vector<ExecutorReply> rows;
        size_t warm = 0;
        for (const auto &plan : plans) {
            const auto id = uint32_t(plan.key.uuid[0] >> 4);
            const bool cold = id == 3;
            const bool first = cold && rounds == 1;
            Check(plan.start == (first ? 0 : 128 + rounds - (cold ? 2 : 1)) &&
                  plan.count == (first ? 128 : 1), "incorrect expert prefix segment");
            ExecutorReply reply{16};
            reply.expertOwner = cold ? 1 : 0;
            reply.computed = plan.start + plan.count;
            reply.usage.pages = first ? 1 : 2;
            reply.usage.slots = 1;
            reply.token = plan.step ? 7 : 0;
            if (plan.trace) reply.logits.assign(reply.vocab, 0.f);
            if (cold || ++warm == 2 || split) {
                // 第一轮拆帧时，首项刚写入第二页，另一个请求仍只有共享前缀。
                const bool partial = split && rounds == 1 && frames == 1;
                reply.readyPages = reply.safePages = cold ? (first ? 3u : 2u) : uint32_t(partial);
                if (growth && !cold && rounds == 1) reply.safePages = 1;
            }
            rows.push_back(std::move(reply));
        }
        return rows;
    };

    ProcessGeneration generation(std::move(backend), "host", "qwen3_5_moe", 256, 0.9, {3, 512},
                                 AdmissionPolicy{}, PrefixOptions{128, 0});
    GenerationEvents events;
    events.trace = [split](uint32_t) { return split; };
    events.resident = [&](uint32_t) { ++notices; };
    events.token = [&](uint32_t, uint32_t token, const std::vector<float> &scores) {
        Check(token == 7 && scores.size() == (split ? 16u : 0u), "incorrect expert sample");
        ++tokens;
    };
    events.done = [&](uint32_t id, const GenerationResult &result, const std::string &error) {
        Check(error.empty() && result.restoredTokens == (id == 3 ? 0u : 128u) &&
              result.tokenIds == std::vector<uint32_t>{7, 7}, "incorrect expert prefix output");
        ++delivered;
    };
    GenerationOptions options;
    options.maxNewTokens = 2;
    for (uint32_t id = 1; id <= 3; ++id)
        generation.Enqueue(id, std::to_string(id) + "0112233445546778899aabbccddeeff",
                           std::vector<uint32_t>(129, 5), options);
    if (restore || growth || release) {
        try {
            generation.Advance(events);
            if (release) generation.Advance(events);
            throw std::runtime_error("accepted excess expert page room");
        } catch (const std::runtime_error &error) {
            Check(std::string(error.what()) == "invalid expert prefix page room" &&
                  opened == (restore ? 2u : 3u) && rounds == (restore ? 0u : release ? 2u : 1u) &&
                  notices == (release ? 6u : 0u) && tokens == (release ? 5u : 0u) &&
                  closed == unsigned(release) && !delivered, "unsafe expert page report");
            Check(bool(generation.CleanupFailure()) == release, "incorrect expert cleanup evidence");
            Refused([&] { generation.RequireIdle(); });
            return;
        }
    }
    generation.Advance(events);
    Check(generation.WorkerPages(0) == 3 && generation.WorkerPages(1) == 1, "incorrect shared occupancy");
    generation.Advance(events);
    generation.Advance(events);
    Check(rounds == 3 && frames == (split ? 7u : 3u) && notices == 7 && tokens == 6 &&
          delivered == 3 && !generation.WorkerPages(0) && !generation.WorkerPages(1),
          "missed expert prefix release");
    generation.Clear();
    generation.Unload();
    Check(cleared, "missing expert prefix clear");
}

/**
 * 用两卡各 2、3 页的加载回执驱动正式入口。整段输入决定可选卡，本轮只领取实际分块。
 * @param mode 覆盖单次、排队、短请求绕过、错误归属、超限拒绝和输出跨页耗尽。
 */
void CheckInputCapacity(const std::string &mode) {
    const bool busy = mode == "budget_input_busy";
    const bool growth = mode == "budget_input_growth";
    const bool wrong = mode == "budget_input_wrong";
    const bool single = mode == "budget_input_single";
    const bool reject = mode == "budget_input_reject";
    Check(busy || growth || wrong || single || reject || mode == "budget_input_chunk", "unknown input case");

    GenerationBackend backend;
    backend.ranks = 1;
    backend.expertWorld = 2;
    backend.residentPageTokens = 128;
    backend.validate = [](const auto &, const auto &, uint32_t) {};
    std::vector<uint32_t> opened, delivered, sizes;
    size_t closed = 0;
    auto execute = [&](const ExecutorCommand &cmd) {
        ExecutorReply reply{16};
        reply.computed = cmd.start + cmd.count;
        reply.usage.pages = (reply.computed + 127) / 128;
        reply.usage.slots = 1;
        if (cmd.step) reply.token = 7;
        if (cmd.trace) reply.logits.resize(16);
        sizes.push_back(cmd.count);
        return reply;
    };
    backend.submit = [&](const ExecutorCommand &cmd, const GenerationInput &) {
        ExecutorReply reply{16};
        if (cmd.op == ExecutorOp::LoadModel) {
            reply.kvPages = 2;
            reply.rankKVPages = {2, 3};
            reply.rankKVPools = {{{1, 2, 4}}, {{1, 4, 3}}};
            reply.rankFeatures.resize(2);
        } else if (cmd.op == ExecutorOp::BeginRequest) {
            const uint32_t id = cmd.key.uuid[0] >> 4;
            const bool small = id == 3;
            Check(cmd.expertEligible == std::vector<bool>{small, !small}, "invalid static or dynamic EP mask");
            opened.push_back(id);
            reply.expertOwner = small || wrong ? 0 : 1;
            reply.usage.slots = 1;
        } else if (cmd.op == ExecutorOp::ExecuteBatch) {
            Check(single, "unexpected single batch");
            return execute(cmd);
        } else if (cmd.op == ExecutorOp::EndRequest) {
            Check(cmd.reason == (growth ? FinishReason::ERROR : FinishReason::LENGTH), "incorrect release reason");
            ++closed;
        } else {
            Check(cmd.op == ExecutorOp::UnloadModel, "unexpected EP command");
            reply.rankUsage.resize(2);
        }
        return reply;
    };
    backend.batch = [&](const std::vector<ExecutorCommand> &plans) {
        std::vector<ExecutorReply> rows;
        for (const auto &cmd : plans) rows.push_back(execute(cmd));
        return rows;
    };

    ProcessGeneration generation(std::move(backend), "host", "qwen3_5_moe", busy ? 512 : 128, 0.9, {2, 1024});
    GenerationOptions options;
    options.maxNewTokens = growth ? 2 : 1;
    auto uuid = [](uint32_t id) { return std::to_string(id) + "0112233445546778899aabbccddeeff"; };
    auto enqueue = [&](uint32_t id, uint32_t length) {
        return generation.Enqueue(id, uuid(id), std::vector<uint32_t>(length, id), options);
    };
    if (reject) {
        try {
            enqueue(1, 385);
            throw std::runtime_error("oversized EP input admitted");
        } catch (const KVCapacityExceeded &error) {
            Check(error.inputTokens == 385 && error.requiredPages == 4 && error.limit.pages == 3 &&
                  !generation.NextWaiting() && opened.empty(), "incorrect rejection evidence");
        }
    }
    if (single) {
        auto result = generation.Generate(std::vector<uint32_t>(257, 1), options, uuid(1), false, {}, {});
        Check(result.tokenIds == std::vector<uint32_t>{7} && result.finishReason == "length", "bad single result");
    } else {
        GenerationEvents events;
        events.done = [&](uint32_t id, const GenerationResult &result, const std::string &error) {
            Check(result.tokenIds == std::vector<uint32_t>{7}, "invalid EP output prefix");
            if (growth)
                Check(result.growthOwner == 1 && result.finishReason == "error" &&
                      error == "next generation step exceeds resident KV capacity", "wrong growth limit");
            else
                Check(!result.growthOwner && result.finishReason == "length" && error.empty(), "bad EP result");
            delivered.push_back(id);
        };
        Check(enqueue(1, busy || growth ? 384 : 257) == 1, "rejection consumed order");
        if (busy) {
            enqueue(2, 257);
            enqueue(3, 128);
        }
        if (wrong) {
            Refused([&] { generation.Advance(events); });
            Check(opened == std::vector<uint32_t>{1} && sizes.empty() && !closed, "executed wrong owner");
            return;
        }
        for (int i = 0; i < 5 && delivered.size() < (busy ? 3u : 1u); ++i) {
            generation.Advance(events);
            if (busy && i == 0)
                Check(generation.NextWaiting() == 2 && opened == std::vector<uint32_t>{1, 3} &&
                      delivered.size() == 2, "blocked short input or dispatched busy owner");
        }
        Check(delivered == opened, "incomplete delivery");
    }

    const std::vector<uint32_t> order = busy ? std::vector<uint32_t>{1, 3, 2} : std::vector<uint32_t>{1};
    const std::vector<uint32_t> expected = busy ? std::vector<uint32_t>{384, 128, 257} :
        std::vector<uint32_t>{128, 128, growth ? 128u : 1u};
    Check(opened == order && closed == order.size() && sizes == expected, "wrong chunk, order or release");
    generation.Unload();
}

/**
 * 用并行的短请求验证已耗尽的请求能否独立收尾。归属回执由主机提供，调度与归还沿用正式入口。
 * @param mode 覆盖整组超限、逆序入队、仍有尾页、仅本卡受限、同卡临时占用、轮间取消和正常结束。
 */
void CheckPeerGrowth(const std::string &mode) {
    const bool busy = mode == "budget_peer_busy";
    const bool reverse = busy || mode == "budget_peer_reverse";
    const bool tail = mode == "budget_peer_tail";
    const bool bound = mode == "budget_peer_bound";
    const bool cancel = mode == "budget_peer_cancel";
    const bool length = mode == "budget_peer_length";
    Check(reverse || tail || bound || cancel || length || mode == "budget_peer_full", "unknown peer growth case");
    const size_t owner = bound ? 0 : 1;
    const size_t peer = busy ? owner : 1 - owner;
    const uint32_t positions = bound || busy ? 256 : (tail ? 383 : 384);
    const auto reason = cancel ? FinishReason::CANCELLED :
                        (tail || length || busy ? FinishReason::LENGTH : FinishReason::ERROR);
    unsigned batches = 0;
    bool closed[3]{}, done[3]{};
    std::vector<uint32_t> outputs[3];

    GenerationBackend backend;
    backend.ranks = 1;
    backend.expertWorld = 2;
    backend.residentPageTokens = 128;
    backend.validate = [](const auto &, const auto &, uint32_t) {};
    backend.submit = [&](const ExecutorCommand &cmd, const GenerationInput &) {
        ExecutorReply reply{16};
        const uint32_t id = cmd.key.uuid[0] >> 4;
        if (cmd.op == ExecutorOp::LoadModel) {
            reply.kvPages = 2;
            reply.rankKVPages = {2, 3};
            reply.rankFeatures.resize(2);
        } else if (cmd.op == ExecutorOp::BeginRequest) {
            Check(id == 1 || id == 2, "invalid admission id");
            reply.expertOwner = id == 1 ? owner : peer;
            Check(cmd.expertEligible.at(*reply.expertOwner), "wrong candidate mask");
            reply.usage.slots = 1;
        } else if (cmd.op == ExecutorOp::EndRequest) {
            Check((id == 1 || id == 2) && !closed[id] && !cmd.release &&
                  cmd.reason == (id == 1 ? reason : FinishReason::LENGTH), "premature or wrong release");
            closed[id] = true;
        } else {
            Check(cmd.op == ExecutorOp::UnloadModel && closed[1] && closed[2], "unexpected control");
            reply.rankUsage.resize(2);
        }
        return reply;
    };
    backend.batch = [&](const std::vector<ExecutorCommand> &plans) {
        ++batches;
        std::vector<ExecutorReply> replies;
        for (const auto &cmd : plans) {
            const uint32_t id = cmd.key.uuid[0] >> 4;
            Check((id == 1 || id == 2) && !closed[id] && cmd.step == outputs[id].size() + 1, "wrong peer step");
            Check(id != 1 || batches == 1 || (tail && batches == 2) || (busy && done[2] && batches == 5),
                  "executed exhausted request");
            ExecutorReply reply{16};
            reply.computed = cmd.start + cmd.count;
            reply.usage = {(reply.computed + 127) / 128, 1, 0};
            reply.token = id;
            replies.push_back(reply);
        }
        return replies;
    };

    ProcessGeneration session(std::move(backend), "host", "qwen3_5_moe", 512, 0.9, {2, 1024});
    auto enqueue = [&](uint32_t id) {
        GenerationOptions options;
        options.maxNewTokens = id == 2 ? 4 : (length ? 1 : 2);
        session.Enqueue(id, std::to_string(id) + "0112233445546778899aabbccddeeff",
                        std::vector<uint32_t>(id == 1 ? positions : 17u, id), options);
    };
    enqueue(reverse ? 2 : 1);
    enqueue(reverse ? 1 : 2);
    bool cancelled = false;
    GenerationEvents events;
    events.cancelled = [&](uint32_t id) { return cancelled && id == 1; };
    events.token = [&](uint32_t id, uint32_t token, const auto &) { outputs[id].push_back(token); };
    events.done = [&](uint32_t id, const GenerationResult &result, const std::string &error) {
        Check(closed[id] && !done[id] && outputs[id] == result.tokenIds && result.admitted, "incorrect delivery");
        if (id == 1 && reason == FinishReason::ERROR) {
            Check(result.finishReason == "error" && result.growthOwner == owner &&
                  error == "next generation step exceeds resident KV capacity", "wrong exhausted owner");
        } else if (id == 1 && cancel) {
            Check(result.finishReason == "cancelled" && !result.growthOwner &&
                  error == "generation cancelled", "cancellation overwritten");
        } else {
            Check(result.finishReason == "length" && !result.growthOwner && error.empty(), "peer failed");
        }
        done[id] = true;
    };
    session.Advance(events);
    Check(done[1] == length && !done[2] && outputs[1].size() == 1 && outputs[2].size() == 1,
          "wrong initial mixed batch");
    cancelled = cancel;
    session.Advance(events);
    Check(done[1] == !(bound || busy) && !done[2] && outputs[2].size() == 2 &&
          session.WorkerPages(1 - owner) == (busy ? 0u : 1u) &&
          session.WorkerPages(owner) == (busy ? 3u : bound ? 2u : 0u),
          "delayed failure, early release or blocked peer");
    for (int i = 0; i < 3 && session.RunningCount(); ++i) session.Advance(events);
    Check(done[1] && done[2] && !session.RunningCount() && batches == (busy ? 5u : 4u) &&
          outputs[1] == std::vector<uint32_t>(tail || busy ? 2 : 1, 1) && outputs[2] == std::vector<uint32_t>(4, 2),
          "incorrect outputs after growth boundary");
    session.Unload();
}

/**
 * 以固定单调时钟驱动真实等待队列，核对受保护请求和同轮短请求分别可用的额度。
 * @param mode 区分保护阈值、资源竞争、归还、取消及不同卡容量。全程不分配显存。
 */
void CheckProtection(const std::string &mode) {
    using Clock = AdmissionTicket::Clock;
    using namespace std::chrono_literals;
    const auto origin = Clock::time_point{} + 10s;
    const bool early = mode == "budget_guard_before";
    const bool cancel = mode == "budget_guard_cancel";
    const bool retry = mode == "budget_guard_retry";
    const bool tp = mode == "budget_guard_tp";
    const bool full = mode == "budget_guard_full";
    const bool best = mode == "budget_guard_best";
    const bool conflict = cancel || retry || mode == "budget_guard_conflict";
    const bool peer = mode == "budget_guard_peer";
    Check(early || tp || full || best || conflict || peer || mode == "budget_guard_boundary", "unknown guard case");

    AdmissionQueue queue;
    AdmissionTicket first{RequestPriority{}, 1};
    AdmissionTicket second{RequestPriority{}, 2};
    queue.Insert(first, origin);
    queue.Insert(second, origin + 1s);
    const auto now = origin + (early ? 4999ms : 5000ms);
    const uint32_t minimum = best ? 257 : 129;
    const std::vector<uint64_t> pools = tp ? std::vector<uint64_t>{} :
        std::vector<uint64_t>{best || peer ? 4u : 2u, 4};
    std::vector<uint64_t> admitted;
    size_t reservations = 0;
    auto scan = [&](bool again) {
        GenerationBudget budget({tp ? 4u : pools.front(), 128}, 6, 1024, 6, 512, 0, std::nullopt,
                                {minimum, 1, 1}, std::nullopt, pools);
        if (tp) budget.Hold(384);
        else {
            budget.Hold(conflict ? 256 : best || peer ? 384 : 128, 0);
            budget.Hold(full ? 512 : best || (again && retry) ? 256 : 384, 1);
        }

        auto remaining = [&](uint64_t order) { return budget.Available(order == 1 ? 4 : 1); };
        auto need = [&](uint64_t order) { return budget.Minimum(order == 1 ? 385 : 1); };
        queue.Scan(now, remaining, need, [&](uint64_t order, AdmissionRoom available) {
            Check(!tp && available.Fits(need(order)), "admission exceeded protected room");
            admitted.push_back(order);
            if (order == 1) {
                Check(again && retry && queue.Remove(first, now), "wrong protected admission");
                return false;
            }

            const auto mask = budget.Eligible(1, 1);
            if (peer) Check(std::count(mask.begin(), mask.end(), true) == 1, "duplicate EP reservation");
            else Check(mask == std::vector<bool>{!again, early || again}, "incorrect protected EP mask");
            const auto retained = early || again ? 0u : minimum;
            Check(available.tokens == 1024 - retained && available.slots == (retained ? 3u : 4u) &&
                  available.stateSlots == available.slots, "incorrect shared hold");
            Check(!queue.Remove(second, now), "short request claimed protection");
            return true;
        }, 2, [&](uint64_t order, uint64_t pages) {
            Check(order == 1 && pages == (best ? 3u : 2u), "wrong protected request");
            ++reservations;
            return budget.ProtectPages(4, pages);
        });

        // 运行请求可以继续使用被保护的新请求尚未分配的页。
        if (!tp && !full && !again)
            Check(budget.Continuation(best ? 256 : 384, 0, 0, 1) > 0, "protected pages stalled running request");
    };

    scan(false);
    Check(reservations == (early ? 0u : 1u), "wrong protection threshold");
    if (conflict || tp) Check(admitted.empty(), "protected pool stolen");
    else Check(admitted == std::vector<uint64_t>{2}, "independent worker blocked");
    if (cancel) Check(queue.Remove(first, now), "cancel did not clear protection");
    if (cancel || retry) {
        scan(true);
        Check(admitted == std::vector<uint64_t>{cancel ? 2u : 1u} && reservations == 1,
              "stale reservation after cancellation or page return");
    }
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
    } else if (mode == "budget_generation" || mode == "budget_misroute" ||
               mode.rfind("budget_release_", 0) == 0) {
        CheckAdmission(mode);
    } else {
        throw std::invalid_argument("unknown budget case");
    }
}

/** 不访问 GPU，使用正式编解码器检查本卡与空闲卡的独立身份。 */
void Host(const std::string &mode) {
    if (mode.rfind("budget_", 0) == 0) {
        if (mode.rfind("budget_input_", 0) == 0) CheckInputCapacity(mode);
        else if (mode.rfind("budget_guard_", 0) == 0) CheckProtection(mode);
        else if (mode.rfind("budget_peer_", 0) == 0) CheckPeerGrowth(mode);
        else if (mode.rfind("budget_prefix", 0) == 0) CheckExpertPrefix(mode);
        else BudgetCase(mode);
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
        // 分在两张卡的单行诊断各有独立应答，同卡两行仍不得回传整行词表。
        a.trace = b.trace = true;
        Check(ExpertRows({{a}, {b}}) == 3, "rejected independent rank traces");
        Refused([&] { ExpertRows({{a, b}, {}}); });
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

/** 在常规专家组回归中验证自动选卡及候选范围，故障用例另行构造本卡占用。 */
void Routing(ProcessGroup &group, uint32_t world, bool roundRobin) {
    // 显式把请求固定在卡 0，不影响轮转起点。自动准入按负载避开卡 0，纯轮转仍选卡 0。
    Check(group.ExpertParallel(), "missing expert topology");
    for (uint8_t id : {20, 21}) {
        ExecutorCommand begin{ExecutorOp::BeginRequest, {{id}, 1}};
        begin.capacity = 8;
        begin.prompt = {2, 5, 7};
        const auto target = id == 20 ? std::optional<size_t>{0} : std::nullopt;
        const auto reply = group.ExecuteExpertControlAsync(target, begin).get();
        Check(reply.expertOwner == (id == 20 || roundRobin ? 0u : 1u), "wrong automatic owner");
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
}

/**
 * 在已有一条完成 Prefill 的请求时，让同卡第二个请求登记失败并立刻复用槽位。
 * @param group 已有完整模型及其原始进程组。
 * @param rank 注入登记失败的唯一归属卡，单卡时固定为零。
 * @param keys 各卡保持活动的原请求，须保留进度和已分配页。
 */
void Registration(ProcessGroup &group, uint32_t rank, const std::vector<RequestKey> &keys) {
    const auto before = group.Workers();
    const bool ep = keys.size() > 1;
    const auto control = [&](const ExecutorCommand &cmd) {
        return ep ? group.ExecuteExpertControlAsync(rank, cmd).get() : group.ExecuteModel(cmd);
    };
    ExecutorCommand begin{ExecutorOp::BeginRequest, {{90}, 1}};
    begin.capacity = 8;
    begin.prompt = {2, 5};
    try {
        control(begin);
        Check(false, "missing MoE allocation failure");
    } catch (const BeginRejected &e) {
        Check(e.Confirmed(begin.key, 1) && e.code == ExecutorCode::RESOURCE_EXHAUSTED &&
              e.released.empty() && std::string(e.what()) == "MoE request registration failed",
              "missing clean MoE rejection");
    }

    try {
        group.QueryWorker(rank, {ExecutorOp::QueryState, begin.key});
        Check(false, "retained failed registration");
    } catch (const RequestQueryError &e) {
        Check(e.key == begin.key && e.code == ExecutorCode::REQUEST_NOT_FOUND, "wrong missing request");
    }
    for (size_t i = 0; i < keys.size(); ++i) {
        const auto local = group.QueryWorker(i, {ExecutorOp::QueryState});
        const auto old = group.QueryWorker(i, {ExecutorOp::QueryState, keys[i]});
        Check(local.usage.slots == 1 && local.usage.pages == 1 && old.computed == 3 - i % 2 &&
              old.usage.slots == 1 && old.usage.pages == 1 && group.Workers().at(i).pid == before.at(i).pid,
              "wrong previous owner");
        std::cout << "RETAINED " << i << " " << old.computed << " " << local.usage.slots
                  << " " << local.usage.pages << " " << before.at(i).pid << "\n";
    }

    begin.key.uuid.front() = 91;
    const auto next = control(begin);
    const auto both = group.QueryWorker(rank, {ExecutorOp::QueryState});
    Check((!ep || next.expertOwner == rank) && !next.computed && next.usage.slots == 1 &&
          !next.usage.pages && both.usage.slots == 2 && both.usage.pages == 1, "registration slot lost");
    ExecutorCommand end{ExecutorOp::EndRequest, begin.key};
    end.reason = FinishReason::CANCELLED;
    const auto done = control(end);
    const auto old = group.QueryWorker(rank, {ExecutorOp::QueryState});
    Check(!done.usage.pages && !done.usage.slots && old.usage.pages == 1 && old.usage.slots == 1,
          "registration changed retained resources");
    std::cout << "REUSED " << rank << " " << both.usage.slots << " " << old.usage.slots << "\n";
}

/**
 * 通过协调进程的公共入口启动 EP，各卡独立生成两个 Token，第二步按奇偶交错。
 * @param worker 已构建的进程后端可执行文件。
 * @param model 当前用例创建的极小权重目录。
 * @param world 使用前两个或四个可见设备，登记故障还覆盖单卡。
 * @param fault 指定故障测试的归属卡。空值执行常规专家组回归。
 */
void Device(const std::string &worker, const std::string &model, uint32_t world,
            std::optional<uint32_t> fault = std::nullopt) {
    Check(((fault && world == 1) || world == 2 || world == 4) && (!fault || *fault < world),
          "invalid EP group size");
    ProcessGroupOptions options;
    options.workerPath = worker;
    options.expertParallel = world > 1;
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
    if (world == 1) {
        Check(info.vocab == 16 && info.kvPages >= 16, "bad MoE load");
    } else {
        Check(info.vocab == 16 && info.rankKVPages.size() == world && info.rankFeatures.size() == world &&
              std::find(info.enabled.begin(), info.enabled.end(), "expert_parallel") != info.enabled.end(), "bad EP load");

        Check(info.rankKVPools.size() == world, "missing EP KV pools");
        for (size_t rank = 0; rank < info.rankKVPools.size(); ++rank) {
            const auto &pools = info.rankKVPools[rank];
            Check(pools.size() == 1 && pools.front().layer == 1 && pools.front().keys == info.rankKVPages[rank] &&
                  pools.front().values == info.rankKVPages[rank], "wrong EP KV owner");
        }
    }

    if (!fault) Routing(group, world, options.expertRoundRobin);

    std::vector<RequestKey> keys(world);
    for (uint32_t i = 0; i < world; ++i) {
        keys[i] = {{uint8_t(i + 1)}, 1};
        ExecutorCommand begin{ExecutorOp::BeginRequest, keys[i]};
        begin.capacity = 8;
        begin.prompt = {2 + i, 5, 7};
        if (i % 2) begin.prompt.pop_back();
        const auto result = world == 1 ? group.ExecuteModel(begin) : group.ExecuteExpertControlAsync(i, begin).get();
        Check(result.usage.slots == 1 && !result.usage.pages && !result.computed, "bad EP begin");
        if (world > 1) Refused([&] { group.ExecuteExpertControlAsync((i + 1) % world, begin).get(); });
    }

    std::cout << std::setprecision(9);
    const uint32_t rounds = world == 1 ? 2 : 3;
    for (uint32_t round = 0; round < rounds; ++round) {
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
        if (!round && world > 1) {
            auto wrong = plans;
            std::swap(wrong[0], wrong[1]);
            Refused([&] { group.ExecuteExpertBatchAsync(wrong).get(); });
        }
        std::vector<std::vector<ExecutorReply>> replies(world);
        if (world == 1) {
            replies.push_back(group.ExecuteModelBatch(plans.front()));
        } else if (round == 1) {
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
        if (fault && !round) Registration(group, *fault, keys);
    }

    for (uint32_t i = 0; i < world; ++i) {
        ExecutorCommand end{ExecutorOp::EndRequest, keys[i]};
        end.reason = FinishReason::LENGTH;
        const auto released = world == 1 ? group.ExecuteModel(end) : group.ExecuteExpertControlAsync(i, end).get();
        const auto free = group.QueryWorker(i, {ExecutorOp::QueryState});
        Check(!released.usage.pages && !released.usage.slots && !free.usage.pages && !free.usage.slots, "EP leak");
    }
    Check(group.ExecuteModel({ExecutorOp::UnloadModel}).HasUsageFrom(world), "EP unload failed");
    group.Stop();
    Check(group.State() == ProcessGroupState::Stopped && group.LastError().empty() && group.Workers().empty(),
          "EP shutdown failed");
    std::cout << "EP_DONE " << world << " " << rounds << " 0 0\n";
}
} // namespace

int main(int argc, char **argv) {
    try {
        if (argc == 2) Host(argv[1]);
        else if (argc == 4) Device(argv[1], argv[2], std::stoul(argv[3]));
        else if (argc == 5) Device(argv[1], argv[2], std::stoul(argv[3]), std::stoul(argv[4]));
        else throw std::invalid_argument("expected mode or worker model world");
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << "\n";
        return 1;
    }
}

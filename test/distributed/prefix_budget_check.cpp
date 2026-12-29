#include "distributed/executor_batch.h"
#include "distributed/executor_protocol.h"
#include "distributed/process_generation.h"

#include <algorithm>
#include <iostream>
#include <numeric>
#include <stdexcept>

namespace {
using namespace weaveinfer::distributed;

/** 输出正式调度器的剩余额度，供独立的报告端按顺序校验。 */
void Snapshot(BudgetPoint point, AdmissionRoom left) {
    std::cout << "ROOM " << int(point) << ' ' << left.slots << ' ' << left.tokens << ' '
              << left.pages << ' ' << left.stateSlots << '\n';
}

/** 复现设计示例。32 个 Decode、复用 1024 个位置的 A 和完整计算的 B 共用一轮。 */
void Mixed() {
    GenerationBudget room({128, 128}, 34, 4096, 34, 2048);
    for (unsigned i = 0; i < 32; ++i) {
        room.Hold(1);
        room.Debit(1, 1, 2, false, 1);
    }
    auto available = room.Available();
    Snapshot(BudgetPoint::Candidate, available);
    room.Restore(1024, 0, available);
    const auto afterRestore = room.Available();
    std::cout << "RESTORED " << afterRestore.tokens << ' ' << afterRestore.pages << '\n';
    room.Debit(1024, 2048, 3072, true, 3072);
    Snapshot(BudgetPoint::Planned, room.Available());
    room.Debit(0, 2016, 2016, true, 2016);
    Snapshot(BudgetPoint::Submit, room.Available());
}

/**
 * 用逐卡正式协议帧提供可控的恢复位置。全组收到同一份执行区间。
 * @param world 实际参与编解码的卡数。
 * @param restored 共同恢复的整页前缀长度。
 * @return 主机适配层，保留公共调度、控制回执合并和批次进度检查。
 */
GenerationBackend Host(size_t world, uint32_t restored) {
    GenerationBackend backend;
    backend.ranks = world;
    backend.residentPageTokens = 128;
    backend.validate = [](const auto &, const auto &, uint32_t) {};
    backend.submit = [=](const ExecutorCommand &cmd, const GenerationInput &) {
        ExecutorReply row{32};
        if (cmd.op == ExecutorOp::LoadModel) {
            row.kvPages = 16;
            row.rankKVPages.assign(world, 16);
            return row;
        }
        if (cmd.op == ExecutorOp::BeginRequest) {
            if (cmd.restoreLimit != 1024 || cmd.restorePages < restored / 128)
                throw std::runtime_error("unexpected restore limit");
            row.computed = restored;
            row.usage = {restored / 128, 1, 0};
        } else if (cmd.op != ExecutorOp::EndRequest && cmd.op != ExecutorOp::UnloadModel) {
            throw std::runtime_error("unexpected control command");
        }
        std::vector<protocol::Message> frames(world);
        for (size_t rank = 0; rank < world; ++rank)
            frames[rank].payload = protocol::EncodeReply(cmd, row, rank);
        return protocol::DecodeGroupControlReply(cmd, frames, world);
    };
    backend.batch = [=](const std::vector<ExecutorCommand> &plans) {
        const auto &cmd = plans.at(0);
        if (plans.size() != 1 || cmd.start != restored || cmd.count != 1152 - restored ||
            cmd.phase != Phase::Prefill || cmd.step != 1)
            throw std::runtime_error("bad uncached execution range");
        ExecutorReply row{32};
        row.computed = cmd.start + cmd.count;
        row.usage = {9, 1, 0};
        row.token = 7;
        std::vector<protocol::Message> frames(world);
        for (size_t rank = 0; rank < world; ++rank)
            frames[rank].payload = protocol::EncodePlanReplies(plans, {row}, rank);
        std::cout << "PLAN " << frames.size() << ' ' << cmd.start << ' ' << cmd.count << '\n';
        return protocol::DecodeGroupPlanReplies(plans, frames, world);
    };
    return backend;
}

/**
 * 两个入口都必须在首次前向前隔离只满足整页、却不满足显式保存间隔的恢复回执。
 * @param session 已配置显式间隔的主机会话，回执中的错误位置由检查器注入。
 * @param direct 为真走同步生成，否则走常驻调度。
 */
void RejectOffInterval(ProcessGeneration &session, bool direct) {
    const std::vector<uint32_t> prompt(1152, 5);
    const std::string uuid = "20112233445546778899aabbccddeeff";
    GenerationOptions options;
    options.maxNewTokens = 1;
    try {
        if (direct) {
            session.Generate(prompt, options, uuid, false, {}, {});
        } else {
            GenerationEvents events;
            events.done = [](uint32_t, const GenerationResult &, const std::string &) {
                throw std::runtime_error("unexpected delivery after invalid restore");
            };
            session.Enqueue(2, uuid, prompt, options);
            session.Advance(events);
        }
    } catch (const std::runtime_error &error) {
        if (std::string(error.what()) != "restored prefix outside snapshot interval") throw;
        try {
            session.RequireIdle();
        } catch (const std::runtime_error &) {
            std::cout << "ISOLATED " << error.what() << '\n';
            return;
        }
    }
    throw std::runtime_error("invalid snapshot interval accepted");
}

/**
 * 用一轮完成一个生成请求，同时记录首块的预算变化和真正交付的结果。
 * @param session 正式生成会话。设备路径与预热共用同一批 Worker。
 * @param warm 只填充首个共享页，后续输入从第二页起不同。
 * @param device 设备模式以实际返回的完整词表复核贪心选取。
 * @param cancel 计划入批后、发往设备前取消，验证只退还未执行部分。
 */
void Request(ProcessGeneration &session, bool warm, bool device, bool cancel) {
    GenerationOptions options;
    options.maxNewTokens = 1;
    std::vector<uint32_t> prompt(warm ? 129 : 1152);
    std::iota(prompt.begin(), prompt.end(), 1000u);
    if (warm) prompt.back() = 2000;
    if (!device) std::fill(prompt.begin(), prompt.end(), 5u);

    const uint32_t seq = warm ? 1 : 2;
    GenerationEvents events;
    bool withdrawn = false, completed = false;
    std::vector<uint32_t> delivered;
    events.trace = [=](uint32_t) { return device; };
    events.cancelled = [&](uint32_t) { return withdrawn; };
    events.budget = [&](BudgetPoint point, uint32_t id, AdmissionRoom left) {
        if (id != (point == BudgetPoint::Submit ? 0 : seq)) throw std::runtime_error("wrong budget owner");
        if (!warm) Snapshot(point, left);
        if (cancel && point == BudgetPoint::Planned) withdrawn = true;
    };
    events.token = [&](uint32_t id, uint32_t token, const std::vector<float> &logits) {
        if (id != seq || cancel || !delivered.empty() ||
            (device ? logits.empty() || token != SampleCpuRow(logits, SamplingParameters{}, 0.0) : token != 7))
            throw std::runtime_error("unexpected sample");
        delivered.push_back(token);
        std::cout << "OUTPUT " << id << ' ' << token << ' ' << logits.size() << '\n';
    };
    events.done = [&](uint32_t id, const GenerationResult &result, const std::string &error) {
        if (completed || id != seq || !error.empty() != cancel || delivered.size() != size_t(!cancel) ||
            delivered != result.tokenIds || result.finishReason != (cancel ? "cancelled" : "length"))
            throw std::runtime_error("incorrect final result");
        completed = true;
        std::cout << "DONE " << id << ' ' << result.restoredTokens << ' ' << result.finishReason << '\n';
    };

    session.Enqueue(seq, std::to_string(seq) + "0112233445546778899aabbccddeeff", prompt, options);
    session.Advance(events);
    if (!completed || session.ActivePages()) throw std::runtime_error("incomplete round or active references");
}
/**
 * 两个请求各占 8 个整页，在下一次追加时由调度器选择一个请求抢占。
 * @param restored 第二代实际可恢复的前缀长度，单位 Token。
 * @param released 记录旧代归还，生命周期覆盖整个会话。
 * @param rejection 测试模式。指定拒绝时模拟新代全卡未分配或一张卡已定向归还。
 * @return 逐卡编解码正式回执的主机适配层，不模拟 GPU 缓存内容。
 */
GenerationBackend ReentryHost(uint32_t restored, bool &released, const std::string &rejection) {
    GenerationBackend backend;
    backend.ranks = 2;
    backend.residentPageTokens = 128;
    backend.validate = [](const auto &, const auto &, uint32_t) {};
    // 只镜像第二代的首次绑定。设备结果值由 TP2 设备用例另外核对。
    auto active = std::make_shared<sync_worker::ActiveRequests>();
    backend.submit = [restored, &released, active, rejection](const ExecutorCommand &cmd, const GenerationInput &) {
        ExecutorReply row{32};
        if (cmd.op == ExecutorOp::LoadModel) {
            row.kvPages = 16;
            row.rankKVPages = {16, 16};
            return row;
        }

        if (cmd.release) {
            if (released || cmd.key.uuid[0] != 0x20 || cmd.key.generation != 1 ||
                cmd.release->computed != 1024 || cmd.release->accepted != 1)
                throw std::runtime_error("unexpected preemption");
            released = true;
        } else if (cmd.op == ExecutorOp::BeginRequest) {
            row.usage.slots = 1;
            if (cmd.key.generation > 1) {
                if (!released || cmd.key.uuid[0] != 0x20 || cmd.key.generation != 2 || cmd.step != 1 ||
                    cmd.prompt.size() != 1025 || cmd.prompt.back() != 17 || cmd.restoreLimit != 1024 ||
                    cmd.restorePages != 8 || !std::all_of(cmd.prompt.begin(), cmd.prompt.end() - 1,
                                                         [](uint32_t token) { return token == 6; }))
                    throw std::runtime_error("wrong generation history or restore budget");
                if (!rejection.empty()) {
                    std::vector<uint8_t> returned;
                    if (rejection == "reenter_host_rollback") returned = {0, 1};
                    throw BeginRejected(cmd.key, ExecutorCode::RESOURCE_EXHAUSTED, "registration refused",
                                        2, ResourceUsage{}, std::move(returned));
                }
                ModelInfo model{};
                model.vocabSize = 32;
                model.capacity.slots = 1;
                auto begin = cmd;
                auto input = std::make_shared<const std::vector<uint32_t>>(std::move(begin.prompt));
                BeginInfo info{cmd.key, 3, restored, {restored / 128, 1, 0}, false, "reentry"};
                if (restored == 896) {
                    // 本卡先命中全部历史，另一张卡拒绝该快照。共同恢复缩短一页后不能沿用旧槽输入。
                    BeginInfo full{cmd.key, 2, 1024, {8, 1, 0}, false, "reentry"};
                    sync_worker::FinishBegin(*active, model, begin, 0, full, false, {}, input);
                    if (active->at(cmd.key.uuid).restoredToken != 17)
                        throw std::runtime_error("missing initial restored input");
                    row.declinedPrefix = 1024;
                    row = protocol::CompletePrefixRestore(cmd, row, [&](ExecutorCommand retry) {
                        return sync_worker::FinishBegin(*active, model, retry, 0, info, false);
                    });
                } else {
                    row = sync_worker::FinishBegin(*active, model, begin, 0, info, false, {}, input);
                }
            }
        } else if (cmd.op != ExecutorOp::EndRequest && cmd.op != ExecutorOp::UnloadModel) {
            throw std::runtime_error("unexpected reentry control");
        } else if (!rejection.empty() && cmd.op == ExecutorOp::EndRequest && cmd.key.generation == 2) {
            throw std::runtime_error("duplicate release of rejected generation");
        }

        std::vector<protocol::Message> frames(2);
        for (size_t rank = 0; rank < frames.size(); ++rank)
            frames[rank].payload = protocol::EncodeReply(cmd, row, rank);
        return protocol::DecodeGroupControlReply(cmd, frames, frames.size());
    };
    backend.batch = [active, restored](const std::vector<ExecutorCommand> &plans) {
        std::vector<ExecutorReply> rows;
        for (const auto &cmd : plans) {
            if (cmd.key.generation == 2 && cmd.start == restored) {
                float slot = -1;
                sync_worker::SampleBindings bindings;
                const auto batch = sync_worker::PrepareBatch({cmd}, *active, &slot, 1, 0, &bindings);
                bindings.Check(batch, *active, &slot, 1);
                const auto &item = batch.items.at(0);
                const auto &owner = active->at(cmd.key.uuid);
                if (owner.accepted != 1 || owner.sample || (restored == 1024
                        ? item.phase != Phase::Decode || item.decodeId != 17 || item.decodeToken != &slot ||
                          item.sampleStep != 2 || item.count != 1
                        : item.phase != Phase::Prefill || item.decodeId || item.decodeToken || owner.restoredToken))
                    throw std::runtime_error("wrong reentry input binding");
            }
            ExecutorReply row{32};
            row.computed = cmd.start + cmd.count;
            row.usage = {(row.computed + 127) / 128, 1, 0};
            if (cmd.step) row.token = uint32_t((cmd.key.uuid[0] >> 4) * 8 + cmd.step);
            rows.push_back(row);
        }
        std::vector<protocol::Message> frames(2);
        for (size_t rank = 0; rank < frames.size(); ++rank)
            frames[rank].payload = protocol::EncodePlanReplies(plans, rows, rank);
        return protocol::DecodeGroupPlanReplies(plans, frames, frames.size());
    };
    return backend;
}

/**
 * 使用正式调度和交付回调，验证抢占不重复输出，重入时仅推进缺失区间。
 * @param session 容量为 16 个公共逻辑页的 TP2 会话。
 * @param device 设备模式用每一步实际返回的完整词表复核贪心采样。
 * @param expected 第二个请求重新准入时应恢复的位置。
 * @param rejected 第二代初始化失败时只保留第一代已经交付的 Token。
 */
void Reentry(ProcessGeneration &session, bool device, uint32_t expected, bool rejected = false) {
    GenerationOptions options;
    options.maxNewTokens = 2;
    std::vector<std::vector<uint32_t>> delivered(3);
    bool done[3]{};
    GenerationEvents events;
    events.trace = [device](uint32_t) { return device; };
    events.token = [&](uint32_t id, uint32_t token, const std::vector<float> &logits) {
        if (!id || id > 2 || done[id] || delivered[id].size() >= 2 ||
            (device ? logits.empty() || token != SampleCpuRow(logits, SamplingParameters{}, 0.0)
                    : token != id * 8 + delivered[id].size() + 1))
            throw std::runtime_error("invalid reentry output");
        delivered[id].push_back(token);
    };
    events.done = [&](uint32_t id, const GenerationResult &result, const std::string &error) {
        if (rejected && id == 2) {
            if (done[id] || !result.admitted || error != "registration refused" || result.finishReason != "error" ||
                delivered[id] != std::vector<uint32_t>{17} || result.tokenIds != delivered[id] || result.restoredTokens)
                throw std::runtime_error("lost earlier delivery on allocation failure");
            done[id] = true;
            std::cout << "REFUSED 2 17\n";
            return;
        }
        if (!id || id > 2 || done[id] || !error.empty() || result.finishReason != "length" ||
            delivered[id].size() != 2 || result.tokenIds != delivered[id] ||
            result.restoredTokens != (id == 2 ? expected : 0))
            throw std::runtime_error("invalid reentry result: " + error);
        done[id] = true;
        std::cout << "REENTER " << id << ' ' << result.restoredTokens << ' ' << delivered[id][0]
                  << ' ' << delivered[id][1] << '\n';
    };

    if (session.ResidentLimit().pages != 16) throw std::runtime_error("wrong reentry pool size");
    for (uint32_t id = 1; id <= 2; ++id)
        session.Enqueue(id, std::to_string(id) + "0112233445546778899aabbccddeeff",
                        std::vector<uint32_t>(1024, 4 + id), options);
    for (int i = 0; i < 30 && !(done[1] && done[2]); ++i) session.Advance(events);
    if (!done[1] || !done[2] || session.ActivePages()) throw std::runtime_error("incomplete reentry");
    session.RequireIdle();
}
} // namespace

/** 主机验证可控的恢复位置，设备模式由两个不同请求真实发布并命中同一页。 */
int main(int argc, char **argv) {
    try {
        if (argc == 2 && std::string(argv[1]) == "mixed") {
            Mixed();
            return 0;
        }
        if (argc != 5 && argc != 7) throw std::invalid_argument("missing budget arguments");
        const size_t world = std::stoul(argv[2]);
        const uint32_t restored = std::stoul(argv[3]);
        const bool cancel = std::string(argv[4]) == "1";
        const bool reenter = std::string(argv[1]).rfind("reenter_", 0) == 0;
        // 主机回执固定模拟双卡。实机用同一正式调度路径，允许四卡各自恢复不同数量的页。
        if (reenter && ((world != 2 && !(argc == 7 && world == 4)) || cancel || restored % 128 || restored > 1024))
            throw std::invalid_argument("invalid reentry arguments");
        if (argc == 7) {
            ProcessGroupOptions options;
            options.workerPath = argv[5];
            for (size_t i = 0; i < world; ++i) options.devices.push_back(int(i));
            options.operationTimeoutMs = 300000;
            options.pageSize = 128;
            options.cacheTokens = 2048;
            ProcessGroup group;
            group.Start(options);
            ProcessGeneration session(group, argv[6], "qwen3_5", reenter ? 128 : 2048, 0.9,
                                      {2, reenter ? 256u : 2048u}, {}, PrefixOptions{reenter ? 1024u : 128u, 0});
            if (reenter) {
                Reentry(session, true, restored);
                // 验收结束后逐卡核对请求占用。允许缓存继续持有前缀，不在正式调度路径增加查询。
                for (size_t rank = 0; rank < world; ++rank) {
                    const auto state = group.QueryWorker(rank, {ExecutorOp::QueryState});
                    if (state.usage.slots || state.usage.pages || state.usage.bytes)
                        throw std::runtime_error("unreleased reentry request on rank " + std::to_string(rank));
                }
            } else {
                std::cout << "POOL " << session.ResidentLimit().pages << '\n';
                Request(session, true, true, false);
                Request(session, false, true, false);
            }
            session.Unload();
            group.Stop();
            if (group.State() != ProcessGroupState::Stopped || !group.LastError().empty())
                throw std::runtime_error("unclean shutdown");
        } else if (reenter) {
            bool released = false;
            const std::string mode = argv[1];
            const bool reject = mode == "reenter_host_refused" || mode == "reenter_host_rollback";
            // 主机要分别构造恢复 128、896 和 1024 的有效快照，按每页保存。设备用例仍按 1024 保存。
            ProcessGeneration session(ReentryHost(restored, released, reject ? mode : ""), "host", "text", 128, 0.9,
                                      {2, 256}, {}, PrefixOptions{128, 0});
            Reentry(session, false, restored, reject);
            if (!released) throw std::runtime_error("missing preemption");
            session.Unload();
        } else {
            const std::string mode = argv[1];
            const bool invalid = mode == "interval_direct" || mode == "interval_batch";
            const auto policy = mode == "first_page" ? PrefixOptions{0, 8} :
                                PrefixOptions{invalid || mode == "longest" ? 1024u : 128u, 0};
            ProcessGeneration session(Host(world, restored), "host", "text", 2048, 0.9, {2, 2048}, {}, policy);
            if (invalid) {
                RejectOffInterval(session, mode == "interval_direct");
            } else {
                Request(session, false, false, cancel);
                session.Unload();
            }
        }
        std::cout << "CHECKED " << argv[1] << ' ' << world << '\n';
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}

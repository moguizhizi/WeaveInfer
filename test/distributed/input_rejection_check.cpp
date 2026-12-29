#include "distributed/executor_batch.h"
#include "distributed/executor_protocol.h"
#include "distributed/process_generation.h"
#include "distributed/process_group.h"

#include <algorithm>
#include <iostream>
#include <optional>
#include <set>

namespace {
using namespace weaveinfer::distributed;
using namespace weaveinfer::distributed::protocol;
using namespace weaveinfer::distributed::sync_worker;

/** 断言异常与预期的运行时协议错误分开处理。 */
void Check(bool ok, const char *reason) {
    if (!ok) throw std::logic_error(reason);
}

/** 通过正式批次完成入口核对紧凑采样行与原始请求。错误证据不全时禁止采样。 */
void Worker(const std::string &mode) {
    ActiveRequests active;
    std::vector<ExecutorCommand> plans;
    BatchReport report;
    report.readyPages = 5;
    LogitsView scores;
    scores.stride = scores.vocabCount = 8;
    auto storage = std::make_shared<std::array<float, 16>>();
    scores.buffer = {std::shared_ptr<const void>(storage, storage->data()), sizeof(*storage), {}};
    const bool decode = mode.rfind("decode_", 0) == 0;
    const bool missing = mode == "decode_history" || mode.rfind("history_", 0) == 0;
    const bool all = mode == "all" || mode == "decode_all";
    const bool succeeds = all || mode == "middle" || mode == "tail" || mode == "decode_mixed" ||
                          mode == "decode_history" || mode == "history_prefill";
    const uint32_t failed = mode == "tail" ? 3 : 2;
    for (uint32_t id = 1; id <= 3; ++id) {
        const RequestKey key{{uint8_t(id)}, 7};
        const bool skip = all || id == failed;
        const uint32_t start = skip ? 128 : 0;
        const BeginInfo begin{key, id, start, {skip ? 1u : 0u, 1, 0}, false, "test"};
        active.emplace(key.uuid, ActiveRequest{begin, start, {}, 0, id - 1});
        ExecutorCommand cmd{ExecutorOp::ExecuteBatch, key};
        cmd.start = start;
        cmd.count = 2;
        cmd.step = 1;
        if (missing && skip) active.at(key.uuid).capacityTokens = 130;
        if (decode && skip) {
            auto &req = active.at(key.uuid);
            req.capacityTokens = (missing || mode == "decode_spare") ? 129 : 128;
            req.sample = 0;
            req.accepted = 1;
            cmd.phase = Phase::Decode;
            cmd.step = 2;
            cmd.count = 1;
        }
        plans.push_back(cmd);
        if (skip) {
            ExecutorError error{ExecutorCode::INVALID_ARGUMENT, ErrorScope::Request, "bad input", key};
            if (missing) error.code = ExecutorCode::INVALID_STATE;
            error.inputRejected = mode != "unproven" && mode != "history_unproven";
            if (mode == "history_native") error.nativeCode = 3;
            if (mode == "scope") error.scope = ErrorScope::Batch;
            if (mode == "generation") ++error.key->generation;
            if (mode == "written") error.code = ExecutorCode::COMPUTE_FAILED;
            if (mode == "native") error.nativeCode = 3;
            if (mode != "unknown") error.usage = begin.usage;
            if (mode == "changed" || mode == "history_wrong_usage") ++error.usage->pages;
            report.items.emplace_back(key, error);
        } else {
            report.items.emplace_back(key, ItemProgress{0, 2, {1, 0, 0}, {}, uint32_t(scores.rows.size())});
            scores.rows.push_back({key, 1});
        }
    }

    float slots[3]{};
    auto input = PrepareBatch(plans, active, slots, 3);
    input.allowInputRejection = mode != "guarded" && mode != "decode_guarded";
    if (mode == "history_capacity") active.at(plans[1].key.uuid).capacityTokens = 129;
    if (mode == "history_draft") input.items[1].prepareDraft = true;
    if (mode == "history_window") input.allowInputRejection = false;
    if (mode == "decode_graph" || mode == "history_graph") input.graphRows = 4;
    if (mode == "decode_expert") input.expertRows = 4;
    if (mode == "decode_unknown") active.at(plans[1].key.uuid).capacityTokens = 0;
    if (mode == "decode_usage") ++std::get<ExecutorError>(report.items[1].second).usage->pages;
    if (mode == "decode_draft") input.items[1].prepareDraft = true;
    if (mode == "decode_token") input.items[1].decodeId = 1;
    if (mode == "decode_step") input.items[1].sampleStep = 3;
    if (mode == "decode_source") input.items[1].decodeToken = nullptr;
    if (mode == "wrong_row") scores.rows.back().key = plans[1].key;
    std::optional<LogitsView> view;
    if (!all) view = scores;
    std::vector<size_t> sampled;
    std::vector<ExecutorReply> replies;
    try {
        replies = FinishBatch(active, input, std::move(report), view, VocabularyShard::Plan(8, 0, 1),
            [&](size_t index, size_t row, ExecutorReply &) {
                Check(row == sampled.size() && index + 1 != failed && !all, "wrong sample index");
                sampled.push_back(index);
                return uint32_t(4 + index);
            });
    } catch (const std::runtime_error &) {
        Check(!succeeds && sampled.empty(), "unexpected batch failure");
        for (const auto &entry : active) {
            const auto &req = entry.second;
            const bool prior = decode && req.begin.restoredTokens;
            Check(req.accepted == uint64_t(prior) && (prior ? req.sample == 0 : !req.sample) &&
                  req.computed == req.begin.restoredTokens, "partially committed batch");
        }
        return;
    }

    Check(succeeds && sampled.size() == (all ? 0 : 2), "invalid success");
    const Message message{Kind::ExecutorReply, 1, 2, EncodePlanReplies(plans, replies)};
    const auto result = DecodeGroupPlanReplies(plans, {message}, 1, true);
    Check(result.size() == 3 && result.back().readyPages == 5, "missing batch balance");
    for (size_t i = 0; i < result.size(); ++i) {
        const auto &req = active.at(plans[i].key.uuid);
        const auto &reply = result[i];
        Check(reply.usage.pages == 1 && reply.usage.slots == 1 && reply.computed == req.computed, "bad usage");
        if (all || i + 1 == failed) {
            Check(reply.missingState == missing && req.outputInvalid == missing &&
                  reply.rejectedInput == "bad input" && (decode ? req.sample == 0 : !req.sample) &&
                  req.accepted == uint64_t(decode) && req.computed == 128 && req.begin.usage.pages == 1,
                  "rejected request changed");
        } else {
            Check(reply.rejectedInput.empty() && req.sample == 4 + i && reply.token == *req.sample &&
                  req.accepted == 1 && req.computed == 2, "lost valid sample");
        }
    }
}

/** 错代次、错步、截断、伪造扩展和未经授权的隔离必须使整批失败。 */
void Wire(const std::string &mode) {
    ExecutorCommand a{ExecutorOp::ExecuteBatch, {{1}, 1}};
    a.count = 1;
    a.step = 1;
    auto b = a;
    b.key.uuid.front() = 2;
    ExecutorReply ok{8, 1, 3, {1, 1, 0}}, bad{8, 0, 0, {0, 1, 0}};
    if (mode.rfind("wire_decode_", 0) == 0) {
        b.phase = Phase::Decode;
        b.step = 2;
        b.start = bad.computed = 128;
        bad.usage.pages = 1;
    }
    bad.rejectedInput = "bad input";
    bad.readyPages = 1;
    const std::vector<ExecutorCommand> plans{a, b};
    Message message{Kind::ExecutorReply, 1, 2, EncodePlanReplies(plans, {ok, bad})};
    const size_t offset = 12 + Get32(message.payload, 4);
    auto &payload = message.payload;
    Check(Get32(payload, offset) == kRejectedInput, "wrong failure tag");
    if (mode == "wire_history_empty") payload.at(offset + 2) = 'S';
    if (mode == "wire_decode_phase") payload.at(offset + 28) ^= 1;
    if (mode == "wire_decode_step") payload.at(offset + 40) = 1;
    if (mode == "wire_decode_pages") payload.at(offset + 56) = 2;
    if (mode == "wire_generation") payload.at(offset + 20) ^= 1;
    if (mode == "wire_count") payload.at(offset + 36) ^= 2;
    if (mode == "wire_step") payload.at(offset + 40) ^= 1;
    if (mode == "wire_pages") payload.at(offset + 56) = 1;
    if (mode == "wire_slots") payload.at(offset + 64) = 0;
    if (mode == "wire_suffix") payload.push_back(0);
    if (mode == "wire_short") payload.pop_back();
    try {
        if (mode == "wire_tp") DecodeGroupPlanReplies(plans, {message, message}, 2, true);
        else DecodeGroupPlanReplies(plans, {message}, 1, mode != "wire_window");
    } catch (const std::runtime_error &error) {
        if (mode == "wire_tp" || mode == "wire_window")
            Check(std::string(error.what()) == "unexpected batch input rejection", "wrong isolation boundary");
        return;
    }
    Check(false, "accepted invalid input rejection");
}

/** 在公共调度器实际推进三条请求，核实拒绝后的收尾与释放和占用异常时的整批保护。 */
void Round(const std::string &mode) {
    const bool missing = mode == "round_history";
    const bool all = mode == "round_all_rejected";
    const auto rejected = [all](uint32_t id) { return all || id == 2; };
    GenerationBackend backend;
    backend.ranks = 1;
    backend.residentPageTokens = 128;
    backend.validate = [](const auto &, const auto &, uint32_t) {};
    std::set<uint32_t> live, delivered, released;
    backend.submit = [&](const ExecutorCommand &cmd, const GenerationInput &) {
        ExecutorReply reply{32};
        const uint32_t id = cmd.key.uuid.front() >> 4;
        if (cmd.op == ExecutorOp::LoadModel) {
            reply.kvPages = 16;
            reply.prefill = PrefillLimits{1, 1, 1};
            return DecodeReply(cmd, EncodeReply(cmd, reply));
        }
        if (cmd.op == ExecutorOp::BeginRequest) {
            Check(live.insert(id).second, "duplicate admission");
            reply.usage.slots = 1;
        } else if (cmd.op == ExecutorOp::EndRequest) {
            Check(live.erase(id) && released.insert(id).second &&
                  cmd.reason == (rejected(id) ? FinishReason::ERROR : FinishReason::LENGTH), "incorrect release");
        } else Check(cmd.op == ExecutorOp::UnloadModel, "unexpected control");
        return reply;
    };
    backend.batch = [&](const std::vector<ExecutorCommand> &commands) {
        Check(live.size() == 3 && commands.size() == 3, "expected three requests");
        std::vector<ExecutorReply> replies;
        for (const auto &cmd : commands) {
            const uint32_t id = cmd.key.uuid.front() >> 4;
            ExecutorReply reply{32, cmd.start + 1, cmd.step ? id + 7 : 0u, {1, 1, 0}};
            if (rejected(id) && cmd.step) {
                reply.missingState = missing;
                reply.rejectedInput = missing ? "missing private linear history" : "invalid prefill input range";
                reply.token = 0;
                reply.computed = cmd.start;
                if (!missing && mode != "round_bad_usage") reply.usage.pages = 0;
            }
            replies.push_back(reply);
        }
        return replies;
    };

    ProcessGeneration session(std::move(backend), "host", "text", missing ? 1 : 2, 0.9, {3, 3});
    GenerationEvents events;
    std::vector<uint32_t> output, notices;
    events.resident = [&](uint32_t id) {
        Check(session.ActivePages() == (missing ? 3u : 2u), "unexpected running KV load");
        notices.push_back(id);
    };
    events.token = [&](uint32_t id, uint32_t token, const auto &) {
        Check(!rejected(id) && token == id + 7, "invalid token callback");
        output.push_back(id);
    };
    events.done = [&](uint32_t id, const GenerationResult &result, const std::string &error) {
        Check(released.count(id) && delivered.insert(id).second, "duplicate or premature finish");
        if (rejected(id))
            Check(result.finishReason == "error" && result.tokenIds.empty() &&
                  error == (missing ? "missing private linear history" : "invalid prefill input range"),
                  "wrong isolated error");
        else
            Check(result.finishReason == "length" && result.tokenIds == std::vector<uint32_t>{id + 7} &&
                  error.empty(), "lost unaffected request");
    };
    GenerationOptions options;
    options.maxNewTokens = 1;
    for (uint32_t id = 1; id <= 3; ++id)
        session.Enqueue(id, std::to_string(id) + "0112233445546778899aabbccddeeff",
                        std::vector<uint32_t>(missing ? 2 : 1, 5), options);
    try {
        if (missing) {
            session.Advance(events);
            Check(output.empty() && delivered.empty() && live.size() == 3 &&
                  notices == std::vector<uint32_t>{1, 2, 3}, "invalid history setup");
            notices.clear();
        }
        session.Advance(events);
    } catch (const std::runtime_error &error) {
        Check(mode == "round_bad_usage" && std::string(error.what()) == "invalid generation batch progress" &&
              delivered.empty() && released.empty() && output.empty() && notices.empty(), "bad invalidation");
        return;
    }
    Check(notices == output, "running load reported for an unexecuted request");
    if (missing) std::sort(output.begin(), output.end());
    Check((mode == "round" || missing || all) && live.empty() && delivered.size() == 3 &&
          (all ? output.empty() : output == std::vector<uint32_t>{1, 3}), "missing results");
    session.Unload();
}

/**
 * 正式单卡批次越界后，检查有效请求仍可 Decode，拒绝项保留原页且单独归还。
 * @param worker 已构建的独立 GPU 工作进程路径。
 * @param directory 本机稠密模型或本次生成的独立 MoE 测试模型。
 * @param mode 两种模型均检查 Prefill 采样边界和普通 Decode 容量，MoE 另覆盖不同位置及分块限制。
 */
void Device(const std::string &worker, const std::string &directory, const std::string &mode) {
    const bool prefix = mode.rfind("moe_prefix_", 0) == 0;
    const uint32_t restored = prefix ? 128u : 0u;
    const bool history = mode == "dense_history_prefill" || mode == "dense_history_decode";
    const bool decode = mode == "decode_dense" || mode == "decode_moe" || mode == "moe_prefix_decode" ||
                        mode == "dense_history_decode";
    const bool moe = mode == "decode_moe" || mode.rfind("moe_", 0) == 0;
    const bool early = mode == "dense_early" || mode == "moe_early";
    const bool missing = mode == "dense_missing" || mode == "moe_missing";
    const bool prior = mode == "moe_prior" || missing || mode == "dense_history_prefill";
    const bool chunk = mode == "moe_chunk";
    const auto reject = [&](uint32_t id) {
        if (mode == "moe_all" || mode == "moe_prefix_all") return true;
        if (mode == "moe_tail" || mode == "moe_prefix_tail") return id == 3;
        return id == (mode == "moe_head" ? 1u : 2u);
    };
    ProcessGroupOptions options;
    if (moe) {
        options.startupModelType = "qwen3_5_moe";
        options.startupModelDir = directory;
    }
    options.workerPath = worker;
    options.devices.push_back(0);
    options.operationTimeoutMs = options.shutdownTimeoutMs = 30000;
    options.pageSize = 128;
    options.cacheTokens = 2048;
    ProcessGroup group;
    group.Start(options);
    const auto pid = group.Workers().at(0).pid;
    ExecutorCommand load{ExecutorOp::LoadModel};
    load.modelType = moe ? options.startupModelType : "qwen3_5";
    load.modelDir = directory;
    load.requestSlots = 3;
    load.prefillLimit = prefix ? restored : (chunk ? 2u : 8u);
    if (prefix) load.prefix = PrefixOptions{restored, 0};
    const auto vocab = group.ExecuteModel(load).vocab;
    Check(moe ? vocab == 16 : vocab > 1003, "wrong vocabulary");

    std::optional<uint32_t> available;
    std::vector<ExecutorCommand> plans;
    for (uint32_t id = 1; id <= 3; ++id) {
        ExecutorCommand begin{ExecutorOp::BeginRequest, {{uint8_t(id)}, 1}};
        begin.capacity = restored + (decode ? (reject(id) && !history ? 2u : 4u) : 3u);
        const uint32_t base = moe ? 2 : 1000;
        begin.prompt = {base, base + id};
        if (chunk && reject(id)) begin.prompt.push_back(7);
        if (prefix) {
            begin.prompt.insert(begin.prompt.begin(), restored, 1);
            begin.restoreLimit = restored;
            begin.restorePages = 1;
        }
        const auto state = group.ExecuteModel(begin);
        const bool hit = prefix && id != 1;
        Check(state.computed == (hit ? restored : 0u) && state.usage.pages == unsigned(hit) &&
              state.sharedPages == unsigned(hit) && state.usage.slots == 1, "invalid initial state");

        ExecutorCommand step{ExecutorOp::ExecuteBatch, begin.key};
        if (prefix) {
            // 第一行先发布，另外两行必须从仍在使用的页恢复。三行都保留本卡独立的活动状态。
            if (!hit) {
                step.count = restored;
                const auto first = group.ExecuteModel(step);
                Check(first.computed == restored && first.readyPages && first.safePages == first.readyPages,
                      "missing shared prefix");
                available = first.readyPages;
            } else {
                Check(state.sharedWith == std::vector<RequestKey>{plans.front().key} &&
                      state.readyPages == available && state.safePages == available, "prefix not reused");
            }
            step.start = restored;
        }
        if (prior && reject(id)) {
            step.count = 1;
            const auto partial = group.ExecuteModel(step);
            Check(partial.computed == 1 && partial.usage.pages == 1, "missing initial page");
            step.start = 1;
        }
        step.count = restored + 2 - step.start;
        step.step = 1;
        if (!decode && !history && reject(id)) {
            if (early) step.count = 1;
            else if (missing) step.step = 0;
            else step.count = restored + 3 - step.start;
        }
        if (decode) {
            const auto first = group.ExecuteModel(step);
            Check(first.computed == restored + 2 && first.usage.pages == 1u + unsigned(prefix) &&
                  first.token < vocab, "invalid first sample");
            if (prefix) {
                Check(available && *available && first.readyPages == *available - 1 &&
                      first.safePages == first.readyPages, "wrong initial tail pages");
                available = first.readyPages;
            }
            std::cout << "FIRST " << id << ' ' << first.token << ' ' << vocab << '\n';
            step.phase = Phase::Decode;
            step.start = restored + 2;
            step.count = 1;
            step.step = 2;
        }
        plans.push_back(step);
    }
    const auto results = group.ExecuteModelBatch(plans);
    Check(results.size() == 3, "incomplete batch");
    if (prefix) {
        // 末项也可能被拒绝。整批全拒时无新增页，普通 Decode 则继续使用先前的尾页。
        uint32_t added = 0;
        for (uint32_t id = 1; id <= plans.size(); ++id) {
            if (!decode && !reject(id)) ++added;
        }
        const auto &tail = results.back();
        Check(available && *available >= added && tail.readyPages == *available - added &&
              tail.safePages == tail.readyPages, "wrong page budget after rejection");
    }
    for (size_t i : {1u, 0u, 2u}) {
        auto cmd = plans[i];
        const auto &reply = results[i];
        const auto query = group.QueryWorker(0, {ExecutorOp::QueryState, cmd.key});
        Check(query.computed == reply.computed && query.usage.pages == reply.usage.pages &&
              query.usage.slots == 1 && reply.vocab == vocab, "wrong post-batch state");
        const bool failed = reject(uint32_t(i + 1));
        if (failed) {
            const auto *reason = history ? "missing private linear history" :
                                 decode ? "decode exceeds request capacity" :
                                 early || missing ? "invalid prefill sampling boundary" : "invalid prefill input range";
            Check(reply.missingState == history && reply.rejectedInput == reason && reply.ValidInputRejection(cmd) &&
                  reply.usage.pages == (cmd.start + 127) / 128, "missing input rejection");
            if (moe || decode)
                std::cout << "REJECT " << i + 1 << ' ' << query.computed << ' ' << query.usage.pages << '\n';
        } else {
            Check(reply.rejectedInput.empty() && reply.computed == restored + (decode ? 3u : 2u) &&
                  reply.usage.pages == 1u + unsigned(prefix) && reply.token < vocab, "unexpected successful row");
            cmd.phase = Phase::Decode;
            cmd.start = reply.computed;
            cmd.count = 1;
            ++cmd.step;
            cmd.trace = true;
            const auto next = group.ExecuteModel(cmd);
            Check(next.computed == cmd.start + 1 && next.logits.size() == vocab &&
                  next.token == SampleCpuRow(next.logits, SamplingParameters{}, 0.0), "incorrect next sample");
            std::cout << "CONTINUE " << i + 1 << ' ' << reply.token << ' ' << next.token << ' ' << vocab << '\n';
        }
        ExecutorCommand end{ExecutorOp::EndRequest, cmd.key};
        end.reason = failed ? FinishReason::ERROR : FinishReason::LENGTH;
        const auto released = group.ExecuteModel(end);
        Check(!released.usage.slots && !released.usage.pages && released.sharedPages == unsigned(prefix && i != 2),
              "incomplete release or wrong shared prefix count");
    }
    Check(pid == group.Workers().at(0).pid && group.ExecuteModel({ExecutorOp::UnloadModel}).HasUsageFrom(1),
          "worker replaced or unload failed");
    group.Stop();
    Check(group.State() == ProcessGroupState::Stopped && group.Workers().empty() && group.LastError().empty(),
          "unclean shutdown");
}
} // namespace

/** 每次独立运行一个明确用例，检查异常由后台脚本记录。 */
int main(int argc, char **argv) {
    try {
        Check(argc == 2 || argc == 4, "expected case [worker model]");
        const std::string mode = argv[1];
        if (argc == 4 && (mode == "device" || mode == "decode_dense" || mode == "decode_moe" ||
                          mode == "dense_early" || mode == "dense_missing" ||
                          mode == "dense_history_prefill" || mode == "dense_history_decode" ||
                          mode == "moe_early" || mode == "moe_missing" ||
                          mode == "moe_middle" || mode == "moe_head" || mode == "moe_tail" ||
                          mode == "moe_all" || mode == "moe_prior" || mode == "moe_chunk" ||
                          mode == "moe_prefix_middle" || mode == "moe_prefix_tail" ||
                          mode == "moe_prefix_all" || mode == "moe_prefix_decode"))
            Device(argv[2], argv[3], mode);
        else if (mode == "round" || mode == "round_bad_usage" || mode == "round_history" ||
                 mode == "round_all_rejected") Round(mode);
        else if (mode.rfind("wire_", 0) == 0) Wire(mode);
        else Worker(mode);
        std::cout << "CHECKED " << mode << '\n';
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}

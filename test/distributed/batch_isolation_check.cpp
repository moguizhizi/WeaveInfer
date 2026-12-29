#include "distributed/executor_batch.h"
#include "distributed/executor_protocol.h"
#include "distributed/process_generation.h"

#include <iostream>
#include <set>

namespace {
using namespace weaveinfer::distributed;
using namespace weaveinfer::distributed::protocol;
using namespace weaveinfer::distributed::sync_worker;
using Plans = std::vector<ExecutorCommand>;
using Results = std::vector<ExecutorReply>;

/** 区分预期的生产异常与检查器自身失败。 */
void Check(bool ok, const char *reason) {
    if (!ok) throw std::logic_error(reason);
}

/** 通过正式完成入口注入采样结果，首行是没有采样任务的中间 Prefill。 */
void Worker(const std::string &mode) {
    ActiveRequests active;
    Plans plans;
    BatchReport report;
    LogitsView scores;
    scores.stride = scores.vocabCount = 8;
    auto storage = std::make_shared<std::array<float, 24>>();
    scores.buffer = {std::shared_ptr<const void>(storage, storage->data()), sizeof(*storage), {}};
    for (uint32_t id = 1; id <= 4; ++id) {
        const RequestKey key{{uint8_t(id)}, 7};
        const BeginInfo begin{key, id, 0, {0, 1, 0}, false, "test"};
        active.emplace(key.uuid, ActiveRequest{begin, 0, {}, 0, id - 1});
        ExecutorCommand cmd{ExecutorOp::ExecuteBatch, key};
        cmd.count = 2;
        ItemProgress progress{0, 2, {1, 0, 0}, {}, std::nullopt};
        if (id > 1) {
            cmd.step = 1;
            progress.logitsRow = uint32_t(scores.rows.size());
            scores.rows.push_back({key, 1});
        }
        if (mode == "changed" && id == 4) progress.released.slots = 1;
        if (mode == "worker_pages" && id == 1) progress.allocated.pages = 0;
        if (mode == "worker_bytes" && id == 4) progress.allocated.bytes = 1;
        report.items.emplace_back(key, progress);
        plans.push_back(cmd);
    }
    if (mode == "guard") active.begin()->second.guard.emplace();
    if (mode == "prefix") report.readyPages = 0;
    const bool safe = mode == "first" || mode == "middle" || mode == "last";
    const bool badAllocation = mode == "changed" || mode == "worker_pages" || mode == "worker_bytes";
    const size_t fault = mode == "first" ? 1 : mode == "last" ? 3 : 2;
    float slots[4]{};
    const auto submitted = PrepareBatch(plans, active, slots, 4);
    size_t calls = 0;
    Results replies;
    try {
        replies = FinishBatch(active, submitted, std::move(report), scores, VocabularyShard::Plan(8, 0, 1),
            [&](size_t index, size_t row, ExecutorReply &) -> uint32_t {
                Check(row == calls && index == row + 1, "invalid sample mapping");
                ++calls;
                if (index != fault) return 5;
                if (mode == "device_error") throw std::runtime_error("device sync failed");
                if (mode == "bad_id") return 8;
                throw NonfiniteLogits();
            }, mode != "disabled");
    } catch (const std::runtime_error &error) {
        if (badAllocation)
            Check(!calls && std::string(error.what()) == "invalid batch KV allocation", "sampled unconfirmed allocation");
        else
            Check(!safe && calls == fault, "unexpected failure path");
        for (const auto &entry : active)
            Check(!entry.second.outputInvalid && !entry.second.computed && !entry.second.accepted &&
                  !entry.second.sample && !entry.second.begin.usage.pages && entry.second.begin.usage.slots == 1 &&
                  !entry.second.begin.usage.bytes, "unexpected partial result");
        return;
    }

    Check(safe && calls == fault && replies.size() == 4, "wrong failure boundary");
    for (size_t i = 0; i < plans.size(); ++i) {
        auto cmd = plans[i];
        const auto &req = active.at(cmd.key.uuid);
        Check(req.outputInvalid && !req.accepted && !req.sample && req.computed == 2 &&
              req.begin.usage.pages == 1 && replies[i].failedSample == fault + 1 &&
              replies[i].ValidFailedSample(cmd, 1), "partial delivery or lost pages");
        cmd.start = 2;
        try {
            PrepareBatch({cmd}, active, slots, 4);
            Check(false, "reused invalid request");
        } catch (const std::runtime_error &) {}
    }
}

/** 两卡独立编码，模拟错代次、缺失分片、失败位置分歧或一张卡误报成功。 */
void Wire(const std::string &mode) {
    Plans plans;
    Results replies;
    for (uint32_t id = 1; id <= 3; ++id) {
        ExecutorCommand cmd{ExecutorOp::ExecuteBatch, {{uint8_t(id)}, 7}};
        cmd.count = 1;
        cmd.step = id == 1 ? 0 : 1;
        plans.push_back(cmd);
        ExecutorReply reply{8, 1, 0, {1, 1, 0}};
        reply.failedSample = 2;
        replies.push_back(reply);
    }

    std::vector<Message> frames(2);
    frames[0].payload = EncodePlanReplies(plans, replies);
    for (auto &reply : replies) {
        reply.usage.bytes = 64;
        if (mode == "wire_disagree") reply.failedSample = 3;
        if (mode == "wire_success") reply.failedSample = 0;
    }
    auto &peer = frames.back().payload;
    peer = EncodePlanReplies(plans, replies, 1);
    if (mode == "wire_generation") ++peer.at(36);
    if (mode == "wire_position") peer.at(12) = 1;
    if (mode == "wire_pages") ++peer.at(72);
    if (mode == "wire_rank") peer.at(4) = 0;
    if (mode == "wire_short") peer.pop_back();
    if (mode == "wire_suffix") peer.push_back(0);
    if (mode == "wire_missing") frames.pop_back();
    if (mode == "wire_mixed") {
        for (auto &reply : replies) reply.failedSample = 0;
        frames.front().payload = EncodePlanReplies(plans, replies);
    }
    try {
        auto result = DecodeGroupPlanReplies(plans, frames, 2, mode != "wire_window");
        Check(mode == "wire_valid" && result.size() == plans.size(), "invalid frame accepted");
        for (size_t i = 0; i < result.size(); ++i)
            Check(result[i].ValidFailedSample(plans[i], 2) && result[i].failedSample == 2 &&
                  result[i].rankUsage.back().bytes == 64, "missing rank usage");
    } catch (const std::runtime_error &) {
        Check(mode != "wire_valid", "valid frame rejected");
    }
}

/** 前两个请求同批失效，第三个须能继续生成。缺少一张卡的占用证据时禁止正常收尾。 */
void Round(bool missing) {
    GenerationBackend backend;
    backend.ranks = 2;
    backend.residentPageTokens = 128;
    backend.validate = [](const auto &, const auto &, uint32_t) {};
    std::set<uint32_t> live, released, done;
    backend.submit = [&](const ExecutorCommand &cmd, const GenerationInput &) {
        ExecutorReply reply{32};
        const uint32_t id = cmd.key.uuid.front() >> 4;
        if (cmd.op == ExecutorOp::LoadModel) {
            reply.kvPages = 16;
            reply.rankKVPages.assign(2, 16);
            return reply;
        }
        if (cmd.op == ExecutorOp::BeginRequest) {
            Check(live.insert(id).second, "duplicate request");
            reply.usage.slots = 1;
        } else if (cmd.op == ExecutorOp::EndRequest) {
            Check(live.erase(id) && released.insert(id).second &&
                  cmd.reason == (id == 3 ? FinishReason::LENGTH : FinishReason::ERROR), "bad release");
        } else Check(cmd.op == ExecutorOp::UnloadModel, "unexpected operation");
        std::vector<Message> frames(2);
        for (size_t rank = 0; rank < 2; ++rank) frames[rank].payload = EncodeReply(cmd, reply, rank);
        return DecodeGroupControlReply(cmd, frames, 2);
    };
    backend.batch = [&](const Plans &plans) {
        const bool fail = released.empty();
        Check(fail ? live == std::set<uint32_t>{1, 2} : live == std::set<uint32_t>{3}, "unexpected owners");
        Check(plans.size() == live.size(), "incomplete plans");
        Results rows(plans.size(), ExecutorReply{32, 1, 0, {1, 1, 0}});
        if (fail) {
            for (auto &row : rows) row.failedSample = 2;
        } else rows.front().token = 7;
        std::vector<Message> frames(2);
        for (size_t rank = 0; rank < 2; ++rank) frames[rank].payload = EncodePlanReplies(plans, rows, rank);
        auto merged = DecodeGroupPlanReplies(plans, frames, 2, true);
        if (missing) merged.back().rankUsage.pop_back();
        if (fail) throw BatchSamplingFailure(std::move(merged));
        return merged;
    };

    ProcessGeneration session(std::move(backend), "host", "text", 128, 0.9, {2, 512});
    GenerationEvents events;
    std::vector<uint32_t> output;
    events.token = [&](uint32_t id, uint32_t token, const auto &) {
        Check(id == 3 && token == 7, "discarded output delivered");
        output.push_back(token);
    };
    events.done = [&](uint32_t id, const GenerationResult &result, const std::string &error) {
        Check(released.count(id) && done.insert(id).second, "duplicate or premature finish");
        if (id == 3)
            Check(error.empty() && result.finishReason == "length" && result.tokenIds == output, "lost valid result");
        else
            Check(result.finishReason == "error" && result.tokenIds.empty() &&
                  error == "nonfinite logits in generation batch", "incorrect batch failure");
    };
    GenerationOptions options;
    options.maxNewTokens = 1;
    for (uint32_t id = 1; id <= 3; ++id)
        session.Enqueue(id, std::to_string(id) + "0112233445546778899aabbccddeeff", {5}, options);
    try {
        session.Advance(events);
    } catch (const std::runtime_error &error) {
        Check(missing && std::string(error.what()) == "unconfirmed sample failure" &&
              done.empty() && released.empty() && output.empty(), "unproven isolation");
        return;
    }
    Check(!missing && done.size() == 2 && output.empty(), "wrong affected batch");
    session.Advance(events);
    Check(done.size() == 3 && live.empty() && output == std::vector<uint32_t>{7}, "failed to resume");
    session.Unload();
}
} // namespace

/** 按用例名执行一次主机检查，未预期的错误由后台脚本记录。 */
int main(int argc, char **argv) {
    try {
        Check(argc == 2, "expected case");
        const std::string mode = argv[1];
        if (mode == "round" || mode == "round_missing") Round(mode == "round_missing");
        else if (mode.rfind("wire_", 0) == 0) Wire(mode);
        else Worker(mode);
        std::cout << "CHECKED " << mode << '\n';
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}

#include "distributed/executor_protocol.h"
#include "distributed/process_generation.h"

#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace weaveinfer::distributed;
using Counts = std::vector<uint64_t>;

/** 用正式单轮预算观察空闲与回收的分界，返回实际允许长度及剩余额度。 */
Counts Measure(const std::string &mode) {
    GenerationBudget room({28, 128}, 4, 4096, 4, 2048, 0, 8);
    if (mode == "fig42" || mode == "withdraw") {
        const auto count = room.Continuation(0);
        room.Debit(0, count, 2048, true);
        const auto left = room.Available();
        if (mode == "withdraw") {
            room.Withdraw(0, count, 2048);
            return {room.Continuation(0), room.Available().tokens, room.Available().pages};
        }
        return {count, left.tokens, left.pages, room.Continuation(0)};
    }
    if (mode == "tail") {
        room.Hold(96);
        return {room.Continuation(96), room.Allowance(96, {1, 5, 0, 1})};
    }
    if (mode == "planned") {
        room.HoldPlanned(128, 512);
        return {room.Continuation(512), room.Available().pages};
    }
    if (mode == "restore") {
        auto available = room.Available();
        room.Restore(256, 0, available);
        return {room.Allowance(256, available), available.pages};
    }
    if (mode == "zero") {
        GenerationBudget none({28, 128}, 4, 4096, 4, 2048, 0, 0);
        return {none.Continuation(0), none.Continuation(96), none.Allowance(0, {1, 0, 2, 1}),
                none.Allowance(128, {1, 10, 0, 1})};
    }
    if (mode == "safe_floor") {
        GenerationBudget low({28, 128}, 4, 4096, 4, 2048, 0, 2, {385, 1, 1}, 3);
        GenerationBudget ok({28, 128}, 4, 4096, 4, 2048, 0, 2, {385, 1, 1}, 4);
        return {low.Continuation(0, 1024), ok.Continuation(0, 1024)};
    }
    if (mode == "safe_growth") {
        GenerationBudget cap({28, 128}, 4, 4096, 4, 2048, 0, 1, {}, 2);
        cap.Hold(0);
        cap.Debit(0, 128, 129, false, 128);
        const auto left = cap.Available();
        const auto next = cap.Continuation(128);
        cap.Withdraw(0, 128, 129, 128);
        return {left.pages, next, cap.Available().pages, cap.Continuation(0)};
    }
    if (mode == "safe_restore") {
        GenerationBudget cap({28, 128}, 4, 4096, 4, 2048, 0, 1, {}, 3);
        auto left = cap.Available();
        cap.RefreshReady(0, false, 1);
        cap.Restore(256, 0, left);
        const auto n = cap.Allowance(256, left, 512);
        cap.Debit(256, n, 512, true, 512);
        return {left.pages, n, cap.Available().pages};
    }
    if (mode == "safe_window") {
        ReleaseBatchWindow window(std::make_shared<SchedulerWake>());
        window.batchLast = {1, 0};
        window.batch.resize(1);
        window.batch.back().safePages = 1;
        window.batch.back().rankSafePages = {6, 1};
        window.released.safePages = 0;
        window.released.rankSafePages = {0, 5};
        std::vector<uint32_t> totals;
        const auto safe = window.LatestSafePages(2, totals);
        return {safe.value(), totals.at(0), totals.at(1)};
    }
    throw std::invalid_argument("unexpected budget case");
}

/** 验证共享引用与空闲量可同时交付，截断或重复扩展一律拒绝。 */
Counts Receipt(const std::string &mode) {
    ExecutorCommand end{ExecutorOp::EndRequest, {{1}, 1}};
    ExecutorReply reply{32};
    reply.sharedPages = 2;
    reply.readyPages = 0;
    if (mode == "safe_short" || mode == "safe_order" || mode == "safe_pair") {
        reply.readyPages = 2;
        reply.safePages = 5;
    }
    auto data = protocol::EncodeReply(end, reply);
    if (mode == "safe_short") data.resize(data.size() - 4);
    if (mode == "safe_order") data[data.size() - 4] = 1;
    if (mode == "short") data.pop_back();
    if (mode == "duplicate") {
        protocol::Put32(data, protocol::kReadyPages);
        protocol::Put32(data, 1);
    }
    try {
        const auto result = protocol::DecodeReply(end, data);
        if (reply.safePages) return {result.sharedPages, result.readyPages.value(), result.safePages.value()};
        return {result.sharedPages, result.readyPages.value()};
    } catch (const std::runtime_error &error) {
        const std::string reason = error.what();
        if (((mode == "short" || mode == "safe_short") && reason == "truncated process TP integer") ||
            (mode == "safe_order" && reason == "invalid available KV pages") ||
            (mode == "duplicate" && reason == "unexpected executor message suffix")) return {1};
        throw;
    }
}

/**
 * 四卡普通批次。第一轮后仅非根卡不可再回收。B 仍可在尾页解码，归还后 A 才可跨页。
 * @param mode 注入不同卡的旧格式、越界证据，或验证正常续算。
 * @return 各轮按 A=1、B=2 编码的入选集合和请求完成次序，协议故障返回故障前交付数量。
 */
Counts SafeRound(const std::string &mode) {
    constexpr size_t world = 4;
    GenerationBackend backend;
    backend.ranks = world;
    backend.residentPageTokens = 128;
    backend.validate = [](const auto &, const auto &, uint32_t) {};
    RequestKey first{};
    Counts batches, done;
    backend.submit = [&](const ExecutorCommand &cmd, const GenerationInput &) {
        if (cmd.op == ExecutorOp::LoadModel) {
            ExecutorReply row{32};
            row.kvPages = 16;
            row.rankKVPages.assign(world, 16);
            return row;
        }
        std::vector<protocol::Message> messages(world);
        for (size_t rank = 0; rank < world; ++rank) {
            ExecutorReply row{32};
            if (cmd.op == ExecutorOp::BeginRequest) {
                if (!first.generation) first = cmd.key;
                row.usage.slots = 1;
            }
            if (cmd.op == ExecutorOp::EndRequest) {
                row.readyPages = 0;
                row.safePages = mode == "safe_idle" && cmd.key == first ? 0 : 1;
            }
            messages[rank].payload = protocol::EncodeReply(cmd, row, rank);
        }
        return protocol::DecodeGroupControlReply(cmd, messages, world);
    };
    backend.batch = [&](const std::vector<ExecutorCommand> &plans) {
        std::vector<ExecutorReply> rows;
        uint64_t mask = 0;
        for (const auto &cmd : plans) {
            mask |= cmd.key == first ? 1 : 2;
            ExecutorReply row{32};
            row.computed = cmd.start + cmd.count;
            row.usage = {(row.computed + 127) / 128, 1, 0};
            row.token = 8 + cmd.step;
            rows.push_back(row);
        }
        batches.push_back(mask);
        std::vector<protocol::Message> messages(world);
        for (size_t rank = 0; rank < world; ++rank) {
            auto &last = rows.back();
            last.readyPages = rank == 3 ? 0 : 1;
            last.safePages = rank == 3 ? 0 : 6;
            if (rank == 2 && mode == "safe_mixed") last.safePages.reset();
            if (rank == 2 && mode == "safe_over") last.safePages = 17;
            messages[rank].payload = protocol::EncodePlanReplies(plans, rows, rank);
        }
        return protocol::DecodeGroupPlanReplies(plans, messages, world);
    };

    ProcessGeneration session(std::move(backend), "host", "safe", 2048, 0.9, {2, 2048}, {}, PrefixOptions{128});
    GenerationOptions options;
    options.maxNewTokens = 2;
    session.Enqueue(1, "10112233445546778899aabbccddeeff", std::vector<uint32_t>(128, 1), options);
    session.Enqueue(2, "20112233445546778899aabbccddeeff", {2}, options);
    GenerationEvents events;
    events.done = [&](uint32_t id, const GenerationResult &result, const std::string &error) {
        if (!error.empty() || result.finishReason != "length" || result.tokenIds != std::vector<uint32_t>{9, 10})
            throw std::runtime_error("incorrect output for safe batch");
        done.push_back(id);
    };
    try {
        for (size_t i = 0; i < 4 && done.size() < 2; ++i) session.Advance(events);
        if (mode == "safe_idle") {
            session.Enqueue(3, "30112233445546778899aabbccddeeff", {3}, options);
            session.Advance(events);
            throw std::runtime_error("idle replica failed to diagnose unsafe capacity");
        }
        session.Unload();
    } catch (const std::runtime_error &error) {
        const std::string message = error.what();
        if (mode == "safe_idle" && message == "no safe KV admission on idle replica")
            return {batches.size(), done.size(), session.NextWaiting()};
        if ((mode == "safe_mixed" && message == "incomplete TP available KV pages") ||
            (mode == "safe_over" && message == "worker KV capacity exceeded"))
            return {batches.size(), done.size()};
        throw;
    }
    batches.insert(batches.end(), done.begin(), done.end());
    return batches;
}

/**
 * 四卡模拟回执经过正式编解码与生成调度，首个请求结束时形成不同的空闲量。
 * @param mode 正常、单请求入口、整组旧帧、清缓存或逐卡错误。
 * @return 第二个请求逐轮真实提交的长度序列。单请求异常返回计算、交付、归还次数及隔离标记。
 */
Counts Drive(const std::string &mode) {
    constexpr size_t world = 4;
    const bool legacy = mode == "legacy";
    const bool direct = mode == "direct" || mode.rfind("direct_", 0) == 0;
    Counts chunks;
    bool seed = true;
    uint64_t batches = 0, delivered = 0, releases = 0;
    auto batch = [&](const std::vector<ExecutorCommand> &commands) {
        if (commands.size() != 1) throw std::runtime_error("unexpected batch size");
        ++batches;
        const auto &cmd = commands.front();
        if (!seed) chunks.push_back(cmd.count);
        if (chunks.size() > 9) throw std::runtime_error("request made no progress");
        std::vector<protocol::Message> messages(world);
        for (size_t rank = 0; rank < world; ++rank) {
            ExecutorReply row{32};
            row.computed = cmd.start + cmd.count;
            row.usage = {(row.computed + 127) / 128, 1, 0};
            if (cmd.step) row.token = 8 + cmd.step;
            if (!legacy && (seed || mode != "lost")) row.readyPages = 0;
            // 首次计算占满 16 页。仅最后一张卡多报余量，整组最小值仍为零。
            if (seed && mode == "direct_over" && rank == 3) row.readyPages = 1;
            if (seed && mode == "direct_safe_over") row.safePages = rank == 3 ? 1 : 0;
            messages[rank].payload = protocol::EncodePlanReplies(commands, {row}, rank);
        }
        auto results = protocol::DecodeGroupPlanReplies(commands, messages, world);
        // 在传输校验后注入错误，独立验证单请求生成入口对后端回执的复核。
        if (seed && mode == "direct_usage") {
            auto &row = results.front();
            --row.usage.pages;
            for (auto &usage : row.rankUsage) --usage.pages;
        }
        return results;
    };

    GenerationBackend backend;
    backend.ranks = world;
    backend.residentPageTokens = 128;
    backend.validate = [](const auto &, const auto &, uint32_t) {};
    backend.batch = batch;
    backend.submit = [&](const ExecutorCommand &cmd, const GenerationInput &) {
        if (cmd.op == ExecutorOp::LoadModel) {
            ExecutorReply reply{32};
            reply.kvPages = 16;
            reply.rankKVPages.assign(world, 16);
            return reply;
        }
        if (cmd.op == ExecutorOp::ExecuteBatch) return batch({cmd}).front();
        if (cmd.op == ExecutorOp::EndRequest) ++releases;
        std::vector<protocol::Message> messages(world);
        for (size_t rank = 0; rank < world; ++rank) {
            ExecutorReply row{32};
            if (cmd.op == ExecutorOp::BeginRequest) {
                row.usage.slots = 1;
                if (mode == "reload" && !seed) {
                    // 恢复 1 页后最小余量从 2 页降到 1 页，不能沿用归还时的旧值或再扣一次。
                    row.computed = 128;
                    row.usage.pages = 1;
                    row.readyPages = rank == 2 ? 1 : 7;
                }
            }
            if (!legacy && cmd.op == ExecutorOp::EndRequest && !(mode == "missing" && rank == 3)) {
                row.readyPages = rank == 2 ? (mode == "empty" ? 0 : 2) : 7;
                if (mode == "over" && rank == 3) row.readyPages = 17;
                if (seed && mode == "direct_shared") row.sharedPages = 1;
            }
            messages[rank].payload = protocol::EncodeReply(cmd, row, rank);
        }
        return protocol::DecodeGroupControlReply(cmd, messages, world);
    };

    ProcessGeneration session(std::move(backend), "host", "ready", 2048, 0.9, {2, 2048}, {}, PrefixOptions{128});
    GenerationOptions options;
    auto request = [&](uint32_t seq, const std::string &uuid, size_t length) {
        options.maxNewTokens = seq;
        const std::vector<uint32_t> prompt(length, 5);
        const std::vector<uint32_t> expected = seq == 1 ? std::vector<uint32_t>{9} : std::vector<uint32_t>{9, 10};
        if (direct) {
            const auto result = session.Generate(prompt, options, uuid, false,
                [&](uint32_t, const std::vector<float> &) { ++delivered; }, {});
            if (result.tokenIds != expected || result.finishReason != "length")
                throw std::runtime_error("unexpected direct output");
            return;
        }
        GenerationEvents events;
        bool done = false;
        events.done = [&](uint32_t id, const GenerationResult &result, const std::string &error) {
            if (mode == "reload" && seq == 2 && result.restoredTokens != 128)
                throw std::runtime_error("unexpected restored position");
            if (id != seq || !error.empty() || result.finishReason != "length" || result.tokenIds != expected)
                throw std::runtime_error("unexpected output");
            done = true;
        };
        session.Enqueue(seq, uuid, prompt, options);
        for (int step = 0; step < 10 && !done; ++step) session.Advance(events);
        if (!done) throw std::runtime_error("no completion");
    };
    try {
        request(1, "10112233445546778899aabbccddeeff", 2048);
        seed = false;
        if (mode == "clear") session.Clear();
        request(2, "20112233445546778899aabbccddeeff", 385);
        session.Unload();
        return chunks;
    } catch (const std::runtime_error &error) {
        const std::string reason = error.what();
        if (seed && (((mode == "direct_over" || mode == "direct_safe_over") && reason == "worker KV capacity exceeded") ||
                     (mode == "direct_usage" && reason == "invalid single request KV usage") ||
                     (mode == "direct_shared" && reason == "unexpected shared pages for single request"))) {
            try {
                session.RequireIdle();
            } catch (const std::runtime_error &failure) {
                if (std::string(failure.what()) != "unconfirmed or active request resources") throw;
                return {batches, delivered, releases, 1};
            }
            throw std::runtime_error("unsafe direct session reused");
        }
        if ((mode == "over" && reason == "worker KV capacity exceeded") ||
            (mode == "missing" && reason == "rank=3 incomplete TP available KV pages") ||
            (mode == "lost" && reason == "missing available KV pages")) return {chunks.size()};
        throw;
    }
}
} // namespace

/** 只接受已声明用例，所有输出交由独立脚本逐项比对。 */
int main(int argc, char **argv) {
    if (argc != 2) return 2;
    try {
        const std::string mode = argv[1];
        Counts data;
        if (mode == "safe_round" || mode == "safe_idle" || mode == "safe_mixed" || mode == "safe_over") data = SafeRound(mode);
        else if (mode == "short" || mode == "duplicate" || mode == "shared" || mode == "safe_short" ||
                 mode == "safe_order" || mode == "safe_pair") data = Receipt(mode);
        else if (mode == "flow" || mode == "empty" || mode == "clear" || mode == "direct" ||
                 mode == "direct_over" || mode == "direct_safe_over" || mode == "direct_usage" || mode == "direct_shared" ||
                 mode == "over" || mode == "missing" || mode == "lost" || mode == "legacy" || mode == "reload") data = Drive(mode);
        else data = Measure(mode);
        std::cout << R"({"backend":"scheduler/host","status":"PASS","scenario":")" << mode << R"(","observed":[)";
        for (size_t i = 0; i < data.size(); ++i) std::cout << (i ? "," : "") << data[i];
        std::cout << "]}" << std::endl;
        return 0;
    } catch (const std::exception &error) {
        std::cerr << argv[1] << ": " << error.what() << std::endl;
        return 1;
    }
}

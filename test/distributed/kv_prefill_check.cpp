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
    throw std::invalid_argument("unexpected budget case");
}

/** 验证共享引用与空闲量可同时交付，截断或重复扩展一律拒绝。 */
Counts Receipt(const std::string &mode) {
    ExecutorCommand end{ExecutorOp::EndRequest, {{1}, 1}};
    ExecutorReply reply{32};
    reply.sharedPages = 2;
    reply.readyPages = 0;
    auto data = protocol::EncodeReply(end, reply);
    if (mode == "short") data.pop_back();
    if (mode == "duplicate") {
        protocol::Put32(data, protocol::kReadyPages);
        protocol::Put32(data, 1);
    }
    try {
        const auto result = protocol::DecodeReply(end, data);
        return {result.sharedPages, result.readyPages.value()};
    } catch (const std::runtime_error &error) {
        const std::string reason = error.what();
        if ((mode == "short" && reason == "truncated process TP integer") ||
            (mode == "duplicate" && reason == "unexpected executor message suffix")) return {1};
        throw;
    }
}

/**
 * 四卡模拟回执经过正式编解码与生成调度，首个请求结束时形成不同的空闲量。
 * @param mode 正常、单请求入口、整组旧帧、清缓存或逐卡错误。
 * @return 第二个请求逐轮真实提交的长度序列，异常路径只返回拒绝前提交次数。
 */
Counts Drive(const std::string &mode) {
    constexpr size_t world = 4;
    const bool legacy = mode == "legacy";
    Counts chunks;
    bool seed = true;
    auto batch = [&](const std::vector<ExecutorCommand> &commands) {
        if (commands.size() != 1) throw std::runtime_error("unexpected batch size");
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
            messages[rank].payload = protocol::EncodePlanReplies(commands, {row}, rank);
        }
        return protocol::DecodeGroupPlanReplies(commands, messages, world);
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
        if (mode == "direct") {
            const auto result = session.Generate(prompt, options, uuid, false, {}, {});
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
        if (mode == "short" || mode == "duplicate" || mode == "shared") data = Receipt(mode);
        else if (mode == "flow" || mode == "empty" || mode == "clear" || mode == "direct" ||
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

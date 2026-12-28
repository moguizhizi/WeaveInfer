#include "distributed/executor_protocol.h"
#include "distributed/process_generation.h"

#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace weaveinfer::distributed;
using Counts = std::vector<uint64_t>;

/** 通过正式加载回执传递限制，截断、重复和零步长均应在调度前被拒绝。 */
Counts Receipt(const std::string &mode) {
    ExecutorCommand load{ExecutorOp::LoadModel};
    ExecutorReply reply{32};
    reply.kvPages = 16;
    if (mode != "legacy") reply.prefill = PrefillLimits{4, 64, 2};
    auto bytes = protocol::EncodeReply(load, reply);
    if (mode == "short") bytes.pop_back();
    if (mode == "zero") std::fill(bytes.end() - 8, bytes.end() - 4, 0);
    if (mode == "duplicate") {
        const auto copy = bytes;
        bytes.insert(bytes.end(), copy.end() - 16, copy.end());
    }
    try {
        auto rules = protocol::DecodeReply(load, bytes).prefill.value_or(PrefillLimits{});
        if (mode == "joint") rules.Intersect({8, 96, 1});
        return {rules.minimum, rules.alignment, rules.tailMinimum, rules.StartupMinimum(128)};
    } catch (const std::runtime_error &error) {
        const std::string reason = error.what();
        if ((mode == "short" && reason == "truncated process TP integer") ||
            (mode == "zero" && reason == "invalid loaded Prefill limits") ||
            (mode == "duplicate" && reason == "unexpected executor message suffix")) return {1};
        throw;
    }
}

/** 按页预算和输入位置直接观察最小步长、空闲量及对齐后的提交长度。 */
Counts Measure(const std::string &mode) {
    const PrefillLimits aligned{1, 128, 1};
    if (mode == "plain") return {PrefillLimits{}.Largest(0, 1024, 32), PrefillLimits{}.Next(0, 1024)};
    if (mode == "aligned") return {aligned.Largest(0, 1024, 127), aligned.Largest(0, 1024, 128),
                                   aligned.Largest(0, 1024, 300)};
    if (mode == "offset") return {aligned.Next(96, 1024), aligned.Largest(96, 1024, 32),
                                  aligned.Largest(96, 1024, 31)};
    if (mode == "tail") {
        const PrefillLimits rules{128, 128, 1};
        return {rules.Largest(256, 276, 32), rules.Largest(256, 276, 19), rules.Next(256, 276)};
    }
    if (mode == "fragment") {
        const PrefillLimits rules{32, 128, 8};
        return {rules.Largest(0, 260, 256), rules.Next(128, 260), rules.Largest(128, 260, 128),
                rules.Largest(128, 260, 132), rules.StartupMinimum(128)};
    }
    if (mode == "pressure") {
        GenerationBudget room({16, 128}, 3, 512, 3, 512, 0, 1, {1, 256, 1});
        return {room.Allowance(0, {1, 255, 3, 1}, 900), room.Allowance(0, {1, 512, 1, 1}, 900),
                room.Continuation(0, 900), room.Continuation(128, 900), room.Continuation(128, 148)};
    }
    if (mode == "reserve") {
        GenerationBudget room({16, 128}, 3, 512, 3, 512, 0, 10, {1, 256, 1});
        room.Debit(0, 256, 900, true, 900);
        Counts values{room.Available().pages, room.Available().tokens};
        room.Withdraw(0, 256, 900, 900);
        values.push_back(room.Available().pages);
        values.push_back(room.Available().tokens);
        return values;
    }
    if (mode == "admit") {
        GenerationBudget room({16, 128}, 3, 512, 3, 512, 0, 10, {1, 256, 1});
        return {room.Minimum(900).tokens, room.Minimum(900).pages, room.Minimum(20).tokens,
                room.Minimum(20).pages};
    }
    throw std::invalid_argument("unknown Prefill limits case");
}

/** 真实选择器取得最小块长后重算自动候选。固定上限冲突不得重启或改写。 */
Counts Startup(const std::string &mode) {
    uint32_t attempts = 0, restarts = 0;
    auto load = [&](ScheduleCandidate plan, uint32_t limit) {
        ++attempts;
        if (limit < 128 || plan.maxBatchedTokens < plan.maxBatch - 1 + 128) throw PrefillBudgetError(128);
    };
    try {
        const auto result = SelectSingleSchedule({4, 130}, mode == "slots" ? -1 : 4, mode == "tokens" ? -1 : 130,
                                                 256, load, [&] { ++restarts; }, 16);
        return {result.maxBatch, result.maxBatchedTokens, attempts, restarts};
    } catch (const std::invalid_argument &error) {
        if (mode == "fixed" && std::string(error.what()).find("--max_batched_tokens >= 131") != std::string::npos)
            return {attempts, restarts};
        throw;
    }
}

/**
 * 用内存应答驱动正式加载、首块准入、续算、控制回执和生成结果检查。
 * @param mode 单请求、跨轮跳过或非法短输入。
 * @return 实际提交长度和批次大小。短输入必须在分配资源前拒绝。
 */
Counts Drive(const std::string &mode) {
    Counts seen;
    uint32_t allocations = 0;
    auto forward = [&](const ExecutorCommand &cmd) {
        ExecutorReply reply{32};
        reply.computed = cmd.start + cmd.count;
        reply.usage = {(reply.computed + 127) / 128, 1, 0};
        if (cmd.step) reply.token = 8 + cmd.step;
        seen.push_back(cmd.count);
        if (seen.size() > 12) throw std::runtime_error("generation stalled");
        return reply;
    };
    GenerationBackend backend;
    backend.ranks = 1;
    backend.residentPageTokens = 128;
    backend.validate = [](const auto &, const auto &, uint32_t) {};
    backend.batch = [&](const std::vector<ExecutorCommand> &commands) {
        std::vector<ExecutorReply> replies;
        seen.push_back(commands.size());
        for (const auto &cmd : commands) replies.push_back(forward(cmd));
        return replies;
    };
    backend.submit = [&](const ExecutorCommand &cmd, const GenerationInput &) {
        ExecutorReply reply{32};
        if (cmd.op == ExecutorOp::LoadModel) {
            reply.kvPages = 16;
            reply.prefill = PrefillLimits{1, 128, mode == "invalid" ? 8u : 1u};
            return protocol::DecodeReply(cmd, protocol::EncodeReply(cmd, reply));
        }
        if (cmd.op == ExecutorOp::ExecuteBatch) return forward(cmd);
        if (cmd.op == ExecutorOp::BeginRequest) {
            ++allocations;
            reply.usage.slots = 1;
        }
        return reply;
    };
    ProcessGeneration session(std::move(backend), "host", "text", 300, 0.9, {3, 300});
    GenerationOptions options;
    options.maxNewTokens = 1;
    const std::string id = "10112233445546778899aabbccddeeff";
    if (mode == "invalid") {
        try {
            session.Enqueue(1, id, std::vector<uint32_t>(7, 2), options);
            throw std::runtime_error("shorter than minimum tail accepted");
        } catch (const std::invalid_argument &error) {
            if (std::string(error.what()) != "prompt shorter than minimum Prefill tail") throw;
            seen = {allocations};
        }
    } else if (mode == "direct") {
        options.maxNewTokens = 2;
        const auto result = session.Generate(std::vector<uint32_t>(385, 5), options, id, false, {}, {});
        if (result.tokenIds != std::vector<uint32_t>{9, 10} || result.finishReason != "length")
            throw std::runtime_error("invalid direct result");
    } else {
        session.Enqueue(1, id, std::vector<uint32_t>(320, 5), options);
        session.Enqueue(2, "20112233445546778899aabbccddeeff", std::vector<uint32_t>(129, 5), options);
        session.Enqueue(3, "30112233445546778899aabbccddeeff", std::vector<uint32_t>(20, 5), options);
        GenerationEvents events;
        std::vector<uint32_t> done;
        events.done = [&](uint32_t seq, const GenerationResult &result, const std::string &error) {
            if (!error.empty() || result.tokenIds != std::vector<uint32_t>{9} || result.finishReason != "length")
                throw std::runtime_error("invalid queued result");
            done.push_back(seq);
        };
        session.Advance(events);
        if (allocations != 2 || done != std::vector<uint32_t>{3}) throw std::runtime_error("invalid first round");
        session.Advance(events);
        if (allocations != 3 || done != std::vector<uint32_t>{3, 1, 2}) throw std::runtime_error("invalid second round");
    }
    session.Unload();
    return seen;
}
} // namespace

/** 每次只驱动一个命名场景。输出证据由外层脚本独立复核。 */
int main(int argc, char **argv) {
    if (argc != 2) return 2;
    try {
        const std::string mode = argv[1];
        Counts data;
        if (mode == "short" || mode == "duplicate" || mode == "zero" || mode == "joint" || mode == "legacy")
            data = Receipt(mode);
        else if (mode == "direct" || mode == "round" || mode == "invalid") data = Drive(mode);
        else if (mode == "slots" || mode == "tokens" || mode == "fixed") data = Startup(mode);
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

#include "distributed/executor_protocol.h"

#include <fstream>
#include <iostream>
#include <iterator>

using namespace weaveinfer::distributed;
using namespace weaveinfer::distributed::protocol;

namespace {
/**
 * 为单项诊断、普通单项和混合批次构造实际提交顺序。
 * @param mode trace 和 single 仅包含末块 Prefill，mixed 另含跨页 Decode 和中间 Prefill。
 * @return 经过正式计划编解码的请求列表。
 */
std::vector<ExecutorCommand> Plans(const std::string &mode) {
    ExecutorCommand first{ExecutorOp::ExecuteBatch, {{1}, 2}};
    first.count = 4;
    first.step = 1;
    first.trace = mode == "trace";
    if (first.trace || mode == "single") return DecodePlans(EncodePlans({first}));
    if (mode != "mixed") throw std::invalid_argument("unknown shape");

    ExecutorCommand next{ExecutorOp::ExecuteBatch, {{2}, 3}};
    next.start = 128;
    next.count = 1;
    next.phase = Phase::Decode;
    next.step = 7;
    ExecutorCommand chunk{ExecutorOp::ExecuteBatch, {{3}, 4}};
    chunk.count = 32;
    return DecodePlans(EncodePlans({first, next, chunk}));
}

/**
 * 复核按请求汇总的值和每卡工作区，再用正式编码器逐字节比对独立输入。
 * @param plans 原批次请求，首个请求采样 ID 为零。
 * @param messages 按连接序号排列的原始消息体。
 * @param results 协调器实际解码结果，单卡不另建逐卡占用表。
 */
void Verify(const std::vector<ExecutorCommand> &plans, const std::vector<Message> &messages,
            const std::vector<ExecutorReply> &results) {
    if (results.size() != plans.size()) throw std::runtime_error("lost result");
    const auto world = messages.size();
    const std::vector<float> scores{3.0f, -1.5f, 0.0f, -2.0f};
    for (size_t rank = 0; rank < world; ++rank) {
        std::vector<ExecutorReply> local;
        for (size_t i = 0; i < plans.size(); ++i) {
            const auto &cmd = plans[i];
            const auto &result = results[i];
            ExecutorReply item;
            item.vocab = 4;
            item.computed = cmd.start + cmd.count;
            item.token = i == 1 ? 3 : 0;
            item.usage = {(item.computed + 127) / 128, 1, 512 + 16 * rank + i};
            if (cmd.trace) item.logits = scores;
            if (result.vocab != item.vocab || result.computed != item.computed ||
                result.token != item.token || result.logits != item.logits ||
                result.usage.pages != item.usage.pages || result.usage.slots != 1 ||
                result.usage.bytes != 512 + i || result.rankUsage.size() != (world > 1 ? world : 0))
                throw std::runtime_error("wrong root result");
            if (world > 1) {
                const auto &usage = result.rankUsage.at(rank);
                if (usage.pages != item.usage.pages || usage.slots != 1 || usage.bytes != item.usage.bytes)
                    throw std::runtime_error("lost local usage");
            }
            local.push_back(std::move(item));
        }
        if (EncodePlanReplies(plans, local, rank) != messages[rank].payload)
            throw std::runtime_error("wrong wire fields");
    }
}

/**
 * 本地错误必须在下发前发现。禁止夹带的字段不得被静默省略，范围错误须定位具体请求。
 * @param name 要注入的单项错误。
 */
void LocalPlan(const std::string &name) {
    auto rows = Plans("mixed");
    auto &cmd = rows.at(1);
    if (name == "prompt") cmd.prompt = {1, 2};
    else if (name == "capacity") cmd.capacity = 512;
    else if (name == "slots") cmd.requestSlots = 2;
    else if (name == "directory") cmd.modelDir = "unused";
    else if (name == "model") cmd.modelType = "unused";
    else if (name == "reason") cmd.reason = FinishReason::LENGTH;
    else if (name == "owner") cmd.expertEligible = {true};
    else if (name == "local_position") cmd.start = 0;
    else if (name == "local_first") cmd.step = 1;
    else if (name == "local_width") cmd.count = 2;
    else throw std::logic_error("unknown field mutation");

    const bool range = name.rfind("local_", 0) == 0;
    for (bool single : {true, false}) {
        try {
            if (single) EncodeCommand(cmd);
            else EncodePlans(rows);
        } catch (const RequestPlanError &error) {
            if (range && error.key == cmd.key) continue;
            throw;
        } catch (const std::invalid_argument &error) {
            if (!range && std::string(error.what()) == "invalid or duplicate batch item") continue;
            throw;
        }
        throw std::logic_error("invalid computation row sent");
    }
    std::cout << "BLOCKED " << name << '\n';
}

/**
 * 用独立生成的小端消息体验证批次下发。逐行比对解码结果，避免对称的字段颠倒漏检。
 * @param path Python 生成的单项或混排消息体，检查器不改写原始证据。
 */
void WirePlan(const char *path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) throw std::runtime_error("cannot open batch input");
    std::vector<uint8_t> bytes{std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>()};
    if (input.bad()) throw std::runtime_error("cannot read batch input");

    std::vector<ExecutorCommand> rows;
    try {
        rows = DecodePlans(bytes);
    } catch (const std::runtime_error &error) {
        std::cout << "REJECTED " << error.what() << '\n';
        return;
    } catch (const std::invalid_argument &error) {
        std::cout << "REJECTED " << error.what() << '\n';
        return;
    }
    if (EncodePlans(rows) != bytes || (rows.size() == 1 && EncodeCommand(DecodeCommand(bytes)) != bytes))
        throw std::logic_error("asymmetric plan encoding");
    for (const auto &row : rows) {
        if (row.op != ExecutorOp::ExecuteBatch || !ValidPlanFields(row, rows.size() > 1))
            throw std::logic_error("unexpected request data");
        for (auto byte : row.key.uuid) std::cout << unsigned(byte) << ' ';
        std::cout << row.key.generation << ' ' << unsigned(row.phase) << ' ' << row.start << ' '
                  << row.count << ' ' << row.step << ' ' << row.trace << ' ' << row.draftCount << '\n';
    }
}
} // namespace

/**
 * 主机协议检查器。验证本地计划、独立指令帧或多卡汇总，仅接受正式实现产生的预期拒绝。
 * @param argc 计划检查固定三个参数，应答检查另附每个连接的输入文件。
 * @param argv 计划模式指定用例名或文件，应答模式指定组大小、批次形状和输入列表。
 * @return 正常汇总或输出拒绝原因时为零，检查器失败返回非零。
 */
int main(int argc, char **argv) {
    if (argc < 3) return 2;
    try {
        if (argc == 3 && std::string(argv[1]) == "--local-plan") {
            LocalPlan(argv[2]);
            return 0;
        }
        if (argc == 3 && std::string(argv[1]) == "--wire-plan") {
            WirePlan(argv[2]);
            return 0;
        }
        const auto world = std::stoul(argv[1]);
        const auto plans = Plans(argv[2]);
        std::vector<Message> messages;
        for (int i = 3; i < argc; ++i) {
            std::ifstream file(argv[i], std::ios::binary);
            if (!file) throw std::runtime_error("cannot open reply");
            std::vector<uint8_t> bytes{std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
            if (file.bad()) throw std::runtime_error("cannot read reply");
            messages.push_back({Kind::ExecutorReply, 17, 9, std::move(bytes)});
        }

        std::vector<ExecutorReply> results;
        try {
            results = DecodeGroupPlanReplies(plans, messages, world);
        } catch (const std::runtime_error &error) {
            std::cout << "REJECTED " << error.what() << '\n';
            return 0;
        }
        Verify(plans, messages, results);
        std::cout << "ACCEPTED " << results.size() << '\n';
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}

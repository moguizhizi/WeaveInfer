#include "distributed/executor_protocol.h"
#include "distributed/mtp.h"
#include <iostream>
#include <map>

namespace {
using namespace weaveinfer::distributed;
using namespace weaveinfer::distributed::protocol;

/**
 * 往返真实加载帧和各卡能力报告。仅在拒绝路径核对到预期错误时返回负值。
 * @param name 单项用例名，每次进程只运行一项。
 * @return 副本候选上限或已核实的拒绝标记。
 */
int64_t Check(const std::string &name) {
    const std::map<std::string, std::string> errors{
        {"negative", "nonnegative"}, {"overflow", "nonnegative"}, {"empty", "empty --mtp"},
        {"zero_tag", "invalid mtp limit"}, {"duplicate_tag", "invalid load extension"},
        {"after_prefix", "unexpected executor message suffix"}, {"late_chunk", "invalid load extension"},
        {"late_memory", "invalid load extension"}, {"short", "truncated process TP integer"},
        {"query", "requires model load"}, {"plan", "invalid or duplicate batch item"},
        {"missing", "inconsistent mtp capability"}, {"no_limit", "inconsistent mtp capability"},
        {"orphan", "inconsistent mtp capability"}, {"unexpected", "inconsistent mtp capability"},
        {"two_limits", "invalid mtp maximum"}, {"leading_zero", "invalid mtp maximum"},
        {"broken", "nonnegative"}, {"large", "nonnegative"}, {"lost_peer", "incomplete mtp rank"}
    };
    const auto expected = errors.find(name);
    try {
        if (name == "negative") return ParseMtpLimit("-1");
        if (name == "overflow") return ParseMtpLimit("4294967296");
        if (name == "empty") return ParseMtpLimit("");

        ExecutorCommand cmd{ExecutorOp::LoadModel};
        cmd.modelDir = "/test";
        cmd.modelType = "model";
        cmd.mtp = ParseMtpLimit(name == "off" || name == "unexpected" ? "0" :
                               name == "small" ? "2" : name == "max" ? "4294967295" : "8");
        if (name == "query") {
            cmd.op = ExecutorOp::QueryState;
            EncodeCommand(cmd);
        }
        if (name == "plan") {
            ExecutorCommand item{ExecutorOp::ExecuteBatch, RequestKey{{1}, 1}};
            item.count = 1;
            item.mtp = 1;
            EncodePlans({item});
        }
        if (name == "prefix" || name == "after_prefix") {
            cmd.requestSlots = 4;
            cmd.prefillLimit = 512;
            cmd.gpuMemoryUtilization = 0.75;
            cmd.prefix = PrefixOptions{128, 0};
        }

        auto body = EncodeCommand(cmd);
        if (name == "off" && body.size() != 12 + cmd.modelDir.size() + cmd.modelType.size())
            throw std::runtime_error("changed disabled frame");
        if (name == "short") body.pop_back();
        if (name == "zero_tag") body.at(body.size() - 4) = 0;
        if (name == "duplicate_tag" || name == "after_prefix") {
            Put32(body, kMtpLimit);
            Put32(body, 1);
        }
        if (name == "late_chunk" || name == "late_memory") {
            Put32(body, name == "late_chunk" ? kPrefillLimit : kGpuMemoryUtilization);
            Put32(body, 1);
        }
        const auto decoded = DecodeCommand(body);
        if (decoded.mtp != cmd.mtp || EncodeCommand(decoded) != body)
            throw std::runtime_error("mtp frame mismatch");

        std::vector<FeatureSet> ranks;
        for (size_t rank = 0; rank < 2; ++rank) {
            ExecutorReply reply;
            reply.vocab = 512;
            reply.enabled = {"text"};
            if (name != "off" && !(rank && name == "missing")) {
                if (!rank || name != "orphan") reply.enabled.push_back("mtp");
                if (!rank || name != "no_limit") {
                    const std::string suffix = !rank ? "12" : name == "leading_zero" ? "05" :
                        name == "broken" ? "5x" : name == "large" ? "4294967296" : "5";
                    reply.enabled.push_back("mtp_max_" + suffix);
                }
                if (rank && name == "two_limits") reply.enabled.push_back("mtp_max_6");
            }
            ranks.push_back(DecodeReply(cmd, EncodeReply(cmd, reply, rank), rank).enabled);
        }
        if (name == "lost_peer") ranks.pop_back();
        const auto value = ReplicaMtpLimit(cmd.mtp, ranks, 2);
        if (expected != errors.end()) throw std::logic_error("invalid capability accepted");
        return value;
    } catch (const std::exception &error) {
        if (expected == errors.end() || std::string(error.what()).find(expected->second) == std::string::npos) throw;
        return -1;
    }
}
} // namespace

/** 使用单个命令行场景驱动主机协议检查，出现非预期异常时保留原因。 */
int main(int argc, char **argv) {
    if (argc != 2) return 2;
    try {
        const auto limit = Check(argv[1]);
        std::cout << "MTP " << argv[1] << ' ' << limit << '\n';
        return 0;
    } catch (const std::exception &error) {
        std::cerr << argv[1] << ": " << error.what() << '\n';
        return 1;
    }
}

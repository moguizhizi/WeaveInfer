#include "weight_validation.h"
#include "executor_protocol.h"
#include "qwen35_checkpoint.h"

namespace weaveinfer::distributed {

std::vector<ExecutorReply> ConfirmWeightLoad(const ExecutorCommand &cmd, const std::vector<int> &devices,
                                            const std::vector<protocol::Message> &messages,
                                            const std::function<void()> &unload) {
    if (cmd.op != ExecutorOp::LoadModel) throw std::logic_error("expected load command");
    try {
        if (devices.empty() || devices.size() != messages.size())
            throw std::runtime_error("incomplete TP weight reports");
        std::vector<ExecutorReply> replies;
        replies.reserve(devices.size());
        for (size_t rank = 0; rank < devices.size(); ++rank) {
            try {
                replies.push_back(protocol::DecodeReply(cmd, messages[rank].payload));
            } catch (const std::exception &e) {
                throw std::runtime_error("rank=" + std::to_string(rank) + " gpu=" +
                                         std::to_string(devices[rank]) + " " + e.what());
            }
        }

        // 只为已接入公共加载协议的模型选择对应的配置校验器。旧协议各自核对。
        if (cmd.modelType == "qwen3_5") qwen35::ValidateWeightReports(cmd, devices, replies);
        else throw std::runtime_error("unregistered weight validator: " + cmd.modelType);
        return replies;
    } catch (const std::exception &error) {
        std::string reason = std::string("LOAD_FAILED scope=Group ") + error.what();
        try {
            unload();
        } catch (const std::exception &cleanup) {
            reason += "; unload unconfirmed: ";
            reason += cleanup.what();
        }
        throw std::runtime_error(reason);
    }
}
} // namespace weaveinfer::distributed

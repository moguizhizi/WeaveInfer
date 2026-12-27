// 公共执行器协议与生命周期的主机侧契约检查。每次只运行指定用例，无需 CUDA 设备。
#include "distributed/executor_protocol.h"
#include "distributed/request_lifecycle.h"
#include "distributed/qwen35_checkpoint.h"
#include <iostream>

namespace {
using namespace weaveinfer::distributed;
using namespace weaveinfer::distributed::protocol;

void Require(bool condition) {
    if (!condition) throw std::runtime_error("unexpected contract result");
}

template<class F> void Reject(F operation) {
    try {
        operation();
    } catch (const std::exception &) {
        return;
    }
    throw std::runtime_error("invalid operation accepted");
}

/** 使用正式加载前检查，拒绝用其他异常替代指定的失败原因。 */
void CheckCheckpoint(const std::string &name, const std::string &directory) {
    const std::map<std::string, std::string> expected{
        {"weights_single", ""}, {"weights_sharded", ""},
        {"weights_truncated", "tensor size/offset mismatch"},
        {"weights_index", "weight_map/header mismatch"},
        {"weights_dtype", "unsupported dtype"},
        {"weights_conv", "unexpected shape: model.language_model.layers.0.linear_attn.conv1d.weight"},
        {"weights_missing", "missing tensor: lm_head.weight"},
        {"weights_duplicate", "duplicate JSON key: hidden_size"}
    };
    const auto &reason = expected.at(name);
    LoadParams params{};
    params.modelDir = directory;
    params.modelType = "qwen3_5";
    qwen35::DenseLayout layout;
    try {
        const auto plan = qwen35::ReadPlan(params, "model.language_model.", layout);
        Require(plan.layerPlanId == "LF" && plan.vocabSize == 16 && plan.vocabCount == 16 &&
                layout.hidden == 8 && layout.mlp == 12 && layout.tied);
    } catch (const std::exception &e) {
        if (reason.empty() || std::string(e.what()).find(reason) == std::string::npos) throw;
        std::cerr << "expected rejection: " << e.what() << std::endl;
        return;
    }
    if (!reason.empty()) throw std::runtime_error("invalid checkpoint accepted");
}

/** 使用正式编解码器和生命周期模块检查边界，失败时由外部报告按用例归档。 */
void Run(const std::string &name) {
    const RequestKey key{{1}, 1};
    ExecutorCommand cmd{ExecutorOp::ExecuteBatch, key};
    cmd.phase = Phase::Decode;
    cmd.start = 128;
    cmd.count = 1;
    cmd.step = 2;
    auto bytes = EncodeCommand(cmd);
    ExecutorReply reply{256, 129, 255, {2, 1, 0}};
    auto response = EncodeReply(cmd, reply);

    if (name == "decode_roundtrip") {
        auto decoded = DecodeCommand(bytes);
        auto result = DecodeReply(decoded, response);
        Require(decoded.key == key && decoded.start == 128 && decoded.step == 2 &&
                decoded.phase == Phase::Decode && result.token == 255 && result.usage.pages == 2);
    } else if (name == "truncated_frame") {
        bytes.pop_back();
        Reject([&] { DecodeCommand(bytes); });
    } else if (name == "unexpected_tail") {
        response.push_back(0);
        Reject([&] { DecodeReply(cmd, response); });
    } else if (name == "stale_generation") {
        ++cmd.key.generation;
        Reject([&] { DecodeReply(cmd, response); });
    } else if (name == "stale_step") {
        ++cmd.step;
        Reject([&] { DecodeReply(cmd, response); });
    } else if (name == "bad_progress") {
        ++reply.computed;
        Reject([&] { DecodeReply(cmd, EncodeReply(cmd, reply)); });
    } else if (name == "stale_cleanup") {
        ExecutorCommand end{ExecutorOp::EndRequest, key};
        end.reason = FinishReason::LENGTH;
        Reject([&] { DecodeReply(end, EncodeReply(end, reply)); });
    } else if (name == "single_consumer") {
        int probes = 0;
        Completion<Done> op([&]() -> std::optional<Result<Done>> {
            if (!probes++) return std::nullopt;
            return Result<Done>{Done{}};
        });
        Require(!op.TryTake());
        auto moved = std::move(op);
        Reject([&] { op.TryTake(); });
        Require(std::holds_alternative<Done>(moved.TryTake().value()));
        Reject([&] { moved.TryTake(); });
    } else if (name == "unregistered_model") {
        ExecutorRegistry registry;
        auto r = registry.Create("unregistered");
        Require(std::get<ExecutorError>(r).code == ExecutorCode::MODEL_NOT_REGISTERED);
    } else if (name == "duplicate_registration") {
        ExecutorRegistry registry;
        auto create = [] { return std::unique_ptr<IModelExecutor>{}; };
        registry.Register("fixture", create);
        Reject([&] { registry.Register("fixture", create); });
    } else if (name == "cancel_before_admit") {
        RequestLifecycle r(key.uuid, 1);
        r.Enqueue();
        r.Finish(FinishReason::CANCELLED);
        Require(r.Status() == RequestLifecycle::State::Finished && !r.CurrentPhase());
        Reject([&] { r.Admit(); });
    } else if (name == "worker_isolation") {
        RequestLifecycle r(key.uuid, 2);
        r.Enqueue();
        r.Admit();
        r.Allocated(key, 0);
        r.Execute(0, Phase::Prefill);
        Reject([&] { r.Execute(1, Phase::Prefill); });
        r.Allocated(key, 1);
        r.Execute(1, Phase::Prefill);
        r.Execute(0, Phase::Decode);
        Reject([&] { r.Execute(0, Phase::Prefill); });
        r.Finish(FinishReason::EOS);
        Reject([&] { r.Released(key, 0); });
        r.Quiescent(key, 0);
        r.Released(key, 0);
        r.Released(key, 0);
        r.Lost(1);
        Require(r.Status() == RequestLifecycle::State::Finishing && r.Reason() == FinishReason::EOS &&
                r.ResourceAt(1) == RequestLifecycle::Resource::Unknown);
        Reject([&] { r.Quiescent({key.uuid, 2}, 1); });
        r.Quiescent(key, 1);
        r.Released(key, 1);
        Require(r.Status() == RequestLifecycle::State::Finished);
    } else {
        throw std::runtime_error("unknown contract case");
    }
}
}

int main(int argc, char **argv) {
    if (argc != 2 && argc != 3) return 2;
    try {
        if (argc == 3) CheckCheckpoint(argv[1], argv[2]);
        else Run(argv[1]);
        std::cout << "{\"status\":\"PASS\",\"backend\":\"process/contract\"}\n";
        return 0;
    } catch (const std::exception &error) {
        std::cerr << argv[1] << " " << error.what() << std::endl;
        return 1;
    }
}

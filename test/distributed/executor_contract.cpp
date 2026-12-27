// 公共执行器协议与生命周期的主机侧契约检查。每次只运行指定用例，无需 CUDA 设备。
#include "distributed/executor_protocol.h"
#include "distributed/request_lifecycle.h"
#include "distributed/qwen35_checkpoint.h"
#include "distributed/qwen3_compat.h"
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

/**
 * 主机契约夹具，仅记录正式兼容适配器发出的调用。分数行使用不可解引用的测试身份，
 * 不进入采样或任何 CUDA 操作，模型数值及设备地址有效性由正式 Worker 回归负责。
 */
class Qwen3Probe final : public IModelExecutor {
    std::string test;                         ///< 当前用例指定的应答故障，其他用例按计划反馈。
    std::vector<std::string> &calls;          ///< 调用方持有的顺序记录。
    RequestKey key{};                         ///< 最近一次 Begin 收到的组内身份。
    uint32_t progress{};                      ///< 该请求已确认的前缀或执行位置。
    bool live{};                              ///< 取消后仍为真，直至匹配的 End。
    bool cancelled{};                         ///< 本次 Begin 探针命中时禁止批次执行。

public:
    Qwen3Probe(std::string name, std::vector<std::string> &events) : test(std::move(name)), calls(events) {}

    Result<ModelInfo> LoadModel(const LoadParams &p) override {
        Require(p.modelType == "qwen3" && p.parallel.rank == 1 && p.parallel.world == 2);
        calls.push_back("load");
        return ModelInfo{"qwen3", "FF", 8, 4, 4, {8, 0, 0}, {"text"}};
    }

    Completion<BeginInfo> BeginRequest(BeginParams p) override {
        Require(!live && p.positionBegin == 7 && p.capacityTokens == 8 && p.input && p.input->size() == 5 &&
                p.restore && p.restore->tokens == 4 && p.restore->sources.empty());
        key = p.key;
        live = true;
        cancelled = p.cancelled && p.cancelled();
        progress = cancelled ? 0 : 4;
        calls.push_back("begin");
        return Completion<BeginInfo>(BeginInfo{key, 42, progress, {}, cancelled});
    }

    Result<BatchSubmission> ExecuteBatch(BatchInput input) override {
        Require(live && !cancelled && input.items.size() == 1);
        const auto &item = input.items[0];
        if (input.uncachedPosition) {
            Require(test == "qwen3_stateless" && *input.uncachedPosition == 0 &&
                    item.key == Qwen3Compat::Key(12, 2) && !item.context && item.phase == Phase::Prefill &&
                    !item.start && item.count == 2 && item.sampleStep == 1 &&
                    input.localTokens && *input.localTokens == std::vector<uint32_t>({2, 3}));
            calls.push_back("diagnostic");
            BatchReport result;
            result.items.emplace_back(item.key, ItemProgress{0, 2, {}, {}, 0});
            DeviceBuffer sentinel{std::make_shared<RequestKey>(item.key), 4 * sizeof(float), {}};
            LogitsView view{std::move(sentinel), 4, 4, 4, {{item.key, 1}}, {4, 3, 2, 1}};
            return BatchSubmission{std::move(view), Completion<BatchReport>(std::move(result))};
        }
        const bool prefill = progress == 4;
        Require(item.key == key && item.context == 42 && item.offset == 0 && item.start == progress &&
                item.count == 1 && item.sampleStep == (prefill ? 1u : 2u) &&
                item.phase == (prefill ? Phase::Prefill : Phase::Decode));
        if (prefill) Require(!input.localTokens);
        else Require(input.localTokens && *input.localTokens == std::vector<uint32_t>{6});
        calls.push_back(prefill ? "prefill" : "decode");
        if (test == "qwen3_failed_batch") {
            ExecutorError error{ExecutorCode::COMPUTE_FAILED, ErrorScope::Group, "injected compute error", key};
            return BatchSubmission{std::nullopt, Completion<BatchReport>(std::move(error))};
        }

        BatchReport result;
        result.items.emplace_back(key, ItemProgress{progress++, 1, {}, {}, 0});
        if (test == "qwen3_stale_batch") ++result.items.front().first.generation;
        DeviceBuffer sentinel{std::make_shared<RequestKey>(key), 4 * sizeof(float), {}};
        LogitsView view{std::move(sentinel), 4, 4, 4, {{key, *item.sampleStep}}, {1, 2, 3, 4}};
        if (test == "qwen3_wrong_shard") view.vocabBegin = 0;
        if (test == "qwen3_stale_sample") ++view.rows.front().step;
        return BatchSubmission{std::move(view), Completion<BatchReport>(std::move(result))};
    }

    Completion<ReleaseInfo> EndRequest(EndParams p) override {
        Require(live && p.key == key && p.reason == (cancelled ? FinishReason::CANCELLED : FinishReason::STOP));
        calls.push_back(cancelled ? "cancel" : "end");
        live = false;
        if (test == "qwen3_stale_release") ++p.key.generation;
        return Completion<ReleaseInfo>(ReleaseInfo{p.key, {}, {}});
    }

    Result<StateSnapshot> QueryState(const StateQuery &q) const override {
        if (q.scope == QueryScope::Resources) {
            calls.push_back("usage");
            return StateSnapshot{true, {}, ResourceUsage{3, 0, 0}};
        }
        Require(live && q.scope == QueryScope::Request && q.uuid == key.uuid && q.generation == key.generation);
        calls.push_back("query");
        return StateSnapshot{true, RequestProgress{key, progress}, {}};
    }

    Result<ClearInfo> ClearCache(const ClearParams &p) override {
        Require(p.kind == CacheKind::Prefix);
        if (const auto *layer = std::get_if<LayerPrefixes>(&p.scope)) {
            Require(layer->layer == 1);
            calls.push_back("layer");
        } else {
            Require(std::holds_alternative<AllPrefixes>(p.scope));
            calls.push_back("all");
        }
        return ClearInfo{};
    }

    Result<Done> UnloadModel() override {
        Require(!live);
        calls.push_back("unload");
        return Done{};
    }
};

/** 经生产兼容入口核对七项操作的参数与回执，单独区分取消、过期应答和执行失败。 */
void CheckQwen3(const std::string &name) {
    std::vector<std::string> calls;
    ExecutorRegistry registry;
    registry.Register("qwen3", [&] { return std::make_unique<Qwen3Probe>(name, calls); });
    Qwen3Compat worker(registry, {"fixture", "qwen3", {1, 1, 2}, {}, {"float16", 4, false, true}, {}});
    auto begin = [&](uint64_t sequence, bool cancel) {
        return worker.Begin(Qwen3Compat::Key(12, sequence), {1, 2, 3, 4, 5}, 8, 7, [cancel] { return cancel; });
    };

    if (name == "qwen3_lifecycle") {
        Require(begin(1, false) == std::vector<float>({1, 2, 3, 4}));
        Require(worker.Query().value().tokens == 5);
        worker.Clear(1);
        Require(worker.Decode(6) == std::vector<float>({1, 2, 3, 4}));
        Require(worker.Query().value().tokens == 6 && worker.Usage(true).freePages == 5);
        worker.End();
        worker.End();
        worker.Clear(-1);
        worker.Unload();
        Require(calls == std::vector<std::string>({"load", "begin", "prefill", "query", "layer", "decode",
                                                   "query", "usage", "end", "all", "unload"}));
        return;
    }
    if (name == "qwen3_stateless") {
        begin(1, false);
        Require(worker.Prefill(Qwen3Compat::Key(12, 2), {2, 3}, 0) == std::vector<float>({4, 3, 2, 1}));
        Require(worker.Query().value().tokens == 5);
        worker.Decode(6);
        Require(worker.Query().value().tokens == 6);
        worker.Unload();
        Require(calls == std::vector<std::string>({"load", "begin", "prefill", "diagnostic", "query",
                                                   "decode", "query", "end", "unload"}));
        return;
    }
    if (name == "qwen3_cancel_reuse") {
        try {
            begin(1, true);
            throw std::runtime_error("cancelled reload unexpectedly computed");
        } catch (const Qwen3GenerationCancelled &) {}
        Reject([&] { worker.Decode(6); });
        worker.End();
        begin(2, false);
        Require(worker.Query().value().key == Qwen3Compat::Key(12, 2));
        worker.Unload();
        Require(calls == std::vector<std::string>({"load", "begin", "cancel", "begin", "prefill", "query",
                                                   "end", "unload"}));
        return;
    }

    const std::map<std::string, std::string> expected{
        {"qwen3_failed_batch", "injected compute error"}, {"qwen3_stale_batch", "mismatched Qwen3 batch response"},
        {"qwen3_wrong_shard", "mismatched Qwen3 logits shard"}, {"qwen3_stale_sample", "mismatched Qwen3 logits shard"},
        {"qwen3_stale_release", "mismatched Qwen3 release"}
    };
    const auto &reason = expected.at(name);
    try {
        begin(1, false);
        if (name == "qwen3_stale_release") worker.End();
    } catch (const std::exception &e) {
        if (std::string(e.what()).find(reason) == std::string::npos) throw;
        std::cerr << "expected rejection: " << e.what() << std::endl;
        return;
    }
    throw std::runtime_error("invalid Qwen3 execution result accepted");
}

/** 使用正式编解码器和生命周期模块检查边界，失败时由外部报告按用例归档。 */
void Run(const std::string &name) {
    if (name.rfind("qwen3_", 0) == 0) return CheckQwen3(name);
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

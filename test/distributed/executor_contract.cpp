// 公共执行器协议与生命周期的主机侧契约检查。每次只运行指定用例，无需 CUDA 设备。
#include "distributed/executor_protocol.h"
#include "distributed/worker_budget.h"
#include "distributed/request_lifecycle.h"
#include "distributed/qwen35_checkpoint.h"
#include "distributed/qwen3_compat.h"
#include <chrono>
#include <future>
#include <initializer_list>
#include <iostream>
#include <random>
#include <thread>
#include <sys/eventfd.h>
#include <unistd.h>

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
        const auto plan = qwen35::ReadPlan(params, layout);
        Require(plan.layerPlanId == "LF" && plan.vocabSize == 16 && plan.vocabCount == 16 &&
                layout.prefix == "model.language_model." && layout.config.hidden == 8 &&
                layout.config.mlp == 12 && layout.config.tied);
    } catch (const std::exception &e) {
        if (reason.empty() || std::string(e.what()).find(reason) == std::string::npos) throw;
        std::cerr << "expected rejection: " << e.what() << std::endl;
        return;
    }
    if (!reason.empty()) throw std::runtime_error("invalid checkpoint accepted");
}

/**
 * 对照两层夹具中的原始张量检查每段切片，区分文件字节偏移与逻辑通道范围。
 * @param layout 正式加载器发布的本卡计划。
 * @param name 带命名空间的张量名。
 * @param axis 预期切分轴，0 为行，1 为列。
 * @param expected 按拼接顺序列出的全局起点与长度，单位为元素。
 */
void CheckRanges(const qwen35::DenseLayout &layout, const std::string &name, uint32_t axis,
                 std::initializer_list<qwen35::Slice> expected) {
    const auto &tensor = layout.tensors.at(name);
    const auto &source = layout.sources.at(name);
    if (tensor.axis != axis || tensor.ranges.size() != expected.size() ||
        source.dtype != "BF16" || source.file.empty() || source.offset <= 8)
        throw std::runtime_error("invalid tensor metadata: " + name);
    size_t i = 0;
    for (const auto &part : expected) {
        const auto &actual = tensor.ranges[i++];
        if (actual.begin != part.begin || actual.count != part.count)
            throw std::runtime_error("unexpected tensor slice: " + name + " segment " + std::to_string(i));
    }
}

/**
 * 从真实文件头生成稠密模型计划，逐卡核对混合层序、位置编码、词表绑定和投影切分。
 * @param name 用例名，拒绝用例必须匹配指定原因并保留先前计划。
 * @param directory 本次用例独占的 HF 小模型目录。
 */
void CheckQwen35Config(const std::string &name, const std::string &directory) {
    const std::map<std::string, std::string> cases{
        {"cfg_flat", ""}, {"cfg_interval", ""}, {"cfg_reverse", ""}, {"cfg_rope", ""},
        {"cfg_untied", ""}, {"cfg_tp2_rank0", ""}, {"cfg_tp2_rank1", ""}, {"cfg_tp2_groups", ""},
        {"cfg_null_text", "invalid text_config"}, {"cfg_unknown", "expected dense Qwen3.5"},
        {"cfg_outer_moe", "without experts"}, {"cfg_text_moe", "without experts"},
        {"cfg_quant", "unquantized"}, {"cfg_bad_dim", "invalid integer hidden_size"},
        {"cfg_conflict", "conflicting Qwen3.5 parameter: hidden_size"},
        {"cfg_tie", "conflicting Qwen3.5 parameter: tie_word_embeddings"},
        {"cfg_theta", "invalid Qwen3.5 rope_theta"}, {"cfg_odd", "invalid Qwen3.5 rotary dimension"},
        {"cfg_sections", "mrope_section does not cover"}, {"cfg_scaling", "unsupported Qwen3.5 rope_type"},
        {"cfg_heads", "incompatible attention layout"}, {"cfg_layer_count", "layer_types length mismatch"},
        {"cfg_wrong_layer", "unexpected attention weights"}, {"cfg_experts", "unexpected expert weights"},
        {"cfg_ambiguous", "ambiguous Qwen3.5 text weight prefix"},
        {"cfg_extra_layer", "invalid Qwen3.5 layer index"}, {"cfg_mixed_prefix", "mixed Qwen3.5 text"},
        {"cfg_conflict_theta", "conflicting Qwen3.5 parameter: rope_theta"},
        {"cfg_tp2_limit", "TP=2 exceeds linear K heads=1"}, {"cfg_bad_rank", "invalid Qwen3.5 rank/world"}
    };
    const auto &expected = cases.at(name);
    LoadParams p{};
    p.modelType = "qwen3_5";
    p.modelDir = directory;
    if (name.rfind("cfg_tp2_", 0) == 0) p.parallel.world = 2;
    if (name == "cfg_tp2_rank1" || name == "cfg_tp2_groups" || name == "cfg_bad_rank") p.parallel.rank = 1;
    qwen35::DenseLayout layout;
    layout.prefix = "previous";
    ModelInfo plan{};
    try {
        plan = qwen35::ReadPlan(p, layout);
    } catch (const std::exception &error) {
        if (expected.empty() || std::string(error.what()).find(expected) == std::string::npos) throw;
        Require(layout.prefix == "previous" && layout.tensors.empty());
        std::cerr << "expected rejection: " << error.what() << std::endl;
        return;
    }
    if (!expected.empty()) throw std::runtime_error("invalid plan accepted");

    const auto &c = layout.config;
    const auto &prefix = layout.prefix;
    Require(prefix == (name == "cfg_flat" ? "model." : "model.language_model."));
    Require(plan.layerPlanId == c.layers && c.layers == (name == "cfg_reverse" ? "FL" : "LF"));
    Require(c.hidden == 8 && c.headDim == 4 && c.mlp == 12 && c.maxPositions == 2048 && c.kernel == 4);
    Require(c.tied == (name != "cfg_untied" && name != "cfg_tp2_rank1") &&
            layout.tensors.size() == (c.tied ? 27 : 28));
    const auto embedding = prefix + "embed_tokens.weight";
    Require(layout.output == (c.tied ? embedding : "lm_head.weight"));
    if (name == "cfg_rope") {
        Require(c.rotaryDim == 4 && c.theta == 10000000 && c.rotaryFactor == 1 &&
                c.sections == std::array<uint32_t, 3>{1, 0, 1} && c.ropeType == "linear" && c.ropeScale == 2);
    } else {
        Require(c.rotaryDim == 2 && c.theta == 10000 && c.ropeType == "default" && c.ropeScale == 1);
    }

    const auto rank = p.parallel.rank;
    const bool tp2 = p.parallel.world == 2;
    Require(plan.vocabSize == (tp2 ? 15 : 16) && plan.vocabBegin == 8 * rank &&
            plan.vocabCount == (tp2 ? 8 - rank : 16));
    CheckRanges(layout, embedding, 0, {{plan.vocabBegin, plan.vocabCount}});
    CheckRanges(layout, layout.output, 0, {{plan.vocabBegin, plan.vocabCount}});
    const auto full = prefix + "layers." + std::to_string(c.layers.find('F')) + ".self_attn.";
    const auto linear = prefix + "layers." + std::to_string(c.layers.find('L')) + ".linear_attn.";
    CheckRanges(layout, full + "q_norm.weight", 0, {{0, 4}});
    const uint32_t values = name == "cfg_tp2_groups" ? 2 : 1;
    CheckRanges(layout, linear + "norm.weight", 0, {{0, 4 / values}});
    if (!tp2) {
        CheckRanges(layout, linear + "in_proj_qkv.weight", 0, {{0, 4}, {4, 4}, {8, 8}});
        return;
    }

    const uint32_t kv = name == "cfg_tp2_groups" ? 4 : 0;
    CheckRanges(layout, full + "q_proj.weight", 0, {{8 * rank, 8}});
    CheckRanges(layout, full + "k_proj.weight", 0, {{kv, 4}});
    CheckRanges(layout, full + "v_proj.weight", 0, {{kv, 4}});
    CheckRanges(layout, full + "o_proj.weight", 1, {{4 * rank, 4}});
    for (auto tensor : {"in_proj_qkv.weight", "conv1d.weight"})
        CheckRanges(layout, linear + tensor, 0, {{2 * rank, 2}, {4 + 2 * rank, 2}, {8 + 4 * rank, 4}});
    for (auto tensor : {"in_proj_a.weight", "in_proj_b.weight", "dt_bias", "A_log"})
        CheckRanges(layout, linear + tensor, 0, {{rank * values, values}});
    CheckRanges(layout, linear + "in_proj_z.weight", 0, {{4 * rank, 4}});
    CheckRanges(layout, linear + "out_proj.weight", 1, {{4 * rank, 4}});
    const auto mlp = prefix + "layers.0.mlp.";
    CheckRanges(layout, mlp + "gate_proj.weight", 0, {{6 * rank, 6}});
    CheckRanges(layout, mlp + "up_proj.weight", 0, {{6 * rank, 6}});
    CheckRanges(layout, mlp + "down_proj.weight", 1, {{6 * rank, 6}});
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
        const bool identified = test == "qwen3_lifecycle" || (test == "qwen3_cancel_reuse" && !p.cancelled);
        Require(!live && p.positionBegin == (identified ? 0u : 7u) && p.capacityTokens == 8 && p.input && p.input->size() == 5 &&
                p.restore && p.restore->tokens == 4 && p.restore->sources.empty());
        key = p.key;
        live = true;
        cancelled = p.cancelled && p.cancelled();
        progress = cancelled ? 0 : 4;
        calls.push_back("begin");
        return Completion<BeginInfo>(BeginInfo{key, 42, progress, {}, cancelled, "test.context"});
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
        Require(input.deviceScoresOnly == (test == "qwen3_cancel_reuse"));
        if (prefill) Require(!input.localTokens && !item.decodeToken && !item.decodeId);
        else if (input.deviceScoresOnly)
            Require(!input.localTokens && item.decodeToken && *item.decodeToken == 0.0f && item.decodeId == 0u);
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
        if (input.deviceScoresOnly) view.hostCopy.clear();
        if (test == "qwen3_wrong_shard") view.vocabBegin = 0;
        if (test == "qwen3_stale_sample") ++view.rows.front().step;
        return BatchSubmission{std::move(view), Completion<BatchReport>(std::move(result))};
    }

    Completion<ReleaseInfo> EndRequest(EndParams p) override {
        const auto expected = test == "qwen3_lifecycle" ? FinishReason::LENGTH :
                              cancelled ? FinishReason::CANCELLED : FinishReason::STOP;
        Require(live && p.key == key && p.reason == expected);
        calls.push_back(cancelled ? "cancel" : "end");
        live = false;
        if (test == "qwen3_stale_release") ++p.key.generation;
        return Completion<ReleaseInfo>(ReleaseInfo{p.key, {{"test.context", 42}}, {}});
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
        const RequestKey key{{13, 6, 71}, 9};
        ExecutorCommand first{ExecutorOp::ExecuteBatch, key};
        first.prompt = {1, 2, 3, 4, 5};
        first.capacity = 8;
        first.count = 5;
        first.step = 1;
        auto wire = EncodeQwen3Plan(first, std::nullopt, 300000);
        Require(Get32(wire, 4) == 300000);
        Reject([&] { worker.ExecutePlan(wire, false); });
        auto truncated = wire;
        truncated.pop_back();
        Reject([&] { worker.ExecutePlan(truncated, true); });
        auto extra = wire;
        extra.push_back(0);
        Reject([&] { worker.ExecutePlan(extra, true); });
        Require(worker.ExecutePlan(wire, true) == std::vector<float>({1, 2, 3, 4}));
        const auto started = worker.Query().value();
        Require(started.key == key && started.tokens == 5);
        worker.Clear(1);

        ExecutorCommand decode{ExecutorOp::ExecuteBatch, key};
        decode.phase = Phase::Decode;
        decode.start = 5;
        decode.step = 2;
        decode.count = 1;
        auto run = [&](const ExecutorCommand &plan) {
            return worker.ExecutePlan(EncodeQwen3Plan(plan, 6, 300000), false);
        };
        auto stale = decode;
        --stale.key.generation;
        Reject([&] { run(stale); });
        stale = decode;
        ++stale.key.uuid[0];
        Reject([&] { run(stale); });
        stale = decode;
        ++stale.start;
        Reject([&] { run(stale); });
        Reject([&] { worker.Decode(6); });
        Require(run(decode) == std::vector<float>({1, 2, 3, 4}));
        ++decode.start;
        Reject([&] { run(decode); });
        Require(worker.Query().value().tokens == 6 && worker.Usage(true).freePages == 5);

        ExecutorCommand end{ExecutorOp::EndRequest, key};
        end.reason = FinishReason::LENGTH;
        Reject([&] { worker.End(); });
        --end.key.generation;
        Reject([&] { worker.End(EncodeCommand(end)); });
        end.key = key;
        worker.End(EncodeCommand(end));
        worker.End(EncodeCommand(end));
        end.reason = FinishReason::STOP;
        Reject([&] { worker.End(EncodeCommand(end)); });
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
        // 取消旧主机请求后，在相同执行器上用新代次验证设备计划。主机标量模拟本卡地址，不执行 CUDA。
        const auto key = Qwen3Compat::Key(12, 2);
        ExecutorCommand first{ExecutorOp::ExecuteBatch, key};
        first.prompt = {1, 2, 3, 4, 5};
        first.capacity = 8;
        first.count = 5;
        first.step = 1;
        SamplingParameters sampling{0.5, 3, 0.75, 99, 1.25};
        std::optional<uint32_t> host = 6;
        auto wire = EncodeQwen3Plan(first, std::nullopt, 300000, &sampling);
        auto plan = DecodeQwen3Plan(wire, true, host, true);
        Require(!host && plan.sampling.temperature == 0.5 && plan.sampling.topK == 3 &&
                plan.sampling.topP == 0.75 && plan.sampling.seed == 99 && plan.sampling.repeatPenalty == 1.25);
        Require(worker.ExecuteDevice(plan, nullptr, std::nullopt, {}).hostCopy.empty());
        Require(worker.Query().value().key == key);

        ExecutorReply row{8, 5, 0, {2, 0, 0}};
        std::vector<Message> replies{{Kind::PrefillLogits, 12, 2, EncodeReply(first, row)},
                                     {Kind::PrefillLogits, 12, 2, EncodeReply(first, row, 1)}};
        auto result = DecodeCompatSamples(first, replies, 2, 4);
        Require(result.token == 0 && result.logits.empty() && result.rankUsage.size() == 2);
        Reject([&] { DecodeCompatSamples(first, replies, 2, 128); });
        ExecutorCommand next{ExecutorOp::ExecuteBatch, key};
        next.phase = Phase::Decode;
        next.start = 5;
        next.step = 2;
        next.count = 1;
        Reject([&] { EncodeQwen3Plan(next, 0, 300000, &sampling); });
        auto bytes = EncodeQwen3Plan(next, std::nullopt, 300000, &sampling);
        auto decode = DecodeQwen3Plan(bytes, false, host, true);
        Require(!host && decode.sampling.IsDefault());
        float slot = float(result.token);
        Require(worker.ExecuteDevice(decode, &slot, result.token, {}).hostCopy.empty());
        Reject([&] { worker.ExecuteDevice(decode, &slot, result.token, {}); });
        ExecutorCommand finish{ExecutorOp::EndRequest, key};
        finish.reason = FinishReason::STOP;
        worker.End(EncodeCommand(finish));
        worker.Unload();
        Require(calls == std::vector<std::string>({"load", "begin", "cancel", "begin", "prefill", "query",
                                                   "decode", "end", "unload"}));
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

/**
 * 通过正式生命周期接口注入计划、汇总前向和采样事件。模拟两张卡的同一段结果已在适配层合并。
 * @param name 指定提前一轮、重复事件、错误归属、收尾丢弃、恢复起点或非法范围检查。
 */
void CheckCounts(const std::string &name) {
    RequestLifecycle request({1}, 2, name == "counts_range" ? UINT32_MAX : 6);
    const auto key = request.Key();
    request.Enqueue();
    request.Admit();
    for (size_t rank = 0; rank < 2; ++rank) {
        request.AllocationSubmitted(key, rank);
        request.Allocated(key, rank);
        request.Execute(key, rank, Phase::Prefill);
    }
    auto check = [&](uint32_t planned, uint32_t computed, uint64_t generated) {
        const auto counts = request.Counts();
        Require(counts.planned == planned && counts.computed == computed && counts.generated == generated);
    };
    ExecutorCommand first{ExecutorOp::ExecuteBatch, key};
    first.count = 4;
    auto last = first;
    last.start = 4;
    last.count = 2;
    last.step = 1;
    auto decode = last;
    decode.phase = Phase::Decode;
    decode.start = 6;
    decode.count = 1;
    decode.step = 2;

    if (name == "counts_restore") {
        request.Restored(key, 4);
        Reject([&] { request.Restored(key, 4); });
        check(4, 4, 0);
        request.Submitted(last);
        Require(request.ForwardCompleted(last, 6) && request.Sampled(key, 1));
        check(6, 6, 1);
        return;
    }
    if (name == "counts_range") {
        Reject([&] { request.Submitted(last); });
        first.count = 0;
        Reject([&] { request.Submitted(first); });
        check(0, 0, 0);
        request.Restored(key, UINT32_MAX - 1);
        last.start = UINT32_MAX - 1;
        Reject([&] { request.Submitted(last); });
        check(UINT32_MAX - 1, UINT32_MAX - 1, 0);
        return;
    }

    request.Submitted(first);
    check(4, 0, 0);
    request.Submitted(last);
    check(6, 0, 0);
    if (name == "counts_invalid") {
        Reject([&] { request.Submitted(decode); });
        Reject([&] { request.ForwardCompleted(last, 6); });
        Reject([&] { request.ForwardCompleted(first, 3); });
        Reject([&] { request.Sampled(key, 0); });
        auto stale = first;
        stale.phase = Phase::Decode;
        Reject([&] { request.ForwardCompleted(stale, 4); });
        stale = first;
        stale.key.generation++;
        Reject([&] { request.ForwardCompleted(stale, 4); });
        check(6, 0, 0);
        Require(request.ForwardCompleted(first, 4));
        auto skipped = decode;
        skipped.step++;
        Reject([&] { request.Submitted(skipped); });
        Reject([&] { request.Sampled(key, 1); });
        Require(request.ForwardCompleted(last, 6));
        Reject([&] { request.Sampled(stale.key, 1); });
        Reject([&] { request.Sampled(key, 2); });
        check(6, 6, 0);
        return;
    }

    Require(request.ForwardCompleted(first, 4));
    check(6, 4, 0);
    request.Submitted(decode);
    check(7, 4, 0);
    Require(request.ForwardCompleted(last, 6));
    check(7, 6, 0);
    if (name == "counts_cancel") {
        request.Finish(FinishReason::CANCELLED);
        Require(!request.Sampled(key, 1) && !request.ForwardCompleted(decode, 7));
        Reject([&] { request.Submitted(decode); });
        check(7, 6, 0);
        return;
    }
    if (name == "counts_duplicate") {
        Require(!request.ForwardCompleted(first, 4) && !request.ForwardCompleted(last, 6));
        Require(request.Sampled(key, 1) && !request.Sampled(key, 1));
        check(7, 6, 1);
        for (size_t rank = 0; rank < 2; ++rank) request.Execute(key, rank, Phase::Decode);
        Require(request.ForwardCompleted(decode, 7) && !request.ForwardCompleted(decode, 7));
        Require(!request.Sampled(key, 1) && request.Sampled(key, 2));
        check(7, 7, 2);
        return;
    }
    Require(name == "counts_ahead");
    Require(request.Sampled(key, 1));
    check(7, 6, 1);
    for (size_t rank = 0; rank < 2; ++rank) request.Execute(key, rank, Phase::Decode);
    Require(request.ForwardCompleted(decode, 7));
    check(7, 7, 1);
    Require(request.Sampled(key, 2));
    check(7, 7, 2);
}

/** 通过公共编解码器核对分块计划，仅最后一个 Prefill 分块和 Decode 交付设备采样结果。 */
void CheckGenerationChunks() {
    GenerationBackend backend;
    backend.ranks = 1;
    backend.validate = [](const auto &prompt, const GenerationOptions &options, uint32_t vocab) {
        Require(prompt.size() == 3 && options.maxNewTokens == 2 && vocab == 4);
    };
    std::vector<ExecutorOp> calls;
    std::vector<uint32_t> starts;
    backend.submit = [&](const ExecutorCommand &command, const GenerationInput &input) {
        const auto cmd = DecodeCommand(EncodeCommand(command));
        calls.push_back(cmd.op);
        Require(!input.previous);
        Require(cmd.prefillLimit == (cmd.op == ExecutorOp::LoadModel ? 2u : 0u));
        ExecutorReply reply{4};
        if (cmd.op == ExecutorOp::BeginRequest) {
            Require(cmd.capacity == 4 && cmd.prompt == std::vector<uint32_t>({3, 1, 2}));
            reply.usage.slots = 1;
        } else if (cmd.op == ExecutorOp::ExecuteBatch) {
            starts.push_back(cmd.start);
            Require(cmd.count == (cmd.start == 0 ? 2u : 1u) && cmd.step == starts.size() - 1);
            Require(cmd.phase == (cmd.start < 3 ? Phase::Prefill : Phase::Decode));
            reply.computed = cmd.start + cmd.count;
            reply.token = uint32_t(cmd.step);
            reply.usage.slots = 1;
            // 本例三个回执分别覆盖 2、3、4 个位置，始终占用同一张 128 Token 的 KV 页。
            reply.usage.pages = 1;
        } else if (cmd.op == ExecutorOp::EndRequest) {
            Require(cmd.reason == FinishReason::LENGTH);
        }
        return DecodeReply(cmd, EncodeReply(cmd, reply));
    };

    ProcessGeneration session(std::move(backend), "fixture", "test", 2);
    GenerationOptions options;
    options.maxNewTokens = 2;
    const auto output = session.Generate({3, 1, 2}, options, "", false, {}, {});
    session.Unload();
    Require(output.tokenIds == std::vector<uint32_t>({1, 2}) && output.finishReason == "length");
    Require(starts == std::vector<uint32_t>({0, 2, 3}));
    Require(calls == std::vector<ExecutorOp>({ExecutorOp::LoadModel, ExecutorOp::BeginRequest,
        ExecutorOp::ExecuteBatch, ExecutorOp::ExecuteBatch, ExecutorOp::ExecuteBatch,
        ExecutorOp::EndRequest, ExecutorOp::UnloadModel}));
}

/**
 * 用两个协议对端驱动正式进程组和 Qwen3 协调入口。仅检查主机端计划、结果和资源归属。
 * @param name 固定的注入场景，与两个对端使用相同名称。
 * @param worker 测试目录中可执行的协议夹具，传递固定 FP32 分片，不加载 CUDA。
 */
void CheckGeneration(const std::string &name, const std::string &worker) {
    ProcessGroup group;
    ProcessGroupOptions config;
    config.workerPath = worker;
    config.devices = {0, 1};
    config.prefixCache = name == "generation_reload";
    group.Start(config);
    Qwen3GenerationAdapter adapter(group, 4096);
    ProcessGeneration session(adapter.Bind(), "fixture", "qwen3");

    GenerationOptions options;
    options.maxNewTokens = 3;
    if (name == "generation_seeded") {
        options.seed = 42;
        options.temperature = 1;
        options.topK = 3;
        options.topP = 0.8;
    }
    if (name == "generation_eos") options.eosTokenIds = {1};

    const std::vector<uint32_t> prompt{3, 1};
    std::vector<uint32_t> observed;
    std::mt19937_64 random(options.seed);
    auto observe = [&](uint32_t token, const std::vector<float> &scores) {
        const float previous = observed.empty() ? 0.0f : float(observed.back());
        Require(scores == std::vector<float>({previous, 2, 2, 1}));
        const double uniform = double(random() >> 11) * (1.0 / 9007199254740992.0);
        Require(token == SampleQwen3(scores, options, uniform));
        observed.push_back(token);
        if (name == "generation_observer") throw std::runtime_error("observer stopped");
    };

    if (name == "generation_borrowed") {
        group.BeginQwen3Request(prompt, 4);
        try {
            GenerateQwen3(group, prompt, options, observe);
            throw std::runtime_error("foreign context accepted");
        } catch (const std::runtime_error &error) {
            Require(std::string(error.what()).find("requires no active request") != std::string::npos);
        }
        Require(group.Qwen3Requests().at(0).active && observed.empty());
        group.EndQwen3Request();
        Require(GenerateQwen3(group, prompt, options, observe).tokenIds == std::vector<uint32_t>({1, 1, 1}));
    } else if (name == "generation_cancel" || name == "generation_reload") {
        const bool reload = name == "generation_reload";
        const int fd = reload ? eventfd(1, EFD_CLOEXEC | EFD_NONBLOCK) : -1;
        Require(!reload || fd >= 0);
        size_t probes = 0;
        auto cancel = [&] { return reload ? ++probes > 1 : !observed.empty(); };
        try {
            session.Generate(prompt, options, "", false, observe, cancel, fd);
            throw std::runtime_error("cancellation ignored");
        } catch (const GenerationCancelled &) {}
        if (reload) close(fd);
        Require(observed.size() == (reload ? 0u : 1u));
        session.RequireIdle();
        Require(session.Generate(prompt, options, "", false, {}, {}).tokenIds == std::vector<uint32_t>({1, 1, 1}));
    } else if (name == "generation_stale" || name == "generation_cleanup" || name == "generation_observer") {
        const bool stale = name == "generation_stale";
        const bool cleanup = name == "generation_cleanup";
        const char *reason = stale ? "session/sequence mismatch" :
                             cleanup ? "invalid/inconsistent Qwen3 request state" : "observer stopped";
        try {
            session.Generate(prompt, options, "", false, observe, {});
            throw std::runtime_error("injected failure ignored");
        } catch (const std::runtime_error &error) {
            Require(std::string(error.what()).find(reason) != std::string::npos);
        }
        Require(observed.size() == (cleanup ? 3u : 1u));
        if (stale || cleanup) {
            Require(group.State() == ProcessGroupState::Failed);
            Reject([&] { session.RequireIdle(); });
            Reject([&] { session.Generate(prompt, options, "", false, {}, {}); });
            group.Stop();
            Require(group.Workers().empty());
            return;
        }
        session.RequireIdle();
        Require(session.Generate(prompt, options, "", false, {}, {}).tokenIds == std::vector<uint32_t>({1, 1, 1}));
    } else {
        const auto output = session.Generate(prompt, options, "", false, observe, {});
        Require(output.tokenIds == observed);
        if (name == "generation_eos") {
            Require(output.finishReason == "eos" && observed == std::vector<uint32_t>({1}));
        } else {
            Require(name == "generation_seeded" && output.finishReason == "length" && observed.size() == 3);
            Require(session.Generate(prompt, options, "", false, {}, {}).tokenIds == observed);
        }
    }

    session.RequireIdle();
    const auto &states = adapter.States();
    Require(states.size() == 2 && !states[0].active && !states[1].active);
    session.Clear();
    session.Unload();
    group.Stop();
    Require(group.LastError().empty() && group.Workers().empty());
}

/**
 * 核对同一裁决内的优先级，以及不同裁决之间的不可覆盖约束。
 * @param name 每次只投递一个指定场景，不引入真实设备依赖。
 */
void CheckFinish(const std::string &name) {
    using State = RequestLifecycle::State;
    using Reason = FinishReason;
    RequestLifecycle request({1}, 1, 1);
    const auto key = request.Key();
    Require(request.Status() == State::Created && request.Reason() == Reason::NONE);
    if (name == "finish_created") {
        request.Finish(Reason::CANCELLED);
        Require(request.Status() == State::Finished && request.Reason() == Reason::CANCELLED);
        return;
    }

    request.Enqueue();
    Require(request.Status() == State::Waiting && request.Reason() == Reason::NONE);
    if (name == "finish_waiting") {
        request.Finish(Reason::TIMEOUT);
        Require(request.Status() == State::Finished && request.Reason() == Reason::TIMEOUT);
        return;
    }

    request.Admit();
    request.AllocationSubmitted(key, 0);
    request.Allocated(key, 0);
    request.Execute(key, 0, Phase::Prefill);
    if (name == "finish_empty") {
        Require(!request.FinishIfNeeded({}) && !request.FinishIfNeeded({Reason::NONE}));
        Reject([&] { request.Finish(Reason::NONE); });
        Reject([&] { request.FinishIfNeeded({Reason::ERROR, static_cast<Reason>(99)}); });
        Require(request.Status() == State::Running && request.Reason() == Reason::NONE &&
                request.CurrentPhase() == Phase::Prefill &&
                request.ResourceAt(0) == RequestLifecycle::Resource::InUse);
        return;
    }

    const std::map<std::string, Reason> expected{
        {"finish_error", Reason::ERROR}, {"finish_cancel", Reason::CANCELLED},
        {"finish_timeout", Reason::TIMEOUT}, {"finish_eos", Reason::EOS},
        {"finish_stop", Reason::STOP}, {"finish_length", Reason::LENGTH}};
    const auto selected = expected.at(name);
    // 独立试算记录不得收到原请求的后续发布。读取期间原请求地址保持稳定。
    const auto original = request;
    std::promise<void> observing, finishing;
    auto started = observing.get_future();
    auto confirmed = finishing.get_future();
    auto reader = std::async(std::launch::async, [&] {
        const auto before = request.ReadOutcome();
        observing.set_value();
        Require(before.state == State::Running && before.reason == Reason::NONE);
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        bool seen = false;
        while (std::chrono::steady_clock::now() < deadline) {
            const auto value = request.ReadOutcome();
            if (value.state == State::Running) {
                Require(!seen && value.reason == Reason::NONE);
            } else {
                Require(value.reason == selected);
                if (value.state == State::Finished) return seen;
                Require(value.state == State::Finishing);
                if (!seen) finishing.set_value();
                seen = true;
            }
            std::this_thread::yield();
        }
        return false;
    });
    started.wait();

    bool changed = false;
    if (name == "finish_error")
        changed = request.FinishIfNeeded({Reason::CANCELLED, Reason::ERROR, Reason::TIMEOUT});
    if (name == "finish_cancel")
        changed = request.FinishIfNeeded({Reason::TIMEOUT, Reason::CANCELLED, Reason::CANCELLED});
    if (name == "finish_timeout")
        changed = request.FinishIfNeeded({Reason::TIMEOUT, Reason::EOS});
    if (name == "finish_eos")
        changed = request.FinishIfNeeded({Reason::LENGTH, Reason::STOP, Reason::EOS});
    if (name == "finish_stop")
        changed = request.FinishIfNeeded({Reason::STOP, Reason::LENGTH});
    if (name == "finish_length")
        changed = request.FinishIfNeeded({Reason::NONE, Reason::LENGTH});

    Require(changed && request.Status() == State::Finishing && request.Reason() == selected);
    Require(confirmed.wait_for(std::chrono::seconds(5)) == std::future_status::ready);
    Require(!request.CurrentPhase() && !request.FinishIfNeeded({Reason::ERROR}));
    request.Quiescent(key, 0);
    request.Released(key, 0);
    request.Finish(Reason::CANCELLED);
    Require(request.Status() == State::Finished && request.Reason() == selected);
    Require(reader.get());
    const auto copy = original.ReadOutcome();
    Require(copy.state == State::Running && copy.reason == Reason::NONE);
}

/**
 * 通过正式生成会话核对采样后同时出现的结束事件，以及归还失败时的双重证据。
 * @param name 决定观察回调和归还确认的故障点，不改变执行器指令的公共编解码。
 */
void CheckFinishSession(const std::string &name) {
    const std::string uuid = "00112233445546778899aabbccddeeff";
    const bool cancel = name == "session_cancel_eos" || name == "session_cancel_cleanup";
    const bool failure = name == "session_observer_cleanup";
    const bool cleanup = name == "session_eos_cleanup" || name == "session_cancel_cleanup" || failure;
    Require(cleanup || cancel || name == "session_eos_length");

    GenerationBackend backend;
    backend.ranks = 1;
    backend.validate = [](const auto &, const auto &, uint32_t) {};
    FinishReason sent = FinishReason::NONE;
    unsigned ends = 0;
    backend.submit = [&](const ExecutorCommand &command, const GenerationInput &) {
        const auto cmd = DecodeCommand(EncodeCommand(command));
        ExecutorReply reply{4};
        if (cmd.op == ExecutorOp::ExecuteBatch) {
            reply.computed = cmd.start + cmd.count;
            reply.token = 2;
        } else if (cmd.op == ExecutorOp::EndRequest) {
            sent = cmd.reason;
            ++ends;
            if (cleanup) throw std::runtime_error("release rejected");
        }
        return reply;
    };
    ProcessGeneration session(std::move(backend));
    GenerationOptions options;
    options.maxNewTokens = 1;
    options.eosTokenIds = {2};
    bool observed = false;
    auto observe = [&](uint32_t token, const auto &) {
        Require(token == 2 && !observed);
        observed = true;
        if (failure) throw std::runtime_error("observer stopped");
    };

    std::string error;
    bool cancelled = false;
    try {
        const auto result = session.Generate({1}, options, uuid, false, observe, [&] { return observed && cancel; });
        Require(result.finishReason == "eos" && result.tokenIds == std::vector<uint32_t>{2});
    } catch (const GenerationCancelled &) {
        cancelled = true;
    } catch (const std::runtime_error &e) {
        error = e.what();
    }
    Require(observed && ends == 1 && cancelled == cancel);
    Require(error == (failure ? "observer stopped" : cleanup && !cancel ? "release rejected" : ""));
    Require(sent == (failure ? FinishReason::ERROR : cancel ? FinishReason::CANCELLED : FinishReason::EOS));
    const auto fault = session.CleanupFailure();
    if (!cleanup) {
        Require(!fault);
        session.RequireIdle();
        return;
    }

    Require(fault && fault->uuid == uuid && fault->generation == 1 && fault->error == "release rejected");
    Require(fault->finishReason == (failure ? "error" : cancel ? "cancelled" : "eos"));
    Reject([&] { session.RequireIdle(); });
    Reject([&] { session.Generate({1}, options, uuid, false, {}, {}); });
    Require(ends == 1);
}

/**
 * 模拟同一请求的两个 Worker 分别返回分配、在途访问与回收证据。只操作正式生命周期记录。
 * @param name 决定第二张卡的响应时序及故障，第一张卡先行归还。
 */
void CheckWorkerResource(const std::string &name) {
    using State = RequestLifecycle::State;
    using Resource = RequestLifecycle::Resource;
    RequestLifecycle request({1}, 2, 1);
    const auto key = request.Key();
    const RequestKey stale{key.uuid, key.generation + 1};
    request.Enqueue();
    request.Admit();
    request.AllocationSubmitted(key, 0);
    request.Allocated(key, 0);
    Reject([&] { request.Allocated(key, 0); });
    request.AllocationSubmitted(key, 1);
    Reject([&] { request.AllocationSubmitted(key, 1); });
    request.Execute(key, 0, Phase::Prefill);
    Reject([&] { request.Execute(key, 1, Phase::Prefill); });
    Reject([&] { request.Lost(stale, 1); });
    Reject([&] { request.Allocated(stale, 1); });
    Require(request.Status() == State::Running && request.Reason() == FinishReason::NONE);

    if (name == "resource_lost_allocation") {
        request.Lost(key, 1);
        Require(request.Reason() == FinishReason::ERROR && request.ResourceAt(1) == Resource::Unknown);
    } else {
        if (name != "resource_late_allocation" && name != "resource_rejected") request.Allocated(key, 1);
        request.Finish(FinishReason::CANCELLED);
    }

    Require(request.ResourceAt(0) == Resource::InUse && !request.CurrentPhase());
    Reject([&] { request.Released(key, 0); });
    Reject([&] { request.VerifiedReleased(key, 0); });
    request.Quiescent(key, 0);
    Require(request.ResourceAt(0) == Resource::Quiescent);
    Require(request.Released(key, 0) && !request.Released(key, 0));
    request.Lost(key, 0);
    Require(request.ResourceAt(0) == Resource::Released && request.Status() == State::Finishing);
    Reject([&] { request.AllocationSubmitted(key, 0); });

    if (name == "resource_rejected") {
        request.AllocationRejected(key, 1);
        Require(request.ResourceAt(1) == Resource::Unallocated);
        Reject([&] { request.Allocated(key, 1); });
    } else if (name == "resource_late_allocation") {
        request.Allocated(key, 1);
        Reject([&] { request.Execute(key, 1, Phase::Prefill); });
        request.Quiescent(key, 1);
        Require(request.Released(key, 1));
    } else if (name == "resource_draining") {
        request.Draining(key, 1);
        Require(request.ResourceAt(1) == Resource::Draining);
        Reject([&] { request.Released(key, 1); });
        Reject([&] { request.VerifiedReleased(key, 1); });
        request.Quiescent(key, 1);
        Reject([&] { request.Draining(key, 1); });
        Require(request.Released(key, 1));
    } else {
        if (name == "resource_lost_release") request.Quiescent(key, 1);
        request.Lost(key, 1);
        Require(request.ResourceAt(1) == Resource::Unknown && request.Status() == State::Finishing);
        Reject([&] { request.Allocated(key, 1); });
        Reject([&] { request.AllocationRejected(key, 1); });
        Reject([&] { request.Released(key, 1); });
        Reject([&] { request.VerifiedReleased(stale, 1); });
        Reject([&] { request.Quiescent({{2}, 1}, 1); });
        if (name == "resource_lost_release") {
            Require(request.VerifiedReleased(key, 1) && !request.VerifiedReleased(key, 1));
        } else {
            if (name == "resource_resume_drain") {
                request.Draining(key, 1);
                Require(request.ResourceAt(1) == Resource::Draining);
            } else {
                Require(name == "resource_lost_allocation");
            }
            request.Quiescent(key, 1);
            Require(request.Released(key, 1));
        }
    }

    Require(request.Status() == State::Finished);
    Require(request.Reason() == (name == "resource_lost_allocation" ? FinishReason::ERROR : FinishReason::CANCELLED));
}

/** 验证初始化结果未知时无法复用原会话，不自动重试初始化或发送无依据的回收命令。 */
void CheckUnconfirmedAllocation(bool fused) {
    GenerationBackend backend;
    backend.ranks = 2;
    backend.fusedPrefill = fused;
    backend.validate = [](const auto &, const auto &, uint32_t) {};
    unsigned calls = 0;
    backend.submit = [&](const ExecutorCommand &cmd, const GenerationInput &) -> std::optional<ExecutorReply> {
        ++calls;
        Require(cmd.op == (fused ? ExecutorOp::ExecuteBatch : ExecutorOp::BeginRequest));
        throw std::runtime_error("allocation reply lost");
    };
    ProcessGeneration session(std::move(backend));
    auto start = [&] { session.Generate({1}, GenerationOptions{}, "", false, {}, {}); };
    try {
        start();
        throw std::runtime_error("missing allocation reply accepted");
    } catch (const std::runtime_error &e) {
        Require(std::string(e.what()) == "allocation reply lost");
    }

    Reject([&] { session.RequireIdle(); });
    Reject(start);
    Require(calls == 1 && !session.CleanupFailure());
}

/**
 * 用两段 Prefill 和首个 Decode 区分计划、实际执行及有效输出。
 * @param name 只注入指定的边界错误，并确认拒绝后可继续执行正确计划。
 */
void CheckPhase(const std::string &name) {
    RequestLifecycle request({1}, 1, 3);
    const auto key = request.Key();
    request.Enqueue();
    request.Admit();
    ExecutorCommand first{ExecutorOp::ExecuteBatch, key};
    first.count = 2;
    if (name == "phase_opening") {
        first.prompt = {2, 3, 4};
        Reject([&] { request.Submitted(first, true); });
        first.count = 3;
        first.step = 1;
        Reject([&] { request.Submitted(first); });
        request.Submitted(first, true);
        request.AllocationSubmitted(key, 0);
        Require(request.ForwardCompleted(first, 3));
        Reject([&] { request.Sampled(key, 1); });
        request.Allocated(key, 0);
        request.Execute(key, 0, Phase::Prefill);
        Require(request.Sampled(key, 1));
        return;
    }

    request.AllocationSubmitted(key, 0);
    request.Allocated(key, 0);
    if (name == "phase_direct") {
        Reject([&] { request.Restored(key, 3); });
        request.Restored(key, 2);
        Reject([&] { request.Execute(key, 0, Phase::Decode); });
        Require(!request.CurrentPhase() && request.Counts().computed == 2);
    } else {
        request.Execute(key, 0, Phase::Prefill);
        if (name == "phase_bounds") {
            auto invalid = first;
            invalid.step = 1;
            Reject([&] { request.Submitted(invalid); });
            invalid.count = 4;
            Reject([&] { request.Submitted(invalid); });
            Require(!request.Counts().planned);
        }
        request.Submitted(first);
        Require(request.ForwardCompleted(first, 2));
        Require(request.CurrentPhase() == Phase::Prefill && !request.Counts().generated);
    }

    request.Execute(key, 0, Phase::Prefill);
    ExecutorCommand tail{ExecutorOp::ExecuteBatch, key};
    tail.start = 2;
    tail.count = 1;
    Reject([&] { request.Submitted(tail); });
    tail.step = 1;
    request.Submitted(tail);
    ExecutorCommand decode{ExecutorOp::ExecuteBatch, key};
    decode.phase = Phase::Decode;
    decode.start = 3;
    decode.count = 1;
    decode.step = 2;
    if (name == "phase_ahead") request.Submitted(decode);
    Require(request.ForwardCompleted(tail, 3));
    Reject([&] { request.Execute(key, 0, Phase::Decode); });
    Require(request.Sampled(key, 1));
    Reject([&] { request.Execute(key, 0, Phase::Prefill); });
    if (name == "phase_ahead") {
        Reject([&] { request.ForwardCompleted(decode, 4); });
    } else {
        Require(name == "phase_direct" || name == "phase_bounds" || name == "phase_decode");
        Reject([&] { request.Submitted(decode); });
    }

    request.Execute(key, 0, Phase::Decode);
    if (name != "phase_ahead") request.Submitted(decode);
    Require(request.ForwardCompleted(decode, 4));
    if (name == "phase_decode") {
        Reject([&] { request.Execute(key, 0, Phase::Decode); });
        Require(request.CurrentPhase() == Phase::Decode && request.Counts().generated == 1);
    }
    Require(request.Sampled(key, 2));
    request.Execute(key, 0, Phase::Decode);
    request.Finish(FinishReason::LENGTH);
    Require(!request.CurrentPhase());
}

/**
 * 检查初始化协议只在重新分配且已生成输出后附加步数，旧帧不受影响。
 * @param name 指定首次初始化、历史内容、非法进度、损坏消息或回执错配。
 */
void CheckHistory(const std::string &name) {
    RequestLifecycle request({1}, 1, 3);
    const std::vector<uint32_t> prompt{4, 5, 6};
    request.Enqueue();
    Reject([&] { PlanGenerationBegin(request, prompt, {}, 6); });
    request.Admit();
    const auto first = PlanGenerationBegin(request, prompt, {}, 6);
    const auto key = first.key;
    request.AllocationSubmitted(key, 0);
    Reject([&] { PlanGenerationBegin(request, prompt, {}, 6); });
    request.Allocated(key, 0);
    if (name == "history_initial") {
        const auto bytes = EncodeCommand(first);
        Require(bytes.size() == 36 + 4 * prompt.size());
        const auto decoded = DecodeCommand(bytes);
        Require(decoded.prompt == prompt && !decoded.step && decoded.key == key && decoded.capacity == 6);
        auto invalid = first;
        invalid.step = 1;
        Reject([&] { EncodeCommand(invalid); });
        auto suffix = bytes;
        Put64(suffix, 1);
        Reject([&] { DecodeCommand(suffix); });
        return;
    }

    const std::vector<uint32_t> accepted{0, 7};
    for (size_t i = 0; i < accepted.size(); ++i) {
        const auto cmd = PlanGenerationStep(request, 3, false);
        request.Execute(key, 0, cmd.phase);
        request.Submitted(cmd);
        Require(request.ForwardCompleted(cmd, cmd.start + cmd.count) && request.Sampled(key, i + 1));
    }
    request.Preempt(key);
    request.Quiescent(key, 0);
    Require(request.Released(key, 0));
    request.Admit();
    const auto begin = PlanGenerationBegin(request, prompt, accepted, 6);
    const auto bytes = EncodeCommand(begin);
    const auto decoded = DecodeCommand(bytes);
    if (name == "history_input") {
        Require(bytes.size() == 36 + 5 * 4 + 8 && decoded.key == request.Key() && decoded.key.generation == 2);
        Require(decoded.prompt == std::vector<uint32_t>({4, 5, 6, 0, 7}) && decoded.step == 2 && decoded.capacity == 6);
        Require(request.Counts().computed == 0 && request.Counts().generated == 2);
    } else if (name == "history_count") {
        Reject([&] { PlanGenerationBegin(request, prompt, {0}, 6); });
        Reject([&] { PlanGenerationBegin(request, {4, 5, 6, 0}, {7}, 6); });
        Reject([&] { PlanGenerationBegin(request, prompt, accepted, 4); });
        auto invalid = begin;
        invalid.step = invalid.prompt.size();
        Reject([&] { EncodeCommand(invalid); });
    } else if (name == "history_wire") {
        auto damaged = bytes;
        damaged.pop_back();
        Reject([&] { DecodeCommand(damaged); });
        damaged = bytes;
        damaged.push_back(0);
        Reject([&] { DecodeCommand(damaged); });
        for (const uint64_t invalid : {0u, 5u, 6u}) {
            damaged.resize(bytes.size() - 8);
            Put64(damaged, invalid);
            Reject([&] { DecodeCommand(damaged); });
        }
    } else {
        Require(name == "history_receipt");
        const auto reply = EncodeReply(decoded, ExecutorReply{16, 0, 0, {0, 1, 0}});
        Require(DecodeReply(begin, reply).usage.slots == 1);
        auto other = begin;
        --other.step;
        Reject([&] { DecodeReply(other, reply); });
        Reject([&] { DecodeReply(first, reply); });
    }
}

/**
 * 驱动普通生成的正式计划与状态模块，核对安全点、两种资源处理方式和续算步号。
 * @param name 指定分块、保留、重算、迟到确认或等待期间终止场景，不模拟设备计算。
 */
void CheckPreemption(const std::string &name) {
    using State = RequestLifecycle::State;
    using Resource = RequestLifecycle::Resource;
    RequestLifecycle request({1}, 2, 3);
    request.Enqueue();
    request.Admit();
    const auto original = request.Key();
    auto allocate = [&](size_t rank) {
        const auto key = request.Key();
        request.AllocationSubmitted(key, rank);
        request.Allocated(key, rank);
    };
    auto submit = [&](const ExecutorCommand &cmd) {
        for (size_t rank = 0; rank < 2; ++rank) request.Execute(cmd.key, rank, cmd.phase);
        request.Submitted(cmd);
        Require(request.ForwardCompleted(cmd, cmd.start + cmd.count));
    };
    allocate(0);
    Reject([&] { request.Preempt(original); });
    allocate(1);

    const bool partial = name == "preempt_chunk";
    const auto first = PlanGenerationStep(request, partial ? 2 : 3, true);
    Require(first.count == (partial ? 2u : 3u) && first.step == (partial ? 0u : 1u));
    submit(first);
    if (!partial) {
        Reject([&] { request.Preempt(original); });
        Reject([&] { PlanGenerationStep(request, 1, false); });
        Require(request.Sampled(original, 1));
        const auto next = PlanGenerationStep(request, 1, false);
        Require(next.phase == Phase::Decode && next.start == 3 && next.step == 2);
        submit(next);
        Require(request.Sampled(original, 2));
    }

    const auto before = request.Counts();
    request.Preempt(original);
    Require(request.Status() == State::Waiting && !request.CurrentPhase() &&
            request.Reason() == FinishReason::NONE && request.Key() == original);
    Reject([&] { PlanGenerationStep(request, 1, false); });
    Reject([&] { request.Admit(); });
    if (name == "preempt_retain" || partial) {
        Reject([&] { request.ConfirmRetained(original, 0, before.computed + 1, before.generated); });
        request.ConfirmRetained(original, 0, before.computed, before.generated);
        Reject([&] { request.Admit(); });
        request.ConfirmRetained(original, 1, before.computed, before.generated);
        request.Admit();
        Require(!request.CurrentPhase() && request.Key() == original);
        Reject([&] { PlanGenerationBegin(request, {4, 5, 6}, {}, 6); });
        const auto next = PlanGenerationStep(request, 4, false);
        Require(next.start == before.computed && next.count == 1 && next.step == before.generated + 1 &&
                next.phase == (partial ? Phase::Prefill : Phase::Decode));
        submit(next);
        Require(request.Sampled(original, next.step));
        request.Preempt(original);
        Reject([&] { request.Admit(); });
        return;
    }

    request.Quiescent(original, 0);
    Require(request.Released(original, 0));
    if (name == "preempt_lost") {
        request.Lost(original, 1);
        Require(request.Status() == State::Finishing && request.Reason() == FinishReason::ERROR);
        Reject([&] { request.Admit(); });
        Require(request.VerifiedReleased(original, 1) && request.Status() == State::Finished);
        return;
    }
    request.ConfirmRetained(original, 1, before.computed, before.generated);
    Reject([&] { request.Admit(); });
    request.Draining(original, 1);
    Reject([&] { request.Admit(); });
    request.Quiescent(original, 1);
    Reject([&] { request.Admit(); });
    if (name == "preempt_cancel") {
        request.Finish(FinishReason::CANCELLED);
        Require(request.Released(original, 1) && request.Status() == State::Finished);
        Require(request.Key() == original && request.Reason() == FinishReason::CANCELLED);
        Reject([&] { request.Admit(); });
        return;
    }

    Require(request.Released(original, 1) && request.Status() == State::Waiting);
    request.Admit();
    const auto key = request.Key();
    Require(key.generation == 2 && key.uuid == original.uuid && !request.CurrentPhase());
    Require(request.Counts().generated == 2 && !request.Counts().computed && !request.Counts().planned);
    Require(request.PrefillEnd() == 5 && request.ResourceAt(0) == Resource::Unallocated);
    allocate(0);
    Reject([&] { request.Execute(key, 0, Phase::Decode); });
    Reject([&] { request.Execute(original, 0, Phase::Prefill); });
    Reject([&] { request.Released(original, 0); });
    Reject([&] { request.Lost(original, 0); });
    Reject([&] { request.Sampled(original, 3); });
    Require(request.Status() == State::Running && request.ResourceAt(0) == Resource::InUse);
    if (name == "preempt_stale") {
        request.Execute(key, 0, Phase::Prefill);
        Reject([&] { request.Execute(key, 1, Phase::Prefill); });
        return;
    }

    allocate(1);
    if (name == "preempt_prefix") request.Restored(key, 3);
    else Require(name == "preempt_cold");
    for (uint32_t start = name == "preempt_prefix" ? 3 : 0; start < 5;) {
        const auto replay = PlanGenerationStep(request, 2, true);
        const auto count = std::min(2u, 5u - start);
        start += count;
        Require(replay.phase == Phase::Prefill && replay.start + count == start && replay.count == count);
        Require(replay.step == (start == 5 ? 3u : 0u) && replay.trace == (start == 5));
        submit(replay);
        Require(request.Counts().generated == 2);
    }
    Require(!request.Sampled(key, 2) && request.Sampled(key, 3));
    const auto next = PlanGenerationStep(request, 2, false);
    Require(next.phase == Phase::Decode && next.start == 5 && next.step == 4);
    submit(next);
    Require(request.Sampled(key, 4));
}

/**
 * 核对加载帧的可选显存比例和 Worker 侧上限。只在加载时发送，旧帧长度保持不变。
 * @param name 独立主机用例名称，错误按实际用例归档。
 */
void CheckUtilization(const std::string &name) {
    ExecutorCommand cmd{ExecutorOp::LoadModel};
    cmd.modelType = "qwen3_5";
    cmd.modelDir = "/tmp/model";
    const auto legacy = EncodeCommand(cmd);
    if (name == "util_default") {
        auto load = DecodeCommand(legacy);
        Require(legacy.size() == 12 + cmd.modelType.size() + cmd.modelDir.size() &&
                load.requestSlots == 1 && load.gpuMemoryUtilization == 0.9 &&
                WorkerEngineLimit(101, load.gpuMemoryUtilization) == 90);
    } else if (name == "util_slots") {
        cmd.requestSlots = 8;
        auto frame = EncodeCommand(cmd);
        auto load = DecodeCommand(frame);
        Require(frame.size() == legacy.size() + 4 && load.requestSlots == 8 && load.gpuMemoryUtilization == 0.9);
    } else if (name == "util_cards") {
        Require(WorkerEngineLimit(24, 0.75) == 18 && WorkerEngineLimit(80, 0.75) == 60);
    } else if (name == "util_floor") {
        // 乘积比下一整字节小 2^-33，使用 64 位有效位的中间浮点数会向上舍入。
        cmd.gpuMemoryUtilization = 0.8749995231701176;
        const auto value = DecodeCommand(EncodeCommand(cmd)).gpuMemoryUtilization;
        Require(value == cmd.gpuMemoryUtilization && WorkerEngineLimit(68720525312ULL, value) == 60130426879ULL);
    } else if (name == "util_tiny") {
        Require(WorkerEngineLimit(SIZE_MAX, std::numeric_limits<double>::min()) == 0);
    } else if (name == "util_under_one") {
        Require(WorkerEngineLimit(UINT64_MAX, std::nextafter(1.0, 0.0)) == UINT64_MAX - 2048);
    } else if (name == "util_asymmetric") {
        cmd.gpuMemoryUtilization = 0.875;
        cmd.requestSlots = 2;
        const auto load = DecodeCommand(EncodeCommand(cmd));
        Require(load.requestSlots == 2 && WorkerEngineLimit(101, load.gpuMemoryUtilization) == 88 &&
                WorkerEngineLimit(257, load.gpuMemoryUtilization) == 224);
    } else if (name == "util_full") {
        Require(WorkerEngineLimit(SIZE_MAX, 1.0) == SIZE_MAX);
    } else if (name == "util_wrong_operation") {
        ExecutorCommand item{ExecutorOp::ExecuteBatch, {{1}, 1}};
        item.count = 1;
        item.gpuMemoryUtilization = 0.75;
        Reject([&] { EncodeCommand(item); });
        Reject([&] { EncodePlans({item}); });
    } else if (name == "util_invalid") {
        cmd.gpuMemoryUtilization = 1.01;
        Reject([&] { EncodeCommand(cmd); });
        Reject([&] { WorkerEngineLimit(128, cmd.gpuMemoryUtilization); });
    } else {
        cmd.gpuMemoryUtilization = 0.8123456789123456;
        if (name == "util_combined") cmd.requestSlots = 7;
        auto frame = EncodeCommand(cmd);
        Require(frame.size() == legacy.size() + 16);
        if (name == "util_roundtrip" || name == "util_combined") {
            auto load = DecodeCommand(frame);
            Require(load.requestSlots == cmd.requestSlots && load.gpuMemoryUtilization == cmd.gpuMemoryUtilization);
            Require(EncodeCommand(load) == frame);
            return;
        }
        if (name == "util_marker") frame[legacy.size() + 4] ^= 1;
        else if (name == "util_truncated") frame.pop_back();
        else if (name == "util_nonfinite") std::fill(frame.end() - 8, frame.end(), 0xff);
        else if (name == "util_redundant") {
            frame.resize(frame.size() - 8);
            uint64_t bits;
            std::memcpy(&bits, &kDefaultGpuMemoryUtilization, sizeof(bits));
            Put64(frame, bits);
        } else throw std::invalid_argument("unknown utilization case");
        Reject([&] { DecodeCommand(frame); });
    }
}

/** 使用正式编解码器和生命周期模块检查边界，失败时由外部报告按用例归档。 */
void Run(const std::string &name) {
    if (name.rfind("util_", 0) == 0) return CheckUtilization(name);
    if (name.rfind("history_", 0) == 0) return CheckHistory(name);
    if (name.rfind("preempt_", 0) == 0) return CheckPreemption(name);
    if (name.rfind("phase_", 0) == 0) return CheckPhase(name);
    if (name == "allocation_split" || name == "allocation_fused")
        return CheckUnconfirmedAllocation(name == "allocation_fused");
    if (name.rfind("resource_", 0) == 0) return CheckWorkerResource(name);
    if (name.rfind("finish_", 0) == 0) return CheckFinish(name);
    if (name.rfind("session_", 0) == 0) return CheckFinishSession(name);
    if (name.rfind("counts_", 0) == 0) return CheckCounts(name);
    if (name == "generation_chunks") return CheckGenerationChunks();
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
        RequestLifecycle r(key.uuid, 1, 1);
        r.Enqueue();
        r.Finish(FinishReason::CANCELLED);
        Require(r.Status() == RequestLifecycle::State::Finished && !r.CurrentPhase());
        Reject([&] { r.Admit(); });
    } else if (name == "worker_isolation") {
        RequestLifecycle r(key.uuid, 2, 1);
        r.Enqueue();
        r.Admit();
        r.AllocationSubmitted(key, 0);
        r.Allocated(key, 0);
        r.Execute(key, 0, Phase::Prefill);
        Reject([&] { r.Execute(key, 1, Phase::Prefill); });
        r.AllocationSubmitted(key, 1);
        r.Allocated(key, 1);
        r.Execute(key, 1, Phase::Prefill);
        Reject([&] { r.Execute(key, 0, Phase::Decode); });
        ExecutorCommand initial{ExecutorOp::ExecuteBatch, key};
        initial.count = 1;
        initial.step = 1;
        r.Submitted(initial);
        Require(r.ForwardCompleted(initial, 1) && r.Sampled(key, 1));
        r.Execute(key, 0, Phase::Decode);
        Reject([&] { r.Execute(key, 0, Phase::Prefill); });
        r.Finish(FinishReason::EOS);
        Reject([&] { r.Released(key, 0); });
        r.Quiescent(key, 0);
        r.Released(key, 0);
        r.Released(key, 0);
        r.Lost(key, 1);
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
        if (argc == 3 && std::string(argv[1]).rfind("generation_", 0) == 0) CheckGeneration(argv[1], argv[2]);
        else if (argc == 3 && std::string(argv[1]).rfind("cfg_", 0) == 0) CheckQwen35Config(argv[1], argv[2]);
        else if (argc == 3) CheckCheckpoint(argv[1], argv[2]);
        else Run(argv[1]);
        std::cout << "{\"status\":\"PASS\",\"backend\":\"process/contract\"}\n";
        return 0;
    } catch (const std::exception &error) {
        std::cerr << argv[1] << " " << error.what() << std::endl;
        return 1;
    }
}

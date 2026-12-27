#include "qwen35_checkpoint.h"
#include "checkpoint_index.h"

namespace weaveinfer::distributed::qwen35 {
namespace {
using json11::Json;

/** 只接受能精确表示的正整数，避免模型参数截断或索引越界。 */
uint32_t Dimension(const Json &value, const char *name, uint32_t limit = 1048576) {
    double n = value[name].number_value();
    if (!value[name].is_number() || !std::isfinite(n) || n < 1 || n > limit || n != std::floor(n))
        throw std::invalid_argument(std::string("invalid Qwen3.5 dimension: ") + name);
    return uint32_t(n);
}

/**
 * 对照 HF 分开存放的投影权重检查 Qwen3.5 稠密文本层。
 * 这里只读文件头。视觉分支可能有五维卷积，文本卷积须严格为 [通道数, 1, 4]。
 * @param directory 本地模型目录。
 * @param prefix 文本权重名称前缀。
 * @param plan 逐层注意力类型，F 为全注意力，L 为线性注意力。
 * @param text 已从外层配置提取的文本配置。
 * @param layout 隐藏维、稠密中间维和输出权重绑定设置。
 * @param vocab 有效词表行数。
 */
void CheckSource(const std::string &directory, const std::string &prefix, const std::string &plan,
                 const Json &text, const DenseLayout &layout, uint32_t vocab) {
    const uint64_t hidden = layout.hidden, mlp = layout.mlp;
    const uint64_t head = Dimension(text, "head_dim");
    const uint64_t q = head * Dimension(text, "num_attention_heads");
    const uint64_t kv = head * Dimension(text, "num_key_value_heads");
    const uint64_t valueHeads = Dimension(text, "linear_num_value_heads");
    const uint64_t valueDim = Dimension(text, "linear_value_head_dim");
    const uint64_t v = valueDim * valueHeads;
    const uint64_t k = uint64_t(Dimension(text, "linear_key_head_dim")) * Dimension(text, "linear_num_key_heads");
    const uint64_t channels = 2 * k + v;
    if (std::max({2 * (q + kv), channels + v, 2 * mlp}) > uint64_t(INT32_MAX))
        throw std::invalid_argument("Qwen3.5 merged projection exceeds tensor dimensions");

    checkpoint::Index index;
    index.IndexDirectory(directory, 5);
    auto expect = [&](const std::string &name, std::vector<uint64_t> shape) {
        auto it = index.sources.find(name);
        if (it == index.sources.end()) throw std::invalid_argument("missing tensor: " + name);
        if (it->second.shape != shape) throw std::invalid_argument("unexpected shape: " + name);
    };
    expect(prefix + "embed_tokens.weight", {vocab, hidden});
    expect(prefix + "norm.weight", {hidden});
    if (!layout.tied || index.sources.count("lm_head.weight")) expect("lm_head.weight", {vocab, hidden});

    for (size_t i = 0; i < plan.size(); ++i) {
        const auto layer = prefix + "layers." + std::to_string(i) + ".";
        expect(layer + "input_layernorm.weight", {hidden});
        expect(layer + "post_attention_layernorm.weight", {hidden});
        expect(layer + "mlp.gate_proj.weight", {mlp, hidden});
        expect(layer + "mlp.up_proj.weight", {mlp, hidden});
        expect(layer + "mlp.down_proj.weight", {hidden, mlp});

        if (plan[i] == 'F') {
            // 每个查询头同时输出查询向量和门控向量。
            const auto attn = layer + "self_attn.";
            expect(attn + "q_proj.weight", {2 * q, hidden});
            expect(attn + "k_proj.weight", {kv, hidden});
            expect(attn + "v_proj.weight", {kv, hidden});
            expect(attn + "o_proj.weight", {hidden, q});
            expect(attn + "q_norm.weight", {head});
            expect(attn + "k_norm.weight", {head});
        } else {
            const auto attn = layer + "linear_attn.";
            expect(attn + "in_proj_qkv.weight", {channels, hidden});
            expect(attn + "in_proj_z.weight", {v, hidden});
            expect(attn + "in_proj_a.weight", {valueHeads, hidden});
            expect(attn + "in_proj_b.weight", {valueHeads, hidden});
            expect(attn + "conv1d.weight", {channels, 1, 4});
            expect(attn + "A_log", {valueHeads});
            expect(attn + "dt_bias", {valueHeads});
            expect(attn + "norm.weight", {valueDim});
            expect(attn + "out_proj.weight", {hidden, v});
        }
    }
}
} // namespace

/** 读取具体模型的布局，同时生成供公共框架检查的能力。 */
ModelInfo ReadPlan(const LoadParams &p, const std::string &prefix, DenseLayout &layout) {
    const auto root = checkpoint::ReadJson(checkpoint::fs::path(p.modelDir) / "config.json");
    if (root.object_items().count("text_config") && !root["text_config"].is_object())
        throw std::invalid_argument("expected Qwen3.5 text_config object");
    const auto &text = root["text_config"].is_object() ? root["text_config"] : root;
    if (p.modelType != "qwen3_5" || root["model_type"].string_value() != p.modelType ||
        (!text["model_type"].is_null() && text["model_type"].string_value() != "qwen3_5_text" &&
         text["model_type"].string_value() != "qwen3_5") ||
        !root["quantization_config"].is_null() || !text["quantization_config"].is_null() ||
        (!text["num_experts"].is_null() && checkpoint::Integer(text["num_experts"], "num_experts") != 0) ||
        (!text["num_experts_per_tok"].is_null() && checkpoint::Integer(text["num_experts_per_tok"], "num_experts_per_tok") != 0))
        throw std::invalid_argument("expected unquantized dense Qwen3.5 text model");

    const auto layers = Dimension(text, "num_hidden_layers", 1024);
    const auto vocab = Dimension(text, "vocab_size", 250000);
    if (Dimension(text, "num_attention_heads") % Dimension(text, "num_key_value_heads") ||
        Dimension(text, "linear_num_value_heads") % Dimension(text, "linear_num_key_heads") ||
        Dimension(text, "linear_conv_kernel_dim") != 4 ||
        Dimension(text, "max_position_embeddings", 16777216) < 2048)
        throw std::invalid_argument("incompatible attention layout or context length");
    const Json &tie = text["tie_word_embeddings"].is_null() ? root["tie_word_embeddings"] : text["tie_word_embeddings"];
    if (!tie.is_null() && !tie.is_bool()) throw std::invalid_argument("invalid tie_word_embeddings");
    layout = {Dimension(text, "hidden_size"), Dimension(text, "intermediate_size"), tie.bool_value()};

    std::string plan;
    if (text["layer_types"].is_array()) {
        if (text["layer_types"].array_items().size() != layers)
            throw std::invalid_argument("Qwen3.5 layer_types length mismatch");
        for (const auto &layer : text["layer_types"].array_items()) {
            if (layer.string_value() == "full_attention") plan.push_back('F');
            else if (layer.string_value() == "linear_attention") plan.push_back('L');
            else throw std::invalid_argument("unsupported Qwen3.5 layer type");
        }
    } else {
        if (!text["layer_types"].is_null()) throw std::invalid_argument("invalid layer_types");
        const auto interval = Dimension(text, "full_attention_interval", layers);
        for (uint32_t i = 1; i <= layers; ++i) plan.push_back(i % interval == 0 ? 'F' : 'L');
    }
    if (plan.find('F') == std::string::npos || plan.find('L') == std::string::npos)
        throw std::invalid_argument("expected Qwen3.5 hybrid attention");
    CheckSource(p.modelDir, prefix, plan, text, layout, vocab);
    return {p.modelType, plan, vocab, 0, vocab, p.limits, {"text", "greedy", "chunked_prefill"}};
}

} // namespace weaveinfer::distributed::qwen35

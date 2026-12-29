#include "qwen35_checkpoint.h"
#include "checkpoint_index.h"
#include <initializer_list>

namespace weaveinfer::distributed::qwen35 {
namespace {
using json11::Json;
using checkpoint::Require;

/** 检查不能截断的正整数模型参数。 */
uint32_t Dimension(const Json &text, const std::string &name, uint32_t limit = 1048576) {
    const auto n = checkpoint::Integer(text[name], name);
    Require(n && n <= limit, "invalid Qwen3.5 dimension: " + name);
    return static_cast<uint32_t>(n);
}

/** 合并同一参数在外层、文本层及 RoPE 子对象中的来源，拒绝相互矛盾的显式值。 */
Json Unique(const std::string &name, std::initializer_list<Json> fields) {
    Json result;
    for (const auto &field : fields) {
        if (field.is_null()) continue;
        Require(result.is_null() || result == field, "conflicting Qwen3.5 parameter: " + name);
        result = field;
    }
    return result;
}

/** 实数最终传给同版本模型的 float 参数，拒绝溢出、零和非数值。 */
double Positive(const Json &field, const std::string &name, double fallback) {
    if (field.is_null()) return fallback;
    const double value = field.number_value();
    Require(field.is_number() && std::isfinite(value) && value >= std::numeric_limits<float>::min() &&
            value <= std::numeric_limits<float>::max(), "invalid Qwen3.5 " + name);
    return value;
}

/**
 * 解析文本层使用的位置编码，默认值与同版本 FP16 前向一致。
 * @param root HF 外层配置。
 * @param text 嵌套文本配置，平铺文件中和 root 相同。
 * @param c 已填入全注意力头尺寸的本次加载配置。
 */
void ParseRope(const Json &root, const Json &text, DenseConfig &c) {
    for (auto key : {"rope_parameters", "rope_scaling"}) {
        for (const auto *source : {&root, &text})
            Require((*source)[key].is_null() || (*source)[key].is_object(), std::string("invalid ") + key);
    }
    auto parameter = [&](const char *name) {
        return Unique(name, {root[name], text[name], root["rope_parameters"][name], text["rope_parameters"][name]});
    };
    c.theta = Positive(parameter("rope_theta"), "rope_theta", 10000.0);
    c.rotaryFactor = Positive(parameter("partial_rotary_factor"), "partial_rotary_factor", 0.25);
    Require(c.rotaryFactor <= 1, "invalid partial_rotary_factor");
    c.rotaryDim = static_cast<uint32_t>(c.headDim * c.rotaryFactor + 1e-5);
    Require(c.rotaryDim > 0 && c.rotaryDim % 2 == 0, "invalid Qwen3.5 rotary dimension");

    const auto &outer = root["rope_scaling"];
    const auto &inner = text["rope_scaling"];
    const auto type = Unique("rope_type", {parameter("rope_type"), outer["type"], inner["type"],
                                          outer["rope_type"], inner["rope_type"]});
    c.ropeType = type.is_null() ? "default" : type.string_value();
    Require(c.ropeType == "default" || c.ropeType == "linear" || c.ropeType == "dynamic",
            "unsupported Qwen3.5 rope_type");
    const auto factor = Unique("rope_scaling.factor", {outer["factor"], inner["factor"],
        root["rope_parameters"]["factor"], text["rope_parameters"]["factor"]});
    c.ropeScale = Positive(factor, "rope_scaling.factor", 1.0);
    if (c.ropeType != "default") {
        Require(!factor.is_null(), "missing rope_scaling.factor");
        // 当前同版加载器识别这两种类型来源，缩放系数只从 rope_scaling 读取。
        Require((!outer["type"].is_null() || !inner["type"].is_null() ||
                 !root["rope_parameters"]["rope_type"].is_null()) &&
                (!outer["factor"].is_null() || !inner["factor"].is_null()),
                "unsupported Qwen3.5 rope scaling layout");
    }

    const auto sections = parameter("mrope_section");
    const uint32_t pairs = c.rotaryDim / 2;
    if (sections.is_null()) {
        const auto base = pairs / 3;
        c.sections = pairs == 32 ? std::array<uint32_t, 3>{11, 11, 10}
                                 : std::array<uint32_t, 3>{base, base, pairs - 2 * base};
    } else {
        Require(sections.is_array() && sections.array_items().size() == 3, "invalid mrope_section");
        uint64_t sum = 0;
        for (size_t i = 0; i < c.sections.size(); ++i) {
            const auto n = checkpoint::Integer(sections[i], "mrope_section");
            Require(n <= pairs, "invalid mrope_section");
            sum += n;
            c.sections[i] = static_cast<uint32_t>(n);
        }
        Require(sum == pairs, "mrope_section does not cover rotary dimension");
    }
}

/** 显式层序优先，只有未提供层序时才按配置周期展开。 */
std::string LayerOrder(const Json &text) {
    const auto count = Dimension(text, "num_hidden_layers", 1024);
    std::string order;
    if (text["layer_types"].is_array()) {
        Require(text["layer_types"].array_items().size() == count, "Qwen3.5 layer_types length mismatch");
        for (const auto &layer : text["layer_types"].array_items()) {
            if (layer.string_value() == "full_attention") order.push_back('F');
            else if (layer.string_value() == "linear_attention") order.push_back('L');
            else throw std::invalid_argument("unsupported Qwen3.5 layer type");
        }
    } else {
        Require(!text.object_items().count("layer_types"), "invalid layer_types");
        const auto interval = Dimension(text, "full_attention_interval", count);
        for (uint32_t i = 1; i <= count; ++i) order.push_back(i % interval == 0 ? 'F' : 'L');
    }
    Require(order.find('F') != std::string::npos && order.find('L') != std::string::npos,
            "expected Qwen3.5 hybrid attention");
    return order;
}
} // namespace

DenseConfig ReadDenseConfig(const LoadParams &p) {
    const auto root = checkpoint::ReadModelConfig(p.modelDir);
    Require(!root.object_items().count("text_config") || root["text_config"].is_object(), "invalid text_config");
    const auto &text = root["text_config"].is_object() ? root["text_config"] : root;
    Require(p.modelType == "qwen3_5" && root["model_type"].string_value() == p.modelType &&
            (!text.object_items().count("model_type") || text["model_type"].string_value() == "qwen3_5_text" ||
             text["model_type"].string_value() == "qwen3_5"), "expected dense Qwen3.5 text model");
    for (const auto *source : {&root, &text}) {
        Require((*source)["quantization_config"].is_null(), "expected unquantized dense Qwen3.5 text model");
        for (auto key : {"num_experts", "num_experts_per_tok"}) {
            const auto &n = (*source)[key];
            Require(n.is_null() || checkpoint::Integer(n, key) == 0, "expected dense Qwen3.5 without experts");
        }
    }
    // 同版 HF 加载器会展平文本字段。若外层还有同名参数，不允许它覆盖已验的文本尺寸。
    for (auto key : {"vocab_size", "hidden_size", "intermediate_size", "max_position_embeddings",
                     "num_hidden_layers", "num_attention_heads", "num_key_value_heads", "head_dim",
                     "linear_num_key_heads", "linear_num_value_heads", "linear_key_head_dim",
                     "linear_value_head_dim", "linear_conv_kernel_dim", "layer_types", "full_attention_interval"}) {
        if (&text != &root && root.object_items().count(key))
            Require(root[key] == text[key], std::string("conflicting Qwen3.5 parameter: ") + key);
    }

    DenseConfig c;
    c.normEps = Positive(Unique("rms_norm_eps", {root["rms_norm_eps"], text["rms_norm_eps"]}), "rms_norm_eps", 1e-6);
    c.vocab = Dimension(text, "vocab_size", 250000);
    c.hidden = Dimension(text, "hidden_size");
    c.mlp = Dimension(text, "intermediate_size");
    c.maxPositions = Dimension(text, "max_position_embeddings", 16777216);
    c.qHeads = Dimension(text, "num_attention_heads");
    c.kvHeads = Dimension(text, "num_key_value_heads");
    c.headDim = Dimension(text, "head_dim");
    c.keyHeads = Dimension(text, "linear_num_key_heads");
    c.valueHeads = Dimension(text, "linear_num_value_heads");
    c.keyDim = Dimension(text, "linear_key_head_dim");
    c.valueDim = Dimension(text, "linear_value_head_dim");
    c.kernel = Dimension(text, "linear_conv_kernel_dim");
    Require(c.valueHeads % c.keyHeads == 0, "incompatible attention layout: TP=" +
            std::to_string(p.parallel.world) + " linear K heads=" + std::to_string(c.keyHeads) +
            " must divide V heads=" + std::to_string(c.valueHeads));
    Require(c.qHeads % c.kvHeads == 0 && c.kernel == 4 && c.maxPositions >= 2048,
            "incompatible attention layout or context length");
    const uint64_t full = 2ULL * (c.qHeads + c.kvHeads) * c.headDim;
    const uint64_t linear = 2ULL * c.keyHeads * c.keyDim + 2ULL * c.valueHeads * c.valueDim;
    Require(std::max(full, linear) <= uint64_t(INT32_MAX), "Qwen3.5 merged projection exceeds tensor dimensions");

    const auto tie = Unique("tie_word_embeddings", {root["tie_word_embeddings"], text["tie_word_embeddings"]});
    Require(tie.is_null() || tie.is_bool(), "invalid tie_word_embeddings");
    c.tied = tie.bool_value();
    if (p.options.mtp) {
        const auto layers = Unique("mtp_num_hidden_layers", {root["mtp_num_hidden_layers"],
                                                             text["mtp_num_hidden_layers"]});
        Require(layers.is_number() && checkpoint::Integer(layers, "mtp_num_hidden_layers") == 1,
                "Qwen3.5 MTP requires one dense prediction layer");
        c.mtp = true;
    }
    c.layers = LayerOrder(text);
    ParseRope(root, text, c);
    return c;
}

} // namespace weaveinfer::distributed::qwen35

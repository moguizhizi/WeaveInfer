#include "distributed/qwen35_moe_shard_loader.h"
#include "checkpoint_index.h"
#include <algorithm>
#include <initializer_list>

namespace weaveinfer::distributed {
namespace {
using checkpoint::Json;
using checkpoint::Multiply;
using checkpoint::Require;
using Shape = std::vector<uint64_t>;

/** 只接受可由设备维度表示的正整数。 */
uint64_t Dimension(const Json &text, const std::string &name) {
    const auto n = checkpoint::Integer(text[name], name);
    Require(n && n <= std::numeric_limits<int>::max(), "invalid MoE dimension: " + name);
    return n;
}

/** 合并文本层、外层和位置编码子对象的同一字段，显式冲突时停止加载。 */
Json Unique(const std::string &key, std::initializer_list<Json> values) {
    Json result;
    for (const auto &value : values) {
        if (value.is_null()) continue;
        Require(result.is_null() || result == value, "conflicting MoE parameter: " + key);
        result = value;
    }
    return result;
}

/** 只接受 FP32 可表示的正参数，避免位置或归一化产生无效结果。 */
float Positive(const Json &v, const std::string &name, float fallback) {
    if (v.is_null()) return fallback;
    const auto x = v.number_value();
    Require(v.is_number() && std::isfinite(x) && x >= std::numeric_limits<float>::min() &&
            x <= std::numeric_limits<float>::max(), "invalid MoE parameter: " + name);
    return static_cast<float>(x);
}

/** 解析 MoE 文本前向所需尺寸和位置参数，先检查通道乘积，再收窄到算子索引宽度。 */
void AttentionConfig(const Json &root, const Json &text, Qwen35MoeText &p) {
    p.positions = Dimension(text, "max_position_embeddings");
    p.queries = Dimension(text, "num_attention_heads");
    p.kv = Dimension(text, "num_key_value_heads");
    p.headDim = Dimension(text, "head_dim");
    p.keyHeads = Dimension(text, "linear_num_key_heads");
    p.valueHeads = Dimension(text, "linear_num_value_heads");
    p.keyDim = Dimension(text, "linear_key_head_dim");
    p.valueDim = Dimension(text, "linear_value_head_dim");
    p.kernel = Dimension(text, "linear_conv_kernel_dim");
    Require(p.queries % p.kv == 0 && p.valueHeads % p.keyHeads == 0, "invalid MoE attention heads");
    Require(2ull * p.queries * p.headDim <= INT32_MAX &&
            2ull * p.keyHeads * p.keyDim + uint64_t(p.valueHeads) * p.valueDim <= INT32_MAX,
            "MoE attention channel overflow");

    for (const auto *obj : {&root, &text}) {
        for (const auto *key : {"rope_parameters", "rope_scaling"})
            Require((*obj)[key].is_null() || (*obj)[key].is_object(), "invalid MoE position config");
    }
    auto parameter = [&](const std::string &key) {
        return Unique(key, {root[key], text[key], root["rope_parameters"][key], text["rope_parameters"][key]});
    };
    const auto &a = root["rope_scaling"], &b = text["rope_scaling"];
    const auto type = Unique("rope_type", {parameter("rope_type"), a["type"], b["type"], a["rope_type"], b["rope_type"]});
    p.ropeType = type.is_null() ? "default" : type.string_value();
    Require(p.ropeType == "default" || p.ropeType == "linear" || p.ropeType == "dynamic", "invalid MoE rope type");
    const auto scale = Unique("rope_scale", {a["factor"], b["factor"], root["rope_parameters"]["factor"],
                                             text["rope_parameters"]["factor"]});
    Require(p.ropeType == "default" || !scale.is_null(), "missing MoE rope scale");
    p.ropeScale = Positive(scale, "rope_scale", 1.f);
    p.theta = Positive(parameter("rope_theta"), "rope_theta", 10000.f);
    p.epsilon = Positive(Unique("rms_norm_eps", {root["rms_norm_eps"], text["rms_norm_eps"]}), "rms_norm_eps", 1e-6f);
    const auto fraction = Positive(parameter("partial_rotary_factor"), "partial_rotary_factor", 0.25f);
    Require(fraction <= 1, "invalid MoE rotary fraction");
    p.rotary = uint32_t(double(p.headDim) * fraction + 1e-5);
    Require(p.rotary && !(p.rotary % 2) && p.rotary <= p.headDim, "invalid MoE rotary dimension");
}

/** 在建立索引前核对架构、路由规模和外层配置，拒绝稠密模型或量化权重。 */
const Json &ParseModel(const Json &root, Qwen35MoeShardPlan &p) {
    const bool nested = root.object_items().count("text_config");
    const auto &text = nested ? root["text_config"] : root;
    const auto type = root["model_type"].string_value();
    Require(type == "qwen3_5_moe" || (!nested && type == "qwen3_5_moe_text"), "expected qwen3_5_moe");
    Require(text.is_object() && (!nested || text["model_type"].string_value() == "qwen3_5_moe_text"),
            "invalid MoE text_config");
    Require(root["quantization_config"].is_null() && text["quantization_config"].is_null(),
            "unsupported MoE quantization");
    if (nested) {
        for (const auto &[name, value] : text.object_items()) {
            if (name == "model_type" || !root.object_items().count(name)) continue;
            if (name == "tie_word_embeddings" || name == "layer_types" || name == "mlp_only_layers" ||
                name == "full_attention_interval" || name == "decoder_sparse_step" || name == "norm_topk_prob" ||
                name.find("num_") == 0 || name.find("linear_") == 0 || name == "head_dim" ||
                name == "vocab_size" || name == "max_position_embeddings" || name == "hidden_size" || name.find("intermediate_size") != std::string::npos)
                Require(root[name] == value, "conflicting MoE parameter: " + name);
        }
    }

    AttentionConfig(root, text, p);
    p.hidden = Dimension(text, "hidden_size");
    p.vocab = Dimension(text, "vocab_size");
    p.experts = Dimension(text, "num_experts");
    p.topK = Dimension(text, "num_experts_per_tok");
    p.expertWidth = Dimension(text, "moe_intermediate_size");
    if (text.object_items().count("norm_topk_prob")) {
        Require(text["norm_topk_prob"].is_bool(), "invalid MoE norm_topk_prob");
        p.normalize = text["norm_topk_prob"].bool_value();
    }
    if (!text["shared_expert_intermediate_size"].is_null())
        p.sharedWidth = checkpoint::Integer(text["shared_expert_intermediate_size"], "shared_expert_intermediate_size");
    Require(p.sharedWidth <= std::numeric_limits<int>::max() && p.topK <= p.experts, "invalid MoE expert dimensions");
    return text;
}

/** 加载期间临时核对全部专家的源布局，同时收集本卡读取任务。引用仅在构造读取器期间有效。 */
struct Planner {
    const checkpoint::Sources &sources;  ///< 全局只读文件元数据。
    Qwen35MoeShardPlan &p;               ///< 当前构造中的本卡计划。
    std::set<std::string> seen;          ///< 每个源只声明一次，包含其他卡的逐专家权重。

    /** 核对完整源形状。未分配给本卡的专家也须有合法元数据。 */
    void Check(const std::string &name, const Shape &shape) {
        const auto source = sources.find(name);
        Require(source != sources.end(), "missing MoE tensor: " + name);
        Require(source->second.shape == shape, "unexpected MoE shape: " + name);
        Require(seen.insert(name).second, "duplicate MoE source: " + name);
    }

    /** 把连续的完整源行加入本卡计划，三维专家权重保留后两个轴。 */
    void Rows(const std::string &name, const std::string &source, uint64_t begin, uint64_t count) {
        auto shape = sources.at(source).shape;
        shape[0] = count;
        uint64_t width = 1;
        for (size_t i = 1; i < shape.size(); ++i) width = Multiply(width, shape[i]);
        auto tensor = checkpoint::MakeTensor(sources, name, shape, {{source, begin, begin + count, 0, width}});
        Require(tensor.bytes <= std::numeric_limits<uint64_t>::max() - p.tensorBytes, "MoE weight size overflow");
        p.tensorBytes += tensor.bytes;
        p.tensors.push_back(std::move(tensor));
    }

    /** 普通权重由所有卡完整读取，分离的路由专家只由归属卡读取。 */
    void Whole(const std::string &name, const Shape &shape, bool local = true) {
        Check(name, shape);
        if (local) Rows(name, name, 0, shape[0]);
    }

    /** 处理稠密 MLP、共享专家和独立存放的路由专家。 */
    void Mlp(const std::string &base, uint64_t width, bool local = true) {
        Whole(base + "gate_proj.weight", {width, p.hidden}, local);
        Whole(base + "up_proj.weight", {width, p.hidden}, local);
        Whole(base + "down_proj.weight", {p.hidden, width}, local);
    }

    /** 每层只允许一种路由专家源布局，三维打包按全局专家编号直接截取。 */
    void Sparse(const std::string &base, bool first) {
        Whole(base + "gate.weight", {p.experts, p.hidden});
        if (p.sharedWidth) {
            Whole(base + "shared_expert_gate.weight", {1, p.hidden});
            Mlp(base + "shared_expert.", p.sharedWidth);
        }

        const auto experts = base + "experts.";
        const auto gateUp = experts + "gate_up_proj", down = experts + "down_proj";
        if (sources.count(gateUp) || sources.count(down)) {
            Check(gateUp, {p.experts, 2 * p.expertWidth, p.hidden});
            Check(down, {p.experts, p.hidden, p.expertWidth});
            for (uint64_t id = p.rank; id < p.experts; id += p.world) {
                if (first) p.localExperts.push_back(id);
                const auto prefix = experts + std::to_string(id);
                Rows(prefix + ".gate_up_proj", gateUp, id, 1);
                Rows(prefix + ".down_proj", down, id, 1);
            }
        } else {
            for (uint64_t id = 0; id < p.experts; ++id) {
                const bool local = id % p.world == uint64_t(p.rank);
                Mlp(experts + std::to_string(id) + ".", p.expertWidth, local);
                if (first && local) p.localExperts.push_back(id);
            }
        }
    }

    /** Attention TP=1 时各副本持有本层所有头、归一化和卷积权重。 */
    void Attention(const std::string &layer, bool full) {
        const auto h = p.hidden;
        Whole(layer + "input_layernorm.weight", {h});
        Whole(layer + "post_attention_layernorm.weight", {h});
        if (full) {
            const auto base = layer + "self_attn.";
            const auto q = p.queries, kv = p.kv, d = p.headDim;
            Whole(base + "q_proj.weight", {2 * q * d, h});
            Whole(base + "k_proj.weight", {kv * d, h});
            Whole(base + "v_proj.weight", {kv * d, h});
            Whole(base + "o_proj.weight", {h, q * d});
            Whole(base + "q_norm.weight", {d});
            Whole(base + "k_norm.weight", {d});
        } else {
            const auto base = layer + "linear_attn.";
            const auto v = p.valueHeads, d = p.valueDim, vw = v * d;
            const auto width = 2 * p.keyHeads * p.keyDim + vw;
            Whole(base + "in_proj_qkv.weight", {width, h});
            Whole(base + "in_proj_z.weight", {vw, h});
            Whole(base + "in_proj_a.weight", {v, h});
            Whole(base + "in_proj_b.weight", {v, h});
            Whole(base + "conv1d.weight", {width, 1, p.kernel});
            Whole(base + "A_log", {v});
            Whole(base + "dt_bias", {v});
            Whole(base + "norm.weight", {d});
            Whole(base + "out_proj.weight", {h, vw});
        }
    }

    /** 词表在本卡完整保留，绑定输出未单独存储时不重复计费。 */
    void Vocabulary(bool tied) {
        const bool nested = sources.count("model.language_model.embed_tokens.weight");
        Require(nested != bool(sources.count("model.embed_tokens.weight")), "missing or ambiguous MoE embedding");
        p.prefix = nested ? "model.language_model." : "model.";
        const auto embedding = p.prefix + "embed_tokens.weight";
        Whole(embedding, {p.vocab, p.hidden});
        Whole(p.prefix + "norm.weight", {p.hidden});
        p.output = tied && !sources.count("lm_head.weight") ? embedding : "lm_head.weight";
        if (p.output != embedding) Whole(p.output, {p.vocab, p.hidden});
    }

    /** 显式注意力层序优先，稠密 MLP 层不持有路由专家。 */
    void Layers(const Json &text) {
        const auto layers = Dimension(text, "num_hidden_layers");
        const auto &types = text["layer_types"];
        const bool listed = text.object_items().count("layer_types");
        Require(layers <= sources.size() && (!listed || (types.is_array() && types.array_items().size() == layers)),
                "invalid MoE layer count");
        const auto interval = listed ? 0 : Dimension(text, "full_attention_interval");
        const auto step = text["decoder_sparse_step"].is_null() ? 1 : Dimension(text, "decoder_sparse_step");
        const auto &dense = text["mlp_only_layers"];
        Require(dense.is_null() || dense.is_array(), "invalid mlp_only_layers");
        std::set<uint64_t> excluded;
        for (const auto &item : dense.array_items()) {
            const auto index = checkpoint::Integer(item, "mlp_only_layers");
            Require(index < layers && excluded.insert(index).second, "invalid MoE dense layer");
        }

        bool sparse = false;
        for (uint64_t i = 0; i < layers; ++i) {
            const auto layer = p.prefix + "layers." + std::to_string(i) + ".";
            const auto kind = listed ? types.array_items()[i].string_value() :
                              ((i + 1) % interval ? "linear_attention" : "full_attention");
            Require(kind == "linear_attention" || kind == "full_attention", "invalid MoE attention type");
            const bool full = kind == "full_attention";
            const bool localMlp = excluded.count(i) || (i + 1) % step;
            const auto denseWidth = localMlp ? uint32_t(Dimension(text, "intermediate_size")) : 0u;
            p.layers.push_back({full, full ? p.fullLayers++ : p.linearLayers++, denseWidth});
            Attention(layer, full);
            if (localMlp) {
                Mlp(layer + "mlp.", denseWidth);
                continue;
            }

            Sparse(layer + "mlp.", !sparse);
            sparse = true;
        }
        Require(sparse, "missing MoE sparse layer");

        // 预测层使用专有的全注意力和专家，不占用主模型层号或公共 KV 页。
        if (p.draftLimit) {
            Require(p.hidden <= INT32_MAX / 2, "invalid MoE prediction input width");
            Whole("mtp.fc.weight", {p.hidden, 2ull * p.hidden});
            Whole("mtp.pre_fc_norm_embedding.weight", {p.hidden});
            Whole("mtp.pre_fc_norm_hidden.weight", {p.hidden});
            Whole("mtp.norm.weight", {p.hidden});
            Attention("mtp.layers.0.", true);
            Sparse("mtp.layers.0.mlp.", false);
        }
        for (const auto &[name, source] : sources) {
            if (seen.count(name) || name.rfind("model.visual.", 0) == 0 || name.rfind("visual.", 0) == 0 ||
                (!p.draftLimit && name.rfind("mtp.", 0) == 0)) continue;
            throw std::runtime_error("unexpected MoE tensor: " + name);
        }
    }
};
} // namespace

Qwen35MoeShardLoader::Qwen35MoeShardLoader(const std::string &directory, int rank, int world, uint32_t mtp) {
    Require(!directory.empty() && rank >= 0 && rank < world, "invalid MoE rank/world");
    plan.rank = rank;
    plan.world = world;
    const auto path = std::filesystem::absolute(directory);
    const auto config = checkpoint::ReadModelConfig(path);
    const auto &text = ParseModel(config, plan);
    if (mtp) {
        const auto depth = Unique("mtp_num_hidden_layers", {config["mtp_num_hidden_layers"],
                                                            text["mtp_num_hidden_layers"]});
        Require(world == 1 && depth.is_number() && checkpoint::Integer(depth, "mtp_num_hidden_layers") == 1,
                "Qwen3.5 MoE MTP requires one sparse prediction layer on a single GPU");
        plan.draftLimit = std::min(mtp, Qwen35MoeText::maxDrafts);
    }
    const auto &tie = text["tie_word_embeddings"].is_null() ? config["tie_word_embeddings"] : text["tie_word_embeddings"];
    Require(tie.is_null() || tie.is_bool(), "invalid MoE tie_word_embeddings");

    checkpoint::Index index;
    index.IndexDirectory(path, 5);
    sources = std::move(index.sources);
    Planner planner{sources, plan, {}};
    planner.Vocabulary(tie.bool_value());
    planner.Layers(text);
    for (size_t i = 0; i < plan.tensors.size(); ++i)
        Require(positions.emplace(plan.tensors[i].name, i).second, "duplicate local MoE target");
}

std::vector<ShardSlice> Qwen35MoeShardLoader::WeightReport(int rank, int world) const {
    Require(rank >= 0 && rank < world && (plan.world == 1 || (rank == plan.rank && world == plan.world)),
            "invalid MoE report topology");
    const uint64_t first = rank, stride = world;
    const auto local = first < plan.experts ? 1 + (plan.experts - 1 - first) / stride : 0;
    const auto selector = "[" + std::to_string(rank) + ":" + std::to_string(plan.experts) +
                          ":" + std::to_string(world) + "].";
    std::vector<ShardSlice> result;
    size_t index = 0;
    auto next = [&]() -> const ShardSlice & {
        const auto &tensor = plan.tensors.at(index++);
        Require(tensor.slices.size() == 1, "invalid MoE source count for " + tensor.name);
        return tensor.slices.front();
    };

    // Worker 检查本地每个专家；协调器沿完整索引逐层取对应子序列。
    // 打包源按选中后的逻辑专家行计，分离源保留单矩阵行列形状。
    const std::string marker = ".mlp.experts.";
    while (index < plan.tensors.size()) {
        const auto &name = plan.tensors[index].name;
        const auto pos = name.find(marker);
        if (pos == std::string::npos) {
            result.push_back(next());
            continue;
        }

        const auto base = name.substr(0, pos + marker.size());
        const bool packed = name == base + std::to_string(plan.rank) + ".gate_up_proj";
        const auto projections = packed ? std::vector<std::string>{"gate_up_proj", "down_proj"} :
            std::vector<std::string>{"gate_proj.weight", "up_proj.weight", "down_proj.weight"};
        uint64_t selected = 0;
        for (uint64_t id = plan.rank; id < plan.experts; id += plan.world) {
            // 全量索引会被每个目标 Rank 查一次，仅在归属卡展开检查该专家的投影。
            if (id % stride != first) {
                Require(index <= plan.tensors.size() && projections.size() <= plan.tensors.size() - index,
                        "missing MoE expert projections for " + base);
                index += projections.size();
                continue;
            }
            for (size_t part = 0; part < projections.size(); ++part) {
                const auto target = base + std::to_string(id) + "." + projections[part];
                Require(plan.tensors.at(index).name == target, "missing MoE expert target " + target);
                const auto &actual = next();
                const auto rows = part + 1 == projections.size() ? plan.hidden : plan.expertWidth;
                const auto cols = part + 1 == projections.size() ? plan.expertWidth : plan.hidden;
                const auto width = packed ? Multiply(Multiply(rows, cols), part ? 1 : 2) : cols;
                Require(actual.source == (packed ? base + projections[part] : target) &&
                        actual.rowBegin == (packed ? id : 0) && actual.rowEnd == (packed ? id + 1 : rows) &&
                        !actual.columnBegin && actual.columnEnd == width, "wrong MoE slice for " + target);
                if (selected) continue;
                auto &slice = result.emplace_back(actual);
                if (world > 1) slice.source = base + selector + projections[part];
                else if (!packed)
                    slice.source = base + "[0," + std::to_string(plan.experts) + ")." + projections[part];
                if (packed) {
                    slice.rowBegin = 0;
                    slice.rowEnd = local;
                }
            }
            ++selected;
        }
        Require(selected == local, "incomplete MoE expert sequence for " + base);
    }
    return result;
}

LoadedShardTensor Qwen35MoeShardLoader::LoadTensor(const std::string &name, uint64_t maxBytes) const {
    const auto it = positions.find(name);
    Require(it != positions.end(), "unknown local MoE tensor: " + name);
    return checkpoint::ReadTensor(sources, plan.tensors.at(it->second), maxBytes, plan.rank);
}

} // namespace weaveinfer::distributed

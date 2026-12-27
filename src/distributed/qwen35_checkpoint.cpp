#include "qwen35_checkpoint.h"
#include "checkpoint_index.h"
#include <charconv>

namespace weaveinfer::distributed::qwen35 {
namespace {
using checkpoint::Require;

/** 按完整单位切分一个轴，不能整除时较小 Rank 多分一个单位。 */
Slice Split(uint32_t units, uint32_t rank, uint32_t world) {
    Require(world && rank < world && units >= world, "empty Qwen3.5 slice or invalid rank/world");
    return {units / world * rank + std::min(rank, units % world),
            units / world + uint32_t(rank < units % world)};
}

/** 将已核对总宽度的头区间转换为通道区间，offset 是融合投影中该段的起点。 */
Slice Channels(Slice heads, uint32_t width, uint32_t offset = 0) {
    return {offset + heads.begin * width, heads.count * width};
}

/**
 * 按 KV 组分配全注意力头。卡数超过 KV 头数时拆分组内 Q，复制这一组的 KV。
 * @param c 完整头数及整除关系已经校验的模型配置。
 * @param p 当前 Worker 的组内身份。
 * @return 本卡 Q 头范围以及依赖的 KV 头范围，均以全局头号计。
 */
std::pair<Slice, Slice> FullHeads(const DenseConfig &c, const ParallelConfig &p) {
    const auto ratio = c.qHeads / c.kvHeads;
    if (p.world <= c.kvHeads) {
        auto kv = Split(c.kvHeads, p.rank, p.world);
        return {Channels(kv, ratio), kv};
    }
    Require(p.world <= c.qHeads, "TP exceeds Qwen3.5 query heads");
    // 将 Rank 分给 KV 头，余数优先落在前面的 KV 组。
    const auto base = p.world / c.kvHeads;
    const auto extra = p.world % c.kvHeads;
    const auto boundary = (base + 1) * extra;
    const auto head = p.rank < boundary ? p.rank / (base + 1) : extra + (p.rank - boundary) / base;
    const auto group = Split(p.world, head, c.kvHeads);
    auto q = Split(ratio, p.rank - group.begin, group.count);
    q.begin += head * ratio;
    return {q, {head, 1}};
}

/**
 * 以输入词表识别文本权重前缀，并核对所有文本层号和结构。只检查文本命名空间，跳过视觉分支。
 * @param index 已验证数据区间的分片索引。
 * @param layers 按层号展开的注意力类型。
 * @return 唯一的文本前缀。混用前缀、越界层及错投给稠密模型的专家权重均拒绝加载。
 */
std::string TextPrefix(const checkpoint::Index &index, const std::string &layers) {
    std::string prefix;
    for (const std::string candidate : {"model.language_model.", "model."}) {
        if (!index.sources.count(candidate + "embed_tokens.weight")) continue;
        Require(prefix.empty(), "ambiguous Qwen3.5 text weight prefix");
        prefix = candidate;
    }
    Require(!prefix.empty(), "missing tensor: Qwen3.5 embed_tokens.weight");
    for (const std::string candidate : {"model.language_model.", "model."}) {
        const auto base = candidate + "layers.";
        for (auto it = index.sources.lower_bound(base); it != index.sources.end(); ++it) {
            const auto &name = it->first;
            if (name.compare(0, base.size(), base) != 0) break;
            Require(candidate == prefix, "mixed Qwen3.5 text weight prefixes: " + name);
            size_t layer = 0;
            const auto *end = name.data() + name.size();
            auto parsed = std::from_chars(name.data() + base.size(), end, layer);
            Require(parsed.ec == std::errc{} && parsed.ptr != end && *parsed.ptr == '.' &&
                    layer < layers.size(), "invalid Qwen3.5 layer index: " + name);
            const auto field = name.substr(parsed.ptr + 1 - name.data());
            Require(field.rfind(layers[layer] == 'F' ? "linear_attn." : "self_attn.", 0) != 0,
                    "unexpected attention weights: " + name);
            Require(field != "mlp.gate.weight" && field.rfind("mlp.experts.", 0) != 0 &&
                    field.rfind("mlp.shared_expert", 0) != 0, "unexpected expert weights: " + name);
        }
    }
    return prefix;
}

/**
 * 将 HF 原张量的形状、精度、所在文件和本卡取用范围绑定到同一个模型实例。
 * @param index 本次解析的 safetensors 文件头，不读取内容。
 * @param layout 当前正在构造的本卡计划。
 * @param name 带完整前缀的 HF 张量名。
 * @param shape 预期全局形状，矩阵为 [输出通道, 输入通道]，卷积为 [通道, 1, 核宽]。
 * @param ranges 本卡所需的连续段，空列表表示完整复制。
 * @param axis 切分轴，默认按第 0 维。
 */
void Add(const checkpoint::Index &index, DenseLayout &layout, const std::string &name,
         std::vector<uint64_t> shape, std::vector<Slice> ranges = std::vector<Slice>{}, uint32_t axis = 0) {
    const auto it = index.sources.find(name);
    Require(it != index.sources.end(), "missing tensor: " + name);
    const auto &source = it->second;
    Require(source.shape == shape && axis < shape.size(), "unexpected shape: " + name);
    if (ranges.empty()) ranges.push_back({0, static_cast<uint32_t>(shape[axis])});
    uint64_t end = 0;
    for (const auto &part : ranges) {
        Require(part.count && part.begin >= end && uint64_t(part.begin) + part.count <= shape[axis],
                "invalid Qwen3.5 slice: " + name);
        end = uint64_t(part.begin) + part.count;
    }
    layout.sources.emplace(name, source);
    TensorPlan plan{axis, std::move(ranges)};
    Require(layout.tensors.emplace(name, std::move(plan)).second, "duplicate planned tensor: " + name);
}

/** 按配置层序记录两类注意力及稠密前馈层的本卡范围。所有尺寸在配置解析时做过溢出检查。 */
void PlanLayers(const checkpoint::Index &index, const ParallelConfig &p, DenseLayout &layout) {
    const auto &c = layout.config;
    const auto [qHeads, kvHeads] = FullHeads(c, p);
    const auto q = Channels(qHeads, c.headDim);
    const auto kv = Channels(kvHeads, c.headDim);
    const auto keys = Split(c.keyHeads, p.rank, p.world);
    const auto values = Channels(keys, c.valueHeads / c.keyHeads);
    const auto v = Channels(values, c.valueDim);
    const auto kWidth = c.keyHeads * c.keyDim, vWidth = c.valueHeads * c.valueDim;
    const std::vector<Slice> qkv{Channels(keys, c.keyDim), Channels(keys, c.keyDim, kWidth),
                                 Channels(values, c.valueDim, 2 * kWidth)};
    const auto mlp = Split(c.mlp, p.rank, p.world);
    const auto h = c.hidden;
    for (size_t i = 0; i < c.layers.size(); ++i) {
        const auto layer = layout.prefix + "layers." + std::to_string(i) + ".";
        const bool full = c.layers[i] == 'F';

        Add(index, layout, layer + "input_layernorm.weight", {h});
        Add(index, layout, layer + "post_attention_layernorm.weight", {h});
        Add(index, layout, layer + "mlp.gate_proj.weight", {c.mlp, h}, {mlp});
        Add(index, layout, layer + "mlp.up_proj.weight", {c.mlp, h}, {mlp});
        Add(index, layout, layer + "mlp.down_proj.weight", {h, c.mlp}, {mlp}, 1);

        if (full) {
            const auto attn = layer + "self_attn.";
            Add(index, layout, attn + "q_proj.weight", {2 * c.qHeads * c.headDim, h},
                {Channels(qHeads, 2 * c.headDim)});
            Add(index, layout, attn + "k_proj.weight", {c.kvHeads * c.headDim, h}, {kv});
            Add(index, layout, attn + "v_proj.weight", {c.kvHeads * c.headDim, h}, {kv});
            Add(index, layout, attn + "o_proj.weight", {h, c.qHeads * c.headDim}, {q}, 1);
            Add(index, layout, attn + "q_norm.weight", {c.headDim});
            Add(index, layout, attn + "k_norm.weight", {c.headDim});
        } else {
            const auto attn = layer + "linear_attn.";
            Add(index, layout, attn + "in_proj_qkv.weight", {2 * kWidth + vWidth, h}, qkv);
            Add(index, layout, attn + "in_proj_z.weight", {vWidth, h}, {v});
            Add(index, layout, attn + "in_proj_a.weight", {c.valueHeads, h}, {values});
            Add(index, layout, attn + "in_proj_b.weight", {c.valueHeads, h}, {values});
            Add(index, layout, attn + "conv1d.weight", {2 * kWidth + vWidth, 1, c.kernel}, qkv);
            Add(index, layout, attn + "A_log", {c.valueHeads}, {values});
            Add(index, layout, attn + "dt_bias", {c.valueHeads}, {values});
            Add(index, layout, attn + "norm.weight", {c.valueDim});
            Add(index, layout, attn + "out_proj.weight", {h, vWidth}, {v}, 1);
        }
    }
}

/** 将按轴切片展开为公共读取器使用的行列范围。卷积的非通道维必须完整保留。 */
ShardTensorPlan LocalPart(const DenseLayout &layout, const std::string &name) {
    const auto &plan = layout.tensors.at(name);
    auto shape = layout.sources.at(name).shape;
    uint64_t width = 1;
    for (size_t i = 1; i < shape.size(); ++i) width = checkpoint::Multiply(width, shape[i]);

    std::vector<ShardSlice> slices;
    uint64_t length = 0;
    for (const auto &part : plan.ranges) {
        uint64_t end = uint64_t(part.begin) + part.count;
        if (plan.axis == 0) slices.push_back({name, part.begin, end, 0, width});
        else slices.push_back({name, 0, shape[0], part.begin, end});
        length += part.count;
    }
    shape[plan.axis] = length;
    return checkpoint::MakeTensor(layout.sources, name, std::move(shape), std::move(slices));
}

/**
 * 按同版稠密前向所需名称和拼接顺序构建本卡目标。绑定输出在设备侧建立别名，不重复读取。
 * @param layout 已按原始命名空间检查过的完整文本计划。
 */
void PlanTargets(DenseLayout &layout) {
    const std::string root = "model.language_model.";
    std::set<std::string> used;
    auto add = [&](const std::string &name, std::vector<std::string> parts = std::vector<std::string>{},
                   bool fp32 = false, bool hostNorm = false) {
        const bool head = name == "lm_head.weight";
        if (parts.empty()) parts.push_back(name);
        DenseTarget target{head ? name : root + name, {}, fp32, hostNorm, {}};
        for (const auto &suffix : parts) {
            const auto source = head ? suffix : layout.prefix + suffix;
            Require(used.insert(source).second, "duplicate text weight: " + source);
            auto part = LocalPart(layout, source);
            if (target.shape.empty()) {
                target.shape = part.shape;
            } else {
                Require(target.shape.size() == 2 && part.shape.size() == 2 && target.shape[1] == part.shape[1],
                        "incompatible projection layout: " + source);
                target.shape[0] += part.shape[0];
            }
            target.parts.push_back(std::move(part));
        }
        for (auto dim : target.shape)
            Require(dim && dim <= std::numeric_limits<int>::max(), "invalid local dimension: " + name);
        layout.targets.push_back(std::move(target));
    };

    add("embed_tokens.weight");
    if (layout.output == "lm_head.weight") add(layout.output);
    add("norm.weight", {}, true, true);
    for (size_t i = 0; i < layout.config.layers.size(); ++i) {
        const auto base = "layers." + std::to_string(i) + ".";
        add(base + "input_layernorm.weight", {}, true, true);
        add(base + "post_attention_layernorm.weight", {}, true, true);
        add(base + "mlp.gateup_proj.weight", {base + "mlp.gate_proj.weight", base + "mlp.up_proj.weight"});
        add(base + "mlp.down_proj.weight");
        if (layout.config.layers[i] == 'F') {
            const auto a = base + "self_attn.";
            add(a + "mergeqkv.weight", {a + "q_proj.weight", a + "k_proj.weight", a + "v_proj.weight"});
            add(a + "q_norm.weight", {}, true, true);
            add(a + "k_norm.weight", {}, true, true);
            add(a + "o_proj.weight");
        } else {
            const auto a = base + "linear_attn.";
            add(a + "in_proj_qkvzba.weight", {a + "in_proj_qkv.weight", a + "in_proj_z.weight",
                                              a + "in_proj_b.weight", a + "in_proj_a.weight"});
            add(a + "conv1d.weight", {}, true);
            add(a + "A_log", {}, true);
            add(a + "dt_bias", {}, true);
            add(a + "norm.weight", {}, true);
            add(a + "out_proj.weight");
        }
    }
    Require(used.size() == layout.tensors.size(), "incomplete Qwen3.5 target plan");
}
} // namespace

ModelInfo ReadPlan(const LoadParams &p, DenseLayout &layout) {
    DenseLayout next;
    next.config = ReadDenseConfig(p);
    const auto &c = next.config;
    const auto &tp = p.parallel;
    Require(tp.world && tp.rank < tp.world, "invalid Qwen3.5 rank/world");
    Require(tp.world <= c.keyHeads, "TP=" + std::to_string(tp.world) + " exceeds linear K heads=" +
            std::to_string(c.keyHeads) + " (replication unsupported)");
    const auto vocab = Split(c.vocab, tp.rank, tp.world);
    checkpoint::Index index;
    index.IndexDirectory(checkpoint::fs::absolute(p.modelDir), 5);
    next.prefix = TextPrefix(index, c.layers);
    const auto embedding = next.prefix + "embed_tokens.weight";
    next.output = c.tied && !index.sources.count("lm_head.weight") ? embedding : "lm_head.weight";
    Add(index, next, embedding, {c.vocab, c.hidden}, {vocab});
    Add(index, next, next.prefix + "norm.weight", {c.hidden});
    if (next.output != embedding) Add(index, next, next.output, {c.vocab, c.hidden}, {vocab});
    PlanLayers(index, tp, next);
    for (const auto &entry : index.sources) {
        const auto &name = entry.first;
        if (name.rfind(next.prefix + "layers.", 0) == 0 || name == "lm_head.bias" ||
            name == next.prefix + "norm.bias")
            Require(next.tensors.count(name), "unsupported Qwen3.5 text tensor: " + name);
    }
    next.rank = tp.rank;
    PlanTargets(next);

    ModelInfo result{p.modelType, c.layers, c.vocab, vocab.begin, vocab.count, p.limits,
                     {"text", "greedy", "chunked_prefill"}};
    layout = std::move(next);
    return result;
}

uint64_t LoadDense(const DenseLayout &layout, size_t readers, uint64_t limit, const DenseWriter &write) {
    std::vector<ShardTensorPlan> firstParts;
    for (const auto &target : layout.targets) {
        firstParts.push_back(target.parts.at(0));
        for (const auto &part : target.parts)
            Require(part.bytes <= limit, "allocation limit exceeded: " + part.name);
    }
    auto order = checkpoint::ReadOrder(layout.sources, firstParts);
    return checkpoint::LoadParallel(layout.targets.size(), readers, order, [&](size_t i) {
        const auto &target = layout.targets[i];
        uint64_t offset = 0, bytes = 0;
        for (const auto &part : target.parts) {
            auto loaded = checkpoint::ReadTensor(layout.sources, part, limit, layout.rank);
            uint64_t size = checkpoint::Multiply(part.bytes / checkpoint::ItemSize(part.dtype), target.fp32 ? 4 : 2);
            Require(size <= UINT64_MAX - offset && loaded.bytesRead <= UINT64_MAX - bytes,
                    "projection size overflow: " + target.name);
            write(i, offset, part, loaded);
            offset += size;
            bytes += loaded.bytesRead;
        }
        return bytes;
    });
}
} // namespace weaveinfer::distributed::qwen35

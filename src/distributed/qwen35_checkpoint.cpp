#include "qwen35_checkpoint.h"
#include "checkpoint_index.h"
#include "weight_trace.h"
#include <algorithm>
#include <cerrno>
#include <charconv>
#include <cstdio>
#include <cstdlib>
#include <future>
#include <iterator>
#include <memory>
#include <optional>
#include <sys/stat.h>
#include <tuple>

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
 * 仅依据配置推导原张量的全局形状和本卡取用范围，协调器和 Worker 共用。
 * @param layout 当前正在构造的本卡计划。
 * @param name 带完整前缀的 HF 张量名。
 * @param shape 预期全局形状，矩阵为 [输出通道, 输入通道]，卷积为 [通道, 1, 核宽]。
 * @param ranges 本卡所需的连续段，空列表表示完整复制。
 * @param axis 切分轴，默认按第 0 维。
 */
void Add(DenseLayout &layout, const std::string &name,
         std::vector<uint64_t> shape, std::vector<Slice> ranges = std::vector<Slice>{}, uint32_t axis = 0) {
    Require(axis < shape.size(), "invalid partition axis: " + name);
    if (ranges.empty()) ranges.push_back({0, static_cast<uint32_t>(shape[axis])});
    uint64_t end = 0;
    for (const auto &part : ranges) {
        Require(part.count && part.begin >= end && uint64_t(part.begin) + part.count <= shape[axis],
                "invalid Qwen3.5 slice: " + name);
        end = uint64_t(part.begin) + part.count;
    }
    TensorPlan plan{axis, std::move(shape), std::move(ranges)};
    Require(layout.tensors.emplace(name, std::move(plan)).second, "duplicate planned tensor: " + name);
}

/**
 * 根据模型配置与本卡身份划定完整头组，先于权重索引解析和张量读取。
 * @param p 本卡在普通 TP 组内的编号与组大小。
 * @param layout 持有已解析的全局尺寸。所有线性层共用同一组头数和同一套分片。
 */
void PlanPartition(const ParallelConfig &p, DenseLayout &layout) {
    const auto &c = layout.config;
    Require(p.world && p.rank < p.world, "invalid Qwen3.5 rank/world");
    Require(p.world <= c.keyHeads, "TP=" + std::to_string(p.world) + " exceeds linear K heads=" +
            std::to_string(c.keyHeads) + " (replication unsupported)");
    const auto [queries, kv] = FullHeads(c, p);
    const auto keys = Split(c.keyHeads, p.rank, p.world);
    const auto values = Channels(keys, c.valueHeads / c.keyHeads);
    layout.partition = {queries, kv, keys, values, Split(c.mlp, p.rank, p.world)};
    layout.rank = p.rank;
    layout.world = p.world;
    layout.vocabulary = VocabularyShard::Plan(c.vocab, p.rank, p.world);
    layout.CheckPartition();
}

/** 按已核对的本卡头组和文件前缀展开各层权重，不重新决定分片。 */
void PlanSources(DenseLayout &layout) {
    const auto &c = layout.config;
    const auto &[qHeads, kvHeads, keys, values, mlp] = layout.partition;
    const Slice vocab{layout.vocabulary.begin, layout.vocabulary.count};
    Add(layout, layout.prefix + "embed_tokens.weight", {c.vocab, c.hidden}, {vocab});
    Add(layout, layout.prefix + "norm.weight", {c.hidden});
    if (layout.output == "lm_head.weight") Add(layout, layout.output, {c.vocab, c.hidden}, {vocab});

    const auto q = Channels(qHeads, c.headDim);
    const auto kv = Channels(kvHeads, c.headDim);
    const auto v = Channels(values, c.valueDim);
    const auto kWidth = c.keyHeads * c.keyDim, vWidth = c.valueHeads * c.valueDim;
    const std::vector<Slice> qkv{Channels(keys, c.keyDim), Channels(keys, c.keyDim, kWidth),
                                 Channels(values, c.valueDim, 2 * kWidth)};
    const auto h = c.hidden;
    if (c.mtp) {
        // 每卡从完整词向量和主模型隐藏态开始。预测层的 Q/K/V、MLP 按本卡全注意力规则切分。
        Add(layout, "mtp.fc.weight", {h, 2 * h});
        Add(layout, "mtp.pre_fc_norm_embedding.weight", {h});
        Add(layout, "mtp.pre_fc_norm_hidden.weight", {h});
        Add(layout, "mtp.norm.weight", {h});
    }
    for (size_t i = 0; i < c.layers.size() + size_t(c.mtp); ++i) {
        const bool draft = i == c.layers.size();
        const auto layer = draft ? "mtp.layers.0." : layout.prefix + "layers." + std::to_string(i) + ".";
        const bool full = draft || c.layers[i] == 'F';

        Add(layout, layer + "input_layernorm.weight", {h});
        Add(layout, layer + "post_attention_layernorm.weight", {h});
        Add(layout, layer + "mlp.gate_proj.weight", {c.mlp, h}, {mlp});
        Add(layout, layer + "mlp.up_proj.weight", {c.mlp, h}, {mlp});
        Add(layout, layer + "mlp.down_proj.weight", {h, c.mlp}, {mlp}, 1);

        if (full) {
            const auto attn = layer + "self_attn.";
            Add(layout, attn + "q_proj.weight", {2 * c.qHeads * c.headDim, h},
                {Channels(qHeads, 2 * c.headDim)});
            Add(layout, attn + "k_proj.weight", {c.kvHeads * c.headDim, h}, {kv});
            Add(layout, attn + "v_proj.weight", {c.kvHeads * c.headDim, h}, {kv});
            Add(layout, attn + "o_proj.weight", {h, c.qHeads * c.headDim}, {q}, 1);
            Add(layout, attn + "q_norm.weight", {c.headDim});
            Add(layout, attn + "k_norm.weight", {c.headDim});
        } else {
            const auto attn = layer + "linear_attn.";
            Add(layout, attn + "in_proj_qkv.weight", {2 * kWidth + vWidth, h}, qkv);
            Add(layout, attn + "in_proj_z.weight", {vWidth, h}, {v});
            Add(layout, attn + "in_proj_a.weight", {c.valueHeads, h}, {values});
            Add(layout, attn + "in_proj_b.weight", {c.valueHeads, h}, {values});
            Add(layout, attn + "conv1d.weight", {2 * kWidth + vWidth, 1, c.kernel}, qkv);
            Add(layout, attn + "A_log", {c.valueHeads}, {values});
            Add(layout, attn + "dt_bias", {c.valueHeads}, {values});
            Add(layout, attn + "norm.weight", {c.valueDim});
            Add(layout, attn + "out_proj.weight", {h, vWidth}, {v}, 1);
        }
    }
}

/** 将按轴切片展开为公共读取器使用的行列范围。卷积的非通道维必须完整保留。 */
std::vector<ShardSlice> ExpandSlices(const std::string &name, const TensorPlan &plan) {
    const auto &shape = plan.shape;
    uint64_t width = 1;
    for (size_t i = 1; i < shape.size(); ++i) width = checkpoint::Multiply(width, shape[i]);

    std::vector<ShardSlice> slices;
    for (const auto &part : plan.ranges) {
        uint64_t end = uint64_t(part.begin) + part.count;
        if (plan.axis == 0) slices.push_back({name, part.begin, end, 0, width});
        else slices.push_back({name, 0, shape[0], part.begin, end});
    }
    return slices;
}

/** 用源精度和配置确定的切分轴生成本卡读取任务。 */
ShardTensorPlan LocalPart(const DenseLayout &layout, const std::string &name) {
    const auto &plan = layout.tensors.at(name);
    auto shape = plan.shape;
    shape[plan.axis] = 0;
    for (const auto &part : plan.ranges) shape[plan.axis] += part.count;
    return checkpoint::MakeTensor(layout.sources, name, std::move(shape), ExpandSlices(name, plan));
}

/**
 * 按同版稠密前向枚举目标名称和融合顺序。绑定的输出头只建别名，不重复读取。
 * @param layout 已从配置推导的头分组和文本前缀。
 * @param visit 按目标调用，传入前向名称、原始源列表、目标精度和首次写入位置。
 */
template<class Visitor>
void VisitTargets(const DenseLayout &layout, Visitor visit) {
    const std::string root = "model.language_model.";
    auto add = [&](const std::string &name, std::vector<std::string> parts = std::vector<std::string>{},
                   bool fp32 = false, bool hostNorm = false) {
        const bool absolute = name == "lm_head.weight" || name.rfind("mtp.", 0) == 0;
        if (parts.empty()) parts.push_back(name);
        if (!absolute) for (auto &part : parts) part = layout.prefix + part;
        visit(absolute ? name : root + name, parts, fp32, hostNorm);
    };

    add("embed_tokens.weight");
    if (layout.output == "lm_head.weight") add(layout.output);
    add("norm.weight", {}, true, true);
    if (layout.config.mtp) {
        add("mtp.fc.weight");
        add("mtp.pre_fc_norm_embedding.weight", {}, true, true);
        add("mtp.pre_fc_norm_hidden.weight", {}, true, true);
        add("mtp.norm.weight", {}, true, true);
    }
    const auto layers = layout.config.layers.size();
    for (size_t i = 0; i < layers + size_t(layout.config.mtp); ++i) {
        const bool draft = i == layers;
        const auto base = draft ? "mtp.layers.0." : "layers." + std::to_string(i) + ".";
        add(base + "input_layernorm.weight", {}, true, true);
        add(base + "post_attention_layernorm.weight", {}, true, true);
        add(base + "mlp.gateup_proj.weight", {base + "mlp.gate_proj.weight", base + "mlp.up_proj.weight"});
        add(base + "mlp.down_proj.weight");
        if (draft || layout.config.layers[i] == 'F') {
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
}

/** 建立读取任务，每个源仅使用一次，融合矩阵只允许沿输出维拼接。 */
void PlanTargets(DenseLayout &layout) {
    std::set<std::string> used;
    VisitTargets(layout, [&](const std::string &name, const std::vector<std::string> &parts,
                             bool fp32, bool hostNorm) {
        DenseTarget target{name, {}, fp32, hostNorm, {}};
        for (const auto &source : parts) {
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
    });
    Require(used.size() == layout.tensors.size(), "incomplete Qwen3.5 target plan");
}

/** 在并发读取前核对目标与各源的绑定，阻止形状相同的 Gate、Up 或 Q、K 被互换。 */
void CheckBindings(const DenseLayout &layout) {
    layout.CheckPartition();
    const auto &v = layout.vocabulary;
    size_t index = 0;
    VisitTargets(layout, [&](const std::string &name, const std::vector<std::string> &parts,
                             bool fp32, bool hostNorm) {
        Require(index < layout.targets.size(), "missing weight target: " + name);
        const auto &target = layout.targets[index++];
        Require(target.name == name && target.hostNorm == hostNorm && target.parts.size() == parts.size(),
                "invalid weight target: " + name);
        Require(target.fp32 == fp32, "target precision mismatch: " + name +
                (fp32 ? " expected=F32 actual=F16" : " expected=F16 actual=F32"));
        for (size_t i = 0; i < parts.size(); ++i) {
            const auto &part = target.parts[i];
            Require(part.name == parts[i], "weight binding mismatch: " + name + " expected=" +
                    parts[i] + " actual=" + part.name);
            if (part.name == layout.prefix + "embed_tokens.weight" || part.name == "lm_head.weight") {
                Require(part.slices.size() == 1 && target.shape == std::vector<uint64_t>{v.rows, layout.config.hidden},
                        "invalid vocabulary target: " + name);
                const auto &s = part.slices.front();
                Require(s.rowBegin == v.begin && s.rowEnd == v.begin + v.count &&
                        !s.columnBegin && s.columnEnd == layout.config.hidden, "invalid slice for vocabulary: " + name);
            }
            for (const auto &slice : part.slices)
                Require(slice.source == part.name, "weight source mismatch: expected=" + part.name +
                        " actual=" + slice.source);
        }
    });
    Require(index == layout.targets.size(), "unexpected additional weight target");
}

/** 核对每个源张量的各段及段内次序，允许不同目标按任意线程完成顺序回报。 */
void CheckSlices(const DenseLayout &layout, const std::vector<ShardSlice> &actual) {
    std::map<std::string, std::vector<const ShardSlice *>> byName;
    for (const auto &slice : actual) {
        Require(layout.tensors.count(slice.source), "unexpected weight slice: " + slice.source);
        byName[slice.source].push_back(&slice);
    }

    auto describe = [](const ShardSlice &s) {
        return "rows=[" + std::to_string(s.rowBegin) + "," + std::to_string(s.rowEnd) +
               ") cols=[" + std::to_string(s.columnBegin) + "," + std::to_string(s.columnEnd) + ")";
    };
    for (const auto &[name, plan] : layout.tensors) {
        const auto expected = ExpandSlices(name, plan);
        const auto &found = byName[name];
        for (size_t i = 0; i < std::max(expected.size(), found.size()); ++i) {
            if (i < expected.size() && i < found.size()) {
                const auto &e = expected[i];
                const auto &a = *found[i];
                if (e.rowBegin == a.rowBegin && e.rowEnd == a.rowEnd &&
                    e.columnBegin == a.columnBegin && e.columnEnd == a.columnEnd) continue;
            }
            throw std::runtime_error("weight slice mismatch: " + name + " part=" + std::to_string(i) +
                " expected=" + (i < expected.size() ? describe(expected[i]) : "none") +
                " actual=" + (i < found.size() ? describe(*found[i]) : "missing"));
        }
    }
}

/** 将源张量的全局形状写入错误信息，保留各维顺序。 */
std::string ShapeText(const std::vector<uint64_t> &shape) {
    std::string text = "[";
    for (auto dim : shape) {
        if (text.size() > 1) text += ",";
        text += std::to_string(dim);
    }
    return text + "]";
}
} // namespace

void DenseLayout::CheckPartition() const {
    Require(config.kvHeads && config.keyHeads && config.qHeads && config.valueHeads &&
            config.qHeads % config.kvHeads == 0 && config.valueHeads % config.keyHeads == 0,
            "invalid dense attention groups");
    const auto expected = VocabularyShard::Plan(config.vocab, rank, world);
    const auto &v = vocabulary;
    Require(v.total == expected.total && v.begin == expected.begin && v.count == expected.count &&
            v.rows == expected.rows, "invalid Qwen3.5 vocabulary layout");
    const auto &part = partition;
    const auto expectedHeads = FullHeads(config, {0, rank, world});
    auto same = [](Slice a, Slice b) { return a.begin == b.begin && a.count == b.count; };
    // 按完整头分界复核两端，避免直接复用分配结果掩盖漏头或重叠。
    const auto boundary = [&](uint32_t index) {
        return index * (config.keyHeads / world) + std::min(index, config.keyHeads % world);
    };
    const auto first = boundary(rank), end = boundary(rank + 1);
    if (first >= end || !same(part.keys, {first, end - first}) ||
        !same(part.values, Channels(part.keys, config.valueHeads / config.keyHeads))) {
        throw std::invalid_argument("invalid dense projection partition: TP=" + std::to_string(world) +
            " rank=" + std::to_string(rank) + " linear K heads=" + std::to_string(config.keyHeads) +
            " V heads=" + std::to_string(config.valueHeads) + " expected K range=[" +
            std::to_string(first) + "," + std::to_string(end) + ") with all associated V heads");
    }
    Require(same(part.queries, expectedHeads.first) && same(part.kv, expectedHeads.second) &&
            same(part.mlp, Split(config.mlp, rank, world)), "invalid dense projection partition");
}

DenseCachePlan DenseLayout::PlanCache(uint32_t positions, uint32_t pageSize) const {
    CheckPartition();
    const auto kv = FullHistoryKV::Plan(positions, pageSize,
        CacheBytes(uint64_t(partition.kv.count) * config.headDim, sizeof(uint16_t)),
        2 * std::count(config.layers.begin(), config.layers.end(), 'F'));

    const uint64_t vWidth = uint64_t(partition.values.count) * config.valueDim;
    const uint64_t channels = 2ULL * partition.keys.count * config.keyDim + vWidth;
    const uint64_t projection = channels + vWidth + 2ULL * partition.values.count;
    if (projection > INT32_MAX || channels * config.kernel > INT32_MAX ||
        !config.keyDim || vWidth > uint64_t(INT32_MAX) / config.keyDim)
        throw std::invalid_argument("Qwen3.5 linear attention dimensions exceed int32");

    const auto linear = std::count(config.layers.begin(), config.layers.end(), 'L');
    const auto layerBytes = CacheBytes(sizeof(uint16_t), linear);
    return {kv, int(channels), int(projection), CacheBytes(channels * config.kernel, layerBytes),
            CacheBytes(vWidth * config.keyDim, layerBytes)};
}

namespace {
using Path = checkpoint::fs::path;

/** 设备号、文件号、长度及纳秒级修改和状态时间。仅可选索引允许缺失。 */
using FileStamp = std::tuple<dev_t, ino_t, off_t, time_t, long, time_t, long>;

/** 获取跟随符号链接后的文件身份，防止预读与后续读取混入两份快照。 */
std::optional<FileStamp> Stamp(const Path &path) {
    struct stat st{};
    if (::stat(path.c_str(), &st) != 0) {
        if (errno == ENOENT) return std::nullopt;
        throw std::runtime_error("cannot inspect Qwen3.5 checkpoint: " + path.string());
    }
    return FileStamp{st.st_dev, st.st_ino, st.st_size, st.st_mtim.tv_sec, st.st_mtim.tv_nsec,
                     st.st_ctim.tv_sec, st.st_ctim.tv_nsec};
}

/**
 * 启动预读和普通加载共用布局推导，预读时同时登记文件快照。
 * @param p 当前 Worker 的目录、模型架构和分片身份。
 * @param layout 通过全部布局校验后才写入本卡读取计划。
 * @param observe 在读取前记录每个依赖文件的身份，普通加载可为空。
 * @return 该分片的模型信息，文件不完整或计划不合法时抛出异常。
 */
ModelInfo BuildPlan(const LoadParams &p, DenseLayout &layout, const std::function<void(const Path &)> &observe) {
    DenseLayout next;
    const auto directory = checkpoint::fs::absolute(p.modelDir);
    if (observe) observe(directory / "config.json");
    next.config = ReadDenseConfig(p);
    const auto &c = next.config;
    PlanPartition(p.parallel, next);
    checkpoint::Index index;
    index.IndexDirectory(directory, 5, observe);
    next.prefix = TextPrefix(index, c.layers);
    const auto embedding = next.prefix + "embed_tokens.weight";
    next.output = c.tied && !index.sources.count("lm_head.weight") ? embedding : "lm_head.weight";
    PlanSources(next);
    for (const auto &[name, plan] : next.tensors) {
        const auto it = index.sources.find(name);
        Require(it != index.sources.end(), "missing tensor: " + name);
        const auto &source = it->second;
        if (source.shape != plan.shape)
            throw std::runtime_error("checkpoint: unexpected shape: " + name +
                " expected=" + ShapeText(plan.shape) + " actual=" + ShapeText(source.shape));
        next.sources.emplace(name, source);
    }
    for (const auto &entry : index.sources) {
        const auto &name = entry.first;
        if (name.rfind(next.prefix + "layers.", 0) == 0 || name == "lm_head.bias" ||
            name == next.prefix + "norm.bias" || (c.mtp && name.rfind("mtp.", 0) == 0))
            Require(next.tensors.count(name), "unsupported Qwen3.5 text tensor: " + name);
    }
    PlanTargets(next);

    const auto &vocab = next.vocabulary;
    ModelInfo result{p.modelType, c.layers, c.vocab, vocab.begin, vocab.count, p.limits,
                     {"text", "greedy", "chunked_prefill"}};
    layout = std::move(next);
    return result;
}

/** 单次启动的本卡预读结果。后台只写私有数据，控制线程接管后才允许设备装载。 */
struct DenseStartup {
    DenseLayout layout; ///< 本卡已校验的切分方案和有限的原始字节，移交后由加载线程释放。
    ModelInfo info; ///< 仅含模型信息，容量在正式加载时绑定。
    std::map<Path, std::optional<FileStamp>> files; ///< 首次访问前的配置、索引和权重文件身份。
};

/** 记录本卡准备与使用时序。不开启诊断时不产生额外 I/O。 */
void TracePreparation(const DenseLayout &layout, const char *event) {
    const auto *trace = std::getenv("WEAVEINFER_WEIGHT_OFFLOAD_TRACE");
    if (trace && std::string(trace) == "1")
        WriteWeightTrace("[weight-startup] rank=%u event=%s parts=%zu\n", layout.rank, event, layout.prepared.size());
}
} // namespace

ModelInfo ReadPlan(const LoadParams &p, DenseLayout &layout) {
    return BuildPlan(p, layout, {});
}

DenseReader PrepareDense(const LoadParams &hint) {
    auto pending = std::make_shared<std::future<DenseStartup>>(std::async(std::launch::async, [hint] {
        DenseStartup startup;
        auto &layout = startup.layout;
        startup.info = BuildPlan(hint, layout, [&](const Path &path) {
            auto stamp = Stamp(path);
            Require(stamp || path.filename() == "model.safetensors.index.json",
                    "missing checkpoint source: " + path.string());
            startup.files.emplace(path, stamp);
        });
        CheckBindings(layout);

        // 只暂存能完整放入本卡主机预算的源段，大张量留给正式装载的并行读取器。
        uint64_t remaining = 16ULL << 20;
        for (const auto &target : layout.targets) {
            for (const auto &part : target.parts) {
                if (part.bytes > remaining) continue;
                auto data = checkpoint::ReadTensor(layout.sources, part, remaining, layout.rank);
                remaining -= data.bytesRead;
                layout.prepared.emplace(part.name, std::move(data));
            }
        }
        TracePreparation(layout, "prepared");
        return startup;
    }));

    return [hint, pending](const LoadParams &p, DenseLayout &layout) {
        if (!pending->valid()) return ReadPlan(p, layout);
        auto startup = pending->get();
        Require(p.modelDir == hint.modelDir && p.modelType == hint.modelType &&
                p.parallel.device == hint.parallel.device && p.parallel.rank == hint.parallel.rank &&
                p.parallel.world == hint.parallel.world, "unexpected prepared weight owner");
        startup.layout.verifySources = [files = std::move(startup.files)] {
            for (const auto &[path, identity] : files)
                Require(Stamp(path) == identity, "checkpoint changed during worker startup: " + path.string());
        };
        startup.layout.verifySources();
        if (bool(p.options.mtp) != startup.layout.config.mtp) {
            // 进程启动时可能只知道目录。按正式加载指令重建目标，保留同一版本的已预读主干分片。
            DenseLayout complete;
            startup.info = ReadPlan(p, complete);
            startup.layout.verifySources();
            complete.verifySources = std::move(startup.layout.verifySources);
            for (auto &part : startup.layout.prepared)
                if (complete.sources.count(part.first)) complete.prepared.emplace(part.first, std::move(part.second));
            startup.layout = std::move(complete);
        }
        startup.info.capacity = p.limits;
        layout = std::move(startup.layout);
        TracePreparation(layout, "accepted");
        return std::move(startup.info);
    };
}

void ValidateWeightReports(const ExecutorCommand &cmd, const std::vector<int> &devices,
                           const std::vector<std::optional<ExecutorReply>> &replies) {
    Require(cmd.op == ExecutorOp::LoadModel && !devices.empty() && devices.size() <= 1024 &&
            devices.size() == replies.size(), "incomplete TP weight reports");
    const auto loaded = std::find_if(replies.begin(), replies.end(), [](const auto &r) { return r.has_value(); });
    if (loaded == replies.end()) return;
    LoadParams expectedLoad{cmd.modelDir, cmd.modelType};
    expectedLoad.options.mtp = cmd.mtp;
    const auto config = ReadDenseConfig(expectedLoad);
    // 文本前缀和可选的独立输出头由文件决定，必须整组一致。其余名称和全部范围独立推导。
    const auto &first = loaded->value().weights;
    auto contains = [&](const std::string &name) {
        return std::any_of(first.begin(), first.end(), [&](const ShardSlice &s) { return s.source == name; });
    };
    const std::string prefix = contains("model.embed_tokens.weight") ? "model." : "model.language_model.";
    const bool shared = config.tied && !contains("lm_head.weight");
    for (uint32_t rank = 0; rank < devices.size(); ++rank) {
        if (!replies[rank]) continue;
        try {
            DenseLayout expected;
            expected.config = config;
            expected.prefix = prefix;
            expected.output = shared ? prefix + "embed_tokens.weight" : "lm_head.weight";
            PlanPartition({devices[rank], rank, uint32_t(devices.size())}, expected);
            PlanSources(expected);
            Require(replies[rank]->vocab == config.vocab, "weight report vocabulary mismatch: expected=" +
                    std::to_string(config.vocab) + " actual=" + std::to_string(replies[rank]->vocab));
            CheckSlices(expected, replies[rank]->weights);
            if (!replies[rank]->rankKVPools.empty()) {
                const auto &pools = replies[rank]->rankKVPools.front();
                size_t index = 0;
                for (size_t layer = 0; layer < config.layers.size(); ++layer) {
                    if (config.layers[layer] != 'F') continue;
                    Require(index < pools.size() && pools[index].layer == layer,
                            "missing KV pools for layer=" + std::to_string(layer));
                    const auto &pool = pools[index];
                    Require((!pool.keyPageTokens && !pool.valuePageTokens) ||
                            (pool.keyPageTokens == 128 && pool.valuePageTokens == 128),
                            "unexpected dense KV page length at layer=" + std::to_string(layer));
                    ++index;
                }
                Require(index == pools.size(), "unexpected KV pool layer");
            }
        } catch (const std::exception &e) {
            throw std::runtime_error("rank=" + std::to_string(rank) + " gpu=" +
                                     std::to_string(devices[rank]) + " " + e.what());
        }
    }

    // 只为完整通过分片核验的组记录实际源区间。部分卡预热失败时不会留下整组加载成功的假象。
    const auto *trace = std::getenv("WEAVEINFER_GENERATION_PROGRESS_TRACE");
    if (!trace || trace[0] != '1' || trace[1] ||
        std::any_of(replies.begin(), replies.end(), [](const auto &reply) { return !reply; })) return;
    const auto embedding = prefix + "embed_tokens.weight";
    for (size_t rank = 0; rank < replies.size(); ++rank) {
        const auto &slices = replies[rank]->weights;
        const auto findSource = [&](const std::string &name) -> const ShardSlice & {
            const auto it = std::find_if(slices.begin(), slices.end(), [&](const auto &s) { return s.source == name; });
            Require(it != slices.end(), "missing validated vocabulary source");
            return *it;
        };
        const auto &input = findSource(embedding);
        const auto &head = shared ? input : findSource("lm_head.weight");
        std::fprintf(stderr, "WEAVEINFER_QWEN35_VOCAB %zu %d %u %u %u %u %u %u %d %zu\n",
                     rank, devices[rank], config.vocab, config.hidden, uint32_t(input.rowBegin), uint32_t(input.rowEnd),
                     uint32_t(head.rowBegin), uint32_t(head.rowEnd), int(shared), slices.size());
    }
}

uint64_t LoadDense(const DenseLayout &layout, size_t readers, uint64_t limit, const DenseWriter &write,
                   std::vector<ShardSlice> *receipt) {
    CheckBindings(layout);
    std::vector<std::vector<ShardSlice>> completed(layout.targets.size());
    std::vector<ShardTensorPlan> firstParts;
    for (const auto &target : layout.targets) {
        firstParts.push_back(target.parts.at(0));
        for (const auto &part : target.parts)
            Require(part.bytes <= limit, "allocation limit exceeded: " + part.name);
    }
    auto order = checkpoint::ReadOrder(layout.sources, firstParts);
    const auto total = checkpoint::LoadParallel(layout.targets.size(), readers, order, [&](size_t i) {
        const auto &target = layout.targets[i];
        uint64_t offset = 0, bytes = 0;
        for (const auto &part : target.parts) {
            const auto ready = layout.prepared.find(part.name);
            LoadedShardTensor local;
            if (ready == layout.prepared.end())
                local = checkpoint::ReadTensor(layout.sources, part, limit, layout.rank);
            const auto &loaded = ready == layout.prepared.end() ? local : ready->second;
            uint64_t size = checkpoint::Multiply(part.bytes / checkpoint::ItemSize(part.dtype), target.fp32 ? 4 : 2);
            Require(size <= UINT64_MAX - offset && loaded.bytesRead <= UINT64_MAX - bytes,
                    "projection size overflow: " + target.name);
            Require(!part.zeroFill && loaded.bytesRead == part.bytes && loaded.data.size() == part.bytes,
                    "incomplete weight read: " + part.name);
            write(i, offset, part, loaded);
            completed[i].insert(completed[i].end(), part.slices.begin(), part.slices.end());
            offset += size;
            bytes += loaded.bytesRead;
        }
        uint64_t expected = target.fp32 ? 4 : 2;
        for (auto dim : target.shape) expected = checkpoint::Multiply(expected, dim);
        Require(offset == expected, "incomplete weight target: " + target.name);
        return bytes;
    });

    std::vector<ShardSlice> actual;
    for (auto &parts : completed)
        actual.insert(actual.end(), std::make_move_iterator(parts.begin()), std::make_move_iterator(parts.end()));
    if (layout.verifySources) layout.verifySources();
    CheckSlices(layout, actual);
    if (receipt) *receipt = std::move(actual);
    return total;
}
} // namespace weaveinfer::distributed::qwen35

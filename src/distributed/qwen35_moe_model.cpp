#include "qwen35_moe_model.h"
#include <stdexcept>

namespace weaveinfer::distributed::qwen35_moe {

Model::Model(const Qwen35MoeShardLoader &loader, int device, ncclComm_t comm, size_t readers,
             uint64_t sourceLimit, uint64_t deviceLimit)
    : config(loader.Plan()), weights(loader, device, readers, sourceLimit, deviceLimit) {
    const auto &plan = loader.Plan();
    auto address = [&](const std::string &name, bool fp32) {
        const auto &tensor = weights.At(name);
        if (tensor.fp32 != fp32 || !tensor.data) throw std::logic_error("invalid MoE binding: " + name);
        return tensor.data;
    };
    embedding = address(plan.prefix + "embed_tokens.weight", false);
    norm = static_cast<const float *>(address(plan.prefix + "norm.weight", true));
    output = address("lm_head.weight", false);

    auto bind = [&](const std::string &root, const Qwen35MoeLayer &spec, size_t i, bool draft) {
        auto matrix = [&](const char *suffix) { return address(root + suffix, false); };
        auto param = [&](const char *suffix) { return static_cast<const float *>(address(root + suffix, true)); };
        Layer layer{};
        layer.plan = spec;
        layer.before = param("input_layernorm.weight");
        layer.after = param("post_attention_layernorm.weight");
        if (spec.full) {
            layer.attention = Full{matrix("self_attn.q_proj.weight"), matrix("self_attn.k_proj.weight"),
                matrix("self_attn.v_proj.weight"), matrix("self_attn.o_proj.weight"),
                param("self_attn.q_norm.weight"), param("self_attn.k_norm.weight")};
        } else {
            layer.attention = Linear{matrix("linear_attn.in_proj_qkv.weight"), matrix("linear_attn.in_proj_z.weight"),
                matrix("linear_attn.in_proj_a.weight"), matrix("linear_attn.in_proj_b.weight"),
                param("linear_attn.conv1d.weight"), param("linear_attn.A_log"), param("linear_attn.dt_bias"),
                param("linear_attn.norm.weight"), matrix("linear_attn.out_proj.weight")};
        }

        if (spec.denseWidth) {
            layer.feedForward = LocalMlp{matrix("mlp.gate_proj.weight"), matrix("mlp.up_proj.weight"),
                                         matrix("mlp.down_proj.weight")};
        } else {
            layer.feedForward.emplace<Block>(plan, weights, i, device, comm, draft);
        }
        return layer;
    };
    if (config.draftLimit) {
        prediction.emplace(Prediction{address("mtp.fc.weight", false),
            static_cast<const float *>(address("mtp.pre_fc_norm_embedding.weight", true)),
            static_cast<const float *>(address("mtp.pre_fc_norm_hidden.weight", true)),
            static_cast<const float *>(address("mtp.norm.weight", true)),
            bind("mtp.layers.0.", {true, 0, 0}, 0, true)});
    }

    layers.reserve(config.layers.size());
    size_t kv = 0, linear = 0;
    for (size_t i = 0; i < config.layers.size(); ++i) {
        const auto &spec = config.layers[i];
        if (spec.state != (spec.full ? kv++ : linear++)) throw std::logic_error("invalid MoE state index");
        layers.push_back(bind(plan.prefix + "layers." + std::to_string(i) + ".", spec, i, false));
    }
    if (kv != config.fullLayers || linear != config.linearLayers)
        throw std::logic_error("invalid MoE layer counts");
}

} // namespace weaveinfer::distributed::qwen35_moe

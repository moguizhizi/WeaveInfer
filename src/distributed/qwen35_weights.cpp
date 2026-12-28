#include "qwen35_weights.h"
#include "model.h"
#include "qwen3_5.h"
#include "weight_transfer.h"

#include <charconv>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <locale>
#include <sstream>
#include <stdexcept>

namespace weaveinfer::distributed::qwen35 {
namespace {

/** 只读取当前 Worker 的加载参数，直接启动未指定时也使用两个读取线程。 */
size_t ReaderCount() {
    const char *value = std::getenv("WEAVEINFER_WORKER_WEIGHT_READERS");
    if (!value) return 2;
    size_t readers = 0;
    const auto *end = value + std::strlen(value);
    const auto result = std::from_chars(value, end, readers);
    if (result.ec != std::errc{} || result.ptr != end || !readers || readers > 32)
        throw std::invalid_argument("invalid Qwen3.5 weight reader count");
    return readers;
}

/**
 * 用本卡投影宽度初始化稠密前向。全局配置保留在布局中，副本内每个 Worker 只执行本地头。
 * @param model 尚未发布的本卡稠密执行实例。
 * @param layout 本卡读取计划，词表 ID、隐藏维度、单头宽度和位置编码保持全局语义。
 */
void Configure(Qwen3_5Model &model, const DenseLayout &layout) {
    const auto &c = layout.config;
    const auto &local = layout.partition;
    auto &w = model.weight;
    auto number = [&](const char *key, auto value) {
        std::ostringstream out;
        out.imbue(std::locale::classic());
        out << std::setprecision(17) << value;
        w.AddDict(key, out.str());
    };
    w.AddDict("model_type", "qwen3_5");
    number("num_hidden_layers", c.layers.size());
    if (c.mtp) number("mtp_num_hidden_layers", 1);
    number("hidden_size", c.hidden);
    number("intermediate_size", local.mlp.count);
    number("vocab_size", c.vocab);
    number("max_position_embeddings", c.maxPositions);
    number("num_attention_heads", local.queries.count);
    number("num_key_value_heads", local.kv.count);
    number("head_dim", c.headDim);
    number("linear_num_key_heads", local.keys.count);
    number("linear_num_value_heads", local.values.count);
    number("linear_key_head_dim", c.keyDim);
    number("linear_value_head_dim", c.valueDim);
    number("linear_conv_kernel_dim", c.kernel);
    number("rms_norm_eps", c.normEps);
    number("rope_theta", c.theta);
    number("partial_rotary_factor", c.rotaryFactor);
    number("rope_scaling.factor", c.ropeScale);
    w.AddDict("rope_scaling.type", c.ropeType);
    w.AddDict("mrope_section", "[" + std::to_string(c.sections[0]) + "," + std::to_string(c.sections[1]) +
              "," + std::to_string(c.sections[2]) + "]");
    w.AddDict("tie_word_embeddings", c.tied ? "true" : "false");
    model.InitParams();
}

/** 仅主线程修改模型权重表。需要加一的 FP32 参数暂留主机，由同版前向首次使用时处理。 */
Data &AllocateTarget(WeightMap &weights, const DenseTarget &target, uint64_t bytes, int device) {
    std::vector<int> dims(target.shape.begin(), target.shape.end());
    weights.AddEmptyWeight(target.name, dims, target.fp32 ? DataType::FLOAT32 : DataType::FLOAT16);
    auto &data = weights[target.name];
    data.weightType = weights.GetWeightType(target.name);
    if (!target.hostNorm) {
        data.dataDevice = DataDevice::CUDA;
        data.dataDeviceIds = {device};
        data.directMemory = true;
    }
    if (data.GetBytes() != bytes) throw std::runtime_error("invalid Qwen3.5 destination size: " + target.name);
    try {
        data.Allocate(false);
        if (target.hostNorm ? !data.cpuData : (!data.cudaData || data.cudaDataBorrowed))
            throw std::runtime_error("invalid destination storage");
    } catch (const std::exception &e) {
        std::string reason = "Qwen3.5 weight allocation failed: " + target.name +
                             " required_bytes=" + std::to_string(bytes);
        size_t free = 0, total = 0;
        if (!target.hostNorm && cudaMemGetInfo(&free, &total) == cudaSuccess)
            reason += " free_bytes=" + std::to_string(free);
        throw std::runtime_error(reason + " " + e.what());
    }
    return data;
}
} // namespace

std::vector<ShardSlice> LoadWeights(Qwen3_5Model &model, const DenseLayout &layout, int device,
                                    uint64_t limit, uint64_t &weightBytes) {
    const auto readers = ReaderCount();
    layout.CheckPartition();
    if (cudaSetDevice(device) != cudaSuccess) throw std::runtime_error("invalid CUDA device");
    Configure(model, layout);
    std::vector<uint64_t> capacities;
    uint64_t required = 0;
    for (const auto &target : layout.targets) {
        const auto before = required;
        for (const auto &part : target.parts)
            required = checkpoint::ReserveWeight("Qwen3.5", part, required, SIZE_MAX, limit, true, target.fp32);
        capacities.push_back(required - before);
    }
    // 预热还会迁移归一化权重，提前计入常驻总量。绑定的 LM Head 只计一次。
    checkpoint::CheckFreeMemory("Qwen3.5", required);
    std::vector<Data *> buffers;
    for (size_t i = 0; i < layout.targets.size(); ++i)
        buffers.push_back(&AllocateTarget(model.weight, layout.targets[i], capacities[i], device));

    std::vector<ShardSlice> receipt;
    LoadDense(layout, readers, SIZE_MAX, [&](size_t i, uint64_t offset, const ShardTensorPlan &part,
                                            const LoadedShardTensor &loaded) {
        const auto &target = layout.targets[i];
        auto &data = *buffers[i];
        if (offset >= capacities[i]) throw std::runtime_error("invalid weight offset: " + part.name);
        void *destination = nullptr;
        checkpoint::HostWriter host;
        if (target.hostNorm) {
            host = [&](size_t start, const void *source, size_t bytes) {
                std::memcpy(data.cpuData + offset + start, source, bytes);
            };
        } else {
            if (cudaSetDevice(device) != cudaSuccess) throw std::runtime_error("invalid CUDA device");
            destination = static_cast<uint8_t *>(data.cudaData) + offset;
        }
        try {
            checkpoint::Transfer(part, loaded, target.fp32, destination, capacities[i] - offset,
                                 cudaStreamPerThread, host);
        } catch (const std::exception &error) {
            throw std::runtime_error("Qwen3.5 tensor " + part.name + ": " + error.what());
        }
    }, &receipt);

    if (layout.output != "lm_head.weight") {
        auto &embedding = model.weight[Qwen3_5Model::language_prefix + "embed_tokens.weight"];
        model.weight.AddEmptyWeight("lm_head.weight", embedding.dims, embedding.dataType);
        auto &head = model.weight["lm_head.weight"];
        head.FakeFrom(embedding, 0);
        head.dataDeviceIds = embedding.dataDeviceIds;
        head.weightType = WeightType::LINEAR;
    }
    model.OnModelWeightsLoaded();
    weightBytes = required;
    return receipt;
}
} // namespace weaveinfer::distributed::qwen35

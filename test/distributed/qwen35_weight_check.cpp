// 只加载本卡小型权重夹具，逐张量保存实际结果。主机和设备两种检查均不执行模型生成。
#include "distributed/qwen35_checkpoint.h"
#include <atomic>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#ifdef WEAVEINFER_CHECK_DEVICE_WEIGHTS
#include "distributed/qwen35_weights.h"
#include "model.h"
#include "qwen3_5.h"
#include <cuda_runtime_api.h>
#endif

namespace {
using namespace weaveinfer;
using namespace weaveinfer::distributed;
namespace fs = std::filesystem;

/** 保留每个本卡目标的形状和字节，交给独立参考实现逐元素核对。 */
void Save(const fs::path &out, const qwen35::DenseTarget &target, const std::vector<uint8_t> &bytes) {
    std::ofstream data(out / (target.name + ".bin"), std::ios::binary);
    data.write(reinterpret_cast<const char *>(bytes.data()), bytes.size());
    data.close();
    std::ofstream shape(out / (target.name + ".dims"));
    for (auto dim : target.shape) shape << dim << ' ';
    shape.close();
    if (!data || !shape) throw std::runtime_error("cannot save " + target.name);
}

#ifdef WEAVEINFER_CHECK_DEVICE_WEIGHTS
/**
 * 使用已加载的本卡张量验证层序绑定，末层不符时不得发布半份计划。
 * @param model 拥有权重的稠密实例，检查结束后仍持有第一次成功绑定的计划。
 * @param order 由正式加载器读取的配置顺序。
 * @return 实际绑定的层序，交给 Python 对照生成夹具时指定的顺序。
 */
std::string CheckLayerPlan(Qwen3_5Model &model, const std::string &order) {
    if (order.empty()) throw std::runtime_error("missing layer order");
    auto wrong = order;
    wrong.back() = order.back() == 'F' ? 'L' : 'F';
    try {
        model.BindProcessLayerPlan(wrong);
        throw std::runtime_error("accepted mismatched attention weights");
    } catch (const std::invalid_argument &error) {
        const auto reason = "Qwen3.5 attention weight mismatch at layer " + std::to_string(order.size() - 1);
        if (error.what() != reason) throw;
    }

    model.BindProcessLayerPlan(order);
    try {
        model.BindProcessLayerPlan(order);
        throw std::runtime_error("allowed replacing a bound layer plan");
    } catch (const std::logic_error &error) {
        if (std::string(error.what()) != "Qwen3.5 process layers already bound") throw;
    }
    std::string actual;
    for (int i = 0; i < model.block_cnt; ++i) actual += model.IsLinearAttentionLayer(i) ? 'L' : 'F';
    if (actual != order) throw std::runtime_error("incorrect bound layer order");
    return actual;
}

/** 调用 Worker 的设备加载方法，回读预热前的实际精度与存储，核对绑定别名。 */
void Check(const qwen35::DenseLayout &layout, const fs::path &out, int device, size_t readers) {
    if (cudaSetDevice(device) != cudaSuccess) throw std::runtime_error("cudaSetDevice failed");
    SetDeviceMap({{"cuda:" + std::to_string(device), 1}});
    SetCudaEmbedding(true);
    setenv("WEAVEINFER_WORKER_WEIGHT_READERS", std::to_string(readers).c_str(), 1);
    Qwen3_5Model model;
    uint64_t weightBytes = 0;
    qwen35::LoadWeights(model, layout, device, SIZE_MAX, weightBytes);
    const auto &p = layout.partition;
    const auto &dict = model.weight.dicts;
    if (model.num_attention_heads != int(p.queries.count) || model.head_dim != int(layout.config.headDim) ||
        dict.at("num_attention_heads") != std::to_string(p.queries.count) ||
        dict.at("num_key_value_heads") != std::to_string(p.kv.count) ||
        dict.at("linear_num_key_heads") != std::to_string(p.keys.count) ||
        dict.at("linear_num_value_heads") != std::to_string(p.values.count) ||
        dict.at("intermediate_size") != std::to_string(p.mlp.count))
        throw std::runtime_error("model did not initialize with local projection dimensions");
    const auto order = CheckLayerPlan(model, layout.config.layers);
    const auto &weights = model.weight.weight;
    const auto &input = weights.at(Qwen3_5Model::language_prefix + "embed_tokens.weight");
    const auto &head = weights.at("lm_head.weight");
    const bool tied = layout.output != "lm_head.weight";
    if (head.isFake != tied || (input.cudaData == head.cudaData) != tied || head.dims != input.dims)
        throw std::runtime_error("incorrect LM head alias");

    uint64_t observed = 0;
    for (const auto &t : layout.targets) {
        const auto &actual = weights.at(t.name);
        if (actual.dims != std::vector<int>(t.shape.begin(), t.shape.end()) ||
            actual.dataType != (t.fp32 ? DataType::FLOAT32 : DataType::FLOAT16) ||
            actual.dataDevice != (t.hostNorm ? DataDevice::CPU : DataDevice::CUDA))
            throw std::runtime_error("incorrect device layout: " + t.name);
        std::vector<uint8_t> bytes(actual.GetBytes());
        if (t.hostNorm) {
            bytes.assign(actual.cpuData, actual.cpuData + actual.GetBytes());
        } else if (cudaMemcpy(bytes.data(), actual.cudaData, bytes.size(), cudaMemcpyDeviceToHost) != cudaSuccess) {
            throw std::runtime_error("device readback failed: " + t.name);
        }
        Save(out, t, bytes);
        observed += bytes.size();
    }
    if (!observed || observed != weightBytes) throw std::runtime_error("incorrect resident weight bytes");
    int runtime = 0;
    if (cudaRuntimeGetVersion(&runtime) != cudaSuccess) throw std::runtime_error("CUDA version unavailable");
    std::cout << "{\"status\":\"PASS\",\"backend\":\"process/device-weights\",\"cuda_runtime\":" << runtime
              << ",\"layer_order\":\"" << order << "\"}\n";
}
#else
/**
 * 在有效的小型 TP2 本卡计划上注入单个故障，检查指定错误和写入边界。
 * @param layout 当前用例独占的计划，不修改原始文件。
 * @param mode 故障名称，未知名称直接失败。
 */
void CheckRejection(qwen35::DenseLayout &layout, const std::string &mode) {
    std::string expected;
    uint64_t limit = 1 << 20;
    auto &first = layout.targets.at(0).parts.at(0);
    if (mode == "source_limit") {
        limit = 1;
        expected = "allocation limit exceeded";
    } else if (mode == "source_size") {
        ++layout.sources.at(first.name).fileSize;
        expected = "source file size changed";
    } else if (mode == "slice_range") {
        first.slices.at(0).rowEnd = UINT64_MAX;
        expected = "invalid slice";
    } else if (mode == "vocabulary_rank") {
        layout.rank = 1;
        expected = "invalid Qwen3.5 vocabulary layout";
    } else if (mode == "vocabulary_storage") {
        ++layout.vocabulary.rows;
        expected = "invalid Qwen3.5 vocabulary layout";
    } else if (mode == "vocabulary_columns") {
        --first.slices.at(0).columnEnd;
        expected = "invalid slice for vocabulary";
    } else if (mode == "vocabulary_head") {
        ++layout.targets.at(1).parts.at(0).slices.at(0).rowBegin;
        expected = "invalid slice for vocabulary: lm_head.weight";
    } else if (mode.rfind("partition_", 0) == 0) {
        auto &p = layout.partition;
        if (mode == "partition_queries") ++p.queries.begin;
        else if (mode == "partition_kv") ++p.kv.begin;
        else if (mode == "partition_keys") ++p.keys.begin;
        else if (mode == "partition_values") ++p.values.begin;
        else if (mode == "partition_mlp") ++p.mlp.begin;
        else throw std::invalid_argument("unknown projection partition");
        expected = "invalid dense projection partition";
    } else if (mode == "partial_kernel") {
        const auto name = layout.prefix + "layers.0.linear_attn.conv1d.weight";
        auto &source = layout.sources.at(name);
        source.shape = {source.shape[0], 2, 2};
        expected = "incomplete convolution kernel";
    } else if (mode == "writer_failure") {
        expected = "injected writer failure";
    } else {
        throw std::invalid_argument("unknown rejection case");
    }

    std::atomic<size_t> writes{0};
    try {
        qwen35::LoadDense(layout, 3, limit, [&](size_t, uint64_t, const auto &, const auto &) {
            ++writes;
            if (mode == "writer_failure") throw std::runtime_error("injected writer failure");
        });
    } catch (const std::exception &error) {
        if (std::string(error.what()).find(expected) == std::string::npos ||
            ((mode == "source_limit" || mode.rfind("vocabulary_", 0) == 0 ||
              mode.rfind("partition_", 0) == 0) && writes.load() != 0)) throw;
        if (mode == "partition_keys" || mode == "partition_values") {
            const auto heads = "TP=" + std::to_string(layout.world) + " rank=" + std::to_string(layout.rank) +
                " linear K heads=" + std::to_string(layout.config.keyHeads) +
                " V heads=" + std::to_string(layout.config.valueHeads);
            if (std::string(error.what()).find(heads) == std::string::npos) throw;
        }
        std::cerr << error.what() << '\n';
        std::cout << "{\"status\":\"PASS\",\"backend\":\"process/host-weights\",\"observed_error\":\""
                  << expected << "\"}\n";
        return;
    }
    throw std::runtime_error("unexpected loading success: " + mode);
}

/** 收集转换前的本卡分段数据，同时校验写入器收到的是转换后字节偏移。 */
void Check(const qwen35::DenseLayout &layout, const fs::path &out, int, size_t readers) {
    std::vector<std::vector<uint8_t>> data(layout.targets.size());
    std::vector<uint64_t> offsets(data.size());
    auto total = qwen35::LoadDense(layout, readers, 1 << 20,
        [&](size_t i, uint64_t offset, const ShardTensorPlan &part, const LoadedShardTensor &source) {
            if (offset != offsets[i]) throw std::runtime_error("incorrect output offset: " + part.name);
            offsets[i] += source.data.size() / (part.dtype == "F32" ? 4 : 2) * (layout.targets[i].fp32 ? 4 : 2);
            data[i].insert(data[i].end(), source.data.begin(), source.data.end());
        });
    for (size_t i = 0; i < data.size(); ++i) Save(out, layout.targets[i], data[i]);
    std::cout << "{\"status\":\"PASS\",\"backend\":\"process/host-weights\",\"source_bytes\":" << total << "}\n";
}

/**
 * 检查提前读取与正式加载交接。变更快照时只移除专用输出目录中刚创建的目录链接。
 * @param p 小型夹具的加载身份，按值修改，不影响其他检查。
 * @param out 本用例私有的新目录。
 * @param mode 正常装载、启动身份不匹配或装载期间文件路径失效。
 */
void CheckStartup(LoadParams p, const fs::path &out, const std::string &mode) {
    const auto link = out / "snapshot";
    if (mode == "startup_changed") {
        fs::create_directory_symlink(fs::absolute(p.modelDir), link);
        p.modelDir = link.string();
    }
    auto read = qwen35::PrepareDense(p);
    p.limits = {16, 2, 0};
    if (mode == "startup_rank") p.parallel.rank ^= 1;
    else if (mode == "startup_device") ++p.parallel.device;
    else if (mode == "startup_world") ++p.parallel.world;
    else if (mode == "startup_type") p.modelType = "unregistered";
    else if (mode == "startup_path") p.modelDir += "/.";
    else if (mode != "startup" && mode != "startup_changed") throw std::invalid_argument("unknown startup mode");

    qwen35::DenseLayout layout;
    std::vector<ShardSlice> receipt;
    const auto expected = mode == "startup_changed" ? "checkpoint changed during worker startup" :
                                                       "unexpected prepared weight owner";
    try {
        auto info = read(p, layout);
        if (info.capacity.slots != 2 || info.capacity.pages != 16 || layout.prepared.empty() ||
            !layout.verifySources || info.vocabBegin != layout.vocabulary.begin)
            throw std::runtime_error("invalid prepared metadata");
        if (mode == "startup_changed") {
            if (!fs::remove(link)) throw std::runtime_error("cannot invalidate test snapshot");
            qwen35::LoadDense(layout, 3, 1 << 20,
                              [](size_t, uint64_t, const ShardTensorPlan &, const LoadedShardTensor &) {}, &receipt);
        }
    } catch (const std::exception &error) {
        if (mode == "startup" || !receipt.empty() || std::string(error.what()).find(expected) == std::string::npos)
            throw;
        std::cout << "{\"status\":\"PASS\",\"backend\":\"process/host-weights\",\"observed_error\":\""
                  << expected << "\"}\n";
        return;
    }
    if (mode != "startup") throw std::runtime_error("invalid startup accepted");

    // 第二次读取必须重新建计划，不能在容量重试或卸载重载后再次使用原暂存。
    qwen35::DenseLayout retry;
    read(p, retry);
    if (!retry.prepared.empty() || retry.verifySources) throw std::runtime_error("stale startup data reused");
    Check(layout, out, p.parallel.device, 3);
}
#endif

/** 在新建的测试进程中执行一次指定 Rank 的加载，错误保留原始诊断并以非零状态退出。 */
int Run(int argc, char **argv) {
    if (argc != 7 && argc != 8) throw std::invalid_argument("expected model output world rank readers device [fault]");
    LoadParams p;
    p.modelDir = argv[1];
    p.modelType = "qwen3_5";
    p.parallel.world = std::stoul(argv[3]);
    p.parallel.rank = std::stoul(argv[4]);
    p.parallel.device = std::stoi(argv[6]);
#ifndef WEAVEINFER_CHECK_DEVICE_WEIGHTS
    if (argc == 8 && std::string(argv[7]).rfind("startup", 0) == 0) {
        CheckStartup(p, argv[2], argv[7]);
        return 0;
    }
#endif
    qwen35::DenseLayout layout;
    const std::string mode = argc == 8 ? argv[7] : "";
    const bool draft = mode == "mtp" || mode == "mtp_start" || mode == "mtp_receipt";
    auto read = mode == "mtp_start" ? qwen35::PrepareDense(p) : qwen35::DenseReader{};
    if (draft) p.options.mtp = 4;
    const auto info = read ? read(p, layout) : qwen35::ReadPlan(p, layout);
    if (layout.config.mtp != draft || (read && (layout.prepared.empty() || !layout.verifySources)))
        throw std::runtime_error("unexpected dense prediction plan");
    if (draft) {
        ExecutorCommand load{ExecutorOp::LoadModel};
        load.modelType = p.modelType;
        load.modelDir = p.modelDir;
        load.mtp = p.options.mtp;
        std::vector<std::optional<ExecutorReply>> reports(layout.world);
        auto &reply = reports.at(layout.rank).emplace();
        reply.vocab = info.vocabSize;
        for (const auto &target : layout.targets)
            for (const auto &part : target.parts) {
                if (mode == "mtp_receipt" && part.name == "mtp.fc.weight") continue;
                reply.weights.insert(reply.weights.end(), part.slices.begin(), part.slices.end());
            }
        qwen35::ValidateWeightReports(load, std::vector<int>(layout.world), reports);
    }
    if (argc == 8 && !draft) {
#ifdef WEAVEINFER_CHECK_DEVICE_WEIGHTS
        throw std::invalid_argument("fault injection requires the host checker");
#else
        CheckRejection(layout, argv[7]);
        return 0;
#endif
    }

    const auto &v = layout.vocabulary;
    if (info.vocabSize != v.total || info.vocabBegin != v.begin || info.vocabCount != v.count)
        throw std::runtime_error("inconsistent vocabulary report");
    std::ofstream mapping(fs::path(argv[2]) / "vocabulary.json");
    mapping << "{\"total\":" << v.total << ",\"begin\":" << v.begin << ",\"count\":" << v.count
            << ",\"rows\":" << v.rows << ",\"ids\":[";
    for (uint32_t row = 0; row < v.count; ++row) {
        const auto token = v.GlobalId(row);
        if (v.LocalRow(token) != row) throw std::runtime_error("invalid vocabulary round trip");
        mapping << (row ? "," : "") << token;
    }
    mapping << "]}\n";
    mapping.close();
    if (!mapping) throw std::runtime_error("cannot save vocabulary mapping");

    const auto &part = layout.partition;
    const auto cache = layout.PlanCache(2048, 128);
    std::ofstream ranges(fs::path(argv[2]) / "partition.json");
    auto interval = [](qwen35::Slice slice) {
        return "[" + std::to_string(slice.begin) + "," + std::to_string(slice.count) + "]";
    };
    ranges << "{\"queries\":" << interval(part.queries) << ",\"kv\":" << interval(part.kv)
           << ",\"keys\":" << interval(part.keys) << ",\"values\":" << interval(part.values)
           << ",\"mlp\":" << interval(part.mlp) << ",\"kv_bytes\":" << cache.kv.totalBytes
           << ",\"channels\":" << cache.channels << ",\"projection\":" << cache.projection
           << ",\"conv_bytes\":" << cache.convolution << ",\"recurrent_bytes\":" << cache.recurrent << "}\n";
    ranges.close();
    if (!ranges) throw std::runtime_error("cannot save projection partition");

    Check(layout, argv[2], p.parallel.device, std::stoul(argv[5]));
    return 0;
}
} // namespace

int main(int argc, char **argv) {
    try {
        return Run(argc, argv);
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}

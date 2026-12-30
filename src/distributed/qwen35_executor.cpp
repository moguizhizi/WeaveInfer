#include "qwen35_executor.h"
#include "devices/cuda/fastllm-cuda.cuh"
#include "devices/cuda/worker_cache_release.h"
#include "devices/cuda/worker_memory_probe.h"
#include "devices/cuda/worker_restore.h"
#include "distributed/kv_page_demand.h"
#include "distributed/executor_command.h"
#include "distributed/startup_schedule.h"
#include "batch_workspace.h"
#include "fp16_sum.h"
#include "hicache.h"
#include "model.h"
#include "qwen3_5.h"
#include "qwen35_cache_state.h"
#include "qwen35_conv_history.h"
#include "qwen35_decode_sum_trace.h"
#include "qwen35_paged_kv.h"
#include "qwen35_state_slots.h"
#include "qwen35_weights.h"
#include "release_history.h"
#include "startup_cache.h"
#include "vocabulary_embedding.h"
#include "weight_transfer.h"
#include "worker_collective.h"
#include "worker_cuda.h"
#include "worker_cuda_graph.h"
#include "devices/cuda/attention/fastllm-attention-backend.h"
#include "executor_result.h"
#include "worker_forward_trace.h"
#include "worker_prefix.h"
#include "worker_host_prefix.h"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <functional>
#include <tuple>
#include <map>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime_api.h>
#include <mutex>
#include <new>
#include <optional>
#include <sstream>
#include <thread>
#include <unordered_set>

namespace weaveinfer::distributed {
namespace {
using Code = ExecutorCode;
using Scope = ErrorScope;
using qwen35::DenseLayout;
constexpr char kContextPool[] = "qwen35.context";
constexpr char kPagePool[] = "qwen35.kv"; ///< 本卡各全注意力层 K、V 池同号页构成一项使用权，仅在本代内解释。

/**
 * 为本卡独占的诊断文件选择目录。单卡沿用原目录，多卡按组内编号隔离同名请求。
 * @param name 显式指定本轮诊断根目录的环境变量。
 * @param parallel 当前 Worker 的不可变设备与进程组信息。
 * @return 未开启时返回空串，无法建立独立目录时终止诊断加载。
 */
std::string TraceDirectory(const char *name, const ParallelConfig &parallel) {
    const auto *root = std::getenv(name);
    if (!root || !*root) return {};
    if (parallel.world == 1) return root;
    const auto dir = std::filesystem::path(root) / ("rank_" + std::to_string(parallel.rank));
    std::filesystem::create_directory(dir);
    return dir.string();
}

/**
 * 独占写入单条索引诊断。拒绝覆盖已有记录，确保重复选择和重复前向能被发现。
 * @param path 本卡独立目录中的文件路径。
 * @param text 完整的主机诊断数据。创建、写入或关闭失败时抛出异常。
 */
void WriteIndexRecord(const std::string &path, const std::string &text) {
    std::unique_ptr<std::FILE, decltype(&std::fclose)> file(std::fopen(path.c_str(), "wx"), std::fclose);
    if (!file || std::fwrite(text.data(), 1, text.size(), file.get()) != text.size() ||
        std::fclose(file.release()) != 0) throw std::runtime_error("cannot write Qwen3.5 request index");
}

/**
 * 将请求标识写入本卡诊断记录，与协调器的 32 位小写十六进制格式保持一致。
 * @param record 当前请求的独立输出流。
 * @param id 内部请求 UUID，不包含资源代次或槽位编号。
 */
void WriteRequestId(std::ostream &record, const RequestId &id) {
    record << RequestIdText(id).data();
}

/**
 * 本卡稠密执行器加载时确定的线性注意力状态规格，所有线性层共用。
 * 请求持有实际矩阵。设备内存由算子按 KV 或 VK 顺序读写，Data 的逻辑维度和步长不变。
 */
struct RecurrentLayout {
    int heads{};     ///< 本卡 V 头数量，每头独立更新一份矩阵。
    int keyDim{};    ///< 逻辑矩阵的行数 K。
    int valueDim{};  ///< 逻辑矩阵的列数 V。

    /**
     * 核对本卡递归状态的逻辑形状、连续步长和实际存储容量。
     * @param state 当前请求单层 FP16 活动矩阵，物理布局由转置标记决定。
     * @return 可供进程单卡前向继续读写时返回 true。
     */
    bool Valid(const Data &state) const {
        const uint64_t perHead = uint64_t(keyDim) * valueDim;
        const uint64_t elements = uint64_t(heads) * perHead;
        return heads > 0 && keyDim > 0 && valueDim > 0 && state.isLinearAttention && !state.isPagedKVCache &&
               state.dataDevice == DataDevice::CUDA && state.cudaData && state.dataType == DataType::FLOAT16 &&
               state.dims.size() == 4 && state.dims[0] == 1 && state.dims[1] == heads &&
               state.dims[2] == keyDim && state.dims[3] == valueDim && state.strides.size() == 4 &&
               state.strides[0] == elements && state.strides[1] == perHead &&
               state.strides[2] == uint64_t(valueDim) && state.strides[3] == 1 &&
               state.GetBytes() == elements * sizeof(uint16_t) && state.expansionSize == elements &&
               state.expansionBytes == elements * sizeof(uint16_t);
    }

    /**
     * 仅在诊断开启时按物理顺序保存原始 FP16 位模式，交由独立检查器还原逻辑坐标。
     * @param file 本次前向独占的记录文件，由执行器关闭，设备读取或写入失败时抛出异常。
     * @param layer 模型层号，从零开始。
     * @param event 转换边界或实际完成更新的算子类型。
     * @param state 当前层的借用矩阵，返回前结束读取，不保留设备指针。
     */
    void Write(std::FILE *file, int layer, Qwen3_5Model::RecurrentEvent event, const Data &state) const {
        if (!Valid(state))
            throw std::runtime_error("invalid Qwen3.5 recurrent layout at layer " + std::to_string(layer));

        std::vector<uint16_t> data(state.expansionSize);
        if (cudaStreamSynchronize(cudaStreamPerThread) != cudaSuccess ||
            cudaMemcpy(data.data(), state.cudaData, state.GetBytes(), cudaMemcpyDeviceToHost) != cudaSuccess)
            throw std::runtime_error("cannot read Qwen3.5 recurrent matrix at layer " + std::to_string(layer));

        const uint64_t header[] = {uint64_t(layer), uint64_t(event), uint64_t(heads), uint64_t(keyDim),
                                   uint64_t(valueDim), uint64_t(state.isLinearAttentionTransposed), state.GetBytes()};
        if (std::fwrite(header, sizeof(header), 1, file) != 1 ||
            std::fwrite(data.data(), sizeof(uint16_t), data.size(), file) != data.size())
            throw std::runtime_error("cannot write Qwen3.5 recurrent matrix at layer " + std::to_string(layer));
    }
};

/** 对照模型计划检查本卡实际保留的张量，校验通过后才能绑定注意力投影。 */
void CheckWeights(const Qwen3_5Model &model, const ModelInfo &plan, const DenseLayout &layout) {
    const auto &weights = model.weight.weight;
    const auto &root = Qwen3_5Model::language_prefix;
    const auto &c = layout.config;
    const auto &local = layout.partition;
    for (const auto &target : layout.targets) {
        const auto it = weights.find(target.name);
        if (it == weights.end()) throw std::runtime_error("missing loaded weight: " + target.name);
        const auto &weight = it->second;
        const auto dtype = target.fp32 ? DataType::FLOAT32 : DataType::FLOAT16;
        if (weight.dims != std::vector<int>(target.shape.begin(), target.shape.end()) ||
            weight.dataType != dtype || weight.isFake ||
            weight.dataDevice != (target.hostNorm ? DataDevice::CPU : DataDevice::CUDA) ||
            (target.hostNorm ? !weight.cpuData : (!weight.cudaData || weight.cudaDataBorrowed)))
            throw std::runtime_error("invalid loaded shape, precision or storage: " + target.name);
    }
    const auto &input = weights.at(root + "embed_tokens.weight");
    const auto &head = weights.at("lm_head.weight");
    const bool tied = layout.output != "lm_head.weight";
    if (head.dataType != input.dataType || head.isFake != tied || (head.cudaData == input.cudaData) != tied)
        throw std::runtime_error("invalid Qwen3.5 weight binding: lm_head.weight");
    const auto &embedding = input.dims;
    if (plan.layerPlanId != c.layers || model.block_cnt != int(c.layers.size()) || model.embed_dim != int(c.hidden) ||
        model.num_attention_heads != int(local.queries.count) || model.head_dim != int(c.headDim) ||
        model.max_positions != int(c.maxPositions) || model.rotary_dim != int(c.rotaryDim))
        throw std::invalid_argument("loaded Qwen3.5 model differs from text configuration");
    const auto &v = layout.vocabulary;
    if (!v.Valid() || v.total != plan.vocabSize || v.begin != plan.vocabBegin || v.count != plan.vocabCount ||
        embedding.size() != 2 || embedding[0] != int(v.rows) || embedding[1] != int(c.hidden) ||
        head.dims != embedding || input.dataDeviceIds != head.dataDeviceIds || head.dataDevice != DataDevice::CUDA)
        throw std::invalid_argument("invalid Qwen3.5 embedding or LM head");
    const int hidden = int(c.hidden), mid = int(local.mlp.count);
    const int q = int(local.queries.count * c.headDim), kv = int(local.kv.count * c.headDim);
    const int keys = int(local.keys.count * c.keyDim), values = int(local.values.count * c.valueDim);
    const int channels = 2 * keys + values;
    for (size_t i = 0; i < plan.layerPlanId.size(); ++i) {
        const auto prefix = root + "layers." + std::to_string(i) + ".";
        auto expect = [&](const char *suffix, const std::vector<int> &shape) {
            if (weights.at(prefix + suffix).dims != shape)
                throw std::invalid_argument("Qwen3.5 weight layout mismatch: " + prefix + suffix);
        };
        expect("mlp.down_proj.weight", {hidden, mid});
        expect("mlp.gateup_proj.weight", {2 * mid, hidden});
        if (plan.layerPlanId[i] == 'F') {
            expect("self_attn.mergeqkv.weight", {2 * (q + kv), hidden});
            expect("self_attn.o_proj.weight", {hidden, q});
        } else {
            expect("linear_attn.in_proj_qkvzba.weight", {channels + values + 2 * int(local.values.count), hidden});
            expect("linear_attn.conv1d.weight", {channels, 1, int(c.kernel)});
            expect("linear_attn.out_proj.weight", {hidden, values});
        }
    }
}

/**
 * 在启动预热结束后核对单卡实际的全注意力页池，补建尚未分配的池。
 * 按正式前向的层号注册，检查时不领页，不为其他请求重复建池。
 * @param model 本次独占 Worker 的稠密模型，已完成设备同步。
 * @param layout K 和 V 各自的 FP16 布局 [页数, 页长, KV 头数, 头维度]。
 * @param minimum 每池需要支持的最大服务上下文。
 * @param layers 本卡模型配置中持有 K、V 页池的层号，独立于实际分配结果。
 * @param pages 按本卡预算确定的每池物理页数，可以大于单请求的最低保障。
 * @param parallel 本 Worker 的设备号和组内身份，用于归属多卡诊断记录。
 * @param trace 按卡记录建池后的物理容量，后续 Graph 专用页在实际取得引用后扣除。
 * @param report 全部池核验成功后替换为本次实际布局，计算图固定保留在选档结束后统一扣除。
 * @return 所有必需池实际初始化后共同支持的请求页数。
 */
uint64_t PrepareStartupKV(Qwen3_5Model &model, const qwen35::KVLayout &layout, const FullHistoryKV &minimum,
                          const std::vector<uint32_t> &layers, uint64_t pages, const ParallelConfig &parallel,
                          bool trace, KVPoolReport &report) {
    const auto device = parallel.device;
    StartupKVPools inventory(minimum, layers);
    KVPoolReport checked;
    checked.reserve(layers.size());
    Data desc(DataType::FLOAT16);
    desc.dims = {layout.heads, 1, layout.width};
    desc.dataDevice = DataDevice::CUDA;
    desc.dataDeviceIds = {device};
    std::unordered_set<const void *> addresses;
    std::vector<int> common;
    for (int i = 0; i < model.block_cnt; ++i) {
        if (model.IsLinearAttentionLayer(i)) continue;
        for (bool key : {true, false}) {
            const std::string name = "layer=" + std::to_string(i) + (key ? " part=K" : " part=V");
            const auto index = model.ProcessKVPoolIndex(i, key);
            auto *pool = GetPagedCacheManager(index);
            if (!pool) {
                checkpoint::CheckFreeMemory("Qwen3.5 KV " + name, pages * minimum.pageBytes);
                pool = AllocatePagedCacheManager(index,
                    PagedCacheManager::PAGED_CACHE_MANAGER_TYPE_KV_CACHE, desc, layout.pageLen, int(pages));
            }
            cudaPointerAttributes attrs{};
            if (!pool || pool != model.GetPagedKVCacheManager(i, key) ||
                !layout.ValidPool(*pool) || pool->isFake || pool->cudaDataBorrowed ||
                !addresses.insert(pool->cudaData).second ||
                cudaPointerGetAttributes(&attrs, pool->cudaData) != cudaSuccess || attrs.device != device)
                throw std::runtime_error("invalid Qwen3.5 startup KV storage " + name);

            uint64_t usable;
            {
                std::lock_guard<std::mutex> lock(pool->pageIndexLocker);
                if (pool->maxPages != int(pages) || pool->expansionBytes != pages * minimum.pageBytes ||
                    pool->pageRefCount.size() != size_t(pool->maxPages) ||
                    !qwen35::ExclusivePagesMatch({}, pool->pageRefCount, pool->freePages, pool->triePages))
                    throw std::runtime_error("unconfirmed Qwen3.5 startup KV pages " + name);
                // 当前稠密执行器建池前已排除不可用于 KV 的预算，池内不另留固定页。
                usable = inventory.Record(uint32_t(i), key, pool->maxPages, 0, pool->expansionBytes);
            }

            if (key) checked.push_back({uint32_t(i), usable, 0});
            else checked.back().values = usable;

            // 融合 Decode 共用插入页号。按正式分配顺序预览，预览函数内部自行加锁。
            auto order = pool->PrepareAppendPages(int(pages));
            if (order.size() != pages || (!common.empty() && order != common))
                throw std::runtime_error("incompatible Qwen3.5 startup KV page order " + name);
            if (common.empty()) common = std::move(order);
            if (trace) {
                const auto label = parallel.world == 1 ? name : "rank=" + std::to_string(parallel.rank) + " " + name;
                std::fprintf(stderr, "QWEN35_KV_POOL %s required=%zu available=%zu bytes=%zu\n",
                             label.c_str(), size_t(minimum.pages), size_t(usable), size_t(pool->expansionBytes));
            }
        }
    }
    const auto usablePages = inventory.Capacity();
    report.swap(checked);
    return usablePages;
}

/**
 * 逐卡诊断配置必须覆盖整个 TP 组。所有 Worker 先检查完整列表，再只使用本卡的值。
 * @param text 逗号分隔的无符号十进制数，按组内 Rank 排列。
 * @param parallel 本次加载的固定通信组布局。
 * @param valid 逐项检查实际单位和上下限。禁止仅一张卡接受非法配置。
 * @return 本卡对应数值。格式、卡数或取值不符时终止加载。
 */
template<class Check>
uint32_t RankDiagnostic(std::string_view text, const ParallelConfig &parallel, Check valid) {
    uint32_t local = 0;
    for (uint32_t i = 0; i < parallel.world; ++i) {
        const auto comma = text.find(',');
        const auto part = text.substr(0, comma);
        uint32_t value = 0;
        const auto parsed = std::from_chars(part.data(), part.data() + part.size(), value);
        if (parsed.ec != std::errc{} || parsed.ptr != part.data() + part.size() ||
            (comma == text.npos) != (i + 1 == parallel.world) || !valid(value))
            throw std::invalid_argument("invalid per-rank Qwen3.5 diagnostic");
        if (i == parallel.rank) local = value;
        if (comma != text.npos) text.remove_prefix(comma + 1);
    }
    return local;
}

/**
 * 预热后在单模型、无活动请求的本卡 Worker 内确定最终共享页池。
 * 先保留预热工作区的实测占用。替换页池时先解除旧地址依赖，再释放并整池重建。
 * @param model 已完成普通预热的稠密模型，禁止用于已有回放图的实例。
 * @param layout 本卡每个 K/V 池的页布局。
 * @param minimum 已由模型配置计算的单请求最低保障。
 * @param params 仅在加载期间有效的 Worker 规划接口。
 * @param info 输入层计划和已去重的权重字节数，每次重新建池后更新逐层容量。
 * @param states 未分配的线性状态池所需字节数。
 * @param trace 是否逐池记录最终可用页数。
 * @param diagnosticLimit 仅索引诊断可收紧实测预算，单位为每池页数。零表示不额外限制。
 * @param graphGroup 多卡图使用的本副本通信组。其他路径为空，不参与图规格或页数协商。
 * @param sums 可选的单行解码诊断，捕获时录制固定地址的 SUM 拷贝节点。
 * @param verification 在每次更换页池前传入 false 销毁旧图，完成分配后传入 true 重新捕获。
 * @return 全部池共同确认的可用页数。无法满足最低保障时中止加载。
 */
uint64_t SizeStartupKV(Qwen3_5Model &model, const qwen35::KVLayout &layout, const FullHistoryKV &minimum,
                       const LoadParams &params, ModelInfo &info, uint64_t states, bool trace,
                       uint32_t diagnosticLimit, ncclComm_t graphGroup, qwen35::DecodeSumTrace *sums,
                       const std::function<void(bool)> &verification) {
    const auto device = params.parallel.device;
    const auto &budget = params.options.kvBudget;
    const auto perPage = minimum.totalBytes / minimum.pages;
    const auto weights = info.weightBytes;
    std::vector<uint32_t> layers;
    for (size_t i = 0; i < info.layerPlanId.size(); ++i)
        if (info.layerPlanId[i] == 'F') layers.push_back(uint32_t(i));

    auto pages = minimum.pages;
    auto prepare = [&](uint64_t count) {
        auto usable = PrepareStartupKV(model, layout, minimum, layers, count, params.parallel, false, info.kvPools);
        if (params.options.graph) {
            // 固定张量和图实例进入显存读数。预热临时页归还后再次核对各池及分配顺序。
            auto capture = [&] { model.CaptureProcessGraph(1); };
            if (sums) sums->Record(true, capture);
            else capture();
            if (info.capacity.slots >= 2) model.CaptureProcessGraph(2);
            if (info.capacity.slots >= 4) model.CaptureProcessGraph(4);
            verification(true);
            usable = PrepareStartupKV(model, layout, minimum, layers, count, params.parallel, false, info.kvPools);
        }
        return usable;
    };
    auto verified = prepare(pages);
    if (budget) {
        auto available = budget(weights, states, minimum.totalBytes);
        if (params.options.cacheTokens)
            available = std::min<uint64_t>(available, CacheBytes(ContextPages(params.options.cacheTokens), perPage));
        if (diagnosticLimit && perPage && available / perPage >= diagnosticLimit)
            available = diagnosticLimit * perPage;
        for (;;) {
            // 本卡不足时也要参加本轮裁决，不能在其他卡进入归约前单独退出。
            const auto local = graphGroup && available < minimum.totalBytes
                ? uint64_t(0) : minimum.PagesWithin(available, layout.pageLen);
            // 重建页池会触发整组重新捕获。每轮取各卡能容纳的共同页数后才能决定退出。
            const auto target = graphGroup ? WorkerWarmupMin(graphGroup, uint32_t(local)) : local;
            if (!target)
                throw std::runtime_error("insufficient TP graph KV capacity after capture");
            if (target < minimum.pages || target > local)
                throw std::runtime_error("invalid graph KV page consensus");
            if (graphGroup)
                std::fprintf(stderr, "QWEN35_GRAPH_KV rank=%u current=%zu local=%zu target=%zu\n",
                             params.parallel.rank, size_t(pages), size_t(local), size_t(target));
            std::fprintf(stderr, "WORKER_KV_BUDGET gpu=%d current=%zu page_bytes=%zu available=%zu target=%zu\n",
                         device, size_t(pages), size_t(perPage), size_t(available), size_t(target));
            if (target == pages) break;

            if (params.options.graph) {
                verification(false);
                model.ReleaseProcessGraph();
            }
            model.ResetCudaServingForKvCacheResize();
            if (cudaDeviceSynchronize() != cudaSuccess)
                throw std::runtime_error("Qwen3.5 cannot confirm KV resize safety");
            ClearAllPagedCacheManagers();
            SetMaxTokens(int(target * layout.pageLen));
            verified = prepare(target);
            pages = target;

            // 设备分配粒度可能额外消耗预算。保留预热时的上限，复核后只能下调，不来回扩缩。
            available = std::min(available, budget(weights, states, pages * perPage));
        }
    }
    if (trace) verified = PrepareStartupKV(model, layout, minimum, layers, pages, params.parallel, true, info.kvPools);
    return verified;
}

/**
 * 绑定预热和正式前向共用的查表操作。输入和输出均留在本卡默认流，模型不接触通信句柄。
 * @param op 与本模型共同持有的分片映射、通信操作及越界标记。
 * @param device 当前 Worker 绑定的设备编号。
 * @param rows 本卡权重实际存储行数。
 * @param hidden 完整隐藏宽度。
 * @return 接收连续 FP32[1,T] 和 FP16[rows,H] 的操作，写入 FP16[1,T,H]，布局错误时抛出异常。
 */
Qwen3_5Model::ProcessEmbedding BindEmbedding(std::shared_ptr<VocabularyEmbedding> op, int device,
                                           uint32_t rows, uint32_t hidden) {
    return [op = std::move(op), device, rows, hidden](const Data &ids, const Data &weight, Data &output) {
        if (ids.dataDevice != DataDevice::CUDA || !ids.cudaData || ids.dataType != DataType::FLOAT32 ||
            ids.dataDeviceIds.size() != 1 || ids.dataDeviceIds.front() != device ||
            ids.dims.size() != 2 || ids.dims[0] != 1 || ids.dims[1] <= 0 ||
            ids.strides.size() != 2 || ids.Count(0) != uint64_t(ids.dims[1]) || ids.strides[1] != 1 ||
            weight.dataDevice != DataDevice::CUDA || weight.dataDeviceIds != ids.dataDeviceIds ||
            weight.dataType != DataType::FLOAT16 || !weight.cudaData || weight.dims.size() != 2 ||
            weight.dims[0] != int(rows) || weight.dims[1] != int(hidden) ||
            weight.strides.size() != 2 || weight.strides[0] != hidden || weight.strides[1] != 1 ||
            uint64_t(ids.dims[1]) * hidden > INT32_MAX)
            throw std::invalid_argument("invalid Qwen3.5 process embedding shape or device");

        output.dataDevice = DataDevice::CUDA;
        output.dataDeviceIds = ids.dataDeviceIds;
        output.dataType = DataType::FLOAT16;
        output.Resize({1, ids.dims[1], int(hidden)});
        output.Allocate(false);
        op->Lookup(static_cast<const float *>(ids.cudaData), weight.cudaData, output.cudaData, ids.dims[1], hidden);
        op->Sum(output.cudaData, output.Count(0));
    };
}

/**
 * 本卡稠密验证前向共用的设备存储。所有行按同一流串行使用，独占至本行前向完成。
 * 加载计划与实际分配共用同一份容量表。绑定后禁止移动对象，卸载前须确认设备访问结束。
 */
class VerificationWorkspace {
    /** 单个连续 FP16 张量的分配记录，成员地址指向本对象持有的张量。 */
    struct Binding {
        Data *tensor;           ///< 张量本体管理设备分配，算子可以调整逻辑形状。
        uint64_t elements;      ///< 最大验证宽度需要的元素数，加载后不变。
        const void *address{};  ///< 分配后记下的本卡首址，逐行复核，不跨进程传输。
    };
    std::vector<Binding> bindings; ///< 用同一顺序规划、分配和核对各个中间张量。
    int device;                    ///< 本实例所属的 CUDA 设备编号。

public:
    Qwen3_5Model::ProcessVerificationWork work; ///< 只供当前验证前向借用，禁止用于保存请求结果。
    uint64_t bytes{}; ///< 本卡只计一次的 FP16 中间张量总字节数，不含各请求自己的输出。
    uint64_t uses{};  ///< 已完成并通过地址检查的验证行数，卸载随实例清零。

    /**
     * 只计算空间，不申请显存，供启动预算在权重和页池分配前使用。
     * @param layout 本卡头数、MLP 通道切分与完整隐藏宽度。
     * @param cache 已按同一卡的头数核准的卷积和线性投影宽度。
     * @param width 最大候选数量加一。
     * @param gpu 本卡设备号。
     */
    VerificationWorkspace(const DenseLayout &layout, const qwen35::DenseCachePlan &cache,
                          uint32_t width, int gpu) : device(gpu) {
        const auto &local = layout.partition;
        const auto &config = layout.config;
        const uint64_t hidden = config.hidden, mlp = local.mlp.count;
        const auto q = CacheBytes(local.queries.count, config.headDim);
        const auto kv = CacheBytes(local.kv.count, config.headDim);
        const auto values = CacheBytes(local.values.count, config.valueDim);
        auto bind = [&](Data &tensor, uint64_t channels) {
            const auto elements = CacheBytes(width, channels);
            if (elements > INT32_MAX) throw std::overflow_error("Qwen3.5 verification tensor too large");
            bindings.push_back({&tensor, elements});
            bytes += elements * sizeof(uint16_t);
        };
        bind(work.attenInput, hidden);
        bind(work.merged, 2 * (q + kv));
        bind(work.qgate, 2 * q);
        bind(work.gate, q);
        bind(work.q, q);
        bind(work.k, kv);
        bind(work.v, kv);
        bind(work.attenOutput, q);
        bind(work.attenLastOutput, hidden);
        bind(work.gateupResult, 2 * mlp);
        bind(work.swigluResult, mlp);
        bind(work.mlpPart, hidden);
        bind(work.gdnMerged, cache.projection);
        bind(work.baMerged, 2ULL * local.values.count);
        bind(work.qkvConvInput, cache.channels);
        bind(work.qkvConvInputPermuted, cache.channels);
        bind(work.z, values);
        bind(work.convOutput, cache.channels);
        bind(work.convOutputPermuted, cache.channels);
        bind(work.coreAttnOut, values);
    }

    VerificationWorkspace(const VerificationWorkspace &) = delete;
    VerificationWorkspace &operator=(const VerificationWorkspace &) = delete;

    /** 通过预热容量检查后一次分配最大形状，后续调用只改逻辑尺寸。 */
    void Allocate() {
        for (auto &binding : bindings) {
            auto &tensor = *binding.tensor;
            tensor.dataDevice = DataDevice::CUDA;
            tensor.dataDeviceIds = {device};
            tensor.dataType = DataType::FLOAT16;
            tensor.Resize({int(binding.elements)});
            tensor.Allocate(false);
            binding.address = tensor.cudaData;
        }
        std::unordered_set<const void *> addresses;
        Check(addresses);
    }

    /**
     * 检查固定容量和独占性，任一检查失败须隔离本卡。
     * @param addresses 已占用的输入输出和缓存地址，调用中加入各工作张量的地址。
     */
    void Check(std::unordered_set<const void *> &addresses) const {
        for (const auto &binding : bindings) {
            const auto &data = *binding.tensor;
            if (!binding.address || data.cudaData != binding.address || data.isFake || data.cudaDataBorrowed ||
                data.dataType != DataType::FLOAT16 || data.dataDevice != DataDevice::CUDA ||
                data.dataDeviceIds.size() != 1 || data.dataDeviceIds.front() != device ||
                data.expansionSize != binding.elements || data.expansionBytes != binding.elements * sizeof(uint16_t) ||
                data.Count(0) > binding.elements || !addresses.insert(binding.address).second)
                throw std::runtime_error("invalid Qwen3.5 verification scratch storage");
        }
    }
};

/** GPU Worker 的本卡稠密实例。权重分片常驻，每个活动请求独立持有本卡逐层状态。 */
class DenseExecutor final : public IModelExecutor {
    uint32_t servicePositions{}; ///< 加载确定的单请求逻辑上限，扩容共享池时保持不变。
    uint32_t prefixPositions{}; ///< 全组一致的页边界标志数，末尾不足一页的位置不生成候选。
    using Layers = std::vector<std::pair<Data, Data>>;
    using Prefixes = WorkerPrefixCache<Layers>;
    // 主机快照按线性层保存卷积、递归两个物理转置标记。逻辑尺寸由本次不可变分片配置确定。
    using Transposes = std::vector<uint8_t>;
    qwen35::DenseReader startup;            ///< 本卡预读任务，一次加载后只允许重新读取快照。
    const hicache::Runtime *hostRuntime;      ///< 借用 Worker 的启动预算，空值表示仅使用显存。
    std::unique_ptr<WorkerHostPrefix> host;  ///< 仅显式开启分层缓存时创建，绝不跨模型复用目录。
    int device{-1};                          ///< 本次加载的 CUDA 设备号，卸载后清除。
    // 沿用线程端全局和单请求的默认快照数量上限。每个实例独立计费与淘汰。
    static constexpr uint32_t kSnapshotLimit = 8;
    static constexpr uint32_t kRequestLimit = 4;
    std::vector<PagedCacheManager *> exclusivePools; ///< 禁用前缀时借用本卡全部 K、V 池，模型卸载前清空。
    std::unique_ptr<Prefixes> prefixes; ///< 本模型实例的本卡索引，销毁必须早于页池。
    std::function<void(uint8_t *, size_t)> intersectPrefixes; ///< 仅启用前缀的多卡实例借用，随模型卸载清空。
    qwen35::SnapshotPolicy policy;      ///< 在本次模型加载时按实际页长确定，禁用缓存时不使用。

    /** 当前请求代次独占一个本卡状态槽。确认设备停止访问后才可销毁并解除分页缓存引用。 */
    struct Request {
        BeginParams params;        ///< 持有 Prompt，直到收尾完成。
        std::shared_ptr<hicache::Request> hostAccess; ///< 持有本代主机访问记录，不持有设备数据。
        ContextRef handle{};       ///< 实例内不复用的逻辑槽位，与层号一起定位卷积和递归状态。
        std::vector<int> pages;    ///< 已核对的本请求物理页号，所有全注意力层的 K、V 共用编号，各池独立。
        size_t readOnly{};         ///< 已恢复或发布的只读前缀页数，未写满尾页永远不包含在内。
        std::vector<int> inputs;   ///< 启用前缀时按实际计算顺序追加，采样尚未输入模型的 ID 不登记。
        uint32_t selectedPrefix{}; ///< 初始化时协商的快照长度。零表示未命中，非零且进度为零表示快照失效或本次领取已撤销。
        bool saved{};              ///< 本代是否已经成功发布过快照，用于按页间隔的首次保存。
        bool missingState{};       ///< 预检发现已确认的线性状态缺失，本代从此仅能查询和归还。
        // 仅诊断时把本请求稳定的描述符映射为局部编号，随请求销毁，不导出主机或设备地址。
        std::map<const Data *, size_t> traceSlots;
        std::vector<const void *> residentAddresses; ///< 仅诊断时按线性层顺序记录本次新借用的保留地址，归还时核对，不导出。
        qwen35::DenseStateSlots::Lease cache; ///< 持有成对的卷积与递归状态和对应的 KV 页描述符。
        std::unique_ptr<Qwen3_5Model::ProcessDraft> draft; ///< 本代从零开始建立的预测历史，恢复缺失预测状态的前缀时保持为空。
        qwen35::CachePosition position; ///< 三类缓存的共同进度及本次分配是否仍可续算。
        uint64_t nextStep{1};      ///< 本代首次采样从已接受步数加一开始，此后仅在产生分数行时递增。
    };
    /**
     * 当前批次最后一个提交段，独占本卡前向和输出缓冲区直到原线程确认设备完成。
     * 快照边界之前的各段已完成，批次应答仍按调度器原始区间合并一次。
     */
    struct ForwardTail {
        BatchItem segment;             ///< 末段的身份、位置和输入引用，Decode 槽仍由 Worker 保留。
        uint32_t start{};              ///< 本次调度的完整区间起点，可能早于末段。
        size_t initialPages{};         ///< 整个区间开始时的页数，用于上报总增量。
        size_t segmentPages{};         ///< 末段开始时的页数，用于核对快照追加。
        uint32_t row{};                ///< 原始采样行，未请求采样时忽略。
        std::shared_ptr<Data> scores;  ///< 保留分数行的目标存储，故障隔离前也不得复用。
        Data scratch;                  ///< 多行拼接的设备源，复制结束前不能归还。
        std::thread::id thread = std::this_thread::get_id(); ///< 只有提交线程可检查其每线程流。
        bool waited{};                 ///< 曾观察到设备未就绪，仅供验收区分立即完成。
    };
    std::optional<BatchWorkspace<Data>> scoreWorkspace; ///< 本卡多行 FP32 结果按行计费，输出消费者和末段共同持有。
    using Verification = Qwen3_5Model::ProcessVerification;
    std::optional<BatchWorkspace<Verification>> verificationPool; ///< 每请求验证行独占一份，确认回调释放前不可覆盖。
    std::unique_ptr<VerificationWorkspace> verificationWork; ///< 验证前向逐行复用，保留回调只持有各自的验证槽。
    /**
     * 本卡验证图的一行。按规格保留捕获时的绑定与写入记录，生命周期短于中转区和验证槽池。
     * 各图共用同一行号的固定设备存储，按本卡流顺序执行，保留回调归还前不得覆盖对应验证槽。
     */
    struct VerificationRow {
        Layers &layers; ///< 借用同一行号的窗口、VK 矩阵和页池绑定，实际页号随每次回放更新。
        const Verification *slot{}; ///< 借用单位容量池内本行的持久存储，不持有请求租约。
        std::vector<const void *> bindings; ///< 各层按 K/V 顺序记录线性状态或页池的设备地址。
        std::vector<const void *> outputs; ///< 验证槽按输入、输出及快照顺序记录的设备地址。
        std::string order; ///< 拥有逐层写入记录借用的层序，直到图失效。
        std::optional<Qwen35CacheProgress> progress; ///< 仅捕获时提交且覆盖完整层序的更新可回放。
        std::vector<std::vector<int>> written; ///< 捕获期间各快照实际写入的掩码，预热记录不计入。
        uint32_t recurrentRows{}; ///< 捕获时逐行递推的实际行数，融合序列不计入。
        explicit VerificationRow(Layers &storage) : layers(storage) {}
    };

    /** 本卡一次精确规格的主模型验证。所有行属于同一张图，任一行失败时均不发布完成记录。 */
    struct VerificationGraph {
        std::vector<std::unique_ptr<VerificationRow>> rows; ///< 捕获后地址固定，每行独立持有分页计划的身份。
        WorkerCudaGraph graph; ///< 当前固定流与页池代次上的整批前向，不包含预测或接受判断。
        uint64_t replays{}; ///< 本规格已确认的真实回放批数，不含捕获与预热。
    };
    using VerificationShape = std::pair<uint32_t, uint32_t>; ///< 真实请求数与每请求验证长度 K+1。
    std::vector<Layers> verificationLayers; ///< 各行独占固定中转区，所有图失效且分页计划释放后才清理。
    std::map<VerificationShape, VerificationGraph> verificationGraphs; ///< 仅同时启用 Graph 和预测时持有本卡实例。
    uint32_t verificationSlots{}; ///< 当前加载已创建的验证槽数，空闲槽原地复用，卸载清零。
    std::optional<ForwardTail> tail;   ///< 一次只允许一个批次占用，确认完成后清空，故障时随实例隔离。
    ParallelConfig parallel{};          ///< 当前模型绑定的设备与进程组，用于校验局部拒绝权限和标记完成来源。
    bool traceCompletion{};            ///< 仅显式验收时按卡输出末段确认信息，卸载时清空。
    uint32_t draftLimit{}; ///< 本次加载核准的每请求候选上限，零表示不维护预测状态，卸载时清空。
    bool graphReady{};                   ///< 全部已声明规格捕获和临时页归还均已确认，模型卸载前清除。
    uint64_t graphReplays{};             ///< 本实例完成的单行图回放数，不包含预热、失败和普通前向。
    uint64_t batchGraphReplays{};        ///< 完成的双行回放次数，按批次计数，模型卸载时清零。
    uint64_t fourGraphReplays{};         ///< 已完成的精确四行回放次数，卸载时清零。
    uint64_t paddedGraphReplays{};       ///< 三个真实请求使用四行图的次数，只在全批确认后计入。
    int paddingPage{-1};                ///< 图专用末页号，所有全注意力池各持一份引用。-1 表示未预留。
    std::unique_ptr<qwen35::DecodeSumTrace> sums; ///< 可选的逐卡诊断，固定页锁定内存晚于图销毁。
    std::unique_ptr<basellm> owner;       ///< 由 Worker 加载、卸载的模型。
    ncclComm_t comm;                     ///< 借用 Worker 的当前通信组，实例不创建或销毁通信组。
    std::shared_ptr<VocabularyEmbedding> embedding; ///< 与模型共用查表状态，在前向完成后检查设备标记。
    Qwen3_5Model *model = nullptr;        ///< 借用 owner，卸载时清空。
    ModelInfo plan;                       ///< 模型实例固定的布局和容量。
    qwen35::KVLayout kvLayout;            ///< 来自本次加载配置与本卡 KV 头数的全注意力页布局。
    std::string indexTraceDir;            ///< 显式开启后记录本次访问的请求、页表及描述符编号。
    bool tracePageRoom{};                ///< 仅显式限制诊断页池时记录逐层真实空闲量与淘汰计数，卸载后关闭。
    std::string graphPeerTest;           ///< 显式诊断中选择末卡延迟或图失效，空值关闭，卸载时清除。
    std::string graphTraceDir;            ///< 显式指定后逐次核查已回放的输入和页表，卸载时清空。
    std::string progressTraceDir;         ///< 仅显式开启时，在段末导出实际输入和有效前缀，卸载时清空。
    std::string releaseTraceDir;          ///< 仅回收验收时记录每个上下文首段状态和归还结果，卸载时清空。
    std::string scoreTraceDir;            ///< 仅在显式诊断时记录首个三请求验证批次的投影与整批分数，写完或卸载时清空。
    std::string kvTraceDir;               ///< 非空时采集第一个页边界及完整验证段，目录由验收进程独占。
    qwen35::ConvLayout convLayout;        ///< 本卡线性注意力的 QKV 通道、固定窗口和输入投影宽度。
    std::string convTraceDir;             ///< 仅诊断时提供的卷积记录目录，卸载后清空。
    RecurrentLayout recurrentLayout;      ///< 来自本卡模型配置，卸载后清空。
    std::string recurrentTraceDir;        ///< 加载时读取，空目录表示不采集递归矩阵。
    uint32_t clearHistoryHandle{};       ///< 仅单卡索引验收时清除指定上下文的一层逻辑历史，命中或卸载后清零。
    std::optional<uint32_t> faultStart;   ///< 仅索引验收时指定故障段起点，默认关闭，卸载时清除。
    bool interruptRollback{};            ///< 仅单卡进度验收中断首次实际回退，不改变候选或接受结果，卸载时清除。
    uint32_t failDescriptor{};            ///< 仅索引诊断指定一次失败的本卡上下文序号，命中或卸载后清零。
    uint32_t failRestoreState{};          ///< 仅逐卡诊断，在指定前缀首次领取卷积历史后拒绝递归分配，回滚或卸载后清零。
    uint32_t expireClaim{};               ///< 仅索引诊断使用，首次选中该位置后模拟快照被淘汰，零表示禁用或已执行。
    uint32_t evictSnapshot{};             ///< 索引诊断中只淘汰一次本卡指定位置的新快照。零表示禁用或已完成。
    bool traceLayers{};                   ///< 加载时按环境开关启用本实例层序诊断，卸载时清空。
    std::unique_ptr<qwen35::DenseStateSlots> stateSlots; ///< 仅本卡使用，所有请求归还后才随模型卸载。
    std::map<RequestId, std::unique_ptr<Request>> active;  ///< 按 UUID 查找，代次和槽位须另行核对。
    ContextRef serial{};                  ///< 实例生命期内不复用编号。
    ReleaseHistory released;              ///< 本卡已核实的各代次回执，定时清理，不持有设备存储。
    bool isolated{};                      ///< 故障后锁定本实例，拒绝续算及按旧页表核销资源，等待进程组回收。

    /**
     * 按本卡物理页号核对一份页表与其他活动请求的交集，同一页有多个同伴也只记一次。
     * @param pages 已校验过的本卡候选页或正要归还的活动页。
     * @param self 收尾时排除本请求，初始化时请求尚未加入活动表。
     * @return 正在被其他请求使用的物理页数。
     */
    uint32_t SharedPages(const std::vector<int> &pages, const Request *self = nullptr) const {
        return uint32_t(std::count_if(pages.begin(), pages.end(), [&](int page) {
            return std::any_of(active.begin(), active.end(), [&](const auto &item) {
                const auto &peer = *item.second;
                return &peer != self && std::find(peer.pages.begin(), peer.pages.end(), page) != peer.pages.end();
            });
        }));
    }

    /** 汇总本卡物理占用。单请求查询仍按其完整逻辑页表报告。 */
    ResourceUsage Usage() const {
        ResourceUsage usage{0, active.size(), 0};
        if (prefixes && active.size() > 1) {
            std::unordered_set<int> physical;
            for (const auto &entry : active)
                physical.insert(entry.second->pages.begin(), entry.second->pages.end());
            usage.pages = physical.size();
            return usage;
        }
        for (const auto &entry : active) usage.pages += entry.second->pages.size();
        return usage;
    }

    /** 确认全注意力缓存能共用本轮 Decode 索引，线性层已产生两份设备状态。 */
    bool CacheReady(Request &request, uint32_t end) const {
        if (!stateSlots->Owns(request.cache, request.params.key, request.handle)) return false;
        const auto &layers = request.cache->layers;
        if (!end || layers.size() != plan.layerPlanId.size()) return false;
        uint64_t historyLeft = plan.convolution.perSlot, stateLeft = plan.recurrent.perSlot;
        const std::vector<int> *decodePages = nullptr;
        for (size_t i = 0; i < layers.size(); ++i) {
            const auto &[key, value] = layers[i];
            if (model->IsLinearAttentionLayer(int(i))) {
                if (!convLayout.Valid(key) || !recurrentLayout.Valid(value) || key.cudaData == value.cudaData ||
                    key.isFake || value.isFake || key.cudaDataBorrowed || value.cudaDataBorrowed ||
                    key.expansionBytes > historyLeft || value.expansionBytes > stateLeft) return false;
                historyLeft -= key.expansionBytes;
                stateLeft -= value.expansionBytes;
                for (const auto &entry : active) {
                    const auto &peer = *entry.second;
                    if (&peer == &request || !peer.position.Confirmed()) continue;
                    const auto &[conv, state] = peer.cache->layers[i];
                    if (key.cudaData == conv.cudaData || key.cudaData == state.cudaData ||
                        value.cudaData == conv.cudaData || value.cudaData == state.cudaData) return false;
                }
                continue;
            }

            // 当前单卡前向中，所有全注意力层的融合 Decode 复用首层生成的插入页号和页表。
            if (!kvLayout.Valid(key, int(end)) || !kvLayout.Valid(value, int(end)) ||
                key.pagedKVCacheData != model->GetPagedKVCacheManager(int(i), true) ||
                value.pagedKVCacheData != model->GetPagedKVCacheManager(int(i), false) ||
                key.pagedKVCacheData == value.pagedKVCacheData || key.pageIndex != value.pageIndex ||
                (decodePages && key.pageIndex != *decodePages)) return false;
            decodePages = &key.pageIndex;
        }
        if (historyLeft || stateLeft || !decodePages || decodePages->size() < request.pages.size() ||
            !std::equal(request.pages.begin(), request.pages.end(), decodePages->begin())) return false;
        if (request.readOnly > end / kvLayout.pageLen ||
            (paddingPage >= 0 && std::find(decodePages->begin(), decodePages->end(), paddingPage) != decodePages->end()))
            return false;
        for (const auto &entry : active) {
            const auto &peer = *entry.second;
            if (&peer != &request && !qwen35::CompatiblePages(*decodePages, request.readOnly,
                                                               peer.pages, peer.readOnly)) return false;
        }
        request.pages = *decodePages;
        return true;
    }

    /**
     * 检查已清除逻辑内容的线性状态仍持有原规格的独占 FP16 分配。
     * @param part 已停止读写的卷积窗口或递归矩阵。
     * @param elements 该层在本卡要求的物理元素数。
     * @return 只有形状及页引用均为空、实际存储完整时为真。地址唯一性由调用者统一核对。
     */
    static bool ClearedStorage(const Data &part, uint64_t elements) {
        return part.dims.empty() && part.strides.empty() && part.expansionDims.empty() &&
               part.pageIndex.empty() && !part.isPagedKVCache && !part.pagedKVCacheData &&
               !part.isLinearAttentionTransposed && !part.lastPageLen && part.isLinearAttention &&
               part.dataType == DataType::FLOAT16 && part.dataDevice == DataDevice::CUDA &&
               part.cudaData && !part.cpuData && !part.isFake && !part.cudaDataBorrowed &&
               part.expansionSize == elements && part.expansionBytes == elements * sizeof(uint16_t);
    }

    /**
     * 核对空闲或刚借出的常驻槽。没有逻辑形状时只按本卡布局检查物理容量与独占性。
     * @param slot 本次加载中已完整核实过的状态槽。
     * @param seen 本轮检查中已登记的私有地址，跨所有槽和所有层排除重叠。
     * @return 任一旧页、有效形状、借用地址或错误容量仍在时返回假。
     */
    bool EmptyResident(const qwen35::DenseStateSlots::Slot &slot,
                       std::unordered_set<const void *> &seen) const {
        if (!slot.resident || slot.layers.size() != plan.layerPlanId.size()) return false;
        const uint64_t window = uint64_t(convLayout.channels) * convLayout.window;
        const uint64_t matrix = uint64_t(recurrentLayout.heads) * recurrentLayout.keyDim * recurrentLayout.valueDim;
        for (size_t i = 0; i < slot.layers.size(); ++i) {
            const auto &[key, value] = slot.layers[i];
            for (auto *part : {&key, &value}) {
                if (plan.layerPlanId[i] != 'L') {
                    if (part->cudaData || !part->dims.empty() || !part->strides.empty() ||
                        !part->expansionDims.empty() || !part->pageIndex.empty() || part->isPagedKVCache ||
                        part->pagedKVCacheData || part->isLinearAttentionTransposed || part->lastPageLen) return false;
                    continue;
                }

                const uint64_t elements = part == &key ? window : matrix;
                if (!ClearedStorage(*part, elements) || !seen.insert(part->cudaData).second) return false;
            }
        }
        return true;
    }

    /**
     * 收尾时核对本卡活动请求的页引用和独占状态，避免先析构错误描述符再检查引用数。
     * 设备访问已结束，执行器串行处理本卡指令。逐池持锁，不跨层持锁。
     * @param checkEmpty 销毁有页请求后仍需检查空池。未执行过前向的请求没有持有页。
     * @param pending 尚未发布的恢复上下文，只在已领取完整页且复制前分配失败时传入。
     * @return 仅当有效进度、线性状态归属及每个 K、V 页池的引用一致时返回 true。
     */
    bool CheckOwnership(bool checkEmpty, const Request *pending = nullptr) const {
        if (kvLayout.pageLen <= 0 || !stateSlots) return false;
        std::vector<int> owned;
        std::unordered_set<const void *> privateBuffers;
        if (!stateSlots->InspectIdle([&](const auto &slot) {
                return !slot.handle && EmptyResident(slot, privateBuffers);
            })) return false;
        if (pending) {
            if (!stateSlots->Owns(pending->cache, pending->params.key, pending->handle)) return false;
            if (!prefixes || !pending->selectedPrefix || pending->position.Confirmed() ||
                !pending->pages.empty() || active.count(pending->params.key.uuid)) return false;
            const auto &layers = pending->cache->layers;
            if (layers.size() != plan.layerPlanId.size()) return false;
            for (size_t i = 0; i < layers.size(); ++i) {
                const auto &[key, value] = layers[i];
                if (model->IsLinearAttentionLayer(int(i))) {
                    for (auto *part : {&key, &value}) {
                        if (part->isPagedKVCache || part->isFake || part->cudaDataBorrowed ||
                            (part->cudaData && !privateBuffers.insert(part->cudaData).second)) return false;
                    }
                    continue;
                }
                if (!kvLayout.Valid(key, int(pending->selectedPrefix)) ||
                    !kvLayout.Valid(value, int(pending->selectedPrefix)) ||
                    key.pagedKVCacheData != model->GetPagedKVCacheManager(int(i), true) ||
                    value.pagedKVCacheData != model->GetPagedKVCacheManager(int(i), false) ||
                    key.pageIndex != value.pageIndex || (!owned.empty() && key.pageIndex != owned)) return false;
                if (owned.empty()) owned = key.pageIndex;
            }
            if (owned.empty()) return false;
        }

        for (const auto &entry : active) {
            const auto &request = *entry.second;
            if (!stateSlots->Owns(request.cache, request.params.key, request.handle)) return false;
            const auto end = request.position.Confirmed();
            const auto &layers = request.cache->layers;
            if (!request.position.UsableAt(end) || layers.size() != plan.layerPlanId.size() ||
                request.pages.size() != (end + kvLayout.pageLen - 1) / kvLayout.pageLen ||
                request.readOnly > end / kvLayout.pageLen || (prefixes && request.inputs.size() != end)) return false;
            if (prefixes) {
                for (const auto &other : active) {
                    const auto &peer = *other.second;
                    if (peer.handle < request.handle &&
                        !qwen35::CompatiblePages(request.pages, request.readOnly, peer.pages, peer.readOnly)) return false;
                }
            }

            if (!end && request.cache->resident) {
                if (!EmptyResident(*request.cache, privateBuffers)) return false;
                continue;
            }
            owned.insert(owned.end(), request.pages.begin(), request.pages.end());
            for (size_t i = 0; i < layers.size(); ++i) {
                const auto &[key, value] = layers[i];
                if (!end) {
                    // 初始化后尚未计算就取消，本代次不应持有任何物理状态。
                    if (!key.pageIndex.empty() || !value.pageIndex.empty() || key.cudaData || value.cudaData)
                        return false;
                } else if (model->IsLinearAttentionLayer(int(i))) {
                    // 预检已禁止该代续算。即使只缺一个逻辑窗口，也必须能独立核实两份设备分配。
                    const bool window = convLayout.Valid(key) || (request.missingState &&
                        ClearedStorage(key, uint64_t(convLayout.channels) * convLayout.window));
                    const bool matrix = recurrentLayout.Valid(value) || (request.missingState &&
                        ClearedStorage(value, uint64_t(recurrentLayout.heads) * recurrentLayout.keyDim * recurrentLayout.valueDim));
                    if (!window || !matrix || key.isFake || value.isFake ||
                        key.cudaDataBorrowed || value.cudaDataBorrowed || key.cpuData || value.cpuData ||
                        !privateBuffers.insert(key.cudaData).second || !privateBuffers.insert(value.cudaData).second)
                        return false;
                } else if ((request.missingState && (!kvLayout.Valid(key, int(end)) ||
                                                    !kvLayout.Valid(value, int(end)))) ||
                           !key.isPagedKVCache || !value.isPagedKVCache ||
                           key.pageIndex != request.pages || value.pageIndex != request.pages ||
                           key.pagedKVCacheData != model->GetPagedKVCacheManager(int(i), true) ||
                           value.pagedKVCacheData != model->GetPagedKVCacheManager(int(i), false)) {
                    return false;
                }
            }
        }

        if (paddingPage >= 0) {
            if (uint64_t(paddingPage) != plan.capacity.pages ||
                std::find(owned.begin(), owned.end(), paddingPage) != owned.end()) return false;
            owned.push_back(paddingPage);
        }
        if (owned.empty() && !checkEmpty) return true;
        for (size_t i = 0; i < plan.layerPlanId.size(); ++i) {
            if (model->IsLinearAttentionLayer(int(i))) continue;
            for (bool key : {true, false}) {
                auto *pool = model->GetPagedKVCacheManager(int(i), key);
                if (!pool) return false;
                std::lock_guard<std::mutex> lock(pool->pageIndexLocker);
                if (pool->pageLen != kvLayout.pageLen || pool->maxPages < int(plan.capacity.pages) ||
                    pool->pageRefCount.size() != size_t(pool->maxPages) ||
                    !(prefixes ? qwen35::SharedPagesMatch : qwen35::ExclusivePagesMatch)(
                        owned, pool->pageRefCount, pool->freePages, pool->triePages))
                    return false;
            }
        }
        return true;
    }

    /**
     * 在设备访问结束后一次取得两种容量。计数异常时禁止发布并隔离本卡。
     * @param report 本次已确认的恢复、批次或归还报告。未启用前缀时沿用原有预算路径。
     */
    template<class Report>
    void ReportPageRoom(Report &report) {
        if (!prefixes) return;
        try {
            // 物理统计包含图的独占引用，实际返回的空闲量已扣除该页。
            const auto room = prefixes->PageRoom(plan.capacity.pages + uint64_t(paddingPage >= 0));
            report.readyPages = room.first;
            report.safePages = room.second;
        } catch (...) {
            isolated = true;
            throw;
        }
    }

    /**
     * 读取当前单卡实例所持有的设备缓存，按底层分配地址核对独占关系。
     * 逐层统计常驻页池，不遍历请求的页表累加物理字节。分别核对快照及已恢复或计算的私有状态。
     * @param audit 卸载前可选的本卡归还记录，普通查询不注册释放通知。
     * @return 各类存储的分配字节数。布局、指针归属或容量不明时返回空值。
     */
    std::optional<CacheStorage> Storage(CacheReleaseLedger *audit = nullptr) const {
        if (!model || !CheckOwnership(audit != nullptr)) return std::nullopt;
        CacheStorage storage;
        std::unordered_set<const void *> seen;
        auto add = [&](const Data &buffer, uint64_t &bytes) {
            if (buffer.dataDevice != DataDevice::CUDA || !buffer.cudaData ||
                buffer.cudaDataBorrowed || buffer.isFake || !buffer.expansionBytes ||
                buffer.expansionBytes > UINT64_MAX - bytes ||
                (audit ? !audit->Track(buffer.cudaData, buffer.expansionBytes, buffer.directMemory)
                       : !seen.insert(buffer.cudaData).second))
                return false;
            bytes += buffer.expansionBytes;
            return true;
        };

        for (size_t i = 0; i < plan.layerPlanId.size(); ++i) {
            if (!model->IsLinearAttentionLayer(int(i))) {
                for (bool key : {true, false}) {
                    const auto *pool = model->GetPagedKVCacheManager(int(i), key);
                    if (!pool || !add(*pool, storage.kvPool)) return std::nullopt;
                }
                continue;
            }
            if (prefixes) {
                for (const auto &entry : prefixes->Entries()) {
                    const auto &[history, state] = entry.state->at(i);
                    if (!add(history, storage.convolution) || !add(state, storage.recurrent)) return std::nullopt;
                }
            }
        }

        // 空闲和已借出两部分互斥。复用槽收到新请求但尚未提交首轮时，物理容量仍然存在。
        auto addSlot = [&](const qwen35::DenseStateSlots::Slot &slot) {
            for (size_t i = 0; i < slot.layers.size(); ++i) {
                if (plan.layerPlanId[i] != 'L') continue;
                const auto &[window, matrix] = slot.layers[i];
                if (!add(window, storage.convolution) || !add(matrix, storage.recurrent)) return false;
            }
            return true;
        };
        if (!stateSlots->InspectIdle(addSlot)) return std::nullopt;
        for (const auto &entry : active) {
            const auto &request = *entry.second;
            if ((request.position.Confirmed() || request.cache->resident) && !addSlot(*request.cache))
                return std::nullopt;
        }

        // Eager 也会持有已经归还的验证槽；缩短 K 不释放先前的快照。图间共用槽只计一次。
        auto snapshots = [&](const Verification &slot) {
            if (slot.states.size() != plan.layerPlanId.size() || slot.written.size() != slot.states.size())
                return false;
            for (size_t i = 0; i < slot.states.size(); ++i) {
                const auto &layer = slot.states[i];
                const auto used = slot.written[i].size();
                if (layer.size() != (plan.layerPlanId[i] == 'L' ? draftLimit : 0) || used > layer.size())
                    return false;
                for (size_t n = 0; n < layer.size(); ++n) {
                    const auto &[window, matrix] = layer[n];
                    // 只有本次 K 之后未分配的默认描述符才可忽略，不能跳过本轮必要的快照。
                    if (n >= used && !window.cudaData && !matrix.cudaData && !window.expansionBytes &&
                        !matrix.expansionBytes && window.dims.empty() && matrix.dims.empty()) continue;
                    if (!convLayout.Valid(window) || !recurrentLayout.Valid(matrix) ||
                        !add(window, storage.convolution) || !add(matrix, storage.recurrent)) return false;
                }
            }
            return true;
        };
        if (verificationPool && !verificationPool->InspectStorage(snapshots)) return std::nullopt;
        return storage;
    }

    /** 只有所有线性层的两份状态都存在、独立且布局与当前模型一致才允许复制。 */
    bool ValidLinear(const Layers &layers) const {
        if (layers.size() != plan.layerPlanId.size()) return false;
        std::unordered_set<const void *> seen;
        for (size_t i = 0; i < layers.size(); ++i) {
            if (!model->IsLinearAttentionLayer(int(i))) continue;
            const auto &[history, state] = layers[i];
            if (!convLayout.Valid(history) || !recurrentLayout.Valid(state) ||
                !seen.insert(history.cudaData).second || !seen.insert(state.cudaData).second) return false;
        }
        return true;
    }

    /**
     * 为尚未发布的恢复上下文取得线性状态。故障注入位于卷积历史绑定之后。
     * @param part 本卡新建的 FP16 状态描述符，四维时为递归矩阵。
     * @param position 选定的前缀长度，单位 Token。
     * @return 明确的容量不足返回 false，其他异常不能当作可撤销的缺额。
     */
    bool AllocateRestorePart(Data &part, uint32_t position) const {
        if (failRestoreState && failRestoreState == position && part.dims.size() == 4) {
            // 本次未取得矩阵使用权，原有常驻容量不随撤销释放。
            qwen35::DenseStateSlots::Slot::Reset(part);
            return false;
        }
        if (!part.cudaData) return TryAllocateRestoreState(part);
        if (part.dims.size() == 4 ? !recurrentLayout.Valid(part) : !convLayout.Valid(part))
            throw std::logic_error("invalid resident prefix destination");
        return true;
    }

    /**
     * 复制所有线性层在同一位置的卷积窗口和递归矩阵。先分配全部独立缓冲，再成组提交复制。
     * @param src 本卡已确认的 FP16 状态，窗口 [1,C,4]，矩阵 [1,H,K,V]，原样保留物理转置标记。
     * @param dst 预先按模型层数建立的空描述符，成功返回后可独立写入。全注意力层不复制。
     * @param restoreAt 恢复时传入前缀长度。零表示发布快照，使用原分配路径。
     * @return 恢复分配缺少容量时返回 false，此时尚未提交任何复制。
     */
    bool CopyLinear(const Layers &src, Layers &dst, uint32_t restoreAt = 0) const {
        if (!ValidLinear(src) || dst.size() != src.size())
            throw std::runtime_error("incomplete Qwen3.5 snapshot");
        std::vector<std::pair<const Data *, Data *>> copies;
        auto prepare = [&](const Data &from, Data &to) {
            if ((!restoreAt && to.cudaData) || !to.dims.empty() || to.cpuData || to.isPagedKVCache)
                throw std::logic_error("nonempty snapshot buffer");
            to.dataDevice = DataDevice::CUDA;
            if (restoreAt) to.dataDeviceIds = {parallel.device};
            else to.dataDeviceIds = from.dataDeviceIds;
            to.dataType = DataType::FLOAT16;
            to.isKVCache = to.isLinearAttention = true;
            to.isLinearAttentionTransposed = from.isLinearAttentionTransposed;
            to.Resize(from.dims);
            if (!restoreAt) to.Allocate(false);
            else if (!AllocateRestorePart(to, restoreAt)) return false;
            if (!to.cudaData || to.cudaData == from.cudaData || to.GetBytes() != from.GetBytes())
                throw std::runtime_error("invalid Qwen3.5 snapshot buffer");
            copies.emplace_back(&from, &to);
            return true;
        };
        for (size_t i = 0; i < src.size(); ++i) {
            if (!model->IsLinearAttentionLayer(int(i))) continue;
            if (!prepare(src[i].first, dst[i].first) || !prepare(src[i].second, dst[i].second)) return false;
        }
        if (!ValidLinear(dst)) throw std::runtime_error("invalid Qwen3.5 snapshot layout");

        cudaError_t status = cudaSuccess;
        for (const auto &[from, to] : copies) {
            status = cudaMemcpyAsync(to->cudaData, from->cudaData, from->GetBytes(),
                                     cudaMemcpyDeviceToDevice, cudaStreamPerThread);
            if (status != cudaSuccess) break;
        }
        const auto done = cudaStreamSynchronize(cudaStreamPerThread);
        RequireWorkerCuda(status, "Qwen3.5 snapshot transfer failed");
        RequireWorkerCuda(done, "Qwen3.5 snapshot completion failed");
        return true;
    }

    /**
     * 按层收集连续的 FP16 卷积和递归分量。主机目录只持有转置标记，不保留设备地址。
     * @param layers 请求独占的各层状态，已完成前向或已按当前分片布局分配。
     * @param flags 备份时输出逐分量的物理转置标记，回载时传空。
     * @return 供本次写穿或回载使用的借用分量，布局不符时拒绝传输。
     */
    std::vector<hicache::Part> LinearParts(const Layers &layers, Transposes *flags = nullptr) const {
        if (!ValidLinear(layers)) throw std::runtime_error("invalid Qwen3.5 host snapshot source");
        std::vector<hicache::Part> parts;
        for (size_t i = 0; i < layers.size(); ++i) {
            if (!model->IsLinearAttentionLayer(int(i))) continue;
            for (auto *data : {&layers[i].first, &layers[i].second}) {
                parts.push_back({static_cast<uint8_t *>(data->cudaData), size_t(data->GetBytes()), device});
                if (flags) flags->push_back(data->isLinearAttentionTransposed);
            }
        }
        return parts;
    }

    /** 校验每个线性层在同一前缀位置的卷积窗口和递归矩阵大小，禁止按总字节数推断可恢复性。 */
    bool ValidHostLinear(const hicache::Hit &hit) const {
        const auto flags = std::static_pointer_cast<Transposes>(hit.layout);
        if (!flags || flags->size() != hit.sizes.size() ||
            std::any_of(flags->begin(), flags->end(), [](uint8_t x) { return x > 1; })) return false;
        const size_t conv = size_t(convLayout.channels) * convLayout.window * sizeof(uint16_t);
        const size_t state = size_t(recurrentLayout.heads) * recurrentLayout.keyDim *
                             recurrentLayout.valueDim * sizeof(uint16_t);
        size_t j = 0;
        for (int i = 0; i < model->block_cnt; ++i) {
            if (!model->IsLinearAttentionLayer(i)) continue;
            if (j + 2 > hit.sizes.size() || hit.sizes[j] != conv || hit.sizes[j + 1] != state) return false;
            j += 2;
        }
        return j && j == hit.sizes.size();
    }

    /**
     * 为 CPU 回载建立独立可写的 FP16 状态，卷积 [1,C,4]、递归 [1,H,K,V]。
     * @param hit 本次加载中已通过尺寸检查的只读状态快照。
     * @param layers 新请求上下文，线性层的逻辑形状为空，已有独占分配时直接覆盖。
     * @param position 已协商的回载位置，单位 Token。
     * @return 容量不足返回 false，禁止在分配不全时发起传输。
     */
    bool AllocateHostLinear(const hicache::Hit &hit, Layers &layers, uint32_t position) const {
        const auto flags = std::static_pointer_cast<Transposes>(hit.layout);
        size_t index = 0;
        auto allocate = [&](Data &to, const std::vector<int> &dims) {
            if (!to.dims.empty() || to.cpuData || to.isPagedKVCache)
                throw std::logic_error("nonempty Qwen3.5 host reload target");
            to.dataDevice = DataDevice::CUDA;
            to.dataDeviceIds = {device};
            to.dataType = DataType::FLOAT16;
            to.isKVCache = to.isLinearAttention = true;
            to.isLinearAttentionTransposed = flags->at(index++);
            to.Resize(dims);
            return AllocateRestorePart(to, position);
        };
        for (size_t i = 0; i < layers.size(); ++i) {
            if (!model->IsLinearAttentionLayer(int(i))) continue;
            if (!allocate(layers[i].first, {1, convLayout.channels, convLayout.window}) ||
                !allocate(layers[i].second, {1, recurrentLayout.heads, recurrentLayout.keyDim, recurrentLayout.valueDim}))
                return false;
        }
        return true;
    }

    /**
     * 按当前未发布的恢复尝试撤销设备状态及 KV 引用。保留上下文位置供组内缩短重试。
     * @param req 仅在显存或主机前缀领取后、复制发出前的明确分配不足时传入。
     * @param hostTargets 主机回载新领的页数，零表示只回载线性状态，空值表示显存命中。
     */
    void RollbackRestore(Request &req, std::optional<size_t> hostTargets) {
        // 未确认归属时禁用本卡，禁止失败出口再次析构这些描述符。
        isolated = true;
        if (!RestoreDeviceIdle() || !CheckOwnership(true, &req))
            throw std::runtime_error("unconfirmed restore allocation ownership");
        auto &layers = req.cache->layers;
        size_t parts = 0;
        for (size_t i = 0; i < layers.size(); ++i) {
            for (auto *part : {&layers[i].first, &layers[i].second}) {
                if (!model->IsLinearAttentionLayer(int(i))) {
                    ReleasePagedCacheReferences(*part, true);
                    qwen35::DenseStateSlots::Slot::Reset(*part);
                } else if (req.cache->resident) {
                    // 只撤销本次已绑定的目标。未触及的层也保留原分配，不能按释放字节数上报。
                    if (!part->dims.empty()) ++parts;
                    qwen35::DenseStateSlots::Slot::Reset(*part);
                    continue;
                } else if (part->cudaData) {
                    part->FreeSpace();
                    ++parts;
                }
                if (part->cudaData || !part->pageIndex.empty())
                    throw std::runtime_error("incomplete restore resource rollback");
            }
        }
        std::unordered_set<const void *> seen;
        if (!RestoreDeviceIdle() || !CheckOwnership(true) ||
            (req.cache->resident && !EmptyResident(*req.cache, seen)))
            throw std::runtime_error("unconfirmed restore resource rollback");
        isolated = false;
        if (failRestoreState == req.selectedPrefix) failRestoreState = 0;
        if (!indexTraceDir.empty()) {
            std::ostringstream record;
            WriteRequestId(record, req.params.key.uuid);
            record << ' ' << req.params.key.generation << ' ' << req.handle << ' ' << req.selectedPrefix
                   << ' ' << req.selectedPrefix / policy.page << ' ' << parts << ' ' << Usage().pages
                   << (hostTargets ? " cpu " : " gpu ") << hostTargets.value_or(0) << '\n';
            WriteIndexRecord(indexTraceDir + "/restore_release_" + std::to_string(req.handle) + ".txt", record.str());
        }
    }

    /** 在完整快照发布或选择性写穿的二次命中时备份，原始输入不包含已接受的生成位置。 */
    void BackupPrefix(const Request &req) const {
        auto flags = std::make_shared<Transposes>();
        auto parts = LinearParts(req.cache->layers, flags.get());
        host->Save(req.hostAccess, req.inputs, req.pages, req.params.input->size() - req.params.accepted,
                   std::move(parts), std::move(flags));
    }

    /**
     * 领取最长有效快照对应的完整页，再复制私有线性状态。失效或分配缺额已确认回滚时允许缩短重试。
     * @param req 新建的空请求，尚未向 Worker 发布上下文。
     * @param maximum 由准入预算和请求边界限制的可恢复长度，单位 Token。
     */
    void RestorePrefix(Request &req, uint32_t maximum) {
        auto fits = [&](const std::vector<int> &pages) {
            return pages.size() - SharedPages(pages) <= req.params.restore->pageBudget;
        };
        // 使用固定的逻辑页上限。各卡页池容量、快照集合或活动引用数可能不同。
        const auto positions = prefixes->Candidates<0>(
            *req.params.input, maximum, fits, [&](const Layers &layers) { return ValidLinear(layers); }, prefixPositions);
        WorkerHostPrefix::Plan reload;
        if (host) {
            const auto begin = req.params.input->begin();
            reload = host->Find(std::vector<int>(begin, begin + maximum),
                [&](size_t total, const std::vector<int> &resident) {
                    return total - SharedPages(resident) <= req.params.restore->pageBudget;
                }, [&](size_t n) { return positions.Has(n); },
                [&](const hicache::Hit &state) { return ValidHostLinear(state); });
        }

        std::optional<std::ostringstream> trace;
        const auto [count, hit] = positions.SelectIncluding([&](size_t n) { return reload.Has(n); }, [&](auto &flags) {
            if (!indexTraceDir.empty()) {
                WriteRequestId(trace.emplace(), req.params.key.uuid);
                *trace << ' ' << req.params.key.generation << ' ' << maximum << ' ';
                for (auto flag : flags) *trace << unsigned(flag);
            }
            if (intersectPrefixes) intersectPrefixes(flags.data(), flags.size());
            if (trace) {
                *trace << ' ';
                for (auto flag : flags) *trace << unsigned(flag);
            }
        });
        if (trace) {
            *trace << ' ' << (count * policy.page) << '\n';
            WriteIndexRecord(indexTraceDir + "/prefix_" + std::to_string(req.handle) + ".txt", trace->str());
        }
        if (!count) return;
        req.selectedPrefix = uint32_t(count * policy.page);
        if (hit && expireClaim == req.selectedPrefix) {
            // 验收时只移除选中的本卡快照。删除后禁止使用借用指针，也不删除其他请求的页。
            if (!prefixes->EvictSnapshot(hit->owner, expireClaim))
                throw std::runtime_error("missing selected snapshot");
            expireClaim = 0;
            return;
        }
        auto &layers = req.cache->layers;
        std::vector<Data *> targets;
        for (size_t i = 0; i < layers.size(); ++i) {
            if (model->IsLinearAttentionLayer(int(i))) continue;
            targets.push_back(&layers[i].first);
            targets.push_back(&layers[i].second);
        }
        const auto end = req.selectedPrefix;
        if (hit) {
            if (!prefixes->Claim(*hit, targets)) return;
            if (!CopyLinear(*hit->state, layers, end)) return RollbackRestore(req, std::nullopt);
        } else {
            const auto minimum = plan.prefill.Next(end, uint32_t(req.params.input->size()));
            const auto capacity = plan.capacity.pages + uint64_t(paddingPage >= 0);
            if (!host->Claim(reload, count, targets, [&](size_t pages) {
                    return prefixes->PrepareReload(pages, minimum, capacity);
                })) return;
            if (!AllocateHostLinear(reload.snapshots.at(count - 1), layers, end))
                return RollbackRestore(req, reload.ReloadPages(count));
            if (!indexTraceDir.empty()) {
                std::ostringstream record;
                WriteRequestId(record, req.params.key.uuid);
                record << ' ' << req.params.key.generation << ' ' << req.handle << ' ' << end
                       << ' ' << reload.ReloadPages(count) << '\n';
                WriteIndexRecord(indexTraceDir + "/reload_start_" + std::to_string(req.handle) + ".txt", record.str());
            }
            host->Load(req.hostAccess, reload, targets.front()->pageIndex, LinearParts(layers));
        }

        req.readOnly = count;
        req.inputs.assign(req.params.input->begin(), req.params.input->begin() + end);
        if (!CacheReady(req, end) || (hit && req.pages != hit->pages))
            throw std::runtime_error("inconsistent Qwen3.5 restored prefix");
        if (hit && host && hostRuntime->config.writePolicy == "write_through_selective") {
            // 显存命中会跳过已恢复区间的前向，不能依赖后续快照发布登记第二次访问。
            BackupPrefix(req);
        }
        if (!hit) {
            const auto reloaded = reload.ReloadPages(count);
            if (reloaded) {
                for (auto *data : targets) RecordPagedCachePrefix(*data, req.inputs);
                prefixes->Prune();
            }
            if (!indexTraceDir.empty()) {
                std::ostringstream record;
                WriteRequestId(record, req.params.key.uuid);
                record << ' ' << req.params.key.generation << ' ' << req.handle << ' ' << end << ' ' << count - reloaded
                       << ' ' << reloaded << ' ' << reload.snapshots[count - 1].sizes.size() << '\n';
                WriteIndexRecord(indexTraceDir + "/host_" + std::to_string(req.handle) + ".txt", record.str());
                if (hostRuntime->config.diskBytes) {
                    std::ostringstream source;
                    WriteRequestId(source, req.params.key.uuid);
                    source << ' ' << req.params.key.generation << ' ' << req.handle << ' ' << end << ' '
                           << reloaded << ' ' << reload.DiskPages(count) << ' '
                           << (reload.snapshots[count - 1].serial == 0) << '\n';
                    WriteIndexRecord(indexTraceDir + "/disk_" + std::to_string(req.handle) + ".txt", source.str());
                }
            }
        }
        // 诊断时保留首次续写前的逐层内容，使用独立文件，不能把恢复记成一次真实前向。
        if (!progressTraceDir.empty()) {
            const auto path = progressTraceDir + "/restore_" + std::to_string(req.handle) + "_" +
                              std::to_string(req.params.key.generation) + ".bin";
            TraceProgress(path, req, std::vector<uint32_t>(req.inputs.begin(), req.inputs.end()));
        }
        req.position.Restore(end);
    }

    /**
     * 只登记实际完成的输入，不把本轮尚未消费的采样结果算入前缀。
     * @param req 已完整通过本段前向核对的请求。
     * @param item 原批次项或在快照边界切出的连续子段。
     * @param oldPages 前向前已持有的逻辑页数，新增页可能淘汰旧索引。
     * @param accepted 验证后真正进入主模型缓存的候选，不含上一轮输入和本轮补充输出。
     */
    void PublishPrefix(Request &req, const BatchItem &item, size_t oldPages,
                       const std::vector<uint32_t> &accepted = std::vector<uint32_t>()) {
        if (oldPages != req.pages.size() && !prefixes->Entries().empty()) prefixes->Prune();
        const auto end = req.position.Confirmed();
        if (req.inputs.size() != item.start || item.start + item.count != end)
            throw std::logic_error("invalid Qwen3.5 prefix position");
        if (item.phase == Phase::Prefill) {
            const auto &prompt = *req.params.input;
            req.inputs.insert(req.inputs.end(), prompt.begin() + item.start, prompt.begin() + end);
        } else {
            if (accepted.size() + 1 != item.count) throw std::logic_error("invalid verified prefix length");
            req.inputs.push_back(int(item.decodeId.value()));
            req.inputs.insert(req.inputs.end(), accepted.begin(), accepted.end());
        }
        if (!policy.Due(end, req.saved)) return;
        if (prefixes->Publish(req.handle, req.inputs, req.pages, [&] {
                auto copy = std::make_unique<Layers>(plan.layerPlanId.size());
                try {
                    CopyLinear(req.cache->layers, *copy);
                } catch (...) {
                    // 只在设备已停止访问时析构临时副本，否则交给故障进程退出回收。
                    if (cudaDeviceSynchronize() != cudaSuccess) copy.release();
                    throw;
                }
                return copy;
            })) {
            req.readOnly = req.pages.size();
            req.saved = true;
            if (req.draft && !progressTraceDir.empty())
                std::fprintf(stderr, "QWEN35_VERIFIED_PREFIX %llu %llu %u %zu\n",
                             static_cast<unsigned long long>(req.handle),
                             static_cast<unsigned long long>(req.params.key.generation), end, req.readOnly);
            if (host) BackupPrefix(req);
            if (evictSnapshot == end) {
                if (!prefixes->EvictSnapshot(req.handle, end))
                    throw std::runtime_error("missing published Qwen3.5 snapshot");
                std::ostringstream record;
                WriteRequestId(record, req.params.key.uuid);
                record << ' ' << req.params.key.generation << ' ' << req.handle << ' ' << end << '\n';
                WriteIndexRecord(indexTraceDir + "/evicted.txt", record.str());
                evictSnapshot = 0;
            }
        }
    }

    /** 按请求身份查找当前分配。旧代次不能访问复用同一 UUID 的新上下文。 */
    Result<Request *> Lookup(const RequestKey &key) {
        const auto found = active.find(key.uuid);
        if (found == active.end())
            return ExecutorError{Code::REQUEST_NOT_FOUND, Scope::Request, "unknown request", key};
        if (!(key == found->second->params.key))
            return ExecutorError{Code::GENERATION_MISMATCH, Scope::Request, "stale generation", key};
        if (!stateSlots->Owns(found->second->cache, key, found->second->handle)) {
            isolated = true;
            return ExecutorError{Code::RESOURCE_UNKNOWN, Scope::Worker, "stale Qwen3.5 state slot", key};
        }
        return found->second.get();
    }

public:
    /** 借用已初始化的进程通信组，加载后至卸载前始终保持同一组。 */
    DenseExecutor(ncclComm_t comm, const hicache::Runtime *runtime, qwen35::DenseReader read)
        : startup(std::move(read)), hostRuntime(runtime), comm(comm) {}

    /** 加载本卡 FP16 文本模型并预热。拒绝将未支持的配置交给其他执行路径。 */
    Result<ModelInfo> LoadModel(const LoadParams &p) override {
        if (owner || isolated) return ExecutorError{Code::BUSY, Scope::Worker, "executor unavailable"};
        if (hostRuntime) {
            const auto &config = hostRuntime->config;
            if (!p.options.prefixCache || !config.enabled || config.metrics || !config.reloadExperiment.empty() ||
                config.writePolicy == "write_back" ||
                (config.snapshotTokens && uint32_t(config.snapshotTokens) != p.options.snapshotTokens))
                return ExecutorError{Code::UNSUPPORTED, Scope::Operation, "invalid Qwen3.5 worker host cache options"};
        }
        servicePositions = p.options.contextLimit;
        prefixPositions = ContextPages(servicePositions);
        if (GetLowMemMode())
            return ExecutorError{Code::UNSUPPORTED, Scope::Operation, "process decode requires CUDA embedding"};
        if (!p.parallel.world || p.parallel.rank >= p.parallel.world || (p.parallel.world > 1 && !comm) ||
            p.modelType != "qwen3_5" ||
            p.options.precision != "float16" ||
            (p.options.prefixCache && p.parallel.world > 1 && !p.options.intersectPrefixes) ||
            (!p.options.prefixCache && (p.options.snapshotTokens || p.options.snapshotPages)) ||
            p.options.pageSize != 128 || !servicePositions || servicePositions > kMaxProcessPositions ||
            p.limits.pages != prefixPositions ||
            !p.limits.slots || p.limits.slots > kMaxLocalRequests || p.options.prefillLimit > servicePositions ||
            p.limits.bytes || GetWeaveInferEnv().cudaGraph || GetWeaveInferEnv().skipWarmup)
            return ExecutorError{Code::UNSUPPORTED, Scope::Operation, "invalid Qwen3.5 FP16 process configuration"};
        std::unique_ptr<Qwen3_5Model> loaded;
        try {
            DenseLayout next;
            auto info = startup ? startup(p, next) : qwen35::ReadPlan(p, next);
            const auto &config = next.config;
            if (servicePositions > config.maxPositions)
                throw std::invalid_argument("Qwen3.5 context exceeds max_position_embeddings");
            if (p.options.mtp) {
                if (!config.mtp || !p.options.selectDraft || config.keyDim != 128 ||
                    config.kernel != 4 || !p.options.recordWarmup)
                    return ExecutorError{Code::UNSUPPORTED, Scope::Operation, "Qwen3.5 MTP requires dense verification with worker sampling"};
                draftLimit = std::min<uint32_t>(p.options.mtp, Qwen3_5Model::ProcessVerification::maxDrafts);
                info.enabled.emplace_back("mtp");
                info.enabled.emplace_back("mtp_max_" + std::to_string(draftLimit));
            } else draftLimit = 0;
            info.enabled.push_back("preempt_release");
            if (hostRuntime) info.enabled.push_back("host_prefix");
            if (hostRuntime && hostRuntime->config.diskBytes) info.enabled.push_back("disk_prefix");
            if (p.options.prefixCache) {
                policy = qwen35::SnapshotPolicy::Plan(p.options.pageSize, p.options.snapshotTokens,
                                                      p.options.snapshotPages);
                info.enabled.push_back("prefix_cache");
                if (p.parallel.world > 1) info.prefixPositions = prefixPositions;
            }
            for (const auto &feature : p.required)
                if (std::find(info.enabled.begin(), info.enabled.end(), feature) == info.enabled.end())
                    return ExecutorError{Code::UNSUPPORTED, Scope::Operation, feature};

            if (p.options.graph && (config.keyDim != 128 || config.kernel != 4 || !p.options.kvBudget))
                return ExecutorError{Code::UNSUPPORTED, Scope::Operation, "unsupported Qwen3.5 graph layout or budget"};
            const auto &local = next.partition;
            const auto cache = next.PlanCache(servicePositions, p.options.pageSize);
            const auto &minimum = cache.kv;
            info.convolution.perSlot = cache.convolution;
            info.recurrent.perSlot = cache.recurrent;
            if (p.options.prefixCache) {
                info.convolution.snapshots = CacheBytes(cache.convolution, kSnapshotLimit);
                info.recurrent.snapshots = CacheBytes(cache.recurrent, kSnapshotLimit);
            }
            if (draftLimit) {
                const auto snapshots = CacheBytes(info.capacity.slots, draftLimit);
                info.convolution.temporary = CacheBytes(cache.convolution, snapshots);
                info.recurrent.temporary = CacheBytes(cache.recurrent, snapshots);
            }
            const auto stateBytes = StatePoolPlan::Plan(info).Additional({});
            // 多行图输出和逐项前向拼接都使用连续 FP32 矩阵，不能挤占 KV 额度。
            std::unique_ptr<VerificationWorkspace> plannedWork;
            const auto scoreRows = CacheBytes(info.capacity.slots, 1 + draftLimit);
            uint64_t scratch = scoreRows > 1 ? CacheBytes(CacheBytes(info.vocabCount, sizeof(float)), scoreRows) : 0;
            if (draftLimit) {
                // 预测层使用独立的 FP16 K/V，各槽保留待确认的隐状态和投影。
                auto reserve = [&](uint64_t bytes) {
                    if (bytes > UINT64_MAX - scratch) throw std::overflow_error("Qwen3.5 prediction budget overflow");
                    scratch += bytes;
                };
                reserve(CacheBytes(CacheBytes(local.kv.count, config.headDim),
                                   2 * sizeof(uint16_t) * servicePositions * info.capacity.slots));
                reserve(CacheBytes(CacheBytes(config.hidden, sizeof(uint16_t)),
                                   servicePositions + info.capacity.slots + scoreRows));
                reserve(CacheBytes(info.vocabCount, sizeof(float))); // 普通行的临时 FP32 输出。
                reserve(CacheBytes(CacheBytes(info.vocabCount, sizeof(uint16_t)), scoreRows)); // 每个验证槽保留本卡 FP16 投影。
                reserve(CacheBytes(scoreRows, 2 * sizeof(float)));  // 各验证槽的 FP32 输入与绝对位置。
                reserve(CacheBytes(info.capacity.slots, (5 + minimum.pages) * sizeof(int32_t)));
                plannedWork = std::make_unique<VerificationWorkspace>(next, cache, draftLimit + 1, p.parallel.device);
                reserve(plannedWork->bytes);
            }
            // 在首次联合前向之前统一核对单请求常驻量和多槽预算。每次加载只做一次裁决。
            if (cudaSetDevice(p.parallel.device) != cudaSuccess) throw std::runtime_error("invalid CUDA device");
            uint64_t weights = 0;
            for (const auto &target : next.targets) {
                for (const auto &part : target.parts)
                    weights = checkpoint::ReserveWeight("Qwen3.5", part, weights, SIZE_MAX, UINT64_MAX,
                                                        true, target.fp32);
            }
            if (weights > p.options.modelStorageLimit)
                throw std::runtime_error("Qwen3.5 weights exceed device memory budget");
            const auto room = p.options.modelStorageLimit - weights;
            const auto single = info.convolution.perSlot + info.recurrent.perSlot;
            const bool shortHistory = minimum.totalBytes > room || single > room - minimum.totalBytes;
            const bool insufficient = shortHistory || stateBytes > room - minimum.totalBytes ||
                                      scratch > room - minimum.totalBytes - stateBytes;
            const auto ready = 2u * next.world;
            const auto localStatus = !insufficient ? ready : (shortHistory || info.capacity.slots == 1)
                ? next.rank : next.world + next.rank;
            const auto status = next.world > 1 ? WorkerWarmupMin(comm, localStatus) : localStatus;
            if (status < ready) {
                isolated = true;
                const bool context = status < next.world;
                std::string message = context ? "insufficient Qwen3.5 context capacity" : "insufficient Qwen3.5 state slots";
                if (next.world > 1) message += " first_insufficient_rank=" + std::to_string(status % next.world);
                return ExecutorError{context ? Code::CONTEXT_CAPACITY : Code::SLOT_CAPACITY, Scope::Worker, std::move(message)};
            }
            const auto afterKV = p.options.modelStorageLimit - minimum.totalBytes;

            // Worker 独立进程不继承旧线程 TP 拓扑和可选生成路径。
            unsetenv("WEAVEINFER_TP");
            unsetenv("WEAVEINFER_QWEN35_THREAD_TP");
            setenv("WEAVEINFER_PREFIX_CACHE", "0", 1);
            setenv("WEAVEINFER_QWEN35_ENABLE_MTP", "0", 1);
            SetDeviceMap({{"cuda:" + std::to_string(p.parallel.device), 1}});
            SetCudaEmbedding(true);
            SetPageLen(128);
            SetMaxTokens(int(prefixPositions * p.options.pageSize));
            loaded = std::make_unique<Qwen3_5Model>();
            auto *q = loaded.get();
            auto receipt = qwen35::LoadWeights(*q, next, p.parallel.device, afterKV - stateBytes, info.weightBytes);
            next.prepared.clear();
            if (!q->CanUseGPUForward()) throw std::runtime_error("Qwen3.5 CUDA forward unavailable");
            CheckWeights(*q, info, next);
            auto lookup = std::make_shared<VocabularyEmbedding>(next.vocabulary, p.parallel.device, next.rank,
                                                                next.world, comm);
            Qwen3_5Model::ProcessProjectionSum sum;
            if (next.world > 1) sum = ProcessFp16Sum(p.parallel.device, next.rank, next.world, comm);
            q->BindProcessLayerPlan(info.layerPlanId,
                                    BindEmbedding(lookup, p.parallel.device, next.vocabulary.rows, config.hidden),
                                    std::move(sum), p.options.selectDraft, servicePositions);
            const char *trace = std::getenv("WEAVEINFER_QWEN35_LAYER_TRACE");
            traceLayers = trace && std::string(trace) == "1";
            const char *completion = std::getenv("WEAVEINFER_QWEN35_COMPLETION_TRACE");
            parallel = p.parallel;
            traceCompletion = completion && std::string(completion) == "1";
            if (traceLayers) {
                std::string order;
                for (int i = 0; i < q->block_cnt; ++i) order += q->IsLinearAttentionLayer(i) ? 'L' : 'F';
                std::fprintf(stderr, "QWEN35_LAYERS plan=%s\n", order.c_str());
            }

            q->SetDataType(DataType::FLOAT16);
            q->SetKVCacheDataType(DataType::FLOAT16);
            q->maxBatch = 1;
            const auto limit = p.options.prefillLimit ? int(p.options.prefillLimit) : int(servicePositions);
            // 稠密文本路径按实际位置执行，KV 页边界和快照间隔均不限制计算块长。
            info.prefill = PrefillLimits{};
            q->chunkedPrefillSize = limit;

            kvLayout = {int(p.options.pageSize), int(local.kv.count), int(config.headDim)};
            recurrentLayout = {int(local.values.count), int(config.keyDim), int(config.valueDim)};
            convLayout = {cache.channels, int(config.kernel), cache.projection};
            auto allocateWork = [&] {
                plannedWork->Allocate();
                verificationWork = std::move(plannedWork);
                verificationPool.emplace(info.capacity.slots);
            };
            uint64_t fixedStates = 0;
            if (draftLimit && p.options.graph) {
                // 固定输入和快照计入实测常驻量。其余槽仍由本卡按需分配。
                allocateWork();
                const auto count = VerificationCapacity(info);
                std::vector<std::shared_ptr<Verification>> leases;
                for (uint32_t i = 0; i < count; ++i) {
                    auto &slot = leases.emplace_back(AcquireVerification(i));
                    if (!slot) throw std::logic_error("missing verification graph slot");
                    PrepareVerification(*slot, draftLimit, info, q->embed_dim);
                }
                fixedStates = CacheBytes(cache.convolution + cache.recurrent, count * draftLimit);
                const uint64_t perSlot = CacheBytes(1 + draftLimit,
                    (uint64_t(config.hidden) + info.vocabCount) * sizeof(uint16_t) + 2 * sizeof(float)) +
                    (5 + minimum.pages) * sizeof(int32_t);
                const uint64_t fixedScratch = verificationWork->bytes + CacheBytes(count, perSlot);
                if (fixedScratch > scratch || fixedStates > stateBytes)
                    throw std::logic_error("invalid verification graph reservation");
                scratch -= fixedScratch;
                info.residentScratch = fixedScratch;
            }

            std::optional<CudaWarmupProbe> probe;
            if (p.options.recordWarmup) probe.emplace(p.parallel.device);
            q->AutoWarmupForPrefill(limit);
            if (cudaDeviceSynchronize() != cudaSuccess || q->chunkedPrefillSize != limit ||
                GetPageLen() != 128 || GetMaxTokens() < servicePositions)
                throw std::runtime_error("Qwen3.5 warmup or capacity check failed");
            lookup->Check();
            const auto graphGroup = p.options.graph && next.world > 1 ? comm : nullptr;
            std::optional<std::string> capacityError;
            if (probe) {
                const auto measured = probe->Finish();
                try {
                    p.options.recordWarmup({measured.samples, measured.total, measured.minFree, info.weightBytes,
                                            minimum.totalBytes, info.convolution.perSlot + info.recurrent.perSlot + fixedStates,
                                            stateBytes, scratch, info.vocabSize, info.residentScratch, draftLimit});
                } catch (const WarmupCapacityError &failure) {
                    capacityError = failure.what();
                }
            }
            // 单卡容量不足时所有参与者都须退出本轮预热，否则其他卡会独自进入图内 SUM。
            if (graphGroup) {
                const auto first = WorkerWarmupMin(graphGroup, !capacityError ? next.world : next.rank);
                if (first < next.world && !capacityError)
                    capacityError = "insufficient graph warmup capacity on rank " + std::to_string(first);
            }
            if (capacityError) {
                isolated = true;
                return ExecutorError{Code::WARMUP_CAPACITY, Scope::Worker, std::move(*capacityError)};
            }

            indexTraceDir = TraceDirectory("WEAVEINFER_QWEN35_INDEX_TRACE_DIR", p.parallel);
            graphTraceDir = TraceDirectory("WEAVEINFER_QWEN35_GRAPH_TRACE_DIR", p.parallel);
            if (const auto *mode = std::getenv("WEAVEINFER_QWEN35_TEST_GRAPH_PEER"); mode && *mode) {
                graphPeerTest = mode;
                if (!p.options.graph || p.parallel.world < 2 || graphTraceDir.empty() ||
                    (graphPeerTest != "delay" && graphPeerTest != "missing"))
                    throw std::invalid_argument("invalid Qwen3.5 TP graph diagnostic");
            }
            progressTraceDir = TraceDirectory("WEAVEINFER_QWEN35_PROGRESS_TRACE_DIR", p.parallel);
            if (const auto *probe = std::getenv("WEAVEINFER_QWEN35_TEST_PARTIAL_ROLLBACK")) {
                if (std::string_view(probe) != "1" || progressTraceDir.empty() || !p.options.prefixCache ||
                    !p.options.mtp || p.parallel.world != 1 || p.options.graph)
                    throw std::invalid_argument("partial rollback requires traced single-rank eager MTP with prefix");
                interruptRollback = true;
            }
            releaseTraceDir = TraceDirectory("WEAVEINFER_QWEN35_RELEASE_TRACE_DIR", p.parallel);
            scoreTraceDir = TraceDirectory("WEAVEINFER_QWEN35_VERIFY_SCORES_DIR", p.parallel);
            kvTraceDir = TraceDirectory("WEAVEINFER_QWEN35_KV_TRACE_DIR", p.parallel);
            uint32_t pageLimit = 0;
            if (const auto *limits = std::getenv("WEAVEINFER_QWEN35_TEST_KV_PAGES")) {
                if (indexTraceDir.empty() || !p.options.prefixCache || !p.options.kvBudget)
                    throw std::invalid_argument("KV page diagnostic requires prefix, budget and index trace");
                pageLimit = RankDiagnostic(limits, p.parallel, [&](uint32_t count) {
                    return count >= minimum.pages && count <= uint32_t(INT32_MAX) / p.options.pageSize;
                });
                tracePageRoom = true;
            }
            recurrentTraceDir = TraceDirectory("WEAVEINFER_QWEN35_RECURRENT_TRACE_DIR", p.parallel);
            convTraceDir = TraceDirectory("WEAVEINFER_QWEN35_CONV_TRACE_DIR", p.parallel);
            if (p.options.graph && (traceLayers || ForwardTrace() || !kvTraceDir.empty() ||
                !convTraceDir.empty() || !recurrentTraceDir.empty()))
                throw std::invalid_argument("graph cannot run per-layer diagnostics");
            const auto sumDir = TraceDirectory("WEAVEINFER_QWEN35_DECODE_SUM_DIR", p.parallel);
            if (!sumDir.empty())
                sums = std::make_unique<qwen35::DecodeSumTrace>(sumDir, p.parallel, config.hidden, info.layerPlanId.size());
            auto bindVerification = [&](bool capture) {
                if (!draftLimit) return;
                if (capture) CaptureVerification(*q, info);
                else ReleaseVerificationGraph();
            };
            info.capacity.pages = SizeStartupKV(*q, kvLayout, minimum, p, info, stateBytes - fixedStates,
                                                !indexTraceDir.empty(), pageLimit, graphGroup, sums.get(),
                                                bindVerification);
            if (p.options.graph) {
                if (graphGroup) ConfirmWorkerCollective(graphGroup);
                lookup->Check();
                paddingPage = qwen35::PlanPaddingPage(info.capacity.pages,
                    std::max<uint64_t>(minimum.pages, p.limits.pages), info.capacity.slots, p.options.graphPadding);
                if (paddingPage >= 0) {
                    // 页池已核对为空，同一物理末页由图持有到卸载，不计入请求可用量。
                    std::vector<int> reserve{paddingPage};
                    for (auto &pair : info.kvPools) {
                        for (bool key : {true, false}) {
                            auto *pool = q->GetPagedKVCacheManager(int(pair.layer), key);
                            if (!pool || pool->maxPages != paddingPage + 1)
                                throw std::runtime_error("invalid graph padding pool");
                            pool->Pick(reserve);
                            std::lock_guard<std::mutex> lock(pool->pageIndexLocker);
                            if (!qwen35::ExclusivePagesMatch(reserve, pool->pageRefCount, pool->freePages, pool->triePages))
                                throw std::runtime_error("unconfirmed graph padding reservation");

                            // 用真实引用重新核对单请求上下文下限，仅发布扣除固定页后的容量。
                            const auto name = "layer=" + std::to_string(pair.layer) + (key ? " part=K" : " part=V");
                            auto &usable = key ? pair.keys : pair.values;
                            usable = minimum.CheckPool(name, pool->maxPages, reserve.size(), pool->expansionBytes);
                        }
                    }
                    info.capacity.pages = uint64_t(paddingPage);
                }
                if (draftLimit) {
                    if (verificationGraphs.empty()) throw std::runtime_error("missing Qwen3.5 verification graph");
                    for (const auto &[shape, spec] : verificationGraphs) {
                        const auto [batch, width] = shape;
                        if (!spec.graph.Active() || spec.rows.size() != batch)
                            throw std::runtime_error("incomplete Qwen3.5 verification graph");
                        info.enabled.emplace_back("mtp_graph_" + std::to_string(batch) + "_" + std::to_string(width));
                        TraceGraphShape(shape, "ready", 0);
                    }
                }
                info.enabled.emplace_back("decode_graph_1");
                std::fprintf(stderr, "QWEN35_GRAPH ready gpu=%d rows=1 pages=%zu\n",
                             p.parallel.device, size_t(info.capacity.pages));
                if (info.capacity.slots >= 2) {
                    info.enabled.emplace_back("decode_graph_2");
                    std::fprintf(stderr, "QWEN35_BATCH_GRAPH ready gpu=%d rows=2 pages=%zu\n",
                                 p.parallel.device, size_t(info.capacity.pages));
                }
                if (info.capacity.slots >= 4) {
                    info.enabled.emplace_back("decode_graph_4");
                    if (paddingPage >= 0) info.enabled.emplace_back("decode_graph_pad_4");
                    std::fprintf(stderr, "QWEN35_FOUR_GRAPH ready gpu=%d pages=%zu padding_page=%d\n",
                                 p.parallel.device, size_t(info.capacity.pages), paddingPage);
                }
            }
            if (const auto *fault = std::getenv("WEAVEINFER_QWEN35_TEST_DESCRIPTOR")) {
                if (indexTraceDir.empty()) throw std::invalid_argument("descriptor probe requires index tracing");
                failDescriptor = RankDiagnostic(fault, p.parallel, [](uint32_t n) { return n <= kMaxLocalRequests; });
            }
            if (const auto *fault = std::getenv("WEAVEINFER_QWEN35_TEST_CLEAR_HISTORY")) {
                if (indexTraceDir.empty() || p.parallel.world != 1 || info.layerPlanId.find('L') == std::string::npos)
                    throw std::invalid_argument("history probe requires single rank index tracing");
                clearHistoryHandle = RankDiagnostic(fault, p.parallel, [](uint32_t n) { return n && n <= kMaxLocalRequests; });
            }
            // 故障注入只在显式索引诊断下启用，在全注意力之后的线性层中断写入。
            if (const auto *fault = std::getenv("WEAVEINFER_QWEN35_TEST_FAIL_AFTER_CONV")) {
                const std::string_view text(fault);
                uint32_t start = 0;
                const auto parsed = std::from_chars(text.data(), text.data() + text.size(), start);
                if (indexTraceDir.empty() || !convTraceDir.empty() || parsed.ec != std::errc{} ||
                    parsed.ptr != text.data() + text.size() || start >= servicePositions ||
                    info.layerPlanId.find("FL") == std::string::npos)
                    throw std::invalid_argument("invalid Qwen3.5 cache fault probe");
                faultStart = start;
            }
            // 仅在显式多卡索引诊断中模拟各卡独立淘汰或状态分配失败。不能注入命中、改写页号或指定恢复结果。
            auto configurePrefixProbe = [&](const char *fault, uint32_t &target) {
                if (!fault) return;
                if (indexTraceDir.empty() || !p.options.prefixCache || next.world < 2)
                    throw std::invalid_argument("snapshot probe requires TP prefix and index tracing");
                target = RankDiagnostic(fault, p.parallel, [&](uint32_t end) {
                    return end < servicePositions && end % policy.page == 0;
                });
            };
            configurePrefixProbe(std::getenv("WEAVEINFER_QWEN35_TEST_EVICT_SNAPSHOT"), evictSnapshot);
            configurePrefixProbe(std::getenv("WEAVEINFER_QWEN35_TEST_EXPIRE_CLAIM"), expireClaim);
            configurePrefixProbe(std::getenv("WEAVEINFER_QWEN35_TEST_RESTORE_STATE"), failRestoreState);
            std::vector<PagedCacheManager *> pools;
            for (int i = 0; i < q->block_cnt; ++i) {
                if (q->IsLinearAttentionLayer(i)) continue;
                for (bool key : {true, false}) pools.push_back(q->GetPagedKVCacheManager(i, key));
            }
            if (p.options.prefixCache) {
                if (hostRuntime) {
                    host = std::make_unique<WorkerHostPrefix>(
                        std::make_shared<hicache::Cache>(*hostRuntime), pools, policy.page);
                    device = p.parallel.device;
                }
                prefixes = std::make_unique<Prefixes>(std::move(pools), policy.page, kSnapshotLimit, kRequestLimit);
                if (next.world > 1) intersectPrefixes = p.options.intersectPrefixes;
            } else {
                exclusivePools = std::move(pools);
            }
            scoreWorkspace.emplace(scoreRows > 1 ? scoreRows : 0);
            if (draftLimit && !p.options.graph) {
                allocateWork();
                info.residentScratch = verificationWork->bytes;
            }
            stateSlots = std::make_unique<qwen35::DenseStateSlots>(info.capacity.slots);
            graphReady = p.options.graph;
            graphReplays = batchGraphReplays = fourGraphReplays = paddedGraphReplays = 0;
            plan = info;
            embedding = std::move(lookup);
            owner = std::move(loaded);
            model = q;
            info.weights = std::move(receipt);
            return info;
        } catch (const std::exception &e) {
            isolated = true;
            std::string reason = "LOAD_FAILED gpu=" + std::to_string(p.parallel.device) +
                                 " rank=" + std::to_string(p.parallel.rank) + " " + e.what();
            // 读取线程已全部退出。若无法确认设备静止，禁止析构复用，交给故障 Worker 退出时销毁。
            const auto status = loaded ? cudaDeviceSynchronize() : cudaSuccess;
            if (status == cudaSuccess && loaded && p.options.graph) {
                try {
                    ReleaseVerificationGraph();
                    loaded->ReleaseProcessGraph();
                } catch (const std::exception &cleanup) {
                    loaded.release();
                    reason += std::string("; graph cleanup unconfirmed: ") + cleanup.what();
                }
            }
            if (status == cudaSuccess && loaded && sums) {
                try {
                    sums->Close();
                    sums.reset();
                } catch (const std::exception &cleanup) {
                    reason += std::string("; SUM cleanup unconfirmed: ") + cleanup.what();
                }
            }
            if (status != cudaSuccess) {
                loaded.release();
                reason += std::string("; device access unconfirmed: ") + cudaGetErrorString(status);
            }
            auto error = sync_worker::DeviceError(e, {Code::LOAD_FAILED, Scope::Worker, std::move(reason)});
            return sync_worker::IsolatedError(std::move(error), int(status));
        }
    }

    /** 初始化建立请求记录，按准入上限领取有效前缀。剩余 Prefill 由后续批次触发。 */
    Completion<BeginInfo> BeginRequest(BeginParams p) override {
        auto reject = [&](Code code, const char *why) {
            return Completion<BeginInfo>(ExecutorError{code, Scope::Request, why, p.key});
        };
        if (!model || isolated) return reject(Code::NOT_READY, "model unavailable");
        if (tail) return reject(Code::BUSY, "batch in flight");
        // 缩短恢复点会替换参数对象，必须在替换前记住本次是否为新分配。
        const bool newAllocation = !p.retryPrefix;
        if (p.retryPrefix) {
            const auto it = active.find(p.key.uuid);
            if (it == active.end()) return reject(Code::REQUEST_NOT_FOUND, "missing prefix request");
            if (!(it->second->params.key == p.key))
                return reject(Code::GENERATION_MISMATCH, "stale prefix rollback");
            if (!prefixes || p.input || p.capacityTokens || p.accepted || p.positionBegin || p.cancelled)
                return reject(Code::INVALID_STATE, "invalid prefix rollback");
            const auto &old = *it->second;
            const auto end = old.position.Confirmed();
            if (old.missingState || !old.params.restore || old.selectedPrefix != p.retryPrefix || p.retryPrefix % policy.page ||
                (end && end != p.retryPrefix) || old.saved || old.readOnly != old.pages.size())
                return reject(Code::INVALID_STATE, "cannot roll back active prefix");
            const auto shorter = p.retryPrefix - policy.page;
            const auto budget = std::min(old.params.restore->pageBudget, uint32_t(shorter / policy.page));
            if (bool(p.restore) != bool(shorter) || (p.restore && (p.restore->tokens != shorter ||
                !p.restore->sources.empty() || p.restore->pageBudget != budget)))
                return reject(Code::INVALID_ARGUMENT, "invalid reduced prefix budget");

            // 只撤销初始化，不能登记本代已经归还。旧槽的输入与已接受步数仍属于原请求。
            auto retry = old.params;
            retry.restore = std::move(p.restore);
            const auto status = cudaDeviceSynchronize();
            if (status != cudaSuccess || !CheckOwnership(true)) {
                isolated = true;
                return Completion<BeginInfo>(sync_worker::IsolatedError({Code::RESOURCE_UNKNOWN, Scope::Worker,
                    "unconfirmed prefix ownership before rollback", p.key}, int(status)));
            }
            const auto retired = old.handle;
            if (end) old.cache->resident = true;
            active.erase(it);
            if (stateSlots->Used() != active.size() || !CheckOwnership(true)) {
                isolated = true;
                return Completion<BeginInfo>(ExecutorError{Code::RELEASE_FAILED, Scope::Worker,
                                                            "unconfirmed prefix rollback", p.key});
            }
            if (!indexTraceDir.empty()) {
                std::ostringstream record;
                WriteRequestId(record, p.key.uuid);
                record << ' ' << p.key.generation << ' ' << retired << ' ' << p.retryPrefix << ' ' << end << '\n';
                WriteIndexRecord(indexTraceDir + "/rollback_" + std::to_string(retired) + ".txt", record.str());
            }
            p = std::move(retry);
        }

        if (const auto it = active.find(p.key.uuid); it != active.end())
            return reject(BeginConflict(it->second->params.key, p.key), "request already active");
        if (active.size() >= plan.capacity.slots) return reject(Code::BUSY, "no free request slot");
        if (p.positionBegin || p.cancelled || (p.restore && (!prefixes || !p.restore->sources.empty())))
            return reject(Code::UNSUPPORTED, "expected local prefix lookup from position zero");
        if (!p.key.generation || p.key.uuid == RequestId{} || !p.input || p.input->size() < plan.prefill.tailMinimum ||
            (p.restore && (!p.restore->tokens || p.restore->tokens % policy.page ||
                           p.restore->tokens > p.input->size() - plan.prefill.tailMinimum)) ||
            p.input->size() > p.capacityTokens || p.capacityTokens > servicePositions ||
            p.accepted >= p.input->size() || (p.accepted && p.key.generation == 1) ||
            std::any_of(p.input->begin(), p.input->end(), [&](uint32_t t) { return t >= plan.vocabSize; }))
            return reject(Code::INVALID_ARGUMENT, "invalid request shape or token");
        if (released.AlreadyReleased(p.key))
            return reject(Code::GENERATION_MISMATCH, "already released generation");
        if (serial == UINT64_MAX) return reject(Code::RESOURCE_EXHAUSTED, "context serial exhausted");

        // 仅处理私有主机描述符分配。注册主机缓存或恢复设备状态之后不再推断零占用。
        const auto key = p.key;
        std::unique_ptr<Request> next;
        try {
            next = std::make_unique<Request>();
            next->nextStep = p.accepted + 1;
            next->params = std::move(p);
            next->handle = ++serial;
            next->cache = stateSlots->Acquire(key, next->handle, plan.layerPlanId.size());
            if (failDescriptor && next->handle == failDescriptor && next->cache && newAllocation) {
                failDescriptor = 0;
                throw std::bad_alloc();
            }
        } catch (const std::bad_alloc &) {
            next.reset();
            if (newAllocation && stateSlots->Used() == active.size() && !active.count(key.uuid) && CheckOwnership(true))
                return Completion<BeginInfo>(ExecutorError{Code::RESOURCE_EXHAUSTED, Scope::Request,
                    "request descriptor allocation failed", key, std::nullopt, ResourceUsage{}});
            isolated = true;
            return Completion<BeginInfo>(ExecutorError{Code::RESOURCE_UNKNOWN, Scope::Worker,
                                                        "unconfirmed descriptor cleanup", key});
        }
        if (!next->cache) {
            isolated = true;
            return Completion<BeginInfo>(ExecutorError{Code::RESOURCE_UNKNOWN, Scope::Worker,
                                                        "inconsistent Qwen3.5 state slots", key});
        }
        if (!indexTraceDir.empty()) {
            for (size_t i = 0; i < next->cache->layers.size(); ++i) {
                const auto &kv = next->cache->layers[i];
                if (next->cache->resident && plan.layerPlanId[i] == 'L') {
                    next->residentAddresses.push_back(kv.first.cudaData);
                    next->residentAddresses.push_back(kv.second.cudaData);
                }
                next->traceSlots.emplace(&kv.first, 2 * i);
                next->traceSlots.emplace(&kv.second, 2 * i + 1);
            }
        }
        if (host) next->hostAccess = host->Begin();
        if (next->params.restore) {
            try {
                RestorePrefix(*next, next->params.restore->tokens);
            } catch (const std::exception &e) {
                // 回滚中途失败时即使同步成功，仍不能假定页归属正确。保留至故障进程退出。
                const bool uncertain = isolated;
                isolated = true;
                const auto status = cudaDeviceSynchronize();
                if (uncertain || status != cudaSuccess) next.release();
                auto error = sync_worker::DeviceError(e, {Code::RESOURCE_UNKNOWN, Scope::Worker, e.what(), key});
                return Completion<BeginInfo>(sync_worker::IsolatedError(std::move(error), int(status)));
            }
        }
        BeginInfo info{next->params.key, next->handle, next->position.Confirmed(),
                       {next->pages.size(), 1, 0}, false, kContextPool};
        if (!info.restoredTokens) info.declinedPrefix = next->selectedPrefix;
        // 最后一页也失效时，缩短后的恢复计划为空，但本卡可能刚归还旧引用。
        if ((next->params.restore || !newAllocation) && !info.declinedPrefix) ReportPageRoom(info);
        if (prefixes && !next->pages.empty()) {
            // CacheReady 已确认所有交集都从第零页开始。最长交集即可描述整段共享关系，
            // 长度相同时按活动表的 UUID 顺序取首个来源，不把本卡物理编号交给协调器。
            for (const auto &entry : active) {
                const auto &peer = *entry.second;
                const auto end = std::mismatch(next->pages.begin(), next->pages.end(),
                                               peer.pages.begin(), peer.pages.end()).first;
                const auto common = uint32_t(end - next->pages.begin());
                if (common <= info.sharedPages) continue;
                info.sharedPages = common;
                info.sharedWith = peer.params.key;
            }
        }
        active.emplace(info.key.uuid, std::move(next));
        return Completion<BeginInfo>(info);
    }

private:
    /**
     * 记录本次实际访问的请求和逐层索引，只读取主机元数据。记录失败交给执行故障路径。
     * @param request 持有本次前向缓存描述符的本地请求。
     * @param item 已验证的批内范围及身份。
     * @param token 本轮 Decode 消费的 ID，Prefill 用零占位。
     */
    void TraceIndex(const Request &request, const BatchItem &item, uint32_t token) const {
        std::ostringstream record;
        WriteRequestId(record, request.params.key.uuid);
        record << ' ' << request.params.key.generation << ' ' << request.handle << ' ' << item.offset
               << ' ' << item.start << ' ' << item.count << ' ' << token << '\n';
        for (size_t i = 0; i < request.cache->layers.size(); ++i) {
            const auto &[key, value] = request.cache->layers[i];
            record << i;
            if (key.isLinearAttention) {
                record << " L " << request.traceSlots.at(&key) << ' ' << request.traceSlots.at(&value);
            } else {
                record << " F";
                for (int page : key.pageIndex) record << ' ' << page;
                for (int page : value.pageIndex) record << ' ' << page;
            }
            record << '\n';
        }

        const auto path = indexTraceDir + "/index_" + std::to_string(request.handle) + "_" +
                          std::to_string(item.start) + ".txt";
        WriteIndexRecord(path, record.str());
        if (tracePageRoom) {
            std::ostringstream room;
            for (size_t i = 0; i < request.cache->layers.size(); ++i) {
                const auto &[key, value] = request.cache->layers[i];
                if (key.isLinearAttention) continue;
                if (!key.pagedKVCacheData || !value.pagedKVCacheData || key.pagedKVCacheData == value.pagedKVCacheData)
                    throw std::runtime_error("invalid traced KV pools");
                for (auto *pool : {key.pagedKVCacheData, value.pagedKVCacheData}) {
                    std::lock_guard<std::mutex> guard(pool->pageIndexLocker);
                    room << i << ' ' << (pool == key.pagedKVCacheData ? "K" : "V") << ' '
                         << pool->maxPages << ' ' << pool->freePages.size() << ' ' << pool->triePages.size()
                         << ' ' << pool->evictedPages << ' ' << pool->transfers.size() << '\n';
                }
            }
            WriteIndexRecord(indexTraceDir + "/room_" + std::to_string(request.handle) + "_" +
                             std::to_string(item.start) + ".txt", room.str());
        }
    }

    /**
     * 仅在验收模式下导出已同步且已校验的本卡状态，不读取尾页中无效的 Token。
     * K、V 按 [位置,头,通道] 输出，卷积为 [通道,窗口]，递归矩阵保留实际 KV 或 VK 顺序。
     * @param path 当前上下文和区间独占的文件，设备读取或落盘失败时中止本次计算。
     * @param req 仍持有所有页面和线性状态的请求，上次确认位置为本段起点。
     * @param ids 本段实际前向输入，不包含本轮新采样的 Token。
     */
    void TraceProgress(const std::string &path, const Request &req, const std::vector<uint32_t> &ids) const {
        std::unique_ptr<std::FILE, decltype(&std::fclose)> file(std::fopen(path.c_str(), "wbx"), std::fclose);
        if (!file) throw std::runtime_error("cannot create Qwen3.5 progress trace");
        auto write = [&](const void *data, size_t bytes) {
            if (std::fwrite(data, 1, bytes, file.get()) != bytes)
                throw std::runtime_error("cannot write Qwen3.5 progress trace");
        };
        std::vector<uint16_t> buffer;
        auto copy = [&](const void *src, size_t elements) {
            buffer.resize(elements);
            const size_t bytes = elements * sizeof(uint16_t);
            if (cudaMemcpy(buffer.data(), src, bytes, cudaMemcpyDeviceToHost) != cudaSuccess)
                throw std::runtime_error("cannot read Qwen3.5 cache contents");
            write(buffer.data(), bytes);
        };

        const uint64_t end = req.position.Confirmed() + ids.size();
        const auto &key = req.params.key;
        write(key.uuid.data(), key.uuid.size());
        const uint64_t range[] = {req.handle, key.generation, req.position.Confirmed(), end};
        write(range, sizeof(range));
        write(ids.data(), ids.size() * sizeof(uint32_t));

        for (size_t i = 0; i < req.cache->layers.size(); ++i) {
            const auto &[k, v] = req.cache->layers[i];
            if (k.isLinearAttention) {
                const uint64_t conv[] = {i, end, uint64_t(convLayout.channels), uint64_t(convLayout.window)};
                write(conv, sizeof(conv));
                copy(k.cudaData, k.expansionSize);
                const uint64_t matrix[] = {i, end, uint64_t(recurrentLayout.heads), uint64_t(recurrentLayout.keyDim),
                                           uint64_t(recurrentLayout.valueDim), uint64_t(v.isLinearAttentionTransposed)};
                write(matrix, sizeof(matrix));
                copy(v.cudaData, v.expansionSize);
                continue;
            }

            const size_t width = size_t(kvLayout.heads) * kvLayout.width;
            for (const Data *data : {&k, &v}) {
                const uint64_t header[] = {i, end, uint64_t(data == &v), uint64_t(kvLayout.heads), uint64_t(kvLayout.width)};
                write(header, sizeof(header));
                const auto *pool = static_cast<const uint16_t *>(data->pagedKVCacheData->cudaData);
                size_t left = end;
                for (int page : data->pageIndex) {
                    const auto rows = std::min(left, size_t(kvLayout.pageLen));
                    copy(pool + size_t(page) * kvLayout.pageLen * width, rows * width);
                    left -= rows;
                }
            }
        }
        if (std::fclose(file.release()) != 0) throw std::runtime_error("cannot close Qwen3.5 progress trace");
    }

    /**
     * 隔离可能已部分覆盖的缓存。各层分页分配可能不同步，保留历史进度供诊断，
     * 禁止续算、按旧页数确认归还或导出前缀，交由现有进程组故障路径回收。
     * @param req 出错的请求上下文，仍持有本代次全部描述符。
     * @param item 失效的输入段，不计入已确认长度。
     * @param error 首次失败的分类、原生码和诊断。后续设备同步只补充清理证据。
     * @return 交给批次完成句柄的 Worker 或通信组错误，不交付分数。
     */
    ExecutorError Isolate(const Request &req, const BatchItem &item, ExecutorError error) {
        isolated = true;
        const auto status = cudaDeviceSynchronize();
        std::ostringstream message;
        message << error.message << " context=" << req.handle << " generation=" << item.key.generation
                << " start=" << item.start << " count=" << item.count
                << " confirmed=" << req.position.Confirmed()
                << " usable=" << req.position.UsableAt(item.start) << " isolated=" << isolated;
        if (status != cudaSuccess) message << " device=" << cudaGetErrorString(status);
        error.message = message.str();
        error.key = item.key;
        return sync_worker::IsolatedError(std::move(error), int(status));
    }

    /** 按请求身份和逻辑位置命名本轮诊断文件，批次换序不改变归属。 */
    static std::string ItemPath(const Request &req, const BatchItem &item, const std::string &dir, const char *prefix) {
        return dir + "/" + prefix + "_" + std::to_string(req.handle) + "_" +
               std::to_string(item.key.generation) + "_" + std::to_string(item.start) + "_" +
               std::to_string(item.count) + (item.phase == Phase::Prefill ? "_prefill.bin" : "_decode.bin");
    }

    /**
     * 显式诊断中回读主模型实际消费的验证输入。采样覆盖第一个输入的来源之前，
     * 同时核对采样槽、验证槽和完整候选。启用进度记录时另存连续的 FP32 输入行和位置行。
     * @param req 本卡活动请求，提供本次诊断的上下文编号。
     * @param item 本次验证的起点、完整宽度和已确认的真实输入。
     * @param state 前向已完成且尚未退还的独占验证区。
     * @param ids 预测器实际返回的 K 个候选，含稍后可能拒绝的后缀。
     */
    void TraceVerificationInput(const Request &req, const BatchItem &item, const Verification &state,
                                const std::vector<uint32_t> &ids) const {
        if (indexTraceDir.empty() && progressTraceDir.empty() && !std::getenv("WEAVEINFER_QWEN35_MTP_TRACE"))
            return;
        if (!item.decodeToken || !item.decodeId || item.count != ids.size() + 1 ||
            state.ids.Count(0) != item.count || state.positions.Count(0) != item.count)
            throw std::runtime_error("invalid Qwen3.5 verification input length");

        float x = -1;
        std::vector<float> input(2 * item.count);
        const auto bytes = item.count * sizeof(float);
        RequireWorkerCuda(cudaMemcpy(&x, item.decodeToken, sizeof(x), cudaMemcpyDeviceToHost), "read verified token");
        RequireWorkerCuda(cudaMemcpy(input.data(), state.ids.cudaData, bytes, cudaMemcpyDeviceToHost),
                          "read Qwen3.5 verification IDs");
        RequireWorkerCuda(cudaMemcpy(input.data() + item.count, state.positions.cudaData, bytes, cudaMemcpyDeviceToHost),
                          "read Qwen3.5 verification positions");
        if (!progressTraceDir.empty()) {
            auto path = ItemPath(req, item, progressTraceDir, "verify_input");
            std::unique_ptr<std::FILE, decltype(&std::fclose)> file(std::fopen(path.c_str(), "wbx"), std::fclose);
            if (!file || std::fwrite(input.data(), sizeof(float), input.size(), file.get()) != input.size() ||
                std::fclose(file.release()) != 0)
                throw std::runtime_error("cannot record Qwen3.5 verification input");
        }

        if (x != float(*item.decodeId) || input[0] != x)
            throw std::runtime_error("wrong Qwen3.5 verification token");
        for (uint32_t i = 0; i < item.count; ++i)
            if ((i && input[i] != float(ids[i - 1])) || input[item.count + i] != float(item.start + i))
                throw std::runtime_error("wrong Qwen3.5 verification candidate or position");
    }

    /**
     * 诊断时记录首个含验证请求的三行 Decode 批次。所有行写完后再读取整批结果，
     * 便于核对后续写入是否覆盖先前的行。普通单步只记录行范围，原始分数沿用采样诊断。
     * @param input 本轮正式执行指令，含每个请求的生成步和验证宽度。
     * @param leases 按批次顺序借用的验证槽，普通 Decode 对应空租约。
     * @param scores 本批 FP32 [总行数, 本卡词表宽度]，读取期间不允许发起新采样。
     * @param rows 本卡采样行数，包含每个请求的候选位置。
     */
    void TraceVerificationScores(const BatchInput &input, const std::vector<std::shared_ptr<Verification>> &leases,
                                 const Data &scores, size_t rows) {
        if (scoreTraceDir.empty() || input.items.size() != 3 || leases.size() != input.items.size() ||
            std::none_of(leases.begin(), leases.end(), [](const auto &lease) { return bool(lease); }) ||
            std::any_of(input.items.begin(), input.items.end(), [](const auto &x) { return x.phase != Phase::Decode; }))
            return;
        const auto path = scoreTraceDir + "/verify_scores.bin";
        std::unique_ptr<std::FILE, decltype(&std::fclose)> file(std::fopen(path.c_str(), "wbx"), std::fclose);
        auto write = [&](const void *data, size_t bytes) {
            if (!file || std::fwrite(data, 1, bytes, file.get()) != bytes)
                throw std::runtime_error("cannot save Qwen3.5 validation scores");
        };
        auto copy = [&](const Data &data, size_t bytes) {
            if (!data.cudaData || data.GetBytes() != bytes || data.expansionBytes < bytes)
                throw std::runtime_error("invalid Qwen3.5 score trace storage");
            std::vector<uint8_t> raw(bytes);
            RequireWorkerCuda(cudaMemcpy(raw.data(), data.cudaData, bytes, cudaMemcpyDeviceToHost), "read scores");
            write(raw.data(), bytes);
        };

        const uint64_t header[] = {parallel.rank, plan.vocabBegin, plan.vocabCount, rows, input.items.size()};
        write(header, sizeof(header));
        for (size_t i = 0; i < leases.size(); ++i) {
            const auto &item = input.items[i];
            const uint64_t fields[] = {item.context, item.key.generation, item.sampleStep.value(), item.start,
                                       item.count, leases[i] ? uint64_t(leases[i]->slot) : UINT64_MAX};
            write(fields, sizeof(fields));
            if (leases[i]) copy(leases[i]->projection, size_t(item.count) * plan.vocabCount * sizeof(uint16_t));
        }
        copy(scores, rows * plan.vocabCount * sizeof(float));
        if (std::fclose(file.release()) != 0) throw std::runtime_error("cannot close Qwen3.5 score trace");
        scoreTraceDir.clear();
    }

    /** 在确认位置前记录本行实际输入和追加后的页表，仅在指定诊断目录时回读设备。 */
    void TraceItem(const Request &req, const BatchItem &item, std::vector<uint32_t> &ids) const {
        const bool prefill = item.phase == Phase::Prefill;
        // 仅诊断时回读实际使用的设备槽，不能用主机回执替代输入证据。
        if (!prefill && (!indexTraceDir.empty() || !progressTraceDir.empty())) {
            if (item.draftCount) {
                // 已在采样前读取并核对。当前槽已经属于本轮最后一个输出，不能再从中读 X。
                ids.insert(ids.begin(), item.decodeId.value());
            } else {
                float id = -1;
                if (cudaMemcpy(&id, item.decodeToken, sizeof(id), cudaMemcpyDeviceToHost) != cudaSuccess ||
                    !(id >= 0 && id < plan.vocabSize) || id != float(uint32_t(id)))
                    throw std::runtime_error("invalid device decode trace");
                ids.insert(ids.begin(), uint32_t(id));
            }
        }
        if (!indexTraceDir.empty()) TraceIndex(req, item, prefill ? 0 : ids.front());
        if (!progressTraceDir.empty()) TraceProgress(ItemPath(req, item, progressTraceDir, "progress"), req, ids);
    }

    /**
     * 回放本次计划选定的完整 Decode 图。所有行均已通过身份、位置与页预算检查。
     * @param requests 本批独立的本卡请求槽，与指令行一一对应。
     * @param input 只含普通单步 Decode，按原顺序读取各请求的设备端采样槽。
     * @param scores 本批独占的连续 FP32 分数，行序由计划决定。
     * @param report 整批完成且所有布局有效后才发布逐请求进度及分数行号。
     * @return 成功时为空，任一环节失败均隔离本卡，不允许按单项再次执行。
     */
    std::optional<ExecutorError> RunGraphBatch(const std::vector<Request *> &requests, const BatchInput &input,
                                               Data &scores, BatchReport &report) {
        std::vector<qwen35::CachePosition *> positions;
        std::vector<Qwen3_5Model::ProcessDecodeRow> rows;
        std::vector<size_t> before;
        size_t current = 0;
        Code failure = Code::RESOURCE_UNKNOWN;
        try {
            for (size_t i = 0; i < requests.size(); ++i) {
                current = i;
                auto &req = *requests[i];
                const auto &item = input.items[i];
                if (!CacheReady(req, item.start))
                    throw std::runtime_error("invalid graph input cache");
                positions.push_back(&req.position);
                before.push_back(req.pages.size());
                rows.push_back({item.start, item.decodeToken, &req.cache->layers,
                                graphTraceDir.empty() ? std::string{} : ItemPath(req, item, graphTraceDir, "graph")});
                rows.back().draft = req.draft.get();
            }

            current = 0;
            qwen35::CachePosition::UpdateDecodeBatch(positions, plan.layerPlanId, [&](Qwen35CacheProgress &writes) {
                failure = Code::COMPUTE_FAILED;
                if (!graphPeerTest.empty() && rows.size() == 1 && rows.front().start == 1) {
                    auto &row = rows.front();
                    row.traceLaunch = true;
                    std::fprintf(stderr, "QWEN35_PEER plan gpu=%d\n", parallel.device);
                    if (parallel.rank + 1 == parallel.world) {
                        // 只让末卡在准备本轮输入之前暂缓，不查询或阻塞其他 Worker 的控制线程。
                        std::this_thread::sleep_for(std::chrono::milliseconds(500));
                        row.unavailable = graphPeerTest == "missing";
                        std::fprintf(stderr, "QWEN35_PEER %s gpu=%d\n",
                                     row.unavailable ? "missing" : "resume", parallel.device);
                    }
                }
                if (sums && rows.size() == 1) sums->Prepare();
                model->ForwardProcessDecodeGraph(rows, scores, writes,
                                                 input.graphRows == rows.size() ? -1 : paddingPage);
                if (parallel.world > 1) ConfirmWorkerCollective(comm);
                embedding->Check();
                if (sums && rows.size() == 1) sums->Save(input.items.front(), true);
                if (scores.dataDevice != DataDevice::CUDA || !scores.cudaData ||
                    scores.dataType != DataType::FLOAT32 || scores.Count(0) != rows.size() * plan.vocabCount)
                    throw std::runtime_error("invalid graph logits");
                failure = Code::RESOURCE_UNKNOWN;
                for (size_t i = 0; i < requests.size(); ++i) {
                    current = i;
                    if (!CacheReady(*requests[i], input.items[i].start + 1))
                        throw std::runtime_error("inconsistent graph cache layout or progress");
                    std::vector<uint32_t> ids;
                    TraceItem(*requests[i], input.items[i], ids);
                }
            });

            for (size_t i = 0; i < requests.size(); ++i) {
                current = i;
                auto &req = *requests[i];
                const auto &item = input.items[i];
                if (prefixes) PublishPrefix(req, item, before[i]);
                ItemProgress progress{item.start, 1, {req.pages.size() - before[i], 0, 0}, {}, uint32_t(i)};
                if (req.draft) {
                    progress.nextDraftLimit = draftLimit;
                    if (std::getenv("WEAVEINFER_QWEN35_MTP_TRACE"))
                        std::fprintf(stderr, "QWEN35_MTP_DECODE %u %llu %llu %u %d %u\n", parallel.rank,
                                     static_cast<unsigned long long>(req.handle),
                                     static_cast<unsigned long long>(item.key.generation), item.start,
                                     req.draft->kv.tokens, draftLimit);
                }
                report.items.emplace_back(item.key, std::move(progress));
                ++req.nextStep;
            }
            if (rows.size() == 1) ++graphReplays;
            else if (rows.size() == 2) ++batchGraphReplays;
            else if (rows.size() == 3) ++paddedGraphReplays;
            else ++fourGraphReplays;
            return std::nullopt;
        } catch (const ExecutorFailure &e) {
            return Isolate(*requests[current], input.items[current], e.detail);
        } catch (const std::exception &e) {
            return Isolate(*requests[current], input.items[current], {failure, Scope::Worker, e.what()});
        } catch (...) {
            return Isolate(*requests[current], input.items[current], {failure, Scope::Worker, "graph batch failure"});
        }
    }

    /**
     * 按本卡核准的最大验证宽度固定输入和隐状态。每层在首次用到第 n 个回退位置时才分配该对张量。
     * @param state 本次验证独占的槽。旧数据在本轮写入确认之前一律不可见。
     * @param count 本轮预测数 K，主模型输入包含上一轮真实采样，实际宽度为 K+1。
     * @param info 本次加载的分片计划，预热时尚未发布。
     * @param hidden 主模型隐藏维度。
     */
    void PrepareVerification(Verification &state, uint32_t count, const ModelInfo &info, int hidden) const {
        if (!count || count > draftLimit || draftLimit > Verification::maxDrafts)
            throw std::logic_error("invalid Qwen3.5 verification width");

        state.addresses.clear();
        state.recurrentRows = 0;
        state.hiddenWritten = false;
        auto bind = [&](Data &data, DataType type, const std::vector<int> &shape, bool linear) {
            if (!data.cudaData) {
                data.dataDevice = DataDevice::CUDA;
                data.dataDeviceIds = {parallel.device};
                data.dataType = type;
                data.isLinearAttention = data.isKVCache = linear;
                data.Resize(shape);
                data.Allocate(false);
            }
            if (!data.cudaData || data.isFake || data.cudaDataBorrowed || data.dataType != type ||
                data.dataDevice != DataDevice::CUDA || data.isPagedKVCache || data.isLinearAttention != linear)
                throw std::runtime_error("invalid Qwen3.5 verification allocation");
            state.addresses.push_back(data.cudaData);
        };
        bind(state.ids, DataType::FLOAT32, {1, int(draftLimit + 1)}, false);
        bind(state.hidden, DataType::FLOAT16, {1, int(draftLimit + 1), hidden}, false);
        bind(state.projection, DataType::FLOAT16, {1, int(draftLimit + 1), int(info.vocabCount)}, false);
        state.projection.Resize({1, int(count + 1), int(info.vocabCount)});
        bind(state.positions, DataType::FLOAT32, {1, int(draftLimit + 1)}, false);
        state.positions.Resize({1, int(count + 1)});
        state.ids.Resize({1, int(count + 1)});
        state.hidden.Resize({1, int(count + 1), hidden});
        bind(state.queries, DataType::INT32, {2}, false);
        bind(state.pageSizes, DataType::INT32, {2}, false);
        bind(state.pages, DataType::INT32, {int(prefixPositions)}, false);
        bind(state.tail, DataType::INT32, {1}, false);

        const auto layers = info.layerPlanId.size();
        if (state.states.empty()) {
            state.states.resize(layers);
            state.written.resize(layers);
        }
        for (size_t i = 0; i < layers; ++i) {
            if (info.layerPlanId[i] != 'L') continue;
            auto &pairs = state.states.at(i);
            if (pairs.empty()) pairs.resize(draftLimit);
            state.written.at(i).assign(count, 0);
            for (size_t n = 0; n < count; ++n) {
                auto &[window, matrix] = pairs.at(n);
                bind(window, DataType::FLOAT16, {1, convLayout.channels, convLayout.window}, true);
                bind(matrix, DataType::FLOAT16,
                     {1, recurrentLayout.heads, recurrentLayout.keyDim, recurrentLayout.valueDim}, true);
            }
        }
    }

    /** @return 在本次加载核准的并发范围内，最大验证图所需的真实行数。 */
    static uint32_t VerificationCapacity(const ModelInfo &info) {
        return info.capacity.slots >= 4 ? 4 : info.capacity.slots >= 2 ? 2 : 1;
    }

    /**
     * 获取本卡请求验证租约，所有区域均为单位容量，永久按原分配顺序复用空闲槽。
     * @param index 选择图时指定捕获行号，普通验证允许任一空闲槽。
     * @return 可独占到本轮保留回调结束的存储，无法取得时为空。
     */
    std::shared_ptr<Verification> AcquireVerification(std::optional<size_t> index = std::nullopt) {
        auto lease = verificationPool->Acquire(1, [&](size_t) {
            auto state = std::make_shared<Verification>();
            state->slot = verificationSlots++;
            return state;
        });
        if (index && lease && lease->slot != *index) return {};
        return lease;
    }

    /**
     * 逐规格记录启动、整批执行及卸载，单行保留已有日志格式。
     * @param shape 本卡验证的请求数与宽度，禁止将普通解码图计入。
     * @param event 启动 ready、整批回放 replay、未命中 eager 或卸载 unloaded。
     * @param replays 此页池代次内已确认的整批回放次数。
     */
    void TraceGraphShape(VerificationShape shape, const char *event, uint64_t replays) const {
        const auto [batch, width] = shape;
        const auto count = static_cast<unsigned long long>(replays);
        if (batch == 1)
            std::fprintf(stderr, "QWEN35_VERIFY_GRAPH %s rank=%u width=%u replays=%llu\n",
                         event, parallel.rank, width, count);
        else
            std::fprintf(stderr, "QWEN35_VERIFY_BATCH %s rank=%u batch=%u width=%u replays=%llu\n",
                         event, parallel.rank, batch, width, count);
    }

    /**
     * 先使所有规格失效，再释放各行分页计划和共用的中转层。
     * @param unload 仅正常卸载反馈最终计数，启动期调整页池时不发布。
     */
    void ReleaseVerificationGraph(bool unload = false) {
        for (auto &entry : verificationGraphs) entry.second.graph.Invalidate();
        for (auto &[shape, spec] : verificationGraphs) {
            for (const auto &row : spec.rows) ReleaseCudaAttentionGraphResources(row.get());
            if (unload) TraceGraphShape(shape, "unloaded", spec.replays);
        }
        verificationGraphs.clear();
        verificationLayers.clear();
    }

    /**
     * 将活跃状态转换成图内融合递推需要的 VK 物理布局。允许在图外更换请求地址。
     * @param matrix 本卡独占的 FP16 矩阵，逻辑维度仍为 [1,H,K,V]。
     */
    void PrepareGraphMatrix(Data &matrix) const {
        if (!recurrentLayout.Valid(matrix)) throw std::runtime_error("invalid verification matrix");
        if (matrix.isLinearAttentionTransposed) return;
        if (!FastllmLinearAttentionStateTransposeKVToVKFloat16(matrix))
            throw std::runtime_error("cannot transpose verification matrix");
        matrix.isLinearAttentionTransposed = true;
    }

    /**
     * 找出图内所有缓存的真实设备首址。全注意力只绑定池，回放时按设备页表选择请求的页。
     * @param spec 本卡验证图，逐层中转区按原始模型顺序持有。
     * @return 已核对的固定地址。失效、重复及布局错误均须终止使用该图。
     */
    std::vector<const void *> VerificationBindings(const VerificationRow &spec) const {
        std::vector<const void *> result;
        const auto &slot = *spec.slot;
        size_t next = 0;
        for (auto *tensor : {&slot.ids, &slot.hidden, &slot.projection, &slot.positions,
                             &slot.queries, &slot.pageSizes, &slot.pages, &slot.tail})
            if (tensor->cudaData != spec.outputs.at(next++))
                throw std::runtime_error("moved verification graph input or output");
        for (size_t i = 0; i < slot.states.size(); ++i) {
            for (size_t n = 0; n < slot.written.at(i).size(); ++n) {
                const auto &[window, matrix] = slot.states[i].at(n);
                if (window.cudaData != spec.outputs.at(next++) || matrix.cudaData != spec.outputs.at(next++))
                    throw std::runtime_error("moved verification graph snapshot");
            }
        }
        std::unordered_set<const void *> used(spec.outputs.begin(), spec.outputs.end());
        if (next != spec.outputs.size() || used.size() != spec.outputs.size() || used.count(nullptr))
            throw std::runtime_error("invalid verification output addresses");
        verificationWork->Check(used);
        for (size_t i = 0; i < spec.order.size(); ++i) {
            const auto &[key, value] = spec.layers.at(i);
            const bool linear = spec.order[i] == 'L';
            if (linear && (!convLayout.Valid(key) || !recurrentLayout.Valid(value) ||
                           !value.isLinearAttentionTransposed))
                throw std::runtime_error("invalid verification graph cache layout");
            for (auto *data : {&key, &value}) {
                const Data *owner = linear ? data : data->pagedKVCacheData;
                if (!owner || !owner->cudaData || !used.insert(owner->cudaData).second)
                    throw std::runtime_error("invalid verification graph cache binding");
                result.push_back(owner->cudaData);
            }
        }
        return result;
    }

    /**
     * 在一行固定存储上预置验证输入。每张图持有自己的分页计划，实际页号仅供捕获使用。
     * @param spec 当前规格的一行，已通过短提示建立模型状态。
     * @param state 同一行号的验证槽，逻辑宽度已切到当前规格。
     * @param start 预热提示长度，不推进真实请求位置。
     * @param width 含真实首项的验证位置数。
     */
    void BindVerificationRow(VerificationRow &spec, Verification &state, int start, int width) {
        spec.slot = &state;
        spec.outputs = state.addresses;
        state.pages.Resize({1});
        state.pages.cpuIntDatas.clear();
        for (size_t i = 0; i < spec.order.size(); ++i) {
            auto &[key, value] = spec.layers[i];
            if (spec.order[i] == 'L') {
                PrepareGraphMatrix(value);
                continue;
            }
            for (auto *cache : {&key, &value}) {
                if (state.pages.cpuIntDatas.empty()) state.pages.cpuIntDatas = cache->pageIndex;
                if (cache->pageIndex.size() != 1 || cache->pageIndex != state.pages.cpuIntDatas ||
                    cache->pageLen < start + width)
                    throw std::runtime_error("invalid verification graph seed pages");
                cache->lastPageLen = start + width;
                cache->Resize({kvLayout.heads, start + width, kvLayout.width});
            }
        }
        state.queries.cpuIntDatas = {0, width};
        state.pageSizes.cpuIntDatas = {0, 1};
        state.tail.cpuIntDatas = {start + width};
        spec.bindings = VerificationBindings(spec);
    }

    /**
     * 按原行号在同一条流上记录主模型前向。逐层临时区按流序复用，每行保留自己的输出与快照。
     * @param q 已完成分片绑定的本卡模型。
     * @param spec 预热和捕获共用的本行绑定。
     * @param state 本行独占的实际输出槽。
     * @param candidates 预热候选，长度固定为当前规格 K。
     * @param start 本卡预热提示长度。
     * @param token 本次捕获前已经写入设备验证输入的首项。
     */
    void CaptureVerificationRow(Qwen3_5Model &q, VerificationRow &spec, Verification &state,
                                const std::vector<uint32_t> &candidates, int start, const float *token) {
        const auto width = uint32_t(candidates.size() + 1);
        state.recurrentRows = 0;
        state.hiddenWritten = false;
        for (auto &flags : state.written) std::fill(flags.begin(), flags.end(), 0);
        Qwen3_5Model::ProcessTrace trace;
        trace.recordLayers = false;
        trace.verification = &state;
        trace.hidden = &state.hidden;
        trace.work = &verificationWork->work;
        trace.verificationGraphOwner = &spec;
        trace.progress = &spec.progress.emplace(spec.order, width);
        q.ForwardProcessTokens(candidates, start, spec.layers, state.projection, false, &trace, token);
        if (!spec.progress->Complete() || !state.hiddenWritten || spec.bindings != VerificationBindings(spec))
            throw std::runtime_error("incomplete verification graph capture");
        for (size_t i = 0; i < spec.order.size(); ++i) {
            if (spec.order[i] != 'L') continue;
            for (size_t k = 0; k < candidates.size(); ++k) {
                const auto &[window, matrix] = state.states.at(i).at(k);
                if (state.written.at(i).at(k) != 3 || !convLayout.Valid(window) ||
                    !recurrentLayout.Valid(matrix) || !matrix.isLinearAttentionTransposed)
                    throw std::runtime_error("incomplete verification graph snapshots");
            }
        }
        spec.written = state.written;
        spec.recurrentRows = state.recurrentRows;
    }

    /**
     * 同一批次只捕获一张图，每个形状使用独立图句柄。整组按相同的规格与行顺序捕获。
     * @param q 已绑定本卡分片、词嵌入和集合通信的稠密模型。
     * @param info 尚未发布的模型计划，记录与分片一致的层序和本卡词表大小。
     */
    void CaptureVerification(Qwen3_5Model &q, const ModelInfo &info) {
        if (!verificationGraphs.empty() || !verificationLayers.empty())
            throw std::logic_error("verification graph already captured");

        constexpr int start = 8;
        const auto count = VerificationCapacity(info);
        verificationLayers.resize(count);
        std::vector<std::shared_ptr<Verification>> leases;
        for (uint32_t i = 0; i < count; ++i) {
            if (!leases.emplace_back(AcquireVerification(i)))
                throw std::logic_error("unavailable verification capture slot");
            auto &layers = verificationLayers[i];
            layers.reserve(info.layerPlanId.size());
            for (size_t layer = 0; layer < info.layerPlanId.size(); ++layer) {
                auto &pair = layers.emplace_back(std::piecewise_construct,
                    std::forward_as_tuple(DataType::FLOAT16), std::forward_as_tuple(DataType::FLOAT16));
                pair.first.SetKVCache();
                pair.second.SetKVCache();
            }
            Data ignored(DataType::FLOAT32);
            q.ForwardProcessTokens(std::vector<uint32_t>(start, 1), 0, layers, ignored, true);
        }

        Data seed(DataType::FLOAT32, {1, 1}, std::vector<float>{1});
        // 显式指定设备列表及复制标志，避免设备号 0 匹配布尔重载而跳过种子拷贝。
        seed.ToDevice(DataDevice::CUDA, {parallel.device}, true);
        auto *token = static_cast<const float *>(seed.cudaData);
        auto capture = [&](uint32_t batch, uint32_t width) {
            auto &spec = verificationGraphs[{batch, width}];
            const std::vector<uint32_t> candidates(width - 1, 1);
            std::unordered_set<const void *> exclusive;
            for (size_t i = 0; i < batch; ++i) {
                auto &row = *spec.rows.emplace_back(std::make_unique<VerificationRow>(verificationLayers[i]));
                auto &state = *leases[i];
                row.order = info.layerPlanId;
                PrepareVerification(state, width - 1, info, q.embed_dim);
                BindVerificationRow(row, state, start, int(width));
                // 页池可共享，其他固定写地址不得跨行重叠。
                for (auto *ptr : row.outputs)
                    if (!exclusive.insert(ptr).second) throw std::runtime_error("aliased verification rows");
                for (size_t j = 0; j < row.order.size(); ++j)
                    if (row.order[j] == 'L' && (!exclusive.insert(row.bindings[2 * j]).second ||
                                               !exclusive.insert(row.bindings[2 * j + 1]).second))
                        throw std::runtime_error("aliased verification states");
                if (!FastllmCudaPreparePagedVerification(state.ids, state.positions, state.queries,
                        state.pageSizes, state.pages, state.tail, start, token, candidates))
                    throw std::runtime_error("invalid verification graph seed");
            }

            spec.graph.Capture(cudaStreamPerThread, [&] {
                for (size_t i = 0; i < batch; ++i)
                    CaptureVerificationRow(q, *spec.rows[i], *leases[i], candidates, start, token);
            }, [] {
                RequireWorkerCuda(cudaStreamSynchronize(cudaStreamPerThread), "finish verification graph warmup");
            });
        };
        for (uint32_t batch = 1; batch <= count; batch *= 2) {
            if (batch > 1 && draftLimit >= 4) capture(batch, 3);
            capture(batch, draftLimit + 1);
        }
        for (auto &layers : verificationLayers) {
            for (size_t i = 0; i < info.layerPlanId.size(); ++i) {
                if (info.layerPlanId[i] == 'L') continue;
                ReleasePagedCacheReferences(layers[i].first, true);
                ReleasePagedCacheReferences(layers[i].second, true);
            }
        }
    }

    /**
     * 整批只发起一次验证回放。按本轮请求顺序重建行映射，KV 直接写活动页，线性状态独立回写。
     * @param batch 已按行数和宽度精确匹配的本卡验证图。
     * @param requests 本轮所有活动请求，提交前已检查身份、代次和预测历史。
     * @param input 组内共同计划，行顺序与设备输出一致。
     * @param leases 在各自保留回调完成前不得被覆盖的固定槽。
     * @param candidates 在图外生成的真实候选，首项来自各请求的本卡采样槽。
     * @param current 正在处理的行，异常时据此报告出错请求。
     * @return 各请求追加前的页数，供本轮实际增量统计和回退。
     */
    std::vector<size_t> ReplayVerification(VerificationGraph &batch, const std::vector<Request *> &requests,
            const BatchInput &input, const std::vector<std::shared_ptr<Verification>> &leases,
            const std::vector<std::vector<uint32_t>> &candidates, size_t &current) {
        batch.graph.RequireWritable(cudaStreamPerThread);
        if (batch.rows.size() != requests.size()) throw std::runtime_error("wrong verification graph size");
        auto transfer = [](Data &to, const Data &from) {
            if (!from.cudaData || !to.cudaData || from.cudaData == to.cudaData ||
                to.dataType != from.dataType || to.dims != from.dims || to.GetBytes() != from.GetBytes())
                throw std::runtime_error("invalid verification graph transfer");
            RequireWorkerCuda(cudaMemcpyAsync(to.cudaData, from.cudaData, from.GetBytes(),
                cudaMemcpyDeviceToDevice, cudaStreamPerThread), "copy verification graph state");
        };

        std::vector<size_t> before;
        before.reserve(requests.size());
        for (size_t row = 0; row < requests.size(); ++row) {
            current = row;
            auto &spec = *batch.rows[row];
            auto &req = *requests[row];
            auto &state = *leases[row];
            const auto &item = input.items[row];
            const auto &ids = candidates[row];
            if (&state != spec.slot || state.slot != row || spec.order != plan.layerPlanId ||
                state.addresses != spec.outputs || spec.bindings != VerificationBindings(spec) ||
                !spec.progress || !spec.progress->Complete() || ids.size() + 1 != item.count)
                throw std::runtime_error("unavailable verification graph binding");
            before.push_back(req.pages.size());
            PrepareVerificationPages(req, item, state);
            if (!FastllmCudaPreparePagedVerification(state.ids, state.positions, state.queries,
                    state.pageSizes, state.pages, state.tail, item.start, item.decodeToken, ids))
                throw std::runtime_error("invalid verification graph input");

            for (size_t i = 0; i < spec.order.size(); ++i) {
                auto &[key, value] = req.cache->layers.at(i);
                auto &[history, matrix] = spec.layers[i];
                if (spec.order[i] == 'F') {
                    if (key.pagedKVCacheData != history.pagedKVCacheData ||
                        value.pagedKVCacheData != matrix.pagedKVCacheData)
                        throw std::runtime_error("verification graph KV pool changed");
                    continue;
                }
                PrepareGraphMatrix(value);
                transfer(history, key);
                transfer(matrix, value);
            }
        }

        if (requests.size() > 1) {
            for (const auto &item : input.items) TraceVerificationStage("verify", item, requests.size());
        }
        batch.graph.Launch(cudaStreamPerThread);
        for (size_t row = 0; row < requests.size(); ++row) {
            current = row;
            auto &spec = *batch.rows[row];
            auto &req = *requests[row];
            auto &state = *leases[row];
            for (size_t i = 0; i < spec.order.size(); ++i) {
                if (spec.order[i] != 'L') continue;
                auto &[key, value] = req.cache->layers.at(i);
                const auto &[history, matrix] = spec.layers[i];
                transfer(key, history);
                transfer(value, matrix);
                for (size_t n = 0; n < input.items[row].draftCount; ++n) {
                    auto &[window, snapshot] = state.states.at(i).at(n);
                    window.cacheUid = key.cacheUid;
                    snapshot.cacheUid = value.cacheUid;
                    snapshot.isLinearAttentionTransposed = true;
                }
            }
            state.hiddenWritten = true;
            state.written = spec.written;
            state.recurrentRows = spec.recurrentRows;
        }
        return before;
    }

    /**
     * 在验证前为各层的两个池领取后缀，按完整验证区间建立唯一页表。只更新临时物理范围，
     * 逻辑进度仍由请求的保留回调确认。任何部分分配或引用检查失败都交给 Worker 隔离。
     * @param req 当前代次的活动请求，既有只读页只能作为历史。
     * @param item 已核准页额度的验证行，含 X 和 K 个候选。
     * @param state 该行独占的固定地址缓冲区，设备写页及注意力读取共用同一份本卡映射。
     */
    void PrepareVerificationPages(Request &req, const BatchItem &item, Verification &state) const {
        const auto end = item.start + item.count;
        const auto first = item.start / kvLayout.pageLen;
        const int tail = (end - 1) % kvLayout.pageLen + 1;
        const auto count = (end - 1) / kvLayout.pageLen + 1;
        if (!CacheReady(req, item.start) || first < req.readOnly || count > state.pages.expansionSize)
            throw std::runtime_error("invalid Qwen3.5 verification page range");

        for (size_t i = 0; i < plan.layerPlanId.size(); ++i) {
            if (plan.layerPlanId[i] != 'F') continue;
            auto &[key, value] = req.cache->layers[i];
            for (auto *cache : {&key, &value}) {
                auto &pool = *cache->pagedKVCacheData;
                cache->pageIndex.reserve(count);
                while (cache->pageIndex.size() < count)
                    cache->pageIndex.push_back(pool.GetUnusedPageIndex(true));
                cache->lastPageLen = tail;
                cache->Resize({kvLayout.heads, int(end), kvLayout.width});

                std::lock_guard<std::mutex> guard(pool.pageIndexLocker);
                for (size_t n = first; n < count; ++n) {
                    const int page = cache->pageIndex[n];
                    if (pool.pageRefCount.at(page) != 1 || pool.pageToTrieNode.count(page) ||
                        pool.transfers.count(page))
                        throw std::runtime_error("nonexclusive Qwen3.5 verification destination");
                }
            }
        }
        if (!CacheReady(req, end) || req.pages.size() != count)
            throw std::runtime_error("inconsistent Qwen3.5 verification page allocation");

        state.queries.cpuIntDatas = {0, int(item.count)};
        state.pageSizes.cpuIntDatas = {0, int(count)};
        state.pages.Resize({int(count)});
        state.pages.cpuIntDatas = req.pages;
        state.tail.cpuIntDatas = {tail};
    }

    /**
     * 校验验证行所有可回退位置。前向已完成，主模型活动状态仍是完整 K+1 行的结果。
     * @param req 当前请求，必须持有与验证结束位置对应的完整页表。
     * @param state 本请求在本批次独占的快照。
     * @param count 验证候选数，每个线性层须同时写入 count 个窗口和矩阵。
     */
    void CheckVerification(const Request &req, const Verification &state, uint32_t count) const {
        if (!state.hiddenWritten || state.addresses.at(0) != state.ids.cudaData ||
            state.addresses.at(1) != state.hidden.cudaData || state.ids.cudaData == state.hidden.cudaData)
            throw std::runtime_error("missing or moved Qwen3.5 verification data");

        size_t cursor = 2;
        std::unordered_set<const void *> addresses{state.ids.cudaData, state.hidden.cudaData};
        verificationWork->Check(addresses);
        for (auto *data : {&state.projection, &state.positions, &state.queries, &state.pageSizes, &state.pages, &state.tail}) {
            if (state.addresses.at(cursor++) != data->cudaData || !addresses.insert(data->cudaData).second)
                throw std::runtime_error("moved or aliased Qwen3.5 verification buffer");
        }
        for (size_t i = 0; i < plan.layerPlanId.size(); ++i) {
            if (plan.layerPlanId[i] != 'L') continue;
            const auto &[window, matrix] = req.cache->layers.at(i);
            if (!addresses.insert(window.cudaData).second || !addresses.insert(matrix.cudaData).second)
                throw std::runtime_error("aliased Qwen3.5 verification input or live state");
        }
        for (size_t i = 0; i < plan.layerPlanId.size(); ++i) {
            if (plan.layerPlanId[i] != 'L') continue;
            if (state.states.at(i).size() != draftLimit || state.written.at(i).size() != count)
                throw std::runtime_error("missing Qwen3.5 verification snapshots");
            for (size_t n = 0; n < count; ++n) {
                const auto &[window, matrix] = state.states[i][n];
                if (state.written[i][n] != 3 || !convLayout.Valid(window) || !recurrentLayout.Valid(matrix) ||
                    state.addresses.at(cursor) != window.cudaData || state.addresses.at(cursor + 1) != matrix.cudaData ||
                    window.isFake || matrix.isFake || window.cudaDataBorrowed || matrix.cudaDataBorrowed ||
                    !addresses.insert(window.cudaData).second || !addresses.insert(matrix.cudaData).second)
                    throw std::runtime_error("invalid Qwen3.5 verification snapshot");
                cursor += 2;
            }
        }
    }

    /**
     * 仅在进度诊断下核对已同步的回退副本。直接比较设备源和目标的原始字节，
     * 不对另一条前向路径应用逐位相同的要求。按层复用临时主机缓冲区，不导出第二份快照。
     * @param req 尚未提交新进度的请求，其已确认位置是本次验证的起点。
     * @param state 本轮验证持有的卷积窗口与递归矩阵快照。
     * @param slot 恢复使用的快照序号，由验收端按实际保留的输入长度独立复核。
     */
    void TraceRollback(const Request &req, const Qwen3_5Model::ProcessVerification &state, uint32_t slot) const {
        std::vector<uint8_t> expected, actual;
        size_t checked = 0;
        auto compare = [&](const Data &live, const Data &saved, size_t layer, const char *part) {
            const size_t bytes = saved.GetBytes();
            if (!bytes || bytes != live.GetBytes() || saved.cudaData == live.cudaData ||
                saved.isLinearAttentionTransposed != live.isLinearAttentionTransposed)
                throw std::runtime_error("invalid Qwen3.5 rollback layout at layer " + std::to_string(layer));
            expected.resize(bytes);
            actual.resize(bytes);
            RequireWorkerCuda(cudaMemcpy(expected.data(), saved.cudaData, bytes, cudaMemcpyDeviceToHost),
                              "read Qwen3.5 verification snapshot");
            RequireWorkerCuda(cudaMemcpy(actual.data(), live.cudaData, bytes, cudaMemcpyDeviceToHost),
                              "read Qwen3.5 restored state");
            if (actual != expected)
                throw std::runtime_error("Qwen3.5 rollback copy mismatch at layer " + std::to_string(layer) + " " + part);
            ++checked;
        };

        for (size_t i = 0; i < plan.layerPlanId.size(); ++i) {
            if (plan.layerPlanId[i] != 'L') continue;
            const auto &live = req.cache->layers.at(i);
            const auto &saved = state.states.at(i).at(slot);
            compare(live.first, saved.first, i, "convolution");
            compare(live.second, saved.second, i, "recurrent");
        }
        std::fprintf(stderr, "QWEN35_ROLLBACK_COPY %llu %llu %u %u %zu\n",
                     static_cast<unsigned long long>(req.handle),
                     static_cast<unsigned long long>(req.params.key.generation), req.position.Confirmed(), slot, checked);
    }

    /**
     * 仅在部分接受时恢复请求持有的三类缓存。先检查所有后缀页，再同步完成本卡两份状态的复制。
     * @param req 仍处于等待确认状态的请求。
     * @param state 已校验的独占快照，按本请求内有效前缀选择。
     * @param slot 快照下标，零表示只保留上一轮输出 X。
     * @param keep 保留的完整及部分 KV 页总数。
     * @param tailLen 最后一页有效位置数，满页取页长。
     */
    void Rollback(Request &req, const Qwen3_5Model::ProcessVerification &state, uint32_t slot,
                  uint32_t keep, uint32_t tailLen) {
        auto &layers = req.cache->layers;
        std::vector<Data *> caches;
        for (size_t i = 0; i < layers.size(); ++i) {
            if (plan.layerPlanId[i] != 'F') continue;
            for (auto *part : {&layers[i].first, &layers[i].second}) {
                auto *pool = part->pagedKVCacheData;
                if (!pool || part->pageIndex != req.pages)
                    throw std::runtime_error("changed Qwen3.5 verification page map");
                std::lock_guard<std::mutex> guard(pool->pageIndexLocker);
                for (size_t n = keep; n < req.pages.size(); ++n) {
                    const auto page = req.pages[n];
                    if (pool->pageRefCount.at(page) != 1 || pool->pageToTrieNode.count(page) ||
                        pool->transfers.count(page))
                        throw std::runtime_error("nonexclusive Qwen3.5 verification page");
                }
                caches.push_back(part);
            }
        }
        for (size_t i = 0; i < layers.size(); ++i) {
            if (plan.layerPlanId[i] != 'L') continue;
            auto restore = [](Data &dst, const Data &src) {
                RequireWorkerCuda(cudaMemcpyAsync(dst.cudaData, src.cudaData, src.GetBytes(),
                    cudaMemcpyDeviceToDevice, cudaStreamPerThread), "restore Qwen3.5 verification snapshot");
                dst.isLinearAttentionTransposed = src.isLinearAttentionTransposed;
            };
            const auto &snapshot = state.states.at(i).at(slot);
            restore(layers[i].first, snapshot.first);
            if (interruptRollback) {
                // 仅中断本次请求的拷贝，保留真实 CUDA 上下文及设备健康状态。
                RequireWorkerCuda(cudaStreamSynchronize(cudaStreamPerThread), "confirm partial convolution restore");
                std::fprintf(stderr, "QWEN35_PARTIAL_ROLLBACK %llu %llu %u %u %zu\n",
                             static_cast<unsigned long long>(req.handle),
                             static_cast<unsigned long long>(req.params.key.generation), req.position.Confirmed(), slot, i);
                throw std::runtime_error("injected partial MTP rollback");
            }
            restore(layers[i].second, snapshot.second);
        }
        RequireWorkerCuda(cudaStreamSynchronize(cudaStreamPerThread), "confirm Qwen3.5 verification rollback");
        if (!progressTraceDir.empty()) TraceRollback(req, state, slot);

        for (auto *part : caches) {
            while (part->pageIndex.size() > keep) {
                const auto page = part->pageIndex.back();
                part->pageIndex.pop_back();
                part->pagedKVCacheData->ReleasePageIndex(page);
            }
            part->lastPageLen = int(tailLen);
            part->Resize({kvLayout.heads, int((keep - 1) * kvLayout.pageLen + tailLen), kvLayout.width});
        }
    }

    /**
     * 候选验证完成后对齐预测层和主模型，最后才允许发布快照、推进采样步和报告页数。
     * @param item 仍持有原始代次和采样槽的验证计划副本。
     * @param before 进入验证前的页数。
     * @param state 已完成写入的临时快照。
     * @param hidden 主模型验证的全部归一化输出。
     * @param ids 实际送入验证前向的候选，不含 X。
     * @param end 已交付输出所对应的主模型输入结束位置。
     * @return 保留的实际总占用。任何一步失败都隔离当前 Worker。
     */
    ResourceUsage Retain(BatchItem item, size_t before, const Qwen3_5Model::ProcessVerification &state,
                         Data &hidden, std::vector<uint32_t> ids, uint32_t end) {
        try {
            auto &req = *std::get<Request *>(Lookup(item.key));
            if (isolated || req.handle != item.context || !req.draft || !item.sampleStep || req.nextStep != *item.sampleStep ||
                ids.size() != item.draftCount)
                throw std::logic_error("stale Qwen3.5 verification");
            const auto candidates = ids;
            req.position.Retain(item.start, item.count, end, uint32_t(kvLayout.pageLen), req.pages, req.readOnly,
                [&](auto slot, auto keep, auto tailLen) { Rollback(req, state, slot, keep, tailLen); },
                [&] {
                    item.count = end - item.start;
                    ids.resize(item.count - 1);
                    model->AlignProcessDraft(*req.draft, item.start, hidden, ids, true);
                    RequireWorkerCuda(cudaStreamSynchronize(cudaStreamPerThread), "confirm Qwen3.5 prediction alignment");
                    embedding->Check();
                    if (!CacheReady(req, end)) return false;
                    auto inputs = ids;
                    TraceItem(req, item, inputs);
                    return true;
                });
            if (std::getenv("WEAVEINFER_QWEN35_MTP_TRACE")) {
                std::ostringstream line;
                if (parallel.world > 1) {
                    // 核对非根卡实际收到的最后输出。原始输入在前向前已独立核对。
                    float result = -1;
                    RequireWorkerCuda(cudaMemcpy(&result, item.decodeToken, sizeof(result), cudaMemcpyDeviceToHost),
                                      "read Qwen3.5 verification output");
                    if (!(result >= 0 && result < plan.vocabSize) || result != float(uint32_t(result)))
                        throw std::runtime_error("invalid Qwen3.5 verification output");
                    line << "QWEN35_MTP_RANK " << parallel.rank << ' ' << uint32_t(result) << ' ';
                } else line << "QWEN35_MTP ";
                line << req.handle << ' ' << item.key.generation << ' ' << req.nextStep
                     << ' ' << item.start << ' ' << end << ' ' << req.pages.size() << ' ' << req.draft->kv.tokens
                     << ' ' << item.decodeId.value();
                for (auto id : candidates) line << ' ' << id;
                std::fprintf(stderr, "%s\n", line.str().c_str());
            }
            if (prefixes) PublishPrefix(req, item, before, ids);
            req.nextStep += item.count;
            return {req.pages.size(), 1, 0};
        } catch (...) {
            isolated = true;
            cudaDeviceSynchronize();
            if (interruptRollback && prefixes) {
                const auto it = active.find(item.key.uuid);
                if (it != active.end() && it->second && it->second->handle == item.context) {
                    const auto &pos = it->second->position;
                    std::fprintf(stderr, "QWEN35_ROLLBACK_STOP %u %u %u %u %zu\n", pos.Confirmed(),
                                 unsigned(pos.UsableAt(item.start)), unsigned(pos.UsableAt(end)),
                                 unsigned(isolated), prefixes->Entries().size());
                }
            }
            throw;
        }
    }

    /**
     * 在主模型验证前推进该请求的预测层，只保留真实输入对应的预测层历史。
     * @param req 已撤销旧缓存确认资格、持有独立预测层状态的请求。
     * @param item 已校验设备输入和预测上限的 Decode 项，零候选时只对齐历史。
     * @return 按预测顺序排列的全局词表 ID。数量或范围不符时抛出异常，由调用方隔离。
     */
    std::vector<uint32_t> Predict(Request &req, const BatchItem &item) {
        auto ids = model->PredictProcessTokens(*req.draft, item.start, item.decodeToken, item.draftCount, item.sampleDraft);
        if (ids.size() != item.draftCount ||
            std::any_of(ids.begin(), ids.end(), [&](auto id) { return id >= plan.vocabSize; }))
            throw std::runtime_error("invalid Qwen3.5 process predictions");
        return ids;
    }

    /**
     * 仅在显式诊断时记录本卡等长验证的阶段边界。
     * @param stage predict 表示候选就绪，verify 表示将要提交主模型前向。
     * @param item 用请求上下文、资源代次和采样步关联的验证项。
     * @param batch 本轮实际参与验证的请求数。
     */
    void TraceVerificationStage(const char *stage, const BatchItem &item, size_t batch) const {
        if (!std::getenv("WEAVEINFER_QWEN35_MTP_TRACE")) return;
        std::fprintf(stderr, "QWEN35_VERIFY_STAGE %u %s %llu %llu %llu %u %zu\n", parallel.rank, stage,
                     static_cast<unsigned long long>(item.context),
                     static_cast<unsigned long long>(item.key.generation),
                     static_cast<unsigned long long>(*item.sampleStep), item.count, batch);
    }

    /**
     * 使用该请求独占的逐层缓存执行一个连续区间，保留原有单卡前向与诊断路径。
     * @param req 全批通过身份、容量校验后借用的上下文，不随批次行号移动。
     * @param item 当前请求的计算范围和可选的采样步。
     * @param scores 本卡紧凑的 FP32 词表分片。单行直接使用模型输出，多行按采样顺序存放。
     * @param row 当前采样行号，非采样项不占行。
     * @param rows 本批总采样行数，可为零。
     * @param pending 仅最后一段可借用执行器保留的缓冲区。诊断和中间段须在本次调用内完成。
     * @param verification 预测验证时独占的本卡存储，普通前向为空。
     * @param batchWrites 等长批次内借用的本行逐层进度，由外层统一登记待确认区间。
     * @param ids 等长批次已生成的本行候选，随结果移交给回退回调。其他路径在本行内准备。
     * @param replayPages 图已提交时记录本行追加前的页数。零页也视为已经提交，禁止再次前向。
     * @return 已完成范围及新增页数，空表示交由原线程跟踪完成。提交后出错时隔离本卡。
     */
    std::optional<Result<ItemProgress>> RunItem(Request &req, const BatchItem &item, Data &scores,
                                                uint32_t row, uint32_t rows, ForwardTail *pending,
                                                const std::shared_ptr<Verification> &verification,
                                                Qwen35CacheProgress *batchWrites = nullptr,
                                                std::vector<uint32_t> ids = std::vector<uint32_t>(),
                                                std::optional<size_t> replayPages = std::nullopt) {
        const bool prefill = item.phase == Phase::Prefill;
        const uint32_t end = item.start + item.count;
        const bool sample = item.sampleStep.has_value();
        const auto before = replayPages.value_or(req.pages.size());
        const auto &prompt = *req.params.input;
        if (prefill) ids.assign(prompt.begin() + item.start, prompt.begin() + end);
        std::optional<Data> ordinaryHidden;

        if (pending) {
            pending->segment = item;
            pending->segmentPages = before;
        }
        if (!graphPeerTest.empty() && item.phase == Phase::Decode && item.start == 1)
            std::fprintf(stderr, "QWEN35_PEER eager gpu=%d\n", parallel.device);
        Data temporary;
        Data &logits = verification ? verification->projection :
                       (sample && rows == 1) ? scores : (pending ? pending->scratch : temporary);
        std::unique_ptr<qwen35::KVProbe> probe;
        std::unique_ptr<std::FILE, decltype(&std::fclose)> convFile(nullptr, std::fclose);
        std::unique_ptr<std::FILE, decltype(&std::fclose)> recurrentFile(nullptr, std::fclose);
        Code failureCode = Code::COMPUTE_FAILED;
        Qwen3_5Model::ProcessTrace trace;
        auto *forwardTrace = ForwardTrace();
        trace.recordLayers = traceLayers || forwardTrace;
        if (forwardTrace) {
            trace.activation = ForwardActivationTrace();
            trace.normalization = ForwardNormTrace();
            trace.heads = ForwardHeadTrace();
        }
        try {
            const bool boundary = int(end) > kvLayout.pageLen - 2 && int(item.start) <= kvLayout.pageLen;
            if (!kvTraceDir.empty() && (verification || boundary)) {
                const auto file = ItemPath(req, item, kvTraceDir, verification ? "verify_kv" : "kv");
                probe = std::make_unique<qwen35::KVProbe>(file, kvLayout, int(item.start), int(end), bool(verification));
                trace.beforeAppend = [&probe](int layer, const Data &key, const Data &value) {
                    probe->BeforeAppend(layer, false, key);
                    probe->BeforeAppend(layer, true, value);
                };
            }
            if (!recurrentTraceDir.empty()) {
                recurrentFile.reset(std::fopen(ItemPath(req, item, recurrentTraceDir, "recurrent").c_str(), "wbx"));
                if (!recurrentFile) throw std::runtime_error("cannot create Qwen3.5 recurrent trace");
                trace.recurrent = [this, &recurrentFile](
                        int layer, Qwen3_5Model::RecurrentEvent event, const Data &state) {
                    recurrentLayout.Write(recurrentFile.get(), layer, event, state);
                };
            }
            if (!convTraceDir.empty()) {
                convFile.reset(std::fopen(ItemPath(req, item, convTraceDir, "conv").c_str(), "wbx"));
                if (!convFile) throw std::runtime_error("cannot create Qwen3.5 convolution trace");
                trace.convHistory = [this, &convFile, count = int(item.count)](
                        int layer, const Data &merged, const Data &history, bool fusedPrefill) {
                    convLayout.Write(convFile.get(), layer, count, merged, history, fusedPrefill);
                };
            }

            if (faultStart && item.start == *faultStart) {
                trace.convHistory = [this](int layer, const Data &, const Data &history, bool) {
                    if (layer > 0 && plan.layerPlanId.at(layer - 1) == 'F') {
                        if (!convLayout.Valid(history)) throw std::runtime_error("invalid cache fault target");
                        throw std::runtime_error("injected failure after convolution layer=" + std::to_string(layer));
                    }
                };
            }

            // 已恢复的前缀缺少预测层历史，整代保持普通 Decode，禁止从空 KV 伪造就绪。
            if (item.prepareDraft && draftLimit && !item.start)
                req.draft = std::make_unique<Qwen3_5Model::ProcessDraft>();
            if (req.draft) {
                trace.hidden = verification ? &verification->hidden : &ordinaryHidden.emplace();
                trace.verification = verification.get();
                if (verification) trace.work = &verificationWork->work;
            }
            auto execute = [&](Qwen35CacheProgress &updates) {
                if (batchWrites) {
                    if (!verification || pending || prefill || !req.draft || ids.size() != item.draftCount)
                        throw std::logic_error("invalid Qwen3.5 staged verification");
                } else if (req.draft && !prefill) {
                    ids = Predict(req, item);
                }
                if (verification && !replayPages) PrepareVerificationPages(req, item, *verification);
                if (batchWrites && !replayPages && rows > item.count) TraceVerificationStage("verify", item, rows / item.count);
                trace.progress = &updates;
                auto forward = [&] {
                    if (replayPages) return;
                    model->ForwardProcessTokens(ids, item.start, req.cache->layers, logits, !sample, &trace,
                                                item.decodeToken);
                };
                const bool traceSum = sums && !graphReady && item.phase == Phase::Decode && rows == 1;
                if (traceSum) {
                    sums->Prepare();
                    sums->Record(false, forward);
                } else forward();
                trace.progress = nullptr;
                const auto elements = uint64_t(1 + item.draftCount) * plan.vocabCount;
                const auto type = verification ? DataType::FLOAT16 : DataType::FLOAT32;
                if (sample && (logits.dataDevice != DataDevice::CUDA || !logits.cudaData ||
                               logits.dataType != type || logits.Count(0) != elements ||
                               row >= rows || item.draftCount >= rows - row))
                    throw std::runtime_error("invalid CUDA logits");
                if (verification && (!sample || rows <= 1 || logits.cudaData != verification->addresses.at(2) ||
                                     elements > uint64_t(INT32_MAX) || logits.expansionBytes < elements * sizeof(uint16_t) ||
                                     logits.dims != std::vector<int>{1, int(item.count), int(plan.vocabCount)}))
                    throw std::runtime_error("invalid Qwen3.5 verification projection");
                if (sample && rows > 1) {
                    if (!row) {
                        const auto *previous = scores.cudaData;
                        scores.dataDevice = DataDevice::CUDA;
                        scores.dataDeviceIds = logits.dataDeviceIds;
                        scores.Resize({int(rows), int(plan.vocabCount)});
                        scores.Allocate();
                        if (!scores.cudaData || (previous && previous != scores.cudaData) ||
                            scores.expansionBytes < uint64_t(rows) * plan.vocabCount * sizeof(float))
                            throw std::runtime_error("invalid batch logits workspace");
                        if (!indexTraceDir.empty())
                            std::fprintf(stderr, "QWEN35_WORKSPACE %u %llu %u %u %u %d\n", parallel.rank,
                                         static_cast<unsigned long long>(req.handle), item.start, rows,
                                         plan.vocabCount, int(previous != nullptr));
                    }
                    if (!scores.cudaData || scores.cudaData == logits.cudaData ||
                        scores.Count(0) != uint64_t(rows) * plan.vocabCount ||
                        scores.dataType != DataType::FLOAT32 || scores.dataDeviceIds != logits.dataDeviceIds)
                        throw std::runtime_error("invalid Qwen3.5 batch score destination");
                    auto *target = static_cast<float *>(scores.cudaData) + size_t(row) * plan.vocabCount;
                    if (verification) {
                        // 直接写到本次验证对应的连续采样行。后续释放验证槽不影响批次输出视图。
                        if (!FastllmHalfToFloat(logits.cudaData, target, int(elements)))
                            throw std::runtime_error("cannot convert Qwen3.5 verification logits");
                        RequireWorkerCuda(cudaGetLastError(), "assemble Qwen3.5 verification logits");
                    } else {
                        RequireWorkerCuda(cudaMemcpyAsync(target, logits.cudaData, sizeof(float) * elements,
                                                         cudaMemcpyDeviceToDevice, cudaStreamPerThread),
                                          "cannot assemble batch logits");
                    }
                }
                if (pending) return;
                if (req.draft && !verification) {
                    std::vector<uint32_t> shifted;
                    if (prefill) shifted.assign(prompt.begin() + item.start + 1, prompt.begin() + end + !sample);
                    model->AlignProcessDraft(*req.draft, item.start, *ordinaryHidden, shifted, sample);
                }
                RequireWorkerCuda(cudaStreamSynchronize(cudaStreamPerThread), "CUDA forward failure");
                embedding->Check();
                if (traceSum) sums->Save(item, false);

                // 固定窗口和递归矩阵沿用原尺寸。还须证明本段确实更新过每一层。
                if (!updates.Complete() || !CacheReady(req, end)) {
                    failureCode = Code::RESOURCE_UNKNOWN;
                    throw std::runtime_error("inconsistent hybrid cache layout or progress");
                }
                if (trace.heads) {
                    // CacheReady 已核验页池、逻辑长度和物理页号。融合 Decode 直接写页，
                    // Prefill 与 Decode 都在受保护的请求上下文中按本轮实际位置取 K。
                    const size_t width = size_t(kvLayout.heads) * kvLayout.width;
                    for (int i = 0; i < model->block_cnt; ++i) {
                        if (model->IsLinearAttentionLayer(i)) continue;
                        const auto &key = req.cache->layers[i].first;
                        const auto *pool = key.pagedKVCacheData;
                        for (uint32_t pos = item.start; pos < end; ++pos) {
                            const auto page = key.pageIndex.at(pos / kvLayout.pageLen);
                            const size_t offset = size_t(page) * kvLayout.pageLen + pos % kvLayout.pageLen;
                            auto *ptr = static_cast<uint16_t *>(pool->cudaData) + offset * width;
                            Data view(DataType::FLOAT16, {1, kvLayout.heads, kvLayout.width}, DataDevice::CUDA, ptr);
                            view.dataDeviceIds = pool->dataDeviceIds;
                            trace.heads(i, "key_row", view);
                        }
                    }
                }
                if (probe) {
                    for (int i = 0; i < model->block_cnt; ++i) {
                        if (model->IsLinearAttentionLayer(i)) continue;
                        const auto &[key, value] = req.cache->layers[i];
                        probe->AfterAppend(i, false, key);
                        probe->AfterAppend(i, true, value);
                    }
                    probe->Finish();
                }
                if (recurrentFile && std::fclose(recurrentFile.release()) != 0)
                    throw std::runtime_error("cannot close Qwen3.5 recurrent trace");
                if (convFile && std::fclose(convFile.release()) != 0)
                    throw std::runtime_error("cannot close Qwen3.5 convolution trace");
                if (verification) {
                    CheckVerification(req, *verification, item.draftCount);
                    TraceVerificationInput(req, item, *verification, ids);
                    if (!replayPages && !verificationGraphs.empty() && std::getenv("WEAVEINFER_QWEN35_MTP_TRACE")) {
                        std::fprintf(stderr, "QWEN35_VERIFY_GRAPH eager rank=%u start=%u width=%u\n",
                                     parallel.rank, item.start, item.count);
                    }
                } else TraceItem(req, item, ids);
                if (!releaseTraceDir.empty() && !item.start)
                    TraceProgress(ItemPath(req, item, releaseTraceDir, "initial"), req, ids);
            };
            if (batchWrites) execute(*batchWrites);
            else req.position.Submit(item.start, item.count, plan.layerPlanId, execute, bool(verification));
            if (pending) return std::nullopt;
            if (verification) {
                if (prefixes && before != req.pages.size()) prefixes->Prune();
                ItemProgress progress{item.start, item.count, {req.pages.size() - before, 0, 0}, {}, row};
                progress.nextDraftLimit = draftLimit;
                auto &result = progress.verification.emplace();
                result.candidates = ids;
                result.retain = [this, item, before, verification, ids = std::move(ids)](uint32_t keep) {
                    return Retain(item, before, *verification, verification->hidden, ids, keep);
                };
                ++verification->uses;
                ++verificationWork->uses;
                if (std::getenv("WEAVEINFER_QWEN35_MTP_TRACE")) {
                    std::fprintf(stderr, "QWEN35_VERIFY_WORK %u %llu %llu %llu %u %u %llu %llu %u\n", parallel.rank,
                                 static_cast<unsigned long long>(req.handle),
                                 static_cast<unsigned long long>(item.key.generation),
                                 static_cast<unsigned long long>(*item.sampleStep), item.count, draftLimit + 1,
                                 static_cast<unsigned long long>(verificationWork->bytes),
                                 static_cast<unsigned long long>(verificationWork->uses), verification->recurrentRows);
                    std::fprintf(stderr, "QWEN35_VERIFY_SLOT %u %llu %llu %llu %u %llu %u\n", parallel.rank,
                                 static_cast<unsigned long long>(req.handle),
                                 static_cast<unsigned long long>(item.key.generation),
                                 static_cast<unsigned long long>(*item.sampleStep), verification->slot,
                                 static_cast<unsigned long long>(verification->uses), item.draftCount);
                }
                return progress;
            }
            req.position.Confirm(end);
            if (prefixes) PublishPrefix(req, item, before);
        } catch (const ExecutorFailure &e) {
            return Isolate(req, item, e.detail);
        } catch (const std::exception &e) {
            return Isolate(req, item, {failureCode, Scope::Worker, e.what()});
        } catch (...) {
            return Isolate(req, item, {Code::RESOURCE_UNKNOWN, Scope::Worker, "unknown Qwen3.5 forward failure"});
        }

        if (forwardTrace) *forwardTrace << item.start << ' ' << item.count << ' ' << trace.visited << '\n';
        if (traceLayers) {
            std::fprintf(stderr, "QWEN35_LAYERS context=%llu generation=%llu phase=%s start=%u count=%u layers=%s\n",
                         static_cast<unsigned long long>(req.handle), static_cast<unsigned long long>(item.key.generation),
                         prefill ? "prefill" : "decode", item.start, item.count, trace.visited.c_str());
        }
        ItemProgress progress{item.start, item.count, {req.pages.size() - before, 0, 0}, {}, std::nullopt};
        if (sample) {
            progress.logitsRow = row;
            if (req.draft) progress.nextDraftLimit = draftLimit;
            ++req.nextStep;
        }
        return progress;
    }

    /**
     * 等长批次先按计划顺序完成所有预测，再执行整批验证图或逐请求执行 Eager 前向。
     * 任一行失败均丢弃整批结果并隔离本卡。只有全部行写入完成才登记各自的待确认区间。
     * @param requests 按提交顺序借用的独立请求上下文。
     * @param input 已校验的纯验证批次，每请求占相同的 K+1 个位置。
     * @param leases 对应各请求独占的验证槽，成功后由各自的回退回调续持。
     * @param scores 本卡 FP32 词表分片，逻辑行号为请求下标乘以 K+1 再加位置下标。
     * @param report 调用方的临时报告，失败时不交给采样器。
     * @return 整批成功时为空，失败时返回关联出错行的隔离信息。
     */
    std::optional<ExecutorError> RunVerificationBatch(
            const std::vector<Request *> &requests, const BatchInput &input,
            const std::vector<std::shared_ptr<Verification>> &leases, Data &scores, BatchReport &report) {
        const auto width = input.items.front().count;
        const auto rows = uint32_t(requests.size() * width);
        size_t current = 0;
        Code failure = Code::RESOURCE_UNKNOWN;
        try {
            std::vector<qwen35::CachePosition *> positions;
            std::vector<std::vector<uint32_t>> candidates(requests.size());
            for (size_t i = 0; i < requests.size(); ++i) {
                current = i;
                if (!CacheReady(*requests[i], input.items[i].start))
                    throw std::runtime_error("invalid Qwen3.5 verification input cache");
                positions.push_back(&requests[i]->position);
            }

            qwen35::CachePosition::UpdateDecodeBatch(positions, plan.layerPlanId, [&](Qwen35CacheProgress &first) {
                failure = Code::COMPUTE_FAILED;
                for (size_t i = 0; i < requests.size(); ++i) {
                    current = i;
                    candidates[i] = Predict(*requests[i], input.items[i]);
                    if (requests.size() > 1) TraceVerificationStage("predict", input.items[i], requests.size());
                }

                VerificationGraph *graph = nullptr;
                std::vector<size_t> before;
                if (input.graphRows) {
                    graph = &verificationGraphs.at({input.graphRows, width});
                    before = ReplayVerification(*graph, requests, input, leases, candidates, current);
                }

                // 首行由批次位置管理器复核。其余各行独立计数，RunItem 逐行核验后才可返回。
                for (size_t i = 0; i < requests.size(); ++i) {
                    current = i;
                    const auto &item = input.items[i];
                    std::optional<Qwen35CacheProgress> other;
                    auto &writes = i ? other.emplace(plan.layerPlanId, width) : first;
                    std::optional<size_t> replayPages;
                    if (graph) {
                        replayPages = before.at(i);
                        writes = *graph->rows[i]->progress;
                    }
                    auto result = RunItem(*requests[i], item, scores, uint32_t(i * width), rows, nullptr,
                                          leases[i], &writes, std::move(candidates[i]), replayPages);
                    if (!result) throw std::logic_error("unexpected deferred verification");
                    if (auto *error = std::get_if<ExecutorError>(&*result)) throw ExecutorFailure(*error);
                    report.items.emplace_back(item.key, std::move(*result));
                }
                if (graph) {
                    graph->graph.Confirm();
                    ++graph->replays;
                    if (std::getenv("WEAVEINFER_QWEN35_MTP_TRACE")) {
                        if (input.graphRows == 1)
                            std::fprintf(stderr, "QWEN35_VERIFY_GRAPH replay rank=%u start=%u width=%u\n",
                                         parallel.rank, input.items.front().start, width);
                        else
                            TraceGraphShape({input.graphRows, width}, "replay", graph->replays);
                    }
                } else if (!verificationGraphs.empty() && std::getenv("WEAVEINFER_QWEN35_MTP_TRACE")) {
                    TraceGraphShape({uint32_t(requests.size()), width}, "eager", 0);
                }
            }, width);
        } catch (const ExecutorFailure &e) {
            if (isolated) return e.detail;
            return Isolate(*requests[current], input.items[current], e.detail);
        } catch (const std::exception &e) {
            return Isolate(*requests[current], input.items[current], {failure, Scope::Worker, e.what()});
        } catch (...) {
            return Isolate(*requests[current], input.items[current],
                           {failure, Scope::Worker, "unknown Qwen3.5 verification failure"});
        }
        return std::nullopt;
    }

    /**
     * 在快照位置切开一次逻辑 Prefill，保留调度器的区间、页增量和采样行语义。
     * @param req 当前请求的独占上下文。
     * @param item 已通过整批范围校验的输入。
     * @param scores 本批结果缓冲区，只有原区间末尾可以产生采样行。
     * @param row 当前采样行。
     * @param rows 本批总采样行数。
     * @param pending 整批末项的在途记录，跨快照边界时只传给最后一段。
     * @param verification 仅验证行持有租约。分块 Prefill 不得占用临时验证槽。
     * @return 原区间的总进度。末段尚未确认时返回空，任一子段失败时不发布部分进度。
     */
    std::optional<Result<ItemProgress>> RunRange(Request &req, const BatchItem &item, Data &scores,
                                                 uint32_t row, uint32_t rows, ForwardTail *pending,
                                                 const std::shared_ptr<Verification> &verification) {
        if (!prefixes || item.phase != Phase::Prefill)
            return RunItem(req, item, scores, row, rows, pending, verification);

        const auto before = req.pages.size();
        const auto end = item.start + item.count;
        auto segment = item;
        while (segment.start < end) {
            segment.count = hicache::ChunkLimit(int(segment.start), int(end - segment.start), int(policy.interval));
            const bool last = segment.start + segment.count == end;
            segment.sampleStep = last ? item.sampleStep : std::nullopt;
            auto result = RunItem(req, segment, scores, row, rows, last ? pending : nullptr, {});
            if (!result || std::holds_alternative<ExecutorError>(*result)) return result;
            segment.start += segment.count;
            segment.offset += segment.count;
        }
        ItemProgress progress{item.start, item.count, {req.pages.size() - before, 0, 0}, {}, std::nullopt};
        if (item.sampleStep) {
            progress.logitsRow = row;
            if (req.draft) progress.nextDraftLimit = draftLimit;
        }
        return progress;
    }

    /**
     * 在提交线程检查最后一段，未完成时不读取设备结果、不发布页数和采样行。
     * @param report 已完成的前序项，末段完成时合并调度原区间后一次性移出。
     * @return 仍在计算时为空。提交后的任何故障都隔离实例，禁止重放。
     */
    std::optional<Result<BatchReport>> PollTail(BatchReport &report) {
        if (!tail || isolated || tail->thread != std::this_thread::get_id()) {
            isolated = true;
            return ExecutorError{Code::RESOURCE_UNKNOWN, Scope::Worker, "invalid forward completion owner"};
        }
        const auto &item = tail->segment;
        const auto found = Lookup(item.key);
        const auto *ptr = std::get_if<Request *>(&found);
        if (!ptr || (*ptr)->handle != item.context || (*ptr)->position.Confirmed() != item.start ||
            (item.sampleStep && *item.sampleStep != (*ptr)->nextStep)) {
            isolated = true;
            return ExecutorError{Code::RESOURCE_UNKNOWN, Scope::Worker, "stale forward completion", item.key};
        }

        auto &req = **ptr;
        const auto status = cudaStreamQuery(cudaStreamPerThread);
        if (status == cudaErrorNotReady) {
            tail->waited = true;
            return std::nullopt;
        }
        if (status != cudaSuccess)
            return Isolate(req, item, {Code::COMPUTE_FAILED, Scope::Worker, cudaGetErrorString(status),
                                       item.key, int(status)});

        const auto end = item.start + item.count;
        Code failure = Code::COMPUTE_FAILED;
        try {
            embedding->Check();
            failure = Code::RESOURCE_UNKNOWN;
            if (!CacheReady(req, end)) throw std::runtime_error("inconsistent hybrid cache layout or progress");
            req.position.Confirm(end);
            if (prefixes) PublishPrefix(req, item, tail->segmentPages);

            ItemProgress progress{tail->start, end - tail->start,
                                  {req.pages.size() - tail->initialPages, 0, 0}, {}, std::nullopt};
            if (item.sampleStep) progress.logitsRow = tail->row;
            report.items.emplace_back(item.key, std::move(progress));
            ReportPageRoom(report);
            if (item.sampleStep) ++req.nextStep;
            if (traceCompletion)
                std::fprintf(stderr, "QWEN35_COMPLETED %u %llu %llu %u %u %u %d\n", parallel.rank,
                             static_cast<unsigned long long>(req.handle),
                             static_cast<unsigned long long>(item.key.generation), tail->start, item.start, end,
                             int(tail->waited));
        } catch (const ExecutorFailure &e) {
            return Isolate(req, item, e.detail);
        } catch (const std::exception &e) {
            return Isolate(req, item, {failure, Scope::Worker, e.what()});
        } catch (...) {
            return Isolate(req, item, {Code::RESOURCE_UNKNOWN, Scope::Worker, "unknown Qwen3.5 completion failure"});
        }

        tail.reset();
        return std::move(report);
    }

    /**
     * 核对本代最后一次访问和实际页归属，统一归还请求独占的本卡上下文。
     * @param request 本次要归还的请求身份和资源代次。
     * @param reason 用于收尾诊断。独立抢占计划没有终止原因。
     * @param preempt 抢占时核对已完成输入和采样边界，普通收尾不携带。
     * @return 首次完成或历史回执。设备访问和页归属存疑时隔离本实例。
     */
    Result<ReleaseInfo> ReleaseAllocation(const RequestKey &request, FinishReason reason,
                                          std::optional<ReleasePoint> preempt) {
        if (auto found = released.Find(request)) {
            if (preempt && !(preempt == found->preempt))
                return ExecutorError{Code::INVALID_STATE, Scope::Request, "conflicting release boundary", request};
            return found->info;
        }
        if (isolated)
            return ExecutorError{Code::RESOURCE_UNKNOWN, Scope::Worker, "isolated Qwen3.5 cache", request};
        auto result = Lookup(request);
        if (auto *error = std::get_if<ExecutorError>(&result)) return *error;
        auto *current = std::get<Request *>(result);
        if (preempt && (current->missingState || current->position.Confirmed() != preempt->computed ||
                        current->nextStep - 1 != preempt->accepted))
            return ExecutorError{Code::INVALID_STATE, Scope::Request, "unconfirmed preemption progress", request};

        auto status = cudaDeviceSynchronize();
        if (status != cudaSuccess) {
            isolated = true;
            return ExecutorError{Code::RESOURCE_UNKNOWN, Scope::Worker,
                                 cudaGetErrorString(status), request, int(status)};
        }
        if (!CheckOwnership(false)) {
            isolated = true;
            return ExecutorError{Code::RESOURCE_UNKNOWN, Scope::Worker,
                                 "invalid cache ownership before release", request};
        }

        const auto handle = current->handle;
        const auto confirmed = current->position.Confirmed();
        const auto pages = current->pages.size();
        const auto shared = prefixes ? SharedPages(current->pages, current) : 0;
        if (shared > current->readOnly) {
            isolated = true;
            return ExecutorError{Code::RESOURCE_UNKNOWN, Scope::Worker, "shared writable page on release", request};
        }

        // 先保存本代解除的每份使用权。冻结的页可能只剩最后一条请求引用，仍由索引决定其去留。
        ReleaseInfo info{request, {{kContextPool, handle}}, {}, shared};
        info.returned.reserve(1 + pages - current->readOnly);
        info.detached.reserve(current->readOnly);
        for (size_t i = 0; i < pages; ++i) {
            auto &list = i < current->readOnly ? info.detached : info.returned;
            list.push_back({kPagePool, uint64_t(current->pages[i])});
        }
        const auto slot = current->cache->index;
        if (!current->residentAddresses.empty()) {
            size_t n = 0, unchanged = 0;
            for (size_t i = 0; i < plan.layerPlanId.size(); ++i) {
                if (plan.layerPlanId[i] != 'L') continue;
                const auto &[window, matrix] = current->cache->layers[i];
                unchanged += window.cudaData == current->residentAddresses.at(n++);
                unchanged += matrix.cudaData == current->residentAddresses.at(n++);
            }
            std::fprintf(stderr, "QWEN35_STATE_REUSE %u %llu %zu %zu %zu\n", parallel.rank,
                         static_cast<unsigned long long>(handle), slot, unchanged, n);
        }
        if (confirmed) current->cache->resident = true;
        active.erase(request.uuid);
        if (stateSlots->Used() != active.size() || (pages && !CheckOwnership(true))) {
            isolated = true;
            return ExecutorError{Code::RELEASE_FAILED, Scope::Worker,
                                 "unconfirmed per-request cache release", request};
        }

        ReportPageRoom(info);
        if (!released.Remember(info, preempt)) {
            isolated = true;
            return ExecutorError{Code::RESOURCE_UNKNOWN, Scope::Worker, "unconfirmed release receipt", request};
        }
        if (!indexTraceDir.empty()) {
            // 历史确认不重复落盘。仅在诊断时导出本卡页号与仍被活动请求持有的引用数。
            std::ostringstream record;
            WriteRequestId(record, request.uuid);
            record << ' ' << request.generation << ' ' << handle << ' ' << shared << '\n';
            for (const auto *list : {&info.returned, &info.detached}) {
                for (const auto &ref : *list) {
                    if (ref.pool != kPagePool) continue;
                    const auto holders = std::count_if(active.begin(), active.end(), [&](const auto &item) {
                        const auto &held = item.second->pages;
                        return std::find(held.begin(), held.end(), int(ref.id)) != held.end();
                    });
                    record << (list == &info.returned ? "R " : "D ") << ref.id << ' ' << holders << '\n';
                }
            }
            WriteIndexRecord(indexTraceDir + "/ownership_" + std::to_string(handle) + ".txt", record.str());

            // 仅输出已核实的槽号、有效进度及归还后的占用，不传递设备地址。
            std::ostringstream slots;
            WriteRequestId(slots, request.uuid);
            slots << ' ' << request.generation << ' ' << handle << ' ' << slot << ' ' << confirmed
                  << ' ' << stateSlots->Used() << ' ' << plan.capacity.slots << '\n';
            WriteIndexRecord(indexTraceDir + "/state_slot_" + std::to_string(handle) + ".txt", slots.str());
        }
        if (!releaseTraceDir.empty()) {
            const auto remaining = Usage();
            std::ostringstream record;
            WriteRequestId(record, request.uuid);
            record << ' ' << request.generation << ' ' << handle << ' ' << uint32_t(reason)
                   << ' ' << confirmed << ' ' << pages << ' ' << remaining.slots << ' ' << remaining.pages;
            std::fprintf(stderr, "%s %s\n", preempt ? "QWEN35_PREEMPT_RELEASE" : "QWEN35_RELEASE",
                         record.str().c_str());
        }
        return info;
    }

    /**
     * 防止续算把已丢失的线性历史当作空上下文初始化。正常路径只检查本请求的描述符。
     * @param req 当前提交的请求，身份及非零已确认位置均已核实。
     * @return 所有线性层都有有效窗口和矩阵时为真，否则须在提交前另行核对整卡资源归属。
     */
    bool HasHistory(Request &req) {
        if (!stateSlots || !stateSlots->Owns(req.cache, req.params.key, req.handle) ||
            req.cache->layers.size() != plan.layerPlanId.size()) return false;
        for (size_t i = 0; i < plan.layerPlanId.size(); ++i) {
            if (plan.layerPlanId[i] != 'L') continue;
            auto &[window, matrix] = req.cache->layers[i];
            if (clearHistoryHandle && req.handle == clearHistoryHandle) {
                // 仅验收使用。在已确认的轮次之间撤销有效形状，保留地址、分配和页表供正式路径核实。
                if (!recurrentLayout.Valid(matrix)) throw std::logic_error("invalid history probe target");
                qwen35::DenseStateSlots::Slot::Reset(matrix);
                clearHistoryHandle = 0;
            }
            if (!convLayout.Valid(window) || !recurrentLayout.Valid(matrix)) return false;
        }
        return true;
    }

public:
    /**
     * 先完成整批资源与身份检查，再回放指定图或逐项前向，结果行按需要采样的请求紧凑排列。
     * @param input 独立的抢占释放计划或有序计算区间。Prefill 读取本地输入，Decode 使用本卡 ID。
     * @return 校验不通过时不触碰任何缓存。执行故障由完成句柄反馈，整批禁止重放。
     */
    Result<BatchSubmission> ExecuteBatch(BatchInput input) override {
        if (input.expertRows)
            return ExecutorError{Code::UNSUPPORTED, Scope::Batch, "unexpected expert parallel input"};
        if (isolated || !model) return ExecutorError{Code::NOT_READY, Scope::Worker, "model unavailable"};
        const bool padded = input.graphRows == 4 && input.items.size() == 3 && paddingPage >= 0;
        bool verificationReplay = false;
        if (input.graphRows && input.graphRows == input.items.size() && input.items.front().draftCount) {
            const auto width = input.items.front().count;
            const auto spec = verificationGraphs.find({input.graphRows, width});
            verificationReplay = spec != verificationGraphs.end() && spec->second.graph.Active() &&
                std::all_of(input.items.begin(), input.items.end(), [width](const BatchItem &item) {
                    return item.phase == Phase::Decode && item.draftCount == width - 1 &&
                           item.count == width && item.sampleStep && *item.sampleStep >= 2;
                });
        }
        if (input.graphRows && (!graphReady || input.graphRows > plan.capacity.slots || input.release ||
                                (input.graphRows != 1 && input.graphRows != 2 && input.graphRows != 4) ||
                                (!padded && input.graphRows != input.items.size()) || input.allowInputRejection ||
                                (!verificationReplay && std::any_of(input.items.begin(), input.items.end(),
                                            [](const auto &item) {
                                                return item.phase != Phase::Decode || item.draftCount || item.count != 1;
                                            }))))
            return ExecutorError{Code::UNSUPPORTED, Scope::Worker, "unavailable scheduled decode graph"};
        if (tail) return ExecutorError{Code::BUSY, Scope::Batch, "batch in flight"};
        if (input.release) {
            if (!input.items.empty() || input.localTokens || input.uncachedPosition ||
                input.tokens.data || input.tokens.bytes || input.tokens.wait ||
                input.positions.data || input.positions.bytes || input.positions.wait)
                return ExecutorError{Code::INVALID_ARGUMENT, Scope::Batch, "mixed allocation release"};

            auto result = ReleaseAllocation(input.release->key, FinishReason::NONE, input.release->point);
            if (auto *error = std::get_if<ExecutorError>(&result)) return *error;
            BatchReport report;
            report.release = std::move(std::get<ReleaseInfo>(result));
            return BatchSubmission{std::nullopt, Completion<BatchReport>(std::move(report))};
        }
        if (input.items.empty() || input.items.size() > plan.capacity.slots ||
            input.localTokens || input.tokens.data || input.positions.data || input.uncachedPosition)
            return ExecutorError{Code::UNSUPPORTED, Scope::Batch, "expected local batch items"};

        const bool isolateInput = input.allowInputRejection && !input.graphRows && !input.expertRows &&
                                  parallel.world == 1 && input.items.size() > 1;
        std::vector<Request *> requests;
        std::vector<SampleRow> rows;
        std::vector<const char *> rejected;
        bool checkPrivateStorage = false;
        uint32_t offset = 0;
        const ResidentKVLimit pool{plan.capacity.pages, uint32_t(kvLayout.pageLen)};
        const auto heldPages = Usage().pages;
        uint64_t pages = heldPages;
        for (const auto &item : input.items) {
            auto found = Lookup(item.key);
            if (auto *error = std::get_if<ExecutorError>(&found)) return *error;
            auto &req = *std::get<Request *>(found);
            const auto length = req.params.input->size();
            const bool resume = item.start == req.selectedPrefix &&
                                CanResumeDecode(req.params.key, req.params.accepted, length, req.selectedPrefix);
            const bool prefill = !resume && req.position.Confirmed() < length;
            const uint64_t end = uint64_t(item.start) + item.count;
            if (req.missingState || (req.selectedPrefix && !req.position.Confirmed()) ||
                (resume && (item.decodeId != req.params.input->back() || item.draftCount)) ||
                item.offset != offset || !item.count || !req.position.UsableAt(item.start) || item.context != req.handle ||
                std::find(requests.begin(), requests.end(), &req) != requests.end() ||
                !item.pageMap.empty() || item.count > UINT32_MAX - offset ||
                item.phase != (prefill ? Phase::Prefill : Phase::Decode) ||
                item.draftCount > draftLimit || (prefill && item.draftCount) ||
                (!prefill && item.count != 1 + item.draftCount) ||
                (item.draftCount && (!req.draft || !item.prepareDraft || (input.graphRows && !verificationReplay) || !item.decodeId)) ||
                (req.draft && !item.prepareDraft) ||
                (!prefill && !item.sampleStep) || (item.sampleStep && *item.sampleStep != req.nextStep))
                return ExecutorError{Code::INVALID_STATE, Scope::Request, "invalid step, range or context", item.key};
            if ((prefill && (item.decodeToken || item.decodeId)) || (!prefill && !item.decodeToken) ||
                (!prefill && prefixes && (!item.decodeId || *item.decodeId >= plan.vocabSize)))
                return ExecutorError{Code::INVALID_ARGUMENT, Scope::Request, "invalid device token source", item.key};
            const char *reason = nullptr;
            if (prefill) {
                reason = item.PrefillInputError(length, uint32_t(model->chunkedPrefillSize));
                if (!reason && plan.prefill.Largest(item.start, uint32_t(length), item.count) != item.count)
                    reason = "invalid prefill input range";
            } else if (!item.draftCount && !item.prepareDraft && item.start == req.params.capacityTokens) {
                reason = "decode exceeds request capacity";
            }
            if ((reason && !isolateInput) || (!reason && end > req.params.capacityTokens))
                return ExecutorError{Code::INVALID_STATE, Scope::Request, "invalid step, range or context", item.key};

            if (item.start && !HasHistory(req)) {
                if (!isolateInput || reason || item.prepareDraft || item.draftCount) {
                    isolated = true;
                    return ExecutorError{Code::RESOURCE_UNKNOWN, Scope::Worker, "unavailable linear history", item.key};
                }
                req.missingState = true;
                checkPrivateStorage = true;
                reason = "missing private linear history";
            }

            // 批内原偏移覆盖所有计划，只有合法输入参与页池试算和分数行紧凑排列。
            requests.push_back(&req);
            rejected.push_back(reason);
            offset += item.count;
            if (!pool.Matches(item.start, req.pages.size(), req.readOnly)) {
                isolated = true;
                return ExecutorError{Code::RESOURCE_UNKNOWN, Scope::Worker, "inconsistent KV append position", item.key};
            }
            if (reason) continue;
            pages += pool.Additional(item.start, item.count);
            if (pages > pool.pages)
                return ExecutorError{Code::RESOURCE_EXHAUSTED, Scope::Batch, "batch exceeds KV page budget", item.key};
            if (item.sampleStep) {
                for (uint32_t n = 0; n <= item.draftCount; ++n)
                    rows.push_back({item.key, *item.sampleStep + n});
            }
        }

        // 异常路径才遍历整卡槽和页池。地址缺失、别名、容量错误或引用数不符均禁止部分执行。
        if (checkPrivateStorage && (!stateSlots || stateSlots->Used() != active.size() || !CheckOwnership(true))) {
            isolated = true;
            return ExecutorError{Code::RESOURCE_UNKNOWN, Scope::Worker, "unconfirmed private history ownership"};
        }

        // 单行直接由模型输出，只有多行拼接占用启动预算中的临时区。
        // 输出视图与异步末段共享本次租约。尚未取得区域时不能淘汰前缀或提交前向。
        auto scores = rows.size() > 1 ? scoreWorkspace->Acquire(rows.size(), [](size_t) {
            return std::make_shared<Data>(DataType::FLOAT32);
        }) : std::make_shared<Data>(DataType::FLOAT32);
        if (!scores) return ExecutorError{Code::BUSY, Scope::Batch, "batch workspace still in use"};

        // 先为整批取得独占租约，旧批次尚未确认时不得部分执行新批次或先淘汰前缀。
        std::vector<std::shared_ptr<Verification>> leases;
        if (draftLimit) {
            leases.resize(requests.size());
            for (size_t i = 0; i < requests.size(); ++i) {
                const auto &item = input.items[i];
                if (!item.draftCount) continue;
                try {
                    leases[i] = AcquireVerification(verificationReplay ? std::optional<size_t>(i) : std::nullopt);
                    if (!leases[i])
                        return ExecutorError{Code::BUSY, Scope::Batch, "verification workspace still in use"};
                    PrepareVerification(*leases[i], item.draftCount, plan, model->embed_dim);
                } catch (const std::exception &e) {
                    return Isolate(*requests[i], item, {Code::RESOURCE_UNKNOWN, Scope::Worker, e.what()});
                }
            }
        }

        if (pages > heldPages) {
            try {
                const auto additional = size_t(pages - heldPages);
                const bool ready = prefixes ? prefixes->PrepareAppend(additional)
                                            : WorkerFreePages(exclusivePools, additional);
                if (!ready)
                    return ExecutorError{Code::RESOURCE_EXHAUSTED, Scope::Batch, "insufficient safe KV pages"};
            } catch (const std::exception &error) {
                isolated = true;
                return ExecutorError{Code::RESOURCE_UNKNOWN, Scope::Worker, error.what()};
            }
        }

        BatchReport report;
        report.items.reserve(requests.size());
        const bool traceOrder = !graphTraceDir.empty() && parallel.world > 1 && requests.size() > 1;
        const bool equalVerification = requests.size() > 1 &&
            std::all_of(input.items.begin(), input.items.end(), [&](const auto &item) {
                return item.draftCount && item.count == input.items.front().count;
            });
        if (input.graphRows && !verificationReplay) {
            if (auto error = RunGraphBatch(requests, input, *scores, report))
                return BatchSubmission{std::nullopt, Completion<BatchReport>(*error)};
        } else if (verificationReplay || equalVerification) {
            if (auto error = RunVerificationBatch(requests, input, leases, *scores, report))
                return BatchSubmission{std::nullopt, Completion<BatchReport>(*error)};
        } else {
            // 诊断回调可能借用栈对象并读回设备数据。前序项还要复用工作区和查表错误标记。
            const bool defer = !draftLimit && !traceOrder && !sums && !traceLayers && !ForwardTrace() && !faultStart && !tracePageRoom &&
                               kvTraceDir.empty() && convTraceDir.empty() && recurrentTraceDir.empty() &&
                               indexTraceDir.empty() && progressTraceDir.empty() && releaseTraceDir.empty();
            uint32_t row = 0;
            for (size_t i = 0; i < requests.size(); ++i) {
                const auto &item = input.items[i];
                if (rejected[i]) {
                    const auto code = requests[i]->missingState ? Code::INVALID_STATE : Code::INVALID_ARGUMENT;
                    ExecutorError error{code, Scope::Request, rejected[i], item.key};
                    error.usage = ResourceUsage{requests[i]->pages.size(), 1, 0};
                    error.inputRejected = true;
                    report.items.emplace_back(item.key, std::move(error));
                    continue;
                }
                if (defer && i + 1 == requests.size()) {
                    tail.emplace();
                    tail->start = item.start;
                    tail->initialPages = requests[i]->pages.size();
                    tail->row = row;
                    tail->scores = scores;
                }
                auto result = RunRange(*requests[i], item, *scores, row, uint32_t(rows.size()),
                                       tail ? &*tail : nullptr, item.draftCount ? leases[i] : nullptr);
                if (!result) break;
                if (auto *error = std::get_if<ExecutorError>(&*result))
                    return BatchSubmission{std::nullopt, Completion<BatchReport>(*error)};
                report.items.emplace_back(item.key, std::move(*result));
                if (item.sampleStep) row += 1 + item.draftCount;
            }
        }

        if (!scoreTraceDir.empty() && !tail) {
            try {
                TraceVerificationScores(input, leases, *scores, rows.size());
            } catch (const std::exception &error) {
                isolated = true;
                return ExecutorError{Code::RESOURCE_UNKNOWN, Scope::Worker, error.what()};
            }
        }

        // 仅在多卡诊断时写入已完成的排列。避免诊断文件错误中断仍借用缓冲区的尾项。
        if (traceOrder) {
            std::ostringstream record;
            record << parallel.rank << ' ' << input.graphRows << ' ' << requests.size() << '\n';
            for (size_t i = 0; i < requests.size(); ++i) {
                const auto &item = input.items[i];
                WriteRequestId(record, item.key.uuid);
                record << ' ' << requests[i]->handle << ' ' << item.key.generation << ' '
                       << item.start << ' ' << item.count << '\n';
            }
            WriteIndexRecord(ItemPath(*requests.front(), input.items.front(), graphTraceDir, "order") + ".txt",
                             record.str());
        }

        std::optional<LogitsView> view;
        if (!rows.empty()) {
            const auto vocab = plan.vocabCount;
            DeviceBuffer buffer{std::shared_ptr<const void>(scores, scores->cudaData), sizeof(float) * vocab * rows.size(), {}};
            view = LogitsView{std::move(buffer), vocab, plan.vocabBegin, vocab, std::move(rows)};
        }
        if (tail) {
            auto poll = [this, report = std::move(report)]() mutable { return PollTail(report); };
            return BatchSubmission{std::move(view), Completion<BatchReport>(std::move(poll))};
        }
        ReportPageRoom(report);
        if (prefixes && std::any_of(input.items.begin(), input.items.end(), [](const auto &item) { return item.draftCount; })) {
            report.retainedRoom = [this] {
                if (isolated || !CheckOwnership(false)) {
                    isolated = true;
                    throw std::runtime_error("inconsistent Qwen3.5 verification ownership");
                }
                BatchReport current;
                ReportPageRoom(current);
                return std::make_pair(current.readyPages.value(), current.safePages.value());
            };
        }
        return BatchSubmission{std::move(view), Completion<BatchReport>(std::move(report))};
    }

    /**
     * 正常收尾时先检查本卡执行流。仍有在途访问时返回可重复检查的句柄，抢占仍经独立计划。
     * @param p 本次普通归还的请求身份、分配代次与已确定原因。
     * @return 历史确认、立即完成的结果或待检查的事件。设备错误时保留原上下文并隔离。
     */
    Completion<ReleaseInfo> EndRequest(EndParams p) override {
        if (p.reason == FinishReason::NONE)
            return Completion<ReleaseInfo>(ExecutorError{Code::INVALID_ARGUMENT, Scope::Request, "missing reason", p.key});
        if (auto prior = released.Find(p.key)) return Completion<ReleaseInfo>(prior->info);
        if (tail && !isolated)
            return Completion<ReleaseInfo>(ExecutorError{Code::BUSY, Scope::Worker, "batch in flight", p.key});
        if (isolated || std::holds_alternative<ExecutorError>(Lookup(p.key)))
            return Completion<ReleaseInfo>(ReleaseAllocation(p.key, p.reason, std::nullopt));

        auto status = cudaStreamQuery(cudaStreamPerThread);
        if (status == cudaSuccess)
            return Completion<ReleaseInfo>(ReleaseAllocation(p.key, p.reason, std::nullopt));

        /** 只标记本次归还之前的本线程流访问，后续独立批次不会改写原事件。 */
        struct ReleaseFence {
            cudaEvent_t event{}; ///< 由完成句柄共享持有，结果取走或故障退出后销毁。
            ~ReleaseFence() { if (event) cudaEventDestroy(event); }
        };
        auto fence = std::make_shared<ReleaseFence>();
        if (status == cudaErrorNotReady) {
            status = cudaEventCreateWithFlags(&fence->event, cudaEventDisableTiming);
            if (status == cudaSuccess) status = cudaEventRecord(fence->event, cudaStreamPerThread);
        }
        if (status != cudaSuccess) {
            isolated = true;
            return Completion<ReleaseInfo>(ExecutorError{Code::RESOURCE_UNKNOWN, Scope::Worker,
                                                         cudaGetErrorString(status), p.key, int(status)});
        }

        return Completion<ReleaseInfo>([this, p, fence]() -> std::optional<Result<ReleaseInfo>> {
            // 旧请求的归还会遍历共享页池，末段确认前不能用半更新的页表核销。
            if (tail && !isolated) return std::nullopt;
            const auto ready = cudaEventQuery(fence->event);
            if (ready == cudaErrorNotReady) return std::nullopt;
            if (ready != cudaSuccess) {
                isolated = true;
                return ExecutorError{Code::RESOURCE_UNKNOWN, Scope::Worker, cudaGetErrorString(ready), p.key, int(ready)};
            }
            // 单流事件不足以证明其他访问都已结束，保持设备同步与原页归属校验。
            return ReleaseAllocation(p.key, p.reason, std::nullopt);
        });
    }

    /** 查询本卡已确认的位置和占用，不触发计算。 */
    Result<StateSnapshot> QueryState(const StateQuery &p) const override {
        if (isolated) return ExecutorError{Code::RESOURCE_UNKNOWN, Scope::Worker, "isolated Qwen3.5 cache"};
        if (tail) return ExecutorError{Code::BUSY, Scope::Worker, "batch in flight"};
        StateSnapshot snapshot{model != nullptr, std::nullopt, std::nullopt};
        if (p.cacheStorage && p.scope != QueryScope::Resources)
            return ExecutorError{Code::INVALID_ARGUMENT, Scope::Operation, "expected worker storage query"};
        if (p.scope == QueryScope::Release) {
            if (!snapshot.loaded) return ExecutorError{Code::NOT_READY, Scope::Worker, "model unavailable"};
            return released.QueryRelease(p);
        }
        if (p.scope == QueryScope::Request) {
            if (!p.uuid || *p.uuid == RequestId{} || (p.generation && !*p.generation))
                return ExecutorError{Code::INVALID_ARGUMENT, Scope::Operation, "invalid request query"};
            const RequestKey asked{*p.uuid, p.generation.value_or(0)};
            // 显式按代次诊断时，即使所有请求已离开，也要排除页池中无法解释的残留引用。
            // 允许只读前缀仍被其他请求持有，或由缓存索引保留为零活动引用的可淘汰页。
            if (p.generation && (!model || !CheckOwnership(true)))
                return ExecutorError{Code::RESOURCE_UNKNOWN, Scope::Worker, "unconfirmed query ownership"};
            const auto found = active.find(*p.uuid);
            if (found == active.end())
                return ExecutorError{Code::REQUEST_NOT_FOUND, Scope::Operation, "unknown UUID", asked};
            const auto *current = found->second.get();
            snapshot.usage = ResourceUsage{current->pages.size(), 1, 0};
            if (p.generation && current->params.key.generation != *p.generation)
                return ExecutorError{Code::GENERATION_MISMATCH, Scope::Operation, "stale generation", asked};
            snapshot.request = RequestProgress{current->params.key, current->position.Confirmed()};
        } else if (p.uuid || p.generation) {
            return ExecutorError{Code::INVALID_ARGUMENT, Scope::Operation, "unexpected request key"};
        }
        if (p.scope == QueryScope::Resources) snapshot.usage = Usage();
        if (p.cacheStorage) {
            snapshot.storage = Storage();
            if (!snapshot.storage)
                return ExecutorError{Code::RESOURCE_UNKNOWN, Scope::Worker, "unconfirmed cache storage"};
        }
        return snapshot;
    }

    /** 整库清理只撤销可复用索引和快照，活动请求持有的完整页与私有状态仍可续算。 */
    Result<ClearInfo> ClearCache(const ClearParams &p) override {
        if (isolated) return ExecutorError{Code::RESOURCE_UNKNOWN, Scope::Worker, "isolated Qwen3.5 cache"};
        if (tail) return ExecutorError{Code::BUSY, Scope::Worker, "batch in flight"};
        if (!std::holds_alternative<AllPrefixes>(p.scope))
            return ExecutorError{Code::UNSUPPORTED, Scope::Operation, "prefix selection disabled"};
        if (!prefixes) return ClearInfo{0, 0, Usage().pages};
        if (!CheckOwnership(true)) {
            isolated = true;
            return ExecutorError{Code::RESOURCE_UNKNOWN, Scope::Worker, "invalid prefix ownership"};
        }
        // 空闲的前缀页原本已经计入可回收额度，清除索引不重复增加物理可用页数。
        if (host) host->Clear();
        const auto removed = prefixes->Clear();
        if (!CheckOwnership(true)) {
            isolated = true;
            return ExecutorError{Code::RESOURCE_UNKNOWN, Scope::Worker, "invalid ownership after prefix clear"};
        }
        return ClearInfo{removed, 0, Usage().pages};
    }

    /** 模型卸载只在 Worker 独占设备池且没有活跃请求时进行。 */
    Result<Done> UnloadModel() override {
        if (!active.empty() || isolated || tail || (stateSlots && stateSlots->Used()) ||
            (scoreWorkspace && scoreWorkspace->Busy()) || (verificationPool && verificationPool->Busy()))
            return ExecutorError{Code::BUSY, Scope::Worker, "model still in use"};
        if (!model) return ExecutorError{Code::NOT_READY, Scope::Worker, "model not loaded"};
        const auto status = cudaDeviceSynchronize();
        if (status != cudaSuccess) {
            isolated = true;
            return ExecutorError{Code::RESOURCE_UNKNOWN, Scope::Worker, "unload synchronization failed",
                                 std::nullopt, int(status)};
        }
        // 在图、前缀和空闲槽仍可枚举时清点。解除图引用后才允许相应池块重新使用。
        const auto rank = parallel.rank;
        CacheReleaseLedger ledger(parallel.device);
        const auto storage = Storage(&ledger);
        if (!storage) {
            isolated = true;
            return ExecutorError{Code::RESOURCE_UNKNOWN, Scope::Worker, "invalid cache inventory on unload"};
        }
        CudaCacheReleaseProbe probe(ledger);
        if (graphReady) {
            try {
                if (paddingPage >= 0 && !CheckOwnership(true))
                    throw std::runtime_error("invalid graph padding ownership");
                ReleaseVerificationGraph(true);
                model->ReleaseProcessGraph();
                if (paddingPage >= 0) {
                    for (int i = 0; i < model->block_cnt; ++i) {
                        if (model->IsLinearAttentionLayer(i)) continue;
                        for (bool key : {true, false})
                            model->GetPagedKVCacheManager(i, key)->ReleasePageIndex(paddingPage);
                    }
                    paddingPage = -1;
                    if (!CheckOwnership(true)) throw std::runtime_error("graph padding release failed");
                }
            } catch (const std::exception &error) {
                isolated = true;
                return sync_worker::DeviceError(error, {Code::RESOURCE_UNKNOWN, Scope::Worker, error.what()});
            }
            std::fprintf(stderr, "QWEN35_GRAPH unloaded gpu=%d rows=1 replays=%llu\n",
                         parallel.device, static_cast<unsigned long long>(graphReplays));
            if (plan.capacity.slots >= 2)
                std::fprintf(stderr, "QWEN35_BATCH_GRAPH unloaded gpu=%d rows=2 replays=%llu\n",
                             parallel.device, static_cast<unsigned long long>(batchGraphReplays));
            if (plan.capacity.slots >= 4)
                std::fprintf(stderr, "QWEN35_FOUR_GRAPH unloaded gpu=%d exact=%llu padded=%llu\n", parallel.device,
                             static_cast<unsigned long long>(fourGraphReplays),
                             static_cast<unsigned long long>(paddedGraphReplays));
            graphReady = false;
            graphReplays = batchGraphReplays = fourGraphReplays = paddedGraphReplays = 0;
        }
        if (sums) {
            try {
                sums->Close();
                sums.reset();
            } catch (const std::exception &error) {
                isolated = true;
                return sync_worker::DeviceError(error, {Code::RESOURCE_UNKNOWN, Scope::Worker, error.what()});
            }
        }
        if (host) host->Clear();
        host.reset();
        device = -1;
        prefixes.reset();
        stateSlots.reset();
        scoreWorkspace.reset();
        verificationPool.reset();
        verificationWork.reset();
        verificationSlots = 0;
        draftLimit = 0;
        exclusivePools.clear();
        intersectPrefixes = {};
        model = nullptr;
        owner.reset();
        embedding.reset();
        plan = {};
        kvLayout = {};
        indexTraceDir.clear();
        tracePageRoom = false;
        progressTraceDir.clear();
        graphTraceDir.clear();
        graphPeerTest.clear();
        releaseTraceDir.clear();
        scoreTraceDir.clear();
        kvTraceDir.clear();
        convLayout = {};
        convTraceDir.clear();
        recurrentLayout = {};
        recurrentTraceDir.clear();
        clearHistoryHandle = 0;
        faultStart.reset();
        interruptRollback = false;
        failDescriptor = 0;
        evictSnapshot = 0;
        expireClaim = 0;
        failRestoreState = 0;
        traceLayers = false;
        parallel = {};
        traceCompletion = false;
        ClearAllPagedCacheManagers();
        if (!ledger.Confirmed()) {
            isolated = true;
            return ExecutorError{Code::RESOURCE_UNKNOWN, Scope::Worker, "unconfirmed cache release on unload"};
        }
        std::fprintf(stderr, "QWEN35_CACHE_RELEASE rank=%u kv=%llu conv=%llu recurrent=%llu "
                             "direct=%llu pooled=%llu allocations=%zu\n",
                     rank, static_cast<unsigned long long>(storage->kvPool),
                     static_cast<unsigned long long>(storage->convolution),
                     static_cast<unsigned long long>(storage->recurrent),
                     static_cast<unsigned long long>(ledger.DirectBytes()),
                     static_cast<unsigned long long>(ledger.PooledBytes()), ledger.Count());
        released.Clear();
        return Done{};
    }
};
} // namespace

void RegisterQwen35Dense(ExecutorRegistry &registry, ncclComm_t comm, const hicache::Runtime *host,
                         qwen35::DenseReader read) {
    registry.Register("qwen3_5", [comm, host, read = std::move(read)] {
        return std::make_unique<DenseExecutor>(comm, host, read);
    });
}
} // namespace weaveinfer::distributed

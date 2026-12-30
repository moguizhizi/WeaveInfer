#include "distributed/qwen3_limits.h"
#include "distributed/qwen3_generation.h"
#include "distributed/batch_invariant.h"
#include "distributed/process_protocol.h"
#include "distributed/pd_protocol.h"

#include <algorithm>
#include <cerrno>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <fstream>
#include <filesystem>
#include <map>
#include <optional>
#include <poll.h>
#include <stdexcept>
#include <thread>
#include <utility>
#include <unistd.h>

#ifdef WEAVEINFER_PROCESS_TP_CUDA
#include <cuda_runtime_api.h>
#include <nccl.h>
#include "distributed/qwen3_device_weights.h"
#include "distributed/qwen3_layer.h"
#include "fastllm.h"
#include "hicache.h"
#include "distributed/process_allreduce.h"
#include "distributed/continuation_trace.h"
#include "distributed/executor_worker.h"
#include "distributed/worker_collective.h"
#include "distributed/worker_cuda.h"
#include "tp_sum_trace.h"
#include "weight_trace.h"
#include "distributed/executor_protocol.h"
#include "distributed/executor_failure.h"
#include "distributed/control_replay.h"
#include "distributed/qwen3_compat.h"
#include "distributed/compat_sampling.h"
#include "distributed/moe_round_protocol.h"
#include "distributed/moe_round_sampling.h"
#include "distributed/qwen3_executor.h"
#endif

using namespace weaveinfer::distributed::protocol;

namespace {
#ifdef WEAVEINFER_PROCESS_TP_CUDA
/**
 * 仅在显式启用进度诊断和迟到回执测试时，延迟目标请求第二步所在的共享续算应答。
 * 首帧已经写完，续算也已算完。仍由唯一读者核对撤销帧，保留所有真实结果和原通信时限。
 * @param target 仅本次会话生效的 32 位十六进制请求 UUID。
 * @param message 已执行的原始续算指令，携带会话、序号和各行的资源代次。
 * @param skipped 执行前已跳过的行，不应作为在途计算证据。
 * @param revoked 执行前已经消费的撤销位，返回时包含本次等待收到的合法增量。
 * @param deadline 原回执的绝对发送期限，缺失通知或身份错误时抛异常。
 */
void HoldCompletedReply(const char *target, const Message &message, uint32_t skipped,
                        uint32_t &revoked, Deadline deadline) {
    const auto plans = DecodePlans(message.payload, true);
    for (size_t i = 0; i < plans.size(); ++i) {
        const auto &plan = plans[i];
        if (plan.step != 2 || (skipped & (1u << i))) continue;
        const auto id = weaveinfer::distributed::RequestIdText(plan.key.uuid);
        if (std::strcmp(id.data(), target)) continue;

        const auto sequence = static_cast<unsigned long long>(message.sequence);
        const auto ready = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now().time_since_epoch());
        std::fprintf(stderr, "WEAVEINFER_LATE ready %s %llu %llu %zu %zu %lld\n", id.data(),
                     static_cast<unsigned long long>(plan.key.generation), sequence, plans.size(), i,
                     static_cast<long long>(ready.count()));
        while (!(revoked & (1u << i))) {
            const auto notice = Receive(kWorkerFd, deadline);
            revoked = ReadRevocation(notice, message.session, message.sequence, uint32_t(plans.size()), revoked);
        }
        std::fprintf(stderr, "WEAVEINFER_LATE revoked %llu %u\n", sequence, revoked);
        return;
    }
}

void CheckCuda(cudaError_t result) {
    if (result != cudaSuccess) {
        throw std::runtime_error(std::string("CUDA: ") + cudaGetErrorString(result));
    }
}

/**
 * 在独立短时进程中检查本卡是否能建立新上下文、分配并读写新显存，退出前销毁该上下文。
 * 不初始化通信、缓存或模型，不访问故障组的地址。异常由调用方按失败退出，禁止继续启动。
 * @param device 当前进程可见的逻辑卡号。
 * @param low 首次握手 UUID 的前八字节，按协议小端序读取。
 * @param high 首次握手 UUID 的后八字节。
 */
void CheckRebuildDevice(int device, uint64_t low, uint64_t high) {
    cudaDeviceProp properties{};
    CheckCuda(cudaGetDeviceProperties(&properties, device));
    std::vector<uint8_t> uuid(16);
    std::memcpy(uuid.data(), properties.uuid.bytes, uuid.size());
    if ((!low && !high) || Get64(uuid, 0) != low || Get64(uuid, 8) != high)
        throw std::runtime_error("CUDA device UUID mismatch before worker rebuild");

    CheckCuda(cudaSetDevice(device));
    void *buffer = nullptr;
    uint32_t observed = 0;
    CheckCuda(cudaMalloc(&buffer, sizeof(observed)));
    CheckCuda(cudaMemsetAsync(buffer, 0xa5, sizeof(observed), cudaStreamPerThread));
    CheckCuda(cudaMemcpyAsync(&observed, buffer, sizeof(observed), cudaMemcpyDeviceToHost, cudaStreamPerThread));
    CheckCuda(cudaStreamSynchronize(cudaStreamPerThread));
    CheckCuda(cudaFree(buffer));
    CheckCuda(cudaDeviceReset());
    if (observed != 0xa5a5a5a5u) throw std::runtime_error("CUDA memory readback mismatch before worker rebuild");
}

void CheckNccl(ncclResult_t result) {
    if (result != ncclSuccess) {
        throw std::runtime_error(std::string("NCCL: ") + ncclGetErrorString(result));
    }
}
#endif

/**
 * 持有单个 worker 的 CUDA/NCCL、可选 Qwen3 权重和管理请求 KV/Graph 的执行器。
 *
 * 失败时由进程退出释放 CUDA 上下文；正常退出必须先同步，再销毁通信组和缓冲。
 * 不在异常析构路径进入可能阻塞的 NCCL 清理，由父进程负责超时终止。
 */
struct DeviceRuntime {
    bool controlOnly;       ///< 纯控制进程不绑定设备，不能加载权重。
    bool cudaGraph;         ///< 是否为本卡解码启用图回放。
    bool customAllReduce;   ///< 进程组初始化时选择归约后端。
    uint32_t legacyContext{}; ///< 兼容接口按进程下发的逻辑上下文。
    bool prefixCache;       ///< 允许跨请求复用完整前缀页。
    bool batchInvariant = false; ///< 仅用于现有 MoE 专用模式。
    bool reportCompatFeatures = false; ///< 启动时由兼容生成入口确定，仅向该连接返回兼容能力段。
#ifdef WEAVEINFER_PROCESS_TP_CUDA
    cudaStream_t stream = nullptr; ///< 本线程默认流，模型卸载后仍可复用。
    ncclComm_t comm = nullptr;     ///< 进程组通信句柄，最后一个模型卸载后才可销毁。
    std::unique_ptr<weaveinfer::distributed::ProcessAllReduce> allReduce; ///< 本组归约服务。
    std::unique_ptr<weaveinfer::hicache::Runtime> hierarchicalCache; // 本 Rank 预算，生命周期覆盖执行器与权重。
    std::unique_ptr<weaveinfer::distributed::Qwen3DeviceWeights> weights; ///< 本卡权重，后于层实例释放。
    std::unique_ptr<weaveinfer::distributed::MoeRoundSampling> moeSampler; ///< EP 加载权重时创建，本卡请求按轮复用。
    std::unique_ptr<weaveinfer::distributed::CompatSampling> sampler; ///< 普通 TP 设备采样及本卡结果槽，晚于层和图释放。
    std::unique_ptr<weaveinfer::distributed::Qwen3LayerExecutor> layerExecutor; ///< 诊断及 PD 共用本卡唯一层实例。
    std::unique_ptr<weaveinfer::distributed::Qwen3Compat> dense; ///< 仅普通稠密 Qwen3 加载后持有。
    bool pdRequest = false; ///< PD 接收端已成功准备独立上下文，直到收尾或卸载。
#endif

    void Bind(int device) {
        if (controlOnly) {
            return;
        }
#ifdef WEAVEINFER_PROCESS_TP_CUDA
        CheckCuda(cudaSetDevice(device));
        stream = cudaStreamPerThread;
#else
        throw std::runtime_error("worker built without CUDA/NCCL; use control-only for transport checks");
#endif
    }

    std::vector<uint8_t> CreateId() {
#ifdef WEAVEINFER_PROCESS_TP_CUDA
        ncclUniqueId id;
        CheckNccl(ncclGetUniqueId(&id));
        const auto *bytes = reinterpret_cast<const uint8_t*>(&id);
        return {bytes, bytes + sizeof(id)};
#else
        throw std::runtime_error("NCCL unavailable");
#endif
    }

    /**
     * 初始化本卡通信组并在发布就绪前核验实际成员。失败由协调器隔离本组。
     * @param device 本进程绑定的逻辑设备号。
     * @param world 协调器分配的组规模。
     * @param rank 本卡在组内的编号。
     * @param payload 本组唯一 NCCL 标识，纯控制模式必须为空。
     */
    void Initialize(int device, int world, int rank, const std::vector<uint8_t> &payload) {
        if (controlOnly) {
            if (!payload.empty()) {
                throw std::runtime_error("control-only initialization must have empty payload");
            }
            return;
        }
#ifdef WEAVEINFER_PROCESS_TP_CUDA
        if (payload.size() != sizeof(ncclUniqueId)) {
            throw std::runtime_error("NCCL unique ID size mismatch");
        }
        ncclUniqueId id;
        memcpy(&id, payload.data(), sizeof(id));
        CheckNccl(ncclCommInitRank(&comm, world, id, rank));
        if (!comm) throw std::runtime_error("missing worker communicator");
        weaveinfer::distributed::WorkerCollective(device, rank, world, comm);
        CheckHealth();
        allReduce = std::make_unique<weaveinfer::distributed::ProcessAllReduce>(stream, comm, customAllReduce);
        CheckHealth();

        const auto *trace = std::getenv("WEAVEINFER_WEIGHT_OFFLOAD_TRACE");
        if (trace && std::string(trace) == "1")
            weaveinfer::WriteWeightTrace("[worker-comm] ready rank=%d world=%d device=%d pid=%d\n",
                                         rank, world, device, int(getpid()));
#endif
    }

    /** 固定输入通信自检，复用正式 Sum、stream 和后端选择；不绕过同步及失败处理。 */
    std::vector<uint8_t> AllReduce(int rank, const std::vector<uint8_t> &payload) {
        if (controlOnly || payload.size() != 8 || !Get32(payload, 0) ||
            Get32(payload, 0) > 131072 || Get32(payload, 4) > 1024) {
            throw std::runtime_error("invalid AllReduce check payload/state");
        }
#ifdef WEAVEINFER_PROCESS_TP_CUDA
        const auto count = Get32(payload, 0), salt = Get32(payload, 4);
        std::vector<float> values(count);
        for (uint32_t i = 0; i < count; ++i) values[i] = (rank + 1) * (1.0f + (i % 257) * 0.125f + salt * 0.25f);
        float *data = nullptr;
        CheckCuda(cudaMalloc(reinterpret_cast<void**>(&data), values.size() * sizeof(float)));
        CheckCuda(cudaMemcpyAsync(data, values.data(), values.size() * sizeof(float), cudaMemcpyHostToDevice, stream));

        // 仅固定输入的通信自检使用。第二张卡等到协调器关闭入口，第一张卡须已提交真实规约。
        const char *gate = std::getenv("WEAVEINFER_TEST_DRAIN_DIR");
        const bool probe = gate && *gate && salt == 17 && count == 257;
        if (probe && rank == 1) {
            const auto deadline = Clock::now() + std::chrono::seconds(10);
            while (!std::filesystem::exists(std::filesystem::path(gate) / "closing")) {
                if (Clock::now() >= deadline) throw std::runtime_error("shutdown probe gate timed out");
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
        }
        allReduce->Sum(data, count);
        if (probe && rank == 0 && !std::filesystem::create_directory(std::filesystem::path(gate) / "submitted"))
            throw std::runtime_error("stale shutdown probe");
        CheckCuda(cudaMemcpyAsync(values.data(), data, values.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
        CheckCuda(cudaStreamSynchronize(stream));
        CheckCuda(cudaFree(data));
        CheckHealth();
        if (probe) {
            const auto info = allReduce->Info();
            weaveinfer::WriteWeightTrace("[worker-close] sum rank=%d pid=%d custom=%d calls=%llu nccl=%llu\n",
                rank, int(getpid()), int(info.active), static_cast<unsigned long long>(info.customCalls),
                static_cast<unsigned long long>(info.ncclCalls));
        }

        std::vector<uint8_t> result;
        for (float value : values) {
            uint32_t bits;
            memcpy(&bits, &value, sizeof(bits));
            Put32(result, bits);
        }
        return result;
#else
        throw std::runtime_error("NCCL unavailable");
#endif
    }

    /**
     * 在最后一笔在途事务返回、公共执行器解除借用后销毁本卡通信资源。
     * 任一步失败均由主循环上报错误，禁止回复正常关闭。
     * @param rank 仅用于关联本次会话的关闭诊断。
     */
    void Shutdown(int rank) {
#ifdef WEAVEINFER_PROCESS_TP_CUDA
        if (!controlOnly) {
            const auto *trace = std::getenv("WEAVEINFER_WEIGHT_OFFLOAD_TRACE");
            auto record = [&](const char *phase) {
                if (trace && std::string(trace) == "1")
                    weaveinfer::WriteWeightTrace("[worker-close] %s rank=%d pid=%d custom=%d\n",
                                                 phase, rank, int(getpid()), int(customAllReduce));
            };
            CheckHealth();
            CheckCuda(cudaStreamSynchronize(stream));
            UnloadWeights();
            CheckHealth();
            record("drained");

            allReduce->Close();
            allReduce.reset();
            CheckHealth();
            record("released");
            CheckNccl(ncclCommDestroy(comm));
            comm = nullptr;
            record("destroyed");
            // 线程默认流由CUDA运行时管理，不调用cudaStreamDestroy。
            stream = nullptr;
        }
#endif
    }

    /**
     * 按控制消息创建本 rank 的 GPU 权重，任何失败交由主循环终止进程。
     * @param rank 本 worker 的 rank。
     * @param world TP 或 EP 进程数。
     * @param payload 两个 uint64 配额及不含 NUL 的模型路径。
     * @param moe true 选择 Qwen2 MoE 专家分片；false 保持稠密 Qwen3 TP。
     * @return 张量数、GPU 字节数、源读取字节数；不是前向就绪标志。
     */
    std::vector<uint8_t> LoadWeights(int rank, int world, const std::vector<uint8_t> &payload, bool moe = false) {
        if (controlOnly) {
            throw std::runtime_error("Qwen3 weights require CUDA");
        }
#ifdef WEAVEINFER_PROCESS_TP_CUDA
        if (weights) {
            throw std::runtime_error("Qwen3 weights already loaded; unload first");
        }
        if (payload.size() <= 16) {
            throw std::runtime_error("invalid Qwen3 load payload");
        }
        std::string directory(payload.begin() + 16, payload.end());
        if (directory.find('\0') != std::string::npos) {
            throw std::runtime_error("invalid Qwen3 path");
        }
        if (moe && customAllReduce) {
            throw std::runtime_error("MoE execution requires NCCL");
        }
        if (batchInvariant && !moe)
            throw std::runtime_error("batch-invariant currently supports Qwen2 MoE only");
        // 同一个旧加载指令也能解析出 Qwen2 MoE TP，必须根据已校验的分片计划分流。
        using namespace weaveinfer::distributed;
        auto loader = std::make_shared<Qwen3ShardLoader>(directory, rank, world,
            moe ? ShardModel::Qwen2Moe : ShardModel::DenseQwen3);
        if (loader->Plan().model == ShardModel::DenseQwen3) {
            int device = -1;
            CheckCuda(cudaGetDevice(&device));
            ExecutorRegistry registry;
            RegisterQwen3Dense(registry, {weights, layerExecutor, stream, comm, *allReduce, hierarchicalCache.get(),
                                           Get64(payload, 0), Get64(payload, 8)}, directory, std::move(loader));
            LoadParams params{directory, "qwen3", {device, uint32_t(rank), uint32_t(world)}, {},
                              {"float16", uint32_t(weaveinfer::GetPageLen()), cudaGraph, prefixCache}, {"text"}};
            params.options.contextLimit = legacyContext;
            dense = std::make_unique<Qwen3Compat>(registry, params);
        } else {
            weights = std::make_unique<Qwen3DeviceWeights>(*loader, stream, Get64(payload, 0), Get64(payload, 8),
                                                            weaveinfer::GetPageLen(), weaveinfer::GetMaxTokens(), legacyContext);
        }

        std::vector<uint8_t> result;
        Put32(result, weights->TensorCount());
        Put64(result, weights->DeviceBytes());
        Put64(result, weights->SourceBytesRead());
        if (moe || weights->Paging()) {
            layerExecutor = std::make_unique<weaveinfer::distributed::Qwen3LayerExecutor>(
                *weights, stream, comm, *allReduce, cudaGraph, prefixCache, batchInvariant, hierarchicalCache.get());
        }
        if (reportCompatFeatures && !moe) {
            FeatureSet enabled;
            if (dense) {
                enabled = dense->Features();
            } else {
                // 旧加载入口也可能命中 Qwen2 MoE 的普通 TP 分片。它不持有稠密执行器。
                if (cudaGraph && weights->Offloaded())
                    throw std::runtime_error("CPU weight offload requires Eager execution");
                enabled = {"text", "single_request", "host_logits", "moe"};
                if (cudaGraph) enabled.emplace_back("legacy_decode_graph");
                if (prefixCache) enabled.emplace_back("prefix_cache");
            }

            const auto &plan = weights->Plan();
            if (plan.vocabSize <= 250000) {
                int device = -1;
                CheckCuda(cudaGetDevice(&device));
                const auto count = uint32_t(plan.vocabCount);
                sampler = std::make_unique<CompatSampling>(ParallelConfig{device, uint32_t(rank), uint32_t(world)}, comm,
                    VocabularyShard{uint32_t(plan.vocabSize), uint32_t(plan.vocabBegin), count, count},
                    uint32_t(weaveinfer::GetPageLen()));
                if (!dense) enabled.emplace_back("request_identity");
                enabled.emplace_back("gpu_sampling");
                enabled.emplace_back("random_sampling");
            }
            PutModelFeatures(result, enabled);
        }
        if (batchInvariant) {
            Put32(result, 1);
            for (auto value : weaveinfer::distributed::MoeBatchInvariantConfig()) Put32(result, value);
        }
        if (reportCompatFeatures && moe) {
            const auto &plan = weights->Plan();
            if (!plan.vocabSize || plan.vocabSize > (kMaxPayload - 20) / 4 || plan.vocabBegin ||
                plan.vocabCount != plan.vocabSize)
                throw std::runtime_error("MoE sampling requires full local vocabulary");
            if (plan.vocabSize <= 250000) {
                int device = -1;
                CheckCuda(cudaGetDevice(&device));
                moeSampler = std::make_unique<MoeRoundSampling>(device, uint32_t(plan.vocabSize));
                layerExecutor->ReserveMoeSampling(moeSampler->Bytes());
            }
            Put32(result, kMoeRoundDeviceV2);
            Put32(result, uint32_t(plan.vocabSize));
        }
        return result;
#else
        throw std::runtime_error("worker built without CUDA");
#endif
    }

    /**
     * 仅目标 rank 在 worker 执行 stream 上读回 GPU 权重，其他 rank 返回空响应。
     * @param rank 当前 rank。
     * @param world 组大小，用于验证目标 rank。
     * @param payload 目标 rank、张量序号、字节偏移及读取长度。
     * @return GPU 读回的 FP16 字节；未加载、越界或 CUDA 错误抛异常。
     */
    std::vector<uint8_t> ReadWeights(int rank, int world, const std::vector<uint8_t> &payload) {
        if (controlOnly || payload.size() != 20 || Get32(payload, 0) >= uint32_t(world)) {
            throw std::runtime_error("invalid Qwen3 read payload/state");
        }
#ifdef WEAVEINFER_PROCESS_TP_CUDA
        if (!weights) {
            throw std::runtime_error("Qwen3 weights not loaded");
        }
        if (Get32(payload, 0) != uint32_t(rank)) {
            return {};
        }
        return weights->Read(Get32(payload, 4), Get64(payload, 8), Get32(payload, 16));
#else
        throw std::runtime_error("worker built without CUDA");
#endif
    }

    /** 同步并卸载可选权重，重复调用无副作用；CUDA 失败交由主循环退出回收。 */
    void UnloadWeights() {
        if (controlOnly) {
            throw std::runtime_error("Qwen3 weights require CUDA");
        }
#ifdef WEAVEINFER_PROCESS_TP_CUDA
        if ((sampler && sampler->Active()) || (moeSampler && moeSampler->Active()))
            throw std::runtime_error("unreleased sampling request");
        if (dense) {
            dense->Unload();
            dense.reset();
            pdRequest = false;
        } else {
            if (layerExecutor) {
                layerExecutor->Clear();
                layerExecutor.reset();
            }
            if (weights) {
                weights->Clear();
                weights.reset();
            }
        }
        if (moeSampler) {
            moeSampler->Close();
            moeSampler.reset();
        }
        if (sampler) {
            sampler->Close();
            sampler.reset();
        }
#endif
    }

    /**
     * 解码整轮 MoE 输入，仅把本 rank 激活送入执行器；空闲 rank 仍参加 NCCL。
     * @param rank 当前 Attention/EP rank。
     * @param world 同一通信组的 rank 数。
     * @param payload 五个头字段及逐 rank 的 Token 数、位置和 FP32 激活。
     * @return 有界中间量与实际通信计数；协议或计算失败退出 worker。
     */
    std::vector<uint8_t> ForwardMoe(int rank, int world, const std::vector<uint8_t> &payload) {
        if (cudaGraph || prefixCache) {
            throw std::runtime_error("MoE single-layer diagnostic requires Eager without prefix cache");
        }
        if (controlOnly || payload.size() < 20 || Get32(payload, 12) != uint32_t(world) ||
            !Get32(payload, 16) || Get32(payload, 16) > INT_MAX) {
            throw std::runtime_error("invalid MoE layer payload/state");
        }
#ifdef WEAVEINFER_PROCESS_TP_CUDA
        if (!weights || weights->Plan().model != weaveinfer::distributed::ShardModel::Qwen2Moe) {
            throw std::runtime_error("MoE weights not loaded");
        }
        uint32_t hidden = Get32(payload, 4), capacity = 1, tokens = 0, position = 0;
        if (hidden != weights->Plan().hiddenSize) throw std::runtime_error("invalid MoE hidden size");
        std::vector<float> input;
        size_t offset = 20;
        for (int peer = 0; peer < world; ++peer) {
            uint32_t count = Get32(payload, offset), begin = Get32(payload, offset + 4);
            offset += 8;
            uint64_t elements = uint64_t(count) * hidden;
            if (count > weaveinfer::distributed::kMaxProcessPositions || begin > 1048576 || elements > (payload.size() - offset) / 4) {
                throw std::runtime_error("invalid MoE rank input");
            }
            capacity = std::max(capacity, count);
            if (peer == rank) {
                tokens = count;
                position = begin;
                for (uint64_t i = 0; i < elements; ++i) {
                    uint32_t bits = Get32(payload, offset + i * 4);
                    float value;
                    memcpy(&value, &bits, sizeof(bits));
                    input.push_back(value);
                }
            }
            offset += elements * 4;
        }
        if (offset != payload.size()) throw std::runtime_error("trailing MoE payload");
        if (!layerExecutor) {
            layerExecutor = std::make_unique<weaveinfer::distributed::Qwen3LayerExecutor>(
                *weights, stream, comm, *allReduce, false, false, batchInvariant);
        }
        auto output = layerExecutor->ForwardMoe(Get32(payload, 0), tokens, capacity, position,
            static_cast<weaveinfer::distributed::Qwen3LayerStage>(Get32(payload, 8)), input);
        std::vector<uint8_t> result;
        Put32(result, output.allGatherCalls);
        Put32(result, output.reduceScatterCalls);
        Put32(result, output.indexedDecode);
        for (const auto *values : {&output.output, &output.routerLogits, &output.routingWeights,
                                   &output.routedOutput, &output.sharedOutput}) {
            Put32(result, values->size());
            for (float value : *values) {
                uint32_t bits;
                memcpy(&bits, &value, sizeof(bits));
                Put32(result, bits);
            }
        }
        for (const auto *values : {&output.selectedExperts, &output.expertTokens}) {
            Put32(result, values->size());
            for (uint32_t value : *values) Put32(result, value);
        }
        return result;
#else
        throw std::runtime_error("worker built without CUDA");
#endif
    }

    /**
     * 解码整组联合操作，每个 worker 只执行本 rank 请求但共同参加专家通信。
     * @param rank 当前 Attention/EP rank。
     * @param world 共同通信组大小。
     * @param payload 轮次头及逐 rank 的动作、容量、位置和 Token ID。
     * @return 本卡的设备采样结果或兼容路径分数，空闲时无结果，失败终止 Worker。
     */
    std::vector<uint8_t> StepMoe(int rank, int world, const std::vector<uint8_t> &payload) {
        if (controlOnly || payload.size() < 12 || Get32(payload, 0) != uint32_t(world) ||
            !Get32(payload, 8) || Get32(payload, 8) > INT_MAX) {
            throw std::runtime_error("invalid joint MoE payload");
        }
#ifdef WEAVEINFER_PROCESS_TP_CUDA
        using namespace weaveinfer::distributed;
        if (!weights || weights->Plan().model != ShardModel::Qwen2Moe) throw std::runtime_error("MoE weights not loaded");
        const auto flags = Get32(payload, 4);
        const bool graph = flags & 1u;
        const bool withState = flags & kMoeWithState;
        if ((flags & ~(1u | kMoeWithState)) || (withState && !reportCompatFeatures))
            throw std::runtime_error("unsupported joint MoE flags");
        QwenMoeStep local;
        size_t offset = 12;
        for (int peer = 0; peer < world; ++peer) {
            QwenMoeStep step;
            const uint32_t action = Get32(payload, offset);
            step.action = static_cast<QwenMoeAction>(action & ~(kMoeStepUuid | kMoeStepSample));
            step.capacity = Get32(payload, offset + 4);
            step.positionBegin = Get32(payload, offset + 8);
            const uint32_t count = Get32(payload, offset + 12);
            offset += 16;
            if (uint32_t(step.action) > 5 || count > weaveinfer::distributed::kMaxProcessPositions || offset > payload.size() ||
                count > (payload.size() - offset)/4 || (graph && step.action == QwenMoeAction::Begin)) {
                throw std::runtime_error("invalid joint MoE rank payload");
            }
            for (uint32_t i = 0; i < count; ++i, offset += 4) step.tokenIds.push_back(Get32(payload, offset));
            step.transferKey = Get64(payload, offset);
            const auto pathLength = Get32(payload, offset + 8);
            offset += 12;
            if (pathLength > 107 || offset > payload.size() || pathLength > payload.size() - offset)
                throw std::runtime_error("invalid prepared MoE notification path");
            step.notifyPath.assign(payload.begin() + offset, payload.begin() + offset + pathLength);
            offset += pathLength;
            if (action & kMoeStepUuid) {
                if (payload.size() - offset < step.uuid.size()) throw std::runtime_error("truncated MoE UUID");
                std::copy_n(payload.begin() + offset, step.uuid.size(), step.uuid.begin());
                offset += step.uuid.size();
                CheckMoeIdentityField(step);
            }
            if (action & kMoeStepSample) ReadMoeSampling(payload, offset, step);
            ValidateMoeStep(step, graph);
            if (peer == rank) local = std::move(step);
        }
        if (offset != payload.size()) throw std::runtime_error("trailing joint MoE payload");
        if (!layerExecutor) layerExecutor = std::make_unique<Qwen3LayerExecutor>(
            *weights, stream, comm, *allReduce, cudaGraph, prefixCache, batchInvariant, hierarchicalCache.get());
        QwenMoeResult result;
        if (local.sampleStep) {
            if (!moeSampler) throw std::runtime_error("MoE sampler not negotiated");
            result = moeSampler->Execute(local, *layerExecutor, graph);
            layerExecutor->CheckScoreRelease();
        } else {
            if (moeSampler && moeSampler->Active() && local.action != QwenMoeAction::End)
                throw std::runtime_error("unexpected change of MoE sampling mode");
            result.logits = layerExecutor->StepMoe(local, graph);
            if (local.action == QwenMoeAction::End && moeSampler) moeSampler->End();
        }
        auto row = EncodeMoeResult(local, result);
        // 只读快照与当前动作在同一个 Worker 线程完成，收尾行也报告释放后的真实占用。
        if (withState) AppendMoeState(row, RequestState(false, false, -1, false, {}));
        return row;
#else
        throw std::runtime_error("worker built without CUDA");
#endif
    }

    /**
     * 解码有界单层任务并复用当前权重、stream 和 NCCL 通信组执行。
     * @param payload 六个 uint32 头字段及行主序 FP32 激活，禁止传递进程指针。
     * @return 同形状 FP32 输出字节；失败终止 worker，不能复用部分状态。
     */
    std::vector<uint8_t> ForwardLayer(const std::vector<uint8_t> &payload) {
        if (controlOnly || payload.size() < 24 || (payload.size() - 24) % 4 ||
            !Get32(payload, 20) || Get32(payload, 20) > INT_MAX) {
            throw std::runtime_error("invalid Qwen3 layer payload/state");
        }
#ifdef WEAVEINFER_PROCESS_TP_CUDA
        if (!weights) {
            throw std::runtime_error("Qwen3 weights not loaded");
        }
        std::vector<float> input((payload.size() - 24) / 4);
        for (size_t i = 0; i < input.size(); ++i) {
            uint32_t bits = Get32(payload, 24 + i * 4);
            memcpy(&input[i], &bits, sizeof(bits));
        }
        if (!layerExecutor) {
            layerExecutor = std::make_unique<weaveinfer::distributed::Qwen3LayerExecutor>(*weights, stream, comm, *allReduce, cudaGraph, prefixCache, batchInvariant, hierarchicalCache.get());
        }
        auto output = layerExecutor->Forward(Get32(payload, 0), Get32(payload, 4), Get32(payload, 8),
            Get32(payload, 12), static_cast<weaveinfer::distributed::Qwen3LayerStage>(Get32(payload, 16)), input);
        std::vector<uint8_t> result;
        for (float value : output) {
            uint32_t bits;
            memcpy(&bits, &value, sizeof(bits));
            Put32(result, bits);
        }
        return result;
#else
        throw std::runtime_error("worker built without CUDA");
#endif
    }

#ifdef WEAVEINFER_PROCESS_TP_CUDA
    /**
     * 从普通 TP 的设备采样帧派发模型计算，模型仅产生分片，公共模块负责汇总和选取。
     * @param payload 已识别的设备采样计划。
     * @param begin 是否含首批输入及固定参数。
     * @param cancelled 仅回载阶段受理的取消探针。
     * @return 单行公共回执，成功后已释放分片引用，图可以在下一步复用。
     */
    std::vector<uint8_t> SamplePlan(const std::vector<uint8_t> &payload, bool begin,
                                    const std::function<bool()> &cancelled) {
        using namespace weaveinfer::distributed;
        if (!sampler || !weights || pdRequest) throw std::runtime_error("device sampling not enabled");
        auto reply = sampler->Execute(payload, begin, [&](ExecutorCommand &plan, const float *slot,
                                                          std::optional<uint32_t> token) -> LogitsView {
            if (dense) return dense->ExecuteDevice(plan, slot, token, cancelled);

            // Qwen2 MoE 普通 TP 使用原模型专有前向，不复用稠密请求上下文。
            const auto &shard = weights->Plan();
            if (shard.model != ShardModel::Qwen2MoeTP) throw std::runtime_error("invalid TP sampling model");
            if (!layerExecutor) {
                layerExecutor = std::make_unique<Qwen3LayerExecutor>(
                    *weights, stream, comm, *allReduce, cudaGraph, prefixCache, batchInvariant, hierarchicalCache.get());
            }
            std::shared_ptr<const void> scores;
            if (begin) {
                layerExecutor->PrepareRequest(std::move(plan.prompt), plan.capacity, 0, cancelled);
                layerExecutor->ExecutePrefill(&scores, true);
            } else {
                if (!slot || !token) throw std::runtime_error("missing MoE decode slot");
                layerExecutor->Decode(*token, &scores, slot);
            }

            const auto state = layerExecutor->RequestInfo();
            if (!state.active || state.tokens != plan.start + plan.count)
                throw std::runtime_error("invalid MoE compatibility progress");
            const auto count = uint32_t(shard.vocabCount);
            DeviceBuffer output{std::move(scores), count * sizeof(float), {}};
            return LogitsView{std::move(output), count, uint32_t(shard.vocabBegin), count, {{plan.key, plan.step}}};
        });
        layerExecutor->CheckScoreRelease();
        return reply;
    }
#endif

    /**
     * 解码无状态 Prefill、请求初始化或单 token Decode，按加载能力返回设备采样或原始分片。
     * @param payload 稠密请求计划或旧位置/Token 帧，第二项固定为回载超时毫秒数。
     * @param kind PrefillQwen3、BeginQwen3Request 或 DecodeQwen3。
     * @param session 当前进程组会话，用于建立兼容请求键。
     * @param sequence 已验证的当前指令序号，仅 Begin 和无状态诊断用于建立请求键。
     * @param cancelled 仅可取消的 Begin 提供，借用本次控制事务的收帧回调。
     * @return 设备采样为公共计算回执，原协议为三项词表元数据及 FP32 logits。失败终止整组。
     */
    std::vector<uint8_t> Prefill(const std::vector<uint8_t> &payload, Kind kind, uint64_t session, uint64_t sequence,
                                 const std::function<bool()> &cancelled = {}) {
        const bool decode = kind == Kind::DecodeQwen3, begin = kind == Kind::BeginQwen3Request;
        const size_t header = begin ? 12 : 8;
#ifdef WEAVEINFER_PROCESS_TP_CUDA
        if ((begin || decode) && payload.size() >= 8 && Get32(payload, 0) == kCompatGpuPlan)
            return SamplePlan(payload, begin, cancelled);
        if (sampler && sampler->Active() && (begin || decode))
            throw std::runtime_error("host input during device sampling");
        const bool planned = (begin || decode) && payload.size() >= 8 && Get32(payload, 0) == kQwen3RequestPlan;
        if (planned && (!reportCompatFeatures || !dense || pdRequest))
            throw std::runtime_error("unexpected Qwen3 request plan");
#else
        const bool planned = false;
#endif
        const bool valid = planned || (decode ? payload.size() == 8 :
            (payload.size() >= header + 4 && payload.size() <= header + weaveinfer::distributed::kQwen3MaxPromptTokens * 4 && (payload.size() - header) % 4 == 0));
        if (controlOnly || !valid || !Get32(payload, 4) || Get32(payload, 4) > INT_MAX) {
            throw std::runtime_error("invalid Qwen3 prefill payload/state");
        }
#ifdef WEAVEINFER_PROCESS_TP_CUDA
        if (!weights) {
            throw std::runtime_error("Qwen3 weights not loaded");
        }
        std::vector<uint32_t> ids;
        if (!planned) {
            for (size_t offset = header; offset < payload.size(); offset += 4) {
                ids.push_back(Get32(payload, offset));
            }
        }

        std::vector<float> logits;
        if (planned) {
            logits = dense->ExecutePlan(payload, begin, cancelled);
        } else if (dense && begin) {
            logits = dense->Begin(dense->Key(session, sequence), std::move(ids), Get32(payload, 8),
                                  Get32(payload, 0), cancelled);
        } else if (dense && kind == Kind::PrefillQwen3) {
            logits = dense->Prefill(dense->Key(session, sequence), std::move(ids), Get32(payload, 0));
        } else if (dense && decode && !pdRequest) {
            logits = dense->Decode(Get32(payload, 0));
        } else {
            // PD 接收端用交接键建上下文，MoE 保持原专用路径。
            if (!layerExecutor) {
                layerExecutor = std::make_unique<weaveinfer::distributed::Qwen3LayerExecutor>(
                    *weights, stream, comm, *allReduce, cudaGraph, prefixCache, batchInvariant, hierarchicalCache.get());
            }
            if (decode) {
                logits = layerExecutor->Decode(Get32(payload, 0));
            } else if (begin) {
                layerExecutor->PrepareRequest(std::move(ids), Get32(payload, 8), Get32(payload, 0), cancelled);
                logits = layerExecutor->ExecutePrefill();
            } else {
                logits = layerExecutor->Prefill(ids, Get32(payload, 0));
            }
        }

        if (dense) layerExecutor->CheckScoreRelease();
        std::vector<uint8_t> result;
        Put64(result, weights->Plan().vocabBegin);
        Put64(result, logits.size());
        Put64(result, weights->Plan().vocabSize);
        for (float value : logits) {
            uint32_t bits;
            memcpy(&bits, &value, sizeof(bits));
            Put32(result, bits);
        }
        return result;
#else
        throw std::runtime_error("worker built without CUDA");
#endif
    }

    /** 执行服务已授权的 PD 存储调用；与 TP/EP 的计算消息保持明确的命令边界。 */
    std::vector<uint8_t> PDStorage(const std::vector<uint8_t> &payload) {
        auto command = DecodePD(payload);
#ifdef WEAVEINFER_PROCESS_TP_CUDA
        if (sampler && sampler->Active()) throw std::runtime_error("PD storage during device sampling");
        if (!weights || controlOnly) throw std::runtime_error("PD storage requires loaded CUDA workers");
        if (command.targetRank < -1 || command.targetRank >= weights->Plan().worldSize)
            throw std::runtime_error("invalid PD target rank");
        if (command.targetRank >= 0 && command.targetRank != weights->Plan().rank) return EncodePDRegions({});
        if (!layerExecutor) layerExecutor = std::make_unique<weaveinfer::distributed::Qwen3LayerExecutor>(
            *weights, stream, comm, *allReduce, cudaGraph, prefixCache, batchInvariant, hierarchicalCache.get());
        auto regions = layerExecutor->PDStorage(command);
        if (dense && command.action == weaveinfer::distributed::PDAction::Prepare && !regions.empty())
            pdRequest = true;
        return EncodePDRegions(regions);
#else
        throw std::runtime_error("PD storage requires CUDA");
#endif
    }

    /** Prefill 的逐层控制通知使用独立本地数据报；KV 仍通过 CUDA IPC 传输。 */
    void PDPrefill(const std::vector<uint8_t> &payload) {
        if (payload.size() < 16) throw std::runtime_error("invalid PD Prefill header");
        auto key = Get64(payload, 0);
        auto length = Get32(payload, 8), count = Get32(payload, 12);
        if (!key || !length || length > 107 || !count || count > weaveinfer::distributed::kQwen3MaxPromptTokens ||
            payload.size() != 16ULL + length + 4ULL * count)
            throw std::runtime_error("invalid PD Prefill payload");
        std::string path(payload.begin() + 16, payload.begin() + 16 + length);
        if (path.find('\0') != std::string::npos) throw std::runtime_error("invalid PD notification path");
        std::vector<uint32_t> tokens;
        for (size_t i = 0; i < count; ++i) tokens.push_back(Get32(payload, 16 + length + 4 * i));
#ifdef WEAVEINFER_PROCESS_TP_CUDA
        if (!layerExecutor || controlOnly) throw std::runtime_error("PD Prefill requires prepared executor");
        layerExecutor->PDPrefill(tokens, key, path);
#else
        throw std::runtime_error("PD Prefill requires CUDA");
#endif
    }

    /** 只查询真实页池CPU计数；未建立执行器时返回0，不为统计提前分配GPU资源。 */
    std::vector<uint8_t> KVUsage() {
        if (controlOnly) throw std::runtime_error("KV pressure requires CUDA");
#ifdef WEAVEINFER_PROCESS_TP_CUDA
        auto info = dense ? dense->Usage(bool(layerExecutor)) :
            (layerExecutor ? layerExecutor->KVUsage() : weaveinfer::distributed::Qwen3KVUsage{});
        std::vector<uint8_t> result;
        Put32(result, info.totalPages);
        Put32(result, info.freePages);
        return result;
#else
        throw std::runtime_error("worker was built without CUDA");
#endif
    }

    /** 查询或同步释放唯一请求 KV；未加载模型也返回全零状态，禁止 control-only。 */
    std::vector<uint8_t> RequestState(bool end, bool clearPrefix, int clearLayer, bool preparePrefix,
                                      const std::vector<uint8_t> &payload) {
        if (controlOnly) {
            throw std::runtime_error("Qwen3 request requires CUDA");
        }
#ifdef WEAVEINFER_PROCESS_TP_CUDA
        if ((clearPrefix || preparePrefix) && prefixCache && weights && !layerExecutor) {
            layerExecutor = std::make_unique<weaveinfer::distributed::Qwen3LayerExecutor>(
                *weights, stream, comm, *allReduce, cudaGraph, prefixCache, batchInvariant, hierarchicalCache.get());
        }
        if (end) {
            // 稠密主机帧也有身份，按活动请求的实际协议收尾。无活动请求时由各自持有者核对重复确认。
            if (sampler && (sampler->Active() || (!dense && !payload.empty()))) {
                if (pdRequest || (!sampler->Active() && layerExecutor && layerExecutor->RequestInfo().active))
                    throw std::runtime_error("stale device sampling finish");
                sampler->End(payload, [&] {
                    if (dense) dense->End(payload);
                    else layerExecutor->EndRequest();
                });
            } else {
                if (!payload.empty() && (!reportCompatFeatures || !dense || pdRequest))
                    throw std::runtime_error("unexpected Qwen3 finish identity");
                if (dense && !pdRequest) dense->End(payload);
                else if (layerExecutor) layerExecutor->EndRequest();
            }
            if (moeSampler) moeSampler->End();
            pdRequest = false;
        }
        if (clearPrefix) {
            if (dense) dense->Clear(clearLayer);
            else if (layerExecutor) layerExecutor->ClearPrefixCache(clearLayer);
        }

        // 公共状态负责进度，原生诊断补齐旧报文中的图、页池、前缀目录及归约统计。
        auto info = layerExecutor ? layerExecutor->RequestInfo() : weaveinfer::distributed::Qwen3RequestInfo{};
        if (dense && !pdRequest) {
            auto progress = dense->Query();
            if (bool(progress) != info.active || (progress && progress->tokens != info.tokens))
                throw std::runtime_error("Qwen3 execution state disagrees with KV progress");
        }
        if (!layerExecutor) info.graph.enabled = cudaGraph;
        if (!layerExecutor) info.prefix.enabled = prefixCache;
        std::vector<uint8_t> result;
        Put32(result, info.active);
        Put32(result, info.tokens);
        Put32(result, info.capacity);
        Put32(result, info.positionBegin);
        Put64(result, info.deviceBytes);
        Put32(result, info.graph.enabled);
        Put32(result, info.graph.active);
        Put64(result, info.graph.captures);
        Put64(result, info.graph.replays);
        Put64(result, info.graph.warmups);
        Put64(result, info.graph.eagerDecodes);
        Put64(result, info.graph.workspaceBytes);
        auto ar = allReduce->Info();
        Put32(result, ar.enabled);
        Put32(result, ar.active);
        Put64(result, ar.customCalls);
        Put64(result, ar.ncclCalls);
        Put64(result, ar.workspaceBytes);
        Put32(result, info.prefix.enabled);
        Put32(result, info.prefix.entries);
        Put64(result, info.prefix.deviceBytes);
        Put64(result, info.prefix.lookups);
        Put64(result, info.prefix.hits);
        Put64(result, info.prefix.reusedTokens);
        Put64(result, info.prefix.lastReusedTokens);
        Put64(result, info.prefix.lastComputedTokens);
        Put64(result, info.prefix.evictions);
        Put64(result, info.prefix.clears);
        Put32(result, info.prefix.directoryVersion); // v2为FT分页缓存。
        Put32(result, info.prefix.snapshots.size());
        for (const auto &snapshot : info.prefix.snapshots) {
            Put32(result, snapshot.first);
            Put32(result, snapshot.second.size());
            for (auto token : snapshot.second) Put32(result, token);
        }
        Put64(result, info.reservedKVBytes);
        if (info.prefix.directoryVersion == 2) {
            Put32(result, info.prefix.pageLen); Put32(result, info.prefix.maxPages);
            Put64(result, info.prefix.poolBytes); Put64(result, info.prefix.activePages); Put64(result, info.prefix.cachedPages);
            Put32(result, info.prefix.backend.size());
            result.insert(result.end(), info.prefix.backend.begin(), info.prefix.backend.end());
            if (weights->Plan().model == weaveinfer::distributed::ShardModel::Qwen2Moe) {
                Put32(result, info.freePages);
                Put32(result, info.contextLimit);
            }
        }
        if (batchInvariant) Put64(result, info.expertGemmSubmissions);
        return result;
#else
        throw std::runtime_error("worker built without CUDA");
#endif
    }

    void CheckHealth() {
#ifdef WEAVEINFER_PROCESS_TP_CUDA
        if (!controlOnly) {
            // 心跳和既有检查点只探测本卡，不阻塞在途工作。其他错误禁止再报告就绪。
            const auto status = cudaStreamQuery(stream);
            if (status != cudaErrorNotReady) weaveinfer::distributed::RequireWorkerCuda(status, "CUDA worker stream");
            weaveinfer::distributed::ConfirmWorkerCollective(comm);
        }
#endif
    }
};

/**
 * 独立监控父进程，设备调用阻塞时仍能发现父进程退出。
 * @param parentPid 启动时核对过的直接父进程 PID。
 * @param rank 正式组内编号，独立检查设备时为 -1。
 * @param fd 父进程控制通道，独立检查传 -1，仅按超时检查父进程。
 */
void WatchParent(pid_t parentPid, int rank, int fd) {
    // 不用 PR_SET_PDEATHSIG：它跟随创建线程退出，可能误杀仍有效的进程组。
    // 独立监控可在主线程阻塞于 CUDA/NCCL 时响应父进程死亡或控制连接关闭。
    std::thread([parentPid, rank, fd]() {
        while (true) {
            pollfd item{fd, POLLRDHUP, 0};
            int result = poll(&item, 1, 250);
            pid_t observedParent = getppid();
            if (observedParent != parentPid ||
                (result > 0 && (item.revents & (POLLRDHUP | POLLHUP | POLLERR | POLLNVAL)))) {
                // 单次短写避免多 worker 日志交错；不依赖可能被主线程占用的 iostream 锁。
                char message[256];
                int length = snprintf(message, sizeof(message),
                    "weaveinfer_tp_worker: rank=%d pid=%d parent_watch exit_code=1 expected_parent=%d "
                    "observed_parent=%d poll_revents=0x%x\n", rank, int(getpid()), int(parentPid),
                    int(observedParent), static_cast<unsigned>(item.revents));
                if (length > 0) {
                    (void)write(STDERR_FILENO, message, std::min<size_t>(length, sizeof(message) - 1));
                }
                _exit(1);
            }
        }
    }).detach();
}

uint64_t ParseUnsigned(const std::string &text) {
    if (text.empty() || text.find_first_not_of("0123456789") != std::string::npos) {
        throw std::runtime_error("worker expects unsigned decimal arguments");
    }
    return std::stoull(text);
}
} // namespace

int main(int argc, char **argv) {
    uint64_t session = 0;
    uint64_t sequence = 0;
    int rank = -1;
    uint32_t command = 0;
    const char *phase = "arguments";
    bool canReport = false;
    PendingReply previous;
    // 故障隔离走 _exit，未完成的模型句柄和本卡资源不能在异常报告前因栈展开而释放。
    DeviceRuntime runtime{};
#ifdef WEAVEINFER_PROCESS_TP_CUDA
    std::optional<weaveinfer::distributed::ExecutorWorker> executor;
    std::optional<weaveinfer::distributed::WorkerSumTrace> sums;
    std::optional<weaveinfer::distributed::ExecutorOrigin> execution;
#endif
    try {
        std::map<std::string, uint64_t> args;
        std::string modelType, modelDir;
        for (int i = 1; i < argc; i += 2) {
            if (i + 1 >= argc) throw std::runtime_error("missing worker argument value");
            const std::string key = argv[i];
            if (key == "--startup-model-type" || key == "--startup-model-dir") {
                auto &value = key == "--startup-model-type" ? modelType : modelDir;
                if (!value.empty() || !argv[i + 1][0]) throw std::runtime_error("invalid worker startup argument");
                value = argv[i + 1];
                continue;
            }
            if (!args.emplace(key, ParseUnsigned(argv[i + 1])).second) {
                throw std::runtime_error("invalid/duplicate worker arguments");
            }
        }
        // 协调进程本身已退出时，服务以同一 Worker 程序直接核对原设备。
        if (argc == 9 && args.count("--check-device-low")) {
            phase = "rebuild_device_check";
            const pid_t parent = getppid();
            if (parent <= 0 || uint64_t(parent) != args.at("--parent-pid") || args.at("--device") > INT_MAX ||
                !args.count("--check-device-high")) throw std::runtime_error("invalid standalone device check");
#ifdef WEAVEINFER_PROCESS_TP_CUDA
            WatchParent(parent, -1, -1);
            CheckRebuildDevice(int(args.at("--device")), args.at("--check-device-low"), args.at("--check-device-high"));
            const char ready[] = "WEAVEINFER_DEVICE_READY\n";
            _exit(write(STDOUT_FILENO, ready, sizeof(ready) - 1) == sizeof(ready) - 1 ? 0 : 1);
#else
            throw std::runtime_error("CUDA required for rebuild device check");
#endif
        }
        if (args.size() != 10 + args.count("--max-context-length") + args.count("--page-size") + args.count("--tokens") + args.count("--batch-invariant") +
                           args.count("--report-device-memory") + args.count("--report-compat-features") +
                           args.count("--cuda-graph-padding") + args.count("--check-device-low") +
                           args.count("--check-device-high") +
                           args.count("--executor-ep") + args.count("--audit-tp-sampling") + args.count("--sampling-benchmark") ||
            args.at("--control-fd") != uint64_t(kWorkerFd) ||
            (args.count("--cuda-graph-padding") && (!args.at("--cuda-graph") || args.at("--cuda-graph-padding") > 1)) ||
            (args.count("--report-compat-features") && (args.at("--report-compat-features") != 1 ||
                args.at("--control-only") || !modelType.empty())) ||
            (args.count("--report-device-memory") && (args.at("--report-device-memory") != 1 || args.at("--control-only"))) ||
            args.at("--world-size") == 0 || args.at("--world-size") > 1024 ||
            args.at("--rank") >= args.at("--world-size") || args.at("--device") > INT_MAX ||
            args.at("--control-only") > 1 || args.at("--cuda-graph") > 1 || args.at("--custom-allreduce") > 1 ||
            args.at("--prefix-cache") > 1 || (args.at("--control-only") && args.at("--prefix-cache")) ||
            (args.at("--custom-allreduce") && (args.at("--world-size") != 2 || args.at("--control-only"))) ||
            (args.at("--control-only") && args.at("--cuda-graph")) || args.at("--parent-pid") == 0 ||
            args.at("--parent-pid") > INT_MAX || args.at("--session") == 0) {
            throw std::runtime_error("invalid worker identity");
        }
        if (modelDir.empty() != modelType.empty() ||
            (!modelDir.empty() && (modelDir.front() != '/' || args.at("--control-only"))))
            throw std::runtime_error("invalid worker startup model");
        if (args.count("--batch-invariant") && (args.at("--batch-invariant") > 1 ||
            (args.at("--batch-invariant") && args.at("--control-only"))))
            throw std::runtime_error("invalid batch-invariant worker mode");
        if (args.count("--executor-ep") && (args.at("--executor-ep") != 1 || args.at("--world-size") < 2 ||
            args.at("--control-only") || args.at("--cuda-graph") || args.at("--custom-allreduce") ||
            args.at("--prefix-cache") || args.count("--batch-invariant") || modelType != "qwen3_5_moe"))
            throw std::runtime_error("invalid expert executor configuration");
        using weaveinfer::distributed::SamplingBenchmark;
        auto benchmark = SamplingBenchmark::Disabled;
        if (args.count("--sampling-benchmark")) {
            const auto mode = args.at("--sampling-benchmark");
            if (args.count("--audit-tp-sampling") || (args.at("--world-size") != 2 && args.at("--world-size") != 4) ||
                (mode != uint32_t(SamplingBenchmark::Cpu) && mode != uint32_t(SamplingBenchmark::Independent)))
                throw std::runtime_error("invalid sampling comparison configuration");
            benchmark = SamplingBenchmark(mode);
        }
        if ((args.count("--audit-tp-sampling") || benchmark != SamplingBenchmark::Disabled) &&
            ((args.count("--audit-tp-sampling") && args.at("--audit-tp-sampling") != 1) ||
            args.at("--world-size") < 2 || args.at("--control-only") || args.at("--cuda-graph") ||
            args.at("--custom-allreduce") || args.at("--prefix-cache") || args.count("--batch-invariant") ||
            args.count("--executor-ep") || modelType != "qwen3_5"))
            throw std::runtime_error("invalid sampling diagnostic configuration");
        session = args.at("--session");
        rank = static_cast<int>(args.at("--rank"));
        pid_t parentPid = static_cast<pid_t>(args.at("--parent-pid"));
        phase = "parent_watch";
        if (getppid() != parentPid) {
            throw std::runtime_error("worker parent is unavailable");
        }
        canReport = true;
        WatchParent(parentPid, rank, kWorkerFd);
        int world = static_cast<int>(args.at("--world-size"));
        int device = static_cast<int>(args.at("--device"));
        runtime.controlOnly = args.at("--control-only") != 0;
        if (args.count("--check-device-low") || args.count("--check-device-high")) {
            phase = "rebuild_device_check";
            if (runtime.controlOnly || !args.count("--check-device-low") || !args.count("--check-device-high"))
                throw std::runtime_error("invalid rebuild device check");
#ifdef WEAVEINFER_PROCESS_TP_CUDA
            CheckRebuildDevice(device, args.at("--check-device-low"), args.at("--check-device-high"));
            _exit(0);
#else
            throw std::runtime_error("CUDA required for rebuild device check");
#endif
        }
        runtime.cudaGraph = args.at("--cuda-graph") != 0;
        runtime.customAllReduce = args.at("--custom-allreduce") != 0;
        if (args.count("--max-context-length")) runtime.legacyContext = args.at("--max-context-length");
        runtime.prefixCache = args.at("--prefix-cache") != 0;
        runtime.reportCompatFeatures = args.count("--report-compat-features") != 0;
        runtime.batchInvariant = args.count("--batch-invariant") && args.at("--batch-invariant") != 0;
#ifdef WEAVEINFER_PROCESS_TP_CUDA
        for (const auto &name : {"--page-size", "--tokens"}) {
            if (args.count(name) && (!args.at(name) || args.at(name) > INT_MAX))
                throw std::runtime_error("invalid paged cache size");
        }
        if (args.count("--page-size")) weaveinfer::SetPageLen(args.at("--page-size"));
        if (args.count("--tokens")) weaveinfer::SetMaxTokens(args.at("--tokens"));
        if (const char *config = std::getenv("WEAVEINFER_WORKER_HICACHE")) {
            phase = "hicache_config";
            runtime.hierarchicalCache = std::make_unique<weaveinfer::hicache::Runtime>(
                weaveinfer::hicache::ParseConfig(config, world));
        }
#endif
        phase = "device_bind";
        runtime.Bind(device);
#ifdef WEAVEINFER_PROCESS_TP_CUDA
        if (const auto *root = std::getenv("WEAVEINFER_WORKER_SUM_TRACE_DIR"); root && *root) {
            if (runtime.controlOnly || runtime.cudaGraph || world < 2)
                throw std::invalid_argument("sum trace requires multi-GPU Eager");
            const auto *mlp = std::getenv("WEAVEINFER_WORKER_MLP_TRACE");
            const auto *norm = std::getenv("WEAVEINFER_WORKER_NORM_TRACE");
            const auto *heads = std::getenv("WEAVEINFER_WORKER_HEAD_TRACE");
            sums.emplace(root, mlp && std::string(mlp) == "1", norm && std::string(norm) == "1",
                         heads && std::string(heads) == "1");
        }
        ControlReplay replay;
        std::optional<DeferredRelease> deferred;
#endif

        phase = "hello";
        std::vector<uint8_t> hello;
        for (uint32_t value : {uint32_t(rank), uint32_t(device), uint32_t(getpid()), uint32_t(!runtime.controlOnly)}) {
            Put32(hello, value);
        }
        int cudaVersion = 0;
        int ncclVersion = 0;
        std::string deviceName = "control-only (no GPU)";
        uint64_t deviceTotal = 0;
        std::vector<uint8_t> deviceUuid(16, 0);
#ifdef WEAVEINFER_PROCESS_TP_CUDA
        if (!runtime.controlOnly) {
            cudaDeviceProp properties;
            CheckCuda(cudaGetDeviceProperties(&properties, device));
            CheckCuda(cudaRuntimeGetVersion(&cudaVersion));
            CheckNccl(ncclGetVersion(&ncclVersion));
            deviceName = properties.name;
            deviceTotal = properties.totalGlobalMem;
            memcpy(deviceUuid.data(), properties.uuid.bytes, deviceUuid.size());
        }
#endif
        Put32(hello, static_cast<uint32_t>(cudaVersion));
        Put32(hello, static_cast<uint32_t>(ncclVersion));
        hello.insert(hello.end(), deviceUuid.begin(), deviceUuid.end());
        if (args.count("--report-device-memory")) {
            Put32(hello, kHelloDeviceMemory);
            Put64(hello, deviceTotal);
        }
        hello.insert(hello.end(), deviceName.begin(), deviceName.end());
        Send(kWorkerFd, {Kind::Hello, session, 0, hello}, Clock::now() + std::chrono::seconds(10));

        bool initialized = false;
        bool idCreated = false;
        // 同一 Begin 最多追加一帧，仅在下一条普通命令前接受相同序号的迟到取消。
        bool acceptCancel = false;
#ifdef WEAVEINFER_PROCESS_TP_CUDA
        std::shared_ptr<weaveinfer::distributed::ExecutorWorker::Startup> startup;
        if (!modelType.empty()) {
            phase = "prepare_weights";
            startup = weaveinfer::distributed::ExecutorWorker::Prepare(
                {modelDir, modelType, {device, uint32_t(rank), uint32_t(world)}});
        }
        std::optional<Message> queued;
        bool allowAhead = false;
        uint32_t aheadCount = 0, revoked = 0;
        const bool traceAdmission = std::getenv("WEAVEINFER_TEST_GREEDY_FIRST_LOAD") != nullptr;
        const auto diagnostics = std::getenv("WEAVEINFER_GENERATION_PROGRESS_TRACE");
        const bool traceAhead = diagnostics && std::string(diagnostics) == "1";
        const bool pressureTarget = traceAhead && ReplyPressureRank(size_t(world)) == size_t(rank);
        const auto traceReply = [&](const char *stage, uint64_t seq) {
            if (!traceAhead) return;
            if (world == 1)
                std::fprintf(stderr, "WEAVEINFER_REPLY %s %llu\n", stage, static_cast<unsigned long long>(seq));
            else if (pressureTarget)
                std::fprintf(stderr, "WEAVEINFER_TP_REPLY %d %s %llu\n", int(rank), stage,
                             static_cast<unsigned long long>(seq));
        };
        const auto lateTarget = traceAhead ? std::getenv("WEAVEINFER_TEST_LATE_REPLY_UUID") : nullptr;
        // 归还可与独立批次同时在途。若归还失败，保留首发指令身份供终止路径编码。
        auto advanceRelease = [&] {
            const auto saved = execution;
            const auto savedPhase = phase;
            phase = "release_progress";
            execution = weaveinfer::distributed::ExecutorOrigin{session, deferred->OriginalSequence(),
                uint32_t(rank), weaveinfer::distributed::ExecutorOp::EndRequest};
            if (auto result = executor->PollRelease()) {
                const auto end = Clock::now() + std::chrono::seconds(10);
                deferred->Finish(replay, *result, [&](const Message &reply) { Send(kWorkerFd, reply, end); });
                deferred.reset();
            }
            execution = saved;
            phase = savedPhase;
            return !deferred;
        };
#endif
        while (true) {
            phase = "receive";
#ifdef WEAVEINFER_PROCESS_TP_CUDA
            execution.reset();
            if (deferred) {
                Message ready{};
                if (!ReceiveDuringRelease(kWorkerFd, ready, advanceRelease)) continue;
                queued.emplace(std::move(ready));
                execution.reset();
            }
            auto message = queued ? std::move(*queued) : Receive(kWorkerFd, Deadline::max());
            queued.reset();
            ExpandUnload(message);
            if (message.kind == Kind::CancelAhead) {
                // 已开始计算的批次仍需完整返回，迟到通知不得撤销后面的同位置请求。
                revoked = ReadRevocation(message, session, sequence, aheadCount, revoked);
                continue;
            }
            const bool ahead = message.kind == Kind::ExecutorCommand && IsAhead(message.payload);
            if (ahead && (!allowAhead || message.sequence != sequence + 1))
                throw std::runtime_error("unexpected continuation sequence");
            allowAhead = false;
            aheadCount = ahead ? Get32(message.payload, 8) : 0;
            revoked = ahead ? Get32(message.payload, 12) : 0;
#else
            auto message = Receive(kWorkerFd, Deadline::max());
#endif
            if (acceptCancel && message.kind == Kind::CancelReload) {
                Validate(message, Kind::CancelReload, session, sequence);
                if (!message.payload.empty()) throw std::runtime_error("invalid late cancellation payload");
                acceptCancel = false;
                continue;
            }
            acceptCancel = message.kind == Kind::BeginCancellable;
            if (acceptCancel) message.kind = Kind::BeginQwen3Request;
            if (message.session != session || message.sequence <= sequence) {
                throw std::runtime_error("worker session/sequence mismatch");
            }
            sequence = message.sequence;
#ifdef WEAVEINFER_PROCESS_TP_CUDA
            if (traceAdmission && message.kind == Kind::Ping)
                std::fprintf(stderr, "WORKER_ADMISSION_PING %d %llu\n", int(rank),
                             static_cast<unsigned long long>(sequence));
#endif
            command = static_cast<uint32_t>(message.kind);
            phase = "execute";
            Kind response;
            std::vector<uint8_t> payload;
            if (message.kind != Kind::Initialize && message.kind != Kind::ExecutorCommand && message.kind != Kind::LoadQwen3 &&
                message.kind != Kind::LoadQwenMoe && message.kind != Kind::ForwardMoeLayer &&
                message.kind != Kind::StepMoe && message.kind != Kind::PDStorage && message.kind != Kind::PDPrefill &&
                message.kind != Kind::ReadWeight && message.kind != Kind::ForwardLayer &&
                message.kind != Kind::PrefillQwen3 && message.kind != Kind::BeginQwen3Request &&
                message.kind != Kind::ClearQwen3Prefix && message.kind != Kind::EndQwen3Request &&
                message.kind != Kind::DecodeQwen3 && message.kind != Kind::AllReduce && !message.payload.empty()) {
                throw std::runtime_error("unexpected worker command payload");
            }
#ifdef WEAVEINFER_PROCESS_TP_CUDA
            const bool retryControl = message.kind == Kind::ExecutorCommand && message.payload.size() >= 4 &&
                                      Get32(message.payload, 0) == kRetryControl;
            if (deferred && retryControl) {
                deferred->Join(message);
                continue;
            }
            if (deferred && message.kind != Kind::ExecutorCommand && message.kind != Kind::Ping)
                throw std::runtime_error("control during pending release");
            if (!retryControl && !deferred) replay.Clear();
            if (executor && executor->Loaded() && message.kind != Kind::ExecutorCommand && message.kind != Kind::Ping &&
                message.kind != Kind::Shutdown)
                throw std::runtime_error("legacy command while generic model loaded");
            if (sums) sums->Begin(message);
#endif
            switch (message.kind) {
#ifdef WEAVEINFER_PROCESS_TP_CUDA
                case Kind::ExecutorCommand: {
                    execution = weaveinfer::distributed::ExecutorOrigin{session, sequence, uint32_t(rank),
                        static_cast<weaveinfer::distributed::ExecutorOp>(Get32(message.payload, retryControl ? 12 : 0))};
                    if (!initialized || runtime.controlOnly || !runtime.comm || runtime.weights ||
                        runtime.customAllReduce || runtime.prefixCache ||
                        runtime.batchInvariant ||
                        std::getenv("WEAVEINFER_WORKER_WEIGHT_OFFLOAD") ||
                        (args.count("--page-size") && args.at("--page-size") != 128))
                        throw std::runtime_error("unsupported executor worker configuration");
                    if (!executor)
                        executor.emplace(weaveinfer::distributed::ParallelConfig{device, uint32_t(rank), uint32_t(world)},
                                         runtime.comm, runtime.hierarchicalCache.get(), std::move(startup),
                                         runtime.cudaGraph, !args.count("--cuda-graph-padding") ||
                                                            args.at("--cuda-graph-padding") != 0,
                                         args.count("--executor-ep") != 0, args.count("--audit-tp-sampling") != 0,
                                         runtime.allReduce.get(), benchmark);
                    if (retryControl) {
                        if (IsReleaseQuery(message))
                            payload = replay.QueryRelease(message, [&](const auto &end) { return executor->QueryRelease(end); });
                        else
                            payload = replay.Dispatch(message, [&](const auto &body) { return executor->Dispatch(body); });
                        response = Kind::ExecutorReply;
                        break;
                    }
                    const weaveinfer::distributed::ContinuationTrace timeline(
                        execution->op == weaveinfer::distributed::ExecutorOp::ExecuteBatch &&
                        Get32(message.payload, 4) != 0);
                    auto prefetch = [&] {
                        if (deferred || queued) return;
                        // 普通批次前向提交后、采样前最多取一条完整计划，不等半帧。
                        allowAhead = true;
                        Message next{};
                        if (!TryReceive(kWorkerFd, next)) return;
                        Validate(next, Kind::ExecutorCommand, session, sequence + 1);
                        if (!IsAhead(next.payload)) throw std::runtime_error("unexpected prefetched command");
                        queued = std::move(next);
                        if (traceAhead && world == 1) std::fprintf(stderr, "WEAVEINFER_AHEAD queued %llu %u\n",
                            static_cast<unsigned long long>(sequence + 1), Get32(queued->payload, 8));
                        if (traceAhead && world > 1) std::fprintf(stderr, "WEAVEINFER_TP_AHEAD %d queued %llu %u\n",
                            int(rank), static_cast<unsigned long long>(sequence + 1), Get32(queued->payload, 8));
                    };
                    auto cancellations = [&] {
                        Message notice{};
                        while (TryReceive(kWorkerFd, notice))
                            revoked = ReadRevocation(notice, session, sequence, aheadCount, revoked);
                        return revoked;
                    };
                    if (execution->op == weaveinfer::distributed::ExecutorOp::BeginRequest ||
                        execution->op == weaveinfer::distributed::ExecutorOp::LoadModel ||
                        execution->op == weaveinfer::distributed::ExecutorOp::ClearCache ||
                        execution->op == weaveinfer::distributed::ExecutorOp::UnloadModel) {
                        try {
                            payload = executor->Dispatch(message.payload);
                            response = Kind::ExecutorReply;
                        } catch (const weaveinfer::distributed::ModelBusy &busy) {
                            auto frame = EncodeModelBusy(busy, *execution);
                            response = frame.kind;
                            payload = std::move(frame.payload);
                        } catch (const weaveinfer::distributed::CacheClearRejected &rejection) {
                            auto frame = EncodeClearRejection(rejection, *execution);
                            response = frame.kind;
                            payload = std::move(frame.payload);
                        } catch (const weaveinfer::distributed::BeginRejected &rejection) {
                            auto frame = EncodeBeginRejection(rejection, *execution);
                            response = frame.kind;
                            payload = std::move(frame.payload);
                        }
                    } else {
                        payload = executor->Dispatch(message.payload, prefetch, cancellations);
                        response = Kind::ExecutorReply;
                    }

                    if (executor->PendingExecution()) {
                        phase = "execution_progress";
                        const bool writingPrevious = previous.Pending();
                        payload = weaveinfer::distributed::sync_worker::DriveExecution(
                            kWorkerFd, previous, [&] { return executor->PollExecution(); }, [&] {
                                if (deferred) advanceRelease();
                                if (allowAhead && !queued) prefetch();
                                // 已提交的行必须完成，迟到撤销只能影响上层采纳，不能修改提交映射。
                                if (ahead) cancellations();
                            });
                        // 续算轮询也可能提前写完首帧。此时如实在 completed 前记录，
                        // 避免漏报排空，也不能将其误算为完成续算后才解除的写端压力。
                        if (writingPrevious && !previous.Pending()) traceReply("drain", sequence - 1);
                    }
                    if (traceAhead && ahead && world == 1)
                        std::fprintf(stderr, "WEAVEINFER_AHEAD completed %llu %u %u\n",
                            static_cast<unsigned long long>(sequence), aheadCount, Get32(payload, 8));
                    if (traceAhead && ahead && world > 1)
                        std::fprintf(stderr, "WEAVEINFER_TP_AHEAD %d completed %llu %u %u\n",
                            int(rank), static_cast<unsigned long long>(sequence), aheadCount, Get32(payload, 8));
                    break;
                }
#endif
                case Kind::PDPrefill:
                    if (!initialized) throw std::runtime_error("PD Prefill before Initialize");
                    runtime.PDPrefill(message.payload);
                    response = Kind::PDPrefillDone;
                    break;
                case Kind::PDStorage:
                    if (!initialized) throw std::runtime_error("PD storage before Initialize");
                    payload = runtime.PDStorage(message.payload);
                    response = Kind::PDStorageResult;
                    break;
                case Kind::StepMoe:
                    if (!initialized) throw std::runtime_error("MoE round before Initialize");
                    payload = runtime.StepMoe(rank, world, message.payload);
                    response = Kind::MoeLogits;
                    break;
                case Kind::QueryQwen3KVUsage:
                    if (!initialized || !message.payload.empty()) throw std::runtime_error("invalid KV pressure query");
                    payload = runtime.KVUsage();
                    response = Kind::Qwen3KVUsageState;
                    break;
                case Kind::EndQwen3Request:
                case Kind::QueryQwen3Request:
                case Kind::ClearQwen3Prefix:
                    if (!initialized) {
                        throw std::runtime_error("Qwen3 request state before Initialize");
                    }
                    {
                        bool clear = message.kind == Kind::ClearQwen3Prefix;
                        int layer = -1;
                        if (message.kind != Kind::EndQwen3Request && !message.payload.empty()) {
                            if (!clear || message.payload.size() != 8) throw std::runtime_error("invalid prefix clear payload");
                            uint32_t target = Get32(message.payload, 0), selected = Get32(message.payload, 4);
                            if (target != UINT32_MAX && target >= uint32_t(world)) throw std::runtime_error("invalid prefix clear rank");
                            if (selected != UINT32_MAX && selected > INT_MAX) throw std::runtime_error("invalid prefix clear layer");
                            clear = target == UINT32_MAX || target == uint32_t(rank);
                            layer = selected == UINT32_MAX ? -1 : int(selected);
                        }
                        payload = runtime.RequestState(message.kind == Kind::EndQwen3Request, clear, layer,
                                                       message.kind == Kind::ClearQwen3Prefix, message.payload);
                    }
                    response = message.kind == Kind::ClearQwen3Prefix ? Kind::Qwen3PrefixCleared :
                        message.kind == Kind::EndQwen3Request ? Kind::Qwen3RequestEnded : Kind::Qwen3RequestState;
                    break;
                case Kind::BeginQwen3Request:
                case Kind::DecodeQwen3:
                case Kind::PrefillQwen3: {
                    if (!initialized) {
                        throw std::runtime_error("PrefillQwen3 before Initialize");
                    }
                    std::function<bool()> cancelled;
                    if (acceptCancel) {
                        const auto deadline = Clock::now() + std::chrono::milliseconds(Get32(message.payload, 4));
                        cancelled = [&, deadline]() {
                            if (!acceptCancel) return true;
                            pollfd item{kWorkerFd, POLLIN, 0};
                            int ready;
                            do { ready = poll(&item, 1, 0); } while (ready < 0 && errno == EINTR);
                            if (ready < 0) throw std::runtime_error("reload cancellation poll failed");
                            if (!ready) return false;
                            auto notice = Receive(kWorkerFd, deadline);
                            Validate(notice, Kind::CancelReload, session, sequence);
                            if (!notice.payload.empty()) throw std::runtime_error("invalid cancellation payload");
                            acceptCancel = false;
                            return true;
                        };
                    }
                    try {
                        payload = runtime.Prefill(message.payload, message.kind, session, sequence, cancelled);
                        response = Kind::PrefillLogits;
                    } catch (const weaveinfer::distributed::Qwen3GenerationCancelled &) {
                        if (!cancelled) throw;
                        response = Kind::ReloadCancelled;
                    }
                    break;
                }
                case Kind::ForwardLayer:
                    if (!initialized) {
                        throw std::runtime_error("ForwardLayer before Initialize");
                    }
                    payload = runtime.ForwardLayer(message.payload);
                    response = Kind::LayerOutput;
                    break;
                case Kind::ForwardMoeLayer:
                    if (!initialized) throw std::runtime_error("MoE forward before Initialize");
                    payload = runtime.ForwardMoe(rank, world, message.payload);
                    response = Kind::MoeLayerOutput;
                    break;
                case Kind::LoadQwenMoe:
                case Kind::LoadQwen3:
#ifdef WEAVEINFER_PROCESS_TP_CUDA
                    if (runtime.hierarchicalCache && runtime.hierarchicalCache->config.diskBytes)
                        throw std::runtime_error("disk prefixes require Qwen3.5 dense TP or single-GPU MoE");
#endif
                    if (!initialized) {
                        throw std::runtime_error("LoadQwen3 before Initialize");
                    }
                    payload = runtime.LoadWeights(rank, world, message.payload, message.kind == Kind::LoadQwenMoe);
                    response = Kind::ModelLoaded;
                    break;
                case Kind::ReadWeight:
                    if (!initialized) {
                        throw std::runtime_error("ReadWeight before Initialize");
                    }
                    payload = runtime.ReadWeights(rank, world, message.payload);
                    response = Kind::WeightData;
                    break;
                case Kind::UnloadQwen3:
                    if (!initialized) {
                        throw std::runtime_error("UnloadQwen3 before Initialize");
                    }
                    runtime.UnloadWeights();
                    response = Kind::ModelUnloaded;
                    break;
                case Kind::CreateId:
                    if (rank != 0 || runtime.controlOnly || initialized || idCreated) {
                        throw std::runtime_error("invalid CreateId state");
                    }
                    payload = runtime.CreateId();
                    idCreated = true;
                    response = Kind::UniqueId;
                    break;
                case Kind::Initialize:
                    if (initialized || (!runtime.controlOnly && rank == 0 && !idCreated)) {
                        throw std::runtime_error("invalid Initialize state");
                    }
                    runtime.Initialize(device, world, rank, message.payload);
#ifdef WEAVEINFER_PROCESS_TP_CUDA
                    if (startup) {
                        const auto *trace = std::getenv("WEAVEINFER_WEIGHT_OFFLOAD_TRACE");
                        if (trace && std::string(trace) == "1")
                            weaveinfer::WriteWeightTrace("[weight-startup] rank=%d event=communicator\n", rank);
                    }
#endif
                    initialized = true;
                    response = Kind::Ready;
                    break;
                case Kind::Ping:
                    if (!initialized) {
                        throw std::runtime_error("Ping before Initialize");
                    }
                    runtime.CheckHealth();
                    response = Kind::Pong;
                    break;
                case Kind::AllReduce:
                    if (!initialized) {
                        throw std::runtime_error("AllReduce before Initialize");
                    }
                    payload = runtime.AllReduce(rank, message.payload);
                    response = Kind::AllReduceResult;
                    break;
                case Kind::Shutdown:
                    if (!initialized) {
                        throw std::runtime_error("Shutdown before Initialize");
                    }
                    phase = "shutdown";
#ifdef WEAVEINFER_PROCESS_TP_CUDA
                    if (sums) sums->Close();
                    if (executor) {
                        executor->Unload();
                        executor.reset();
                    }
#endif
                    runtime.Shutdown(rank);
                    Send(kWorkerFd, {Kind::Bye, session, sequence, {}}, Clock::now() + std::chrono::seconds(10));
                    _exit(0);
                default:
                    throw std::runtime_error("unknown worker command");
            }
            auto responseTimeout = message.kind == Kind::ForwardLayer ?
                std::chrono::milliseconds(Get32(message.payload, 20)) :
                message.kind == Kind::ForwardMoeLayer ? std::chrono::milliseconds(Get32(message.payload, 16)) :
                message.kind == Kind::StepMoe ? std::chrono::milliseconds(Get32(message.payload, 8)) :
                (message.kind == Kind::PrefillQwen3 || message.kind == Kind::BeginQwen3Request || message.kind == Kind::DecodeQwen3) ?
                std::chrono::milliseconds(Get32(message.payload, 4)) :
                std::chrono::milliseconds(10000);
#ifdef WEAVEINFER_PROCESS_TP_CUDA
            if (sums) sums->Finish();
            // 公共批次在回填活动表前已检查。兼容入口同样不能交付已知故障组的计算结果。
            if (world > 1 && (response == Kind::PrefillLogits || response == Kind::LayerOutput ||
                response == Kind::MoeLayerOutput || response == Kind::MoeLogits ||
                response == Kind::PDPrefillDone || response == Kind::AllReduceResult))
                runtime.CheckHealth();
            // 每个 Rank 使用会话独占目录。原子替换避免服务读取部分计数。
            if (runtime.hierarchicalCache && runtime.hierarchicalCache->config.metrics &&
                runtime.layerExecutor && (message.kind == Kind::EndQwen3Request ||
                message.kind == Kind::ClearQwen3Prefix || message.kind == Kind::StepMoe ||
                message.kind == Kind::PDStorage)) {
                if (auto directory = std::getenv("WEAVEINFER_HICACHE_METRICS_DIR")) {
                    std::string path = std::string(directory) + "/hicache-" + std::to_string(rank) + ".txt";
                    std::ofstream file(path + ".tmp");
                    for (const auto &metric : runtime.layerExecutor->CacheStats())
                        file << metric.first << " " << metric.second << "\n";
                    file.close();
                    if (!file || std::rename((path + ".tmp").c_str(), path.c_str()) != 0)
                        std::cerr << "cannot publish HiCache metrics for rank " << rank << std::endl;
                }
            }
#endif
            phase = "reply";
            const auto deadline = Clock::now() + responseTimeout;
#ifdef WEAVEINFER_PROCESS_TP_CUDA
            if (response == Kind::ExecutorReply && payload.empty()) {
                if (deferred || previous.Pending() || queued) throw std::logic_error("overlapping release");
                deferred.emplace(message, retryControl);
                Send(kWorkerFd, deferred->Progress(), deadline);
                continue;
            }
            if (allowAhead) {
                const bool probe = pressureTarget && queued && Get32(queued->payload, 8) > 1;
                const bool blocked = previous.Start(kWorkerFd, {response, session, sequence, std::move(payload)},
                                                    deadline, probe);
                if (probe && blocked) traceReply("saturated", sequence);
                if (previous.Pending() && !queued) {
                    Message next{};
                    if (previous.ReceiveOrDrain(next)) {
                        Validate(next, Kind::ExecutorCommand, session, sequence + 1);
                        if (!IsAhead(next.payload)) throw std::runtime_error("unexpected queued reply dependency");
                        queued = std::move(next);
                    }
                }
                if (previous.Pending()) traceReply("pending", sequence);
                continue;
            }
            if (previous.Pending()) {
                if (!ahead) throw std::logic_error("lost reply dependency");
                previous.Drain();
                traceReply("drain", sequence - 1);
            }
            if (lateTarget && ahead && aheadCount > 1)
                HoldCompletedReply(lateTarget, message, Get32(payload, 8), revoked, deadline);
#endif
            Send(kWorkerFd, {response, session, sequence, std::move(payload)}, deadline);
        }
    } catch (const std::exception &e) {
        // 先保存本地原因；协调器收到错误帧后可能立即终止其余 worker。
        std::string diagnostic = "weaveinfer_tp_worker: rank=" + std::to_string(rank) +
            " pid=" + std::to_string(getpid()) + " sequence=" + std::to_string(sequence) +
            " phase=" + phase + " command=" + std::to_string(command) + ": " + e.what() + "\n";
        (void)write(STDERR_FILENO, diagnostic.data(), diagnostic.size());
        // 旧帧尚未写完时，禁止把错误帧追加到半帧中。连接退出仍由协调器检测并隔离。
        if (canReport && !previous.Pending()) {
            try {
                const auto deadline = Clock::now() + std::chrono::seconds(1);
                Message frame{Kind::Error, session, sequence, {}};
#ifdef WEAVEINFER_PROCESS_TP_CUDA
                if (const auto *failure = dynamic_cast<const weaveinfer::distributed::ExecutorFailure *>(&e);
                    execution && failure) {
                    try {
                        frame = EncodeExecutorFailure(failure->detail, *execution);
                    } catch (const std::exception &) {
                        // 无法形成可信的结构化错误时仍保留旧诊断，不得借机报告成功。
                    }
                }
#endif
                if (frame.kind == Kind::Error) {
                    std::string reason = e.what();
                    reason.resize(std::min<size_t>(reason.size(), 4096));
                    frame.payload.assign(reason.begin(), reason.end());
                }
                Send(kWorkerFd, frame, deadline);
            } catch (...) {
            }
        }
        // 避免 CUDA/NCCL 异常退出时静态析构再次阻塞；父进程负责回收。
        _exit(1);
    }
}

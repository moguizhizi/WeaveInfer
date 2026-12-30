#include "distributed/qwen3_limits.h"
#include "distributed/qwen3_generation.h"
#include "distributed/qwen3_layer.h"
#include "distributed/sm70_expert_gemm.h"
#include "process_protocol.h"
#include "worker_cuda.h"
#include "worker_cuda_graph.h"
#include "worker_nccl.h"
#include "worker_forward_trace.h"
#include "qwen_moe_qkv.cuh"
#include "qwen_moe_trace.cuh"
#include "qwen_moe_block_trace.cuh"

#include <cuda_fp16.h>
#include <cublas_v2.h>
#include <algorithm>
#include <cmath>
#include <chrono>
#include <cstdlib>
#include <exception>
#include <stdexcept>
#include <utility>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>
#include "qwen3_paged_cache.cuh"

namespace weaveinfer {
namespace distributed {
namespace {
struct PDLayerNotice {
    int fd;
    sockaddr_un address;
    uint64_t key;
    uint32_t rank, layer;
};

/** GPU 前序工作完成后发送独立控制通知；回调不调用 CUDA，也不修改计算状态。 */
void CUDART_CB PDNotify(void *opaque) {
    std::unique_ptr<PDLayerNotice> notice(static_cast<PDLayerNotice*>(opaque));
    uint64_t packet[3] = {notice->key, notice->rank, notice->layer};
    (void)sendto(notice->fd, packet, sizeof(packet), MSG_DONTWAIT | MSG_NOSIGNAL,
        reinterpret_cast<sockaddr*>(&notice->address), sizeof(notice->address));
}
/**
 * 从复制的词嵌入表查找输入激活。普通输入由调用方校验，采样槽由公共采样在本卡确认。
 * @param ids GPU uint32 [tokens]。读取结果槽时为空。
 * @param embedding FP16 行主序 [vocab,hidden]。
 * @param x FP16 行主序 [tokens,hidden] 输出。
 * @param count tokens*hidden，已检查不超出 int。
 * @param hidden 每个词嵌入的宽度。
 * @param sampled 本卡 FP32[1] 结果槽，仅单步解码时可用，词表范围内的整数可精确表示。
 */
__global__ void Embed(const uint32_t *ids, const half *embedding, half *x, int count, int hidden,
                      const float *sampled) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        const uint32_t id = sampled ? uint32_t(*sampled) : ids[i / hidden];
        x[i] = embedding[uint64_t(id) * hidden + i % hidden];
    }
}

/** 图回放前把已验证的本卡 FP32[1] 采样槽转换到固定 uint32[1] 输入，避免捕获临时地址。 */
__global__ void PrepareMoeGraphId(uint32_t *input, const float *sampled) {
    *input = uint32_t(*sampled);
}

void Cuda(cudaError_t result) {
    RequireWorkerCuda(result, "Qwen3 layer CUDA");
}
void Blas(cublasStatus_t result) {
    if (result != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error("Qwen3 layer cuBLAS: " + std::to_string(int(result)));
    }
}

/**
 * 将独立连续 Q/K/V 投影逐位拷贝到 Attention 使用的行交错布局。
 * @param q FP16 [T,qWidth]；投影完成后只读，不执行额外类型转换。
 * @param k FP16 [T,kvWidth]。
 * @param v FP16 [T,kvWidth]。
 * @param qkv FP16 [T,qWidth+2*kvWidth] 输出，与三个输入不重叠。
 * @param count T*(qWidth+2*kvWidth)，已由调用方限制在 int 范围内。
 * @param qWidth Q 通道数。
 * @param kvWidth K 和 V 各自的通道数，允许与 qWidth 不同。
 */
__global__ void PackMoeQkv(const half *q, const half *k, const half *v, half *qkv,
                          int count, int qWidth, int kvWidth) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const int width = qWidth + 2 * kvWidth, row = i / width, col = i % width;
    if (col < qWidth) qkv[i] = q[row * qWidth + col];
    else if (col < qWidth + kvWidth) qkv[i] = k[row * kvWidth + col - qWidth];
    else qkv[i] = v[row * kvWidth + col - qWidth - kvWidth];
}

void Nccl(ncclResult_t result) {
    RequireNccl(result, "Qwen3 layer NCCL");
}

/**
 * 对每行执行 RMSNorm；FP32 求和，归一化后转 FP16，再乘 FP16 权重并转 FP16。
 * @param x 行主序 FP16 输入。
 * @param weight 长度 width 的 FP16 scale。
 * @param output FP16 输出，可与 x 相同。
 * @param width 归一化维度。
 * @param rowStride token 间跨度，包含 QKV 融合行中的其他头。
 * @param heads 每 token 的待处理头数。
 * @param offset 融合行内待处理部分的起点。
 * @param epsilon 分母中的正数常量。
 */
__global__ void Norm(const half *x, const half *weight, half *output, int width,
                     int rowStride, int heads, int offset, float epsilon) {
    __shared__ float sums[256];
    int base = (blockIdx.x / heads) * rowStride + (blockIdx.x % heads) * width + offset;
    float sum = 0;
    for (int i = threadIdx.x; i < width; i += blockDim.x) {
        float v = __half2float(x[base + i]);
        sum += v * v;
    }
    sums[threadIdx.x] = sum;
    __syncthreads();
    for (int step = 128; step; step /= 2) {
        if (threadIdx.x < step) {
            sums[threadIdx.x] += sums[threadIdx.x + step];
        }
        __syncthreads();
    }
    float scale = rsqrtf(sums[0] / width + epsilon);
    for (int i = threadIdx.x; i < width; i += blockDim.x) {
        half normalized = __float2half_rn(__half2float(x[base + i]) * scale);
        output[base + i] = __float2half_rn(__half2float(normalized) * __half2float(weight[i]));
    }
}

/**
 * 按 Qwen3 split-half 约定旋转 Q/K；FP32 三角函数，最终转 FP16，V 保持原样。
 * @param qkv FP16 [T,(qHeads+2*kvHeads)*dim]，原地更新 Q/K。
 * @param qHeads 本 rank 的 Q 头数。
 * @param kvHeads 本 rank 的 KV 头数。
 * @param dim 偶数头维度。
 * @param stride 每 token 的元素跨度。
 * @param positionBegin 序列的连续位置起点。
 * @param theta RoPE 基数。
 * @param decodeMeta 可空的 GPU uint32[2]，依次为历史长度和本次 RoPE 位置；Graph 重放时读取。
 */
__global__ void Rope(half *qkv, int qHeads, int kvHeads, int dim, int stride,
                     int positionBegin, float theta, const uint32_t *decodeMeta = nullptr) {
    if (decodeMeta) positionBegin = decodeMeta[1];
    int head = blockIdx.x % (qHeads + kvHeads), token = blockIdx.x / (qHeads + kvHeads);
    int base = token * stride + head * dim;
    for (int i = threadIdx.x; i < dim / 2; i += blockDim.x) {
        float angle = (positionBegin + token) / powf(theta, float(2 * i) / dim);
        // cos/sin 与 eager FP16 激活保持同精度；每个乘法分别转 FP16 后再加减。
        float c = __half2float(__float2half_rn(cosf(angle)));
        float s = __half2float(__float2half_rn(sinf(angle)));
        float a = __half2float(qkv[base + i]), b = __half2float(qkv[base + i + dim / 2]);
        float ac = __half2float(__float2half_rn(a * c)), bs = __half2float(__float2half_rn(b * s));
        float bc = __half2float(__float2half_rn(b * c)), as = __half2float(__float2half_rn(a * s));
        qkv[base + i] = __float2half_rn(ac - bs);
        qkv[base + i + dim / 2] = __float2half_rn(bc + as);
    }
}

/**
 * 清零空闲 Attention 副本的输出，避免空页表留下的工作区数据进入专家路由。
 * @param output 当前层单行 FP16 Attention 输出。
 * @param count 输出元素数。
 * @param meta EP 图的设备端元数据，第三项为本轮有效 Token 数。
 */
__global__ void MaskIdleAttention(half *output, int count, const uint32_t *meta) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count && !meta[2]) output[i] = __float2half(0.0f);
}

template<class T>
__global__ void Bias(T *values, const half *bias, int count, int width) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        values[i] = T(float(values[i]) + __half2float(bias[i % width]));
    }
}

/**
 * 将 bias 广播到 GEMM 的 C 矩阵，由 beta=1 在累加器中相加后统一转换输出类型。
 *
 * 此处只复制 FP16 bias，不读取旧输出；随后同 stream 的 GEMM 覆盖整个矩阵。
 * 避免先将点积转 FP16、再单独加 bias 的二次舍入，支持 Graph 重放复用缓冲。
 * @param values 行主序 [tokens,width]，T 为 half 或 float。
 * @param bias FP16 [width]，只读且不与 values 重叠。
 * @param count tokens*width，已由调用方检查边界。
 * @param width 输出通道数。
 */
template<class T>
__global__ void BroadcastBias(T *values, const half *bias, int count, int width) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        values[i] = T(__half2float(bias[i % width]));
    }
}

__global__ void Residual(half *x, const float *partial, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        half projected = __float2half_rn(partial[i]);
        x[i] = __float2half_rn(__half2float(x[i]) + __half2float(projected));
    }
}

/** Gate/Up 按行拼接为 [T,2*M]，SiLU 先转 FP16，再与 Up 相乘转 FP16。 */
__global__ void Swiglu(const half *gateup, half *output, int count, int width) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        int base = (i / width) * 2 * width + i % width;
        float gate = __half2float(gateup[base]);
        half activated = __float2half_rn(gate / (1 + expf(-gate)));
        output[i] = __float2half_rn(__half2float(activated) * __half2float(gateup[base + width]));
    }
}
#include "qwen_moe_kernels.cuh"
} // namespace

/** 单个进程 Worker 的执行状态。借用权重和通信组，独占页池、请求引用及捕获资源。 */
struct Qwen3LayerExecutor::Impl {
    const Qwen3DeviceWeights &weights;
    cudaStream_t stream;
    ncclComm_t comm;
    ProcessAllReduce &allReduce;
    cublasHandle_t blas = nullptr;
    cublasLtHandle_t qkvLt = nullptr;
    bool batchInvariant = false;
    uint64_t expertGemmSubmissions = 0;
    std::vector<std::unique_ptr<detail::MoeQkvLtPlan>> qkvPlans, graphQkvPlans;
    std::string forwardTraceDirectory;
    std::unique_ptr<detail::MoeForwardTrace> forwardTrace;
    uint64_t forwardTraceRound = 0;
    std::string blockTraceDirectory;
    std::unique_ptr<detail::MoeBlockTrace> blockTrace;
    uint64_t blockTraceRound = 0;
    std::vector<void*> buffers;
    size_t allocated = 0;
    size_t moeSamplingBytes = 0; ///< EP 采样槽与排序区由 Worker 持有，加载时一次性计入本卡 512 MiB 工作区。
    size_t batchWorkspaceLimit = 0; ///< 仅显式普通 TP 常驻路径设置。最大分块预热和在线分配均受本卡预算约束。
    // 执行器独占本 rank 所有层的物理页与目录。EP 结束请求后保留图和页池。
    std::unique_ptr<detail::ProcessPagedKV> paged;
    RequestId moeUuid{}; ///< 仅联合 EP 执行时绑定本地请求，KV 完成回收后清零。图回放不能改变此标识。
    Qwen3RequestInfo request; ///< 只记录恢复或已完成计算的位置，收尾后清零。
    bool awaitingPrefill = false; ///< 普通 TP 开始恢复前置位，首次前向成功或收尾后清除，期间禁止 Decode。
    std::vector<uint32_t> pendingPrompt; ///< 仅恢复成功后持有完整输入。取消或未初始化时不得用于计算。
    Qwen3GraphInfo graphInfo;
    Qwen3PrefixInfo prefixInfo;
    uint32_t *prefixVote = nullptr; // Dense TP 最多两个输入和两个输出，首次协商时分配，模型卸载时释放。
    std::shared_ptr<hicache::Cache> host; // 单 Rank 目录，跨请求保留。
    std::shared_ptr<hicache::Request> access; // 仅在本地活跃请求内有效。
    std::unique_ptr<hicache::Reload> reload; // 所有分量就绪且发布后解除临时引用。
    std::vector<int> history; // 含已计算的 Prompt 与已实际写入的 Decode Token。
    size_t promptSize = 0; // 本轮 Prompt 边界。
    size_t recorded = 0; // 已检查卸载资格的完整页数。
    std::chrono::steady_clock::time_point prefillBegin; // 仅用于标定 Prefill 耗时。
    std::vector<void*> graphBuffers; ///< 图固定地址列表，失效确认后统一释放，借出分数由 graphScores 持有。
    size_t graphAllocated = 0;       ///< 本卡图的分配字节，含仍供采样借用的固定输出。
    WorkerCudaGraph decodeGraph;    ///< 当前模型普通 Decode 的本卡实例，持有至既定销毁边界。
    uint32_t *graphIds = nullptr;    ///< 主机采样时回放前更新的设备 Token 输入。
    const float *graphDecodeToken = nullptr; ///< 设备采样时借用本卡结果槽，图销毁后解除引用。
    uint32_t *graphMeta = nullptr;   ///< 设备端位置和有效数量，按当前模型布局准备。
    half *graphX = nullptr;          ///< 单步 FP16 隐藏状态，图有效期内保持地址。
    float *graphLogits = nullptr; // 捕获和重放复用的固定输出地址。
    std::shared_ptr<const void> graphScores; // 公共接口借出的设备分数，末次消费前不得覆盖。
    std::shared_ptr<cudaError_t> scoreStatus = std::make_shared<cudaError_t>(cudaSuccess); // 同步 Worker 检查末次引用释放结果，失败后不可复用。
    uint64_t pdReceiveKey = 0; // 当前未提交的接收操作标识，跨请求导出引用由页池单独持有。
    uint32_t pdReceiveTokens = 0; // 已预分配的完整 Prompt 长度，单位为 Token。
    int pdNotifyFd = -1;
    sockaddr_un pdNotifyAddress{};
    uint64_t pdPrefillKey = 0;

    static constexpr size_t kWorkspaceBytes = 256ULL * 1024 * 1024; ///< 兼容 TP 每套临时或图工作区的字节上限。

    /**
     * 按稠密模型最宽分片确定单请求 Prefill 的块长，防止不均匀分片造成集合通信错位。
     * 仅为尚未恢复的后缀预算临时空间。所有层复用同一组工作张量，末块需额外输出词表分数。
     * @param remaining 尚需计算的 Token 数，必须为正。
     * @return 可一次处理的 Token 数，需要拆分时尽量对齐 KV 页。单个位置无法容纳时抛异常。
     */
    size_t PrefillChunk(size_t remaining) const {
        const auto &p = weights.Plan();
        if (p.model != ShardModel::DenseQwen3) return remaining;
        const uint64_t world = p.worldSize;
        const auto widest = [world](uint64_t n) { return n / world + (n % world != 0); };
        const uint64_t kv = widest(p.kvHeads);
        const uint64_t group = p.queryHeads / p.kvHeads;
        // 超过 KV 头数时，每头至少由 floor(world / kvHeads) 张卡分担其 Q 头。
        const uint64_t replicas = std::max<uint64_t>(1, world / p.kvHeads);
        const uint64_t q = kv * ((group + replicas - 1) / replicas);

        // 对应 RunTokens 和 Prepare 中 ID、输入、归一化、FP32 部分和、QKV、注意力输出及两组 MLP 张量。
        const uint64_t perToken = sizeof(uint32_t) + 8 * p.hiddenSize +
                                  4 * (q + kv) * p.headDim + 6 * widest(p.intermediateSize);
        const uint64_t scores = sizeof(float) * widest(p.vocabSize);
        const size_t budget = batchWorkspaceLimit ? batchWorkspaceLimit : kWorkspaceBytes;
        if (scores >= budget || perToken > budget - scores)
            throw std::runtime_error("Qwen3 workspace cannot fit one prefill token");
        const size_t limit = (budget - scores) / perToken;
        if (remaining <= limit) return remaining;
        const size_t page = paged->PageLen();
        return limit >= page ? limit - limit % page : limit;
    }

    void *Allocate(size_t bytes, bool persistent = false) {
        auto &pool = persistent ? graphBuffers : buffers;
        auto &used = persistent ? graphAllocated : allocated;
        const size_t budget = batchWorkspaceLimit ? batchWorkspaceLimit :
                              (weights.Plan().model == ShardModel::Qwen2Moe ? 512ULL * 1024 * 1024 : kWorkspaceBytes);
        const size_t total = weights.Plan().model == ShardModel::Qwen2Moe ? graphAllocated + allocated + moeSamplingBytes : used;
        if (total > budget || bytes > budget - total) {
            if (batchWorkspaceLimit) throw std::runtime_error("scheduled TP layer exceeds worker memory budget");
            throw std::runtime_error(weights.Plan().model == ShardModel::Qwen2Moe ?
                "MoE layer workspace exceeds 512 MiB" : "Qwen3 layer workspace exceeds 256 MiB");
        }
        pool.push_back(nullptr);
        Cuda(cudaMalloc(&pool.back(), bytes));
        used += bytes;
        return pool.back();
    }

    /**
     * 在原工作区预算内分配本卡 FP32 [vocabCount] 输出，按需交给外部消费者持有。
     * @param persistent 图回放使用固定地址，计入图工作区直至图销毁。
     * @param owner 指定时从裸指针释放列表移交所有权，避免计算完成后重复释放。
     * @return 当前流可写的设备地址，分配失败由 Worker 隔离。
     */
    float *AllocateScores(bool persistent, std::shared_ptr<const void> *owner) {
        auto data = static_cast<float*>(Allocate(weights.Plan().vocabCount * sizeof(float), persistent));
        if (owner) {
            (persistent ? graphBuffers : buffers).pop_back();
            *owner = std::shared_ptr<float>(data, [status = scoreStatus](float *ptr) {
                // 计算异常时由 Worker 退出回收，避免析构线程阻塞在未完成的集合通信中。
                if (std::uncaught_exceptions()) return;
                const auto error = cudaFree(ptr);
                if (error != cudaSuccess) *status = error;
            });
        }
        return data;
    }

    const Qwen3DeviceTensor *ValidateWeight(const std::string &name, const std::vector<uint64_t> &shape, bool optional = false) {
        auto tensor = weights.Find(name);
        if (!tensor && optional) {
            return nullptr;
        }
        if (!tensor || tensor->shape != shape) {
            throw std::runtime_error("Qwen3 layer missing/mismatched weight: " + name);
        }
        return tensor;
    }

    const half *Weight(const std::string &name, const std::vector<uint64_t> &shape, bool optional = false) {
        auto tensor = ValidateWeight(name, shape, optional);
        return tensor ? static_cast<const half*>(weights.ExecutionPointer(*tensor)) : nullptr;
    }

    /**
     * 执行行主序线性计算 Y[T,N]=X[T,K]*W[N,K]^T+bias[N]。
     *
     * Qwen2 MoE 使用与 HF/PyTorch 常规 FP16 GEMM 一致的 FP32 计算类型和
     * Tensor Op 算法选项。PEDANTIC 的不同累加路径会令 router 分数产生一个
     * FP16 间隔的差异，并改变 Top-K 边界。此策略覆盖一般 MoE Linear；
     * 有偏置的 QKV 改用独立 Lt 投影，以保留 HF 的矩阵形状和 epilogue。
     * Dense Qwen3 保留 PEDANTIC 策略。复用执行器的 handle、stream 和工作区，
     * 可选 bias 先广播到输出，再以 beta=1 在 GEMM 中相加，避免点积提前转
     * FP16；无 bias 仍使用 beta=0。工作区在同 stream 内覆盖，不分配或同步；
     * cuBLAS 失败直接上抛，不切换算法重试。
     *
     * @param x 连续 FP16 激活 [T,K]。
     * @param w 连续 FP16 权重 [N,K]。
     * @param y 连续输出 [T,N]，类型由 fp32 指定。
     * @param t Token 行数 T，由调用方验证为正数。
     * @param n 输出通道数 N。
     * @param k 输入通道数 K。
     * @param fp32 true 输出 FP32，用于投影中间值或 logits；false 输出 FP16。
     * @param bias 可空的 FP16 [N]；非空时在最终输出转换前相加，不与 x/w/y 重叠。
     */
    void Linear(const half *x, const half *w, void *y, int t, int n, int k, bool fp32,
                const half *bias = nullptr) {
        const bool moe = weights.Plan().model != ShardModel::DenseQwen3;
        const auto computeType = moe ? CUBLAS_COMPUTE_32F : CUBLAS_COMPUTE_32F_PEDANTIC;
        const auto algorithm = moe ? CUBLAS_GEMM_DEFAULT_TENSOR_OP : CUBLAS_GEMM_DEFAULT;
        const float alpha = 1, beta = bias ? 1 : 0;

        if (bias) {
            if (fp32) {
                BroadcastBias<<<(t*n+255)/256,256,0,stream>>>(static_cast<float*>(y), bias, t*n, n);
            } else {
                BroadcastBias<<<(t*n+255)/256,256,0,stream>>>(static_cast<half*>(y), bias, t*n, n);
            }
            Cuda(cudaGetLastError());
        }

        Blas(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, n, t, k, &alpha,
            w, CUDA_R_16F, k, x, CUDA_R_16F, k, &beta, y, fp32 ? CUDA_R_32F : CUDA_R_16F,
            n, computeType, algorithm));
    }

    struct Workspace {
        half *norm = nullptr, *qkv = nullptr, *context = nullptr, *gateup = nullptr, *activated = nullptr;
        float *partial = nullptr;
        half *qkvParts[3]{};
        void *qkvLtWorkspace = nullptr;
        bool persistent = false;
    };
    Workspace graphWorkspace;

    /**
     * 对协作执行同一请求的 TP 分片取最小值，两次协商复用设备缓冲，避免在回载中途分配或释放显存。
     * @param local 本 Rank 连续前缀长度，或提交结束后是否允许继续计算的 0/1 标记。
     * @param gpu 可选输入输出，返回全组在 GPU 上共同命中的长度，供每个 Rank 判断是否需要回载表决。
     * @return 全组最短前缀或全组是否继续。Attention DP 不在不同请求之间发起集合通信。
     */
    uint32_t PrefixMinimum(uint32_t local, uint32_t *gpu = nullptr) {
        if (weights.Plan().model == ShardModel::Qwen2Moe) return local;

        uint32_t lengths[2] = {local, gpu ? *gpu : 0};
        const size_t count = gpu ? 2 : 1;
        const size_t bytes = count * sizeof(uint32_t);
        if (!prefixVote) Cuda(cudaMalloc(reinterpret_cast<void**>(&prefixVote), 4 * sizeof(uint32_t)));
        Cuda(cudaMemcpyAsync(prefixVote, lengths, bytes, cudaMemcpyHostToDevice, stream));
        Nccl(ncclAllReduce(prefixVote, prefixVote + 2, count, ncclUint32, ncclMin, comm, stream));
        Cuda(cudaMemcpyAsync(lengths, prefixVote + 2, bytes, cudaMemcpyDeviceToHost, stream));
        Synchronize();
        if (gpu) *gpu = lengths[1];
        return lengths[0];
    }

    /**
     * 恢复完整前缀并统计实际复用量。已导出接收页时必须保持 IPC 地址不变。
     * @param ids 完整 Prompt ID。
     * @param position Prompt 的 RoPE 起点。
     * @param prepared 已存在固定的 PD 接收页，需在发布就绪前完成本地复制。
     * @param cancelled 普通 Dense 会话提交回载期间的同步探针，PD 和独立副本留空。
     * @return 复用的 Token 数，关闭缓存时为零。
     */
    uint32_t RestorePrefix(const std::vector<uint32_t> &ids, uint32_t position, bool prepared = false,
                           const std::function<bool()> &cancelled = {}) {
        if (!prefixInfo.enabled) return 0;
        std::vector<int> tokens(ids.begin(), ids.end());
        const uint32_t gpu = paged->Query(tokens, position);
        uint32_t local = gpu;
        auto views = paged->Views();
        if (host && host->config.enabled) {
            access = host->Begin();
            history = tokens;
            promptSize = tokens.size();
            recorded = 0;
            reload.reset(new hicache::Reload());
            std::vector<PagedCacheManager*> managers;
            for (auto *view : views) managers.push_back(view->pagedKVCacheData);
            auto length = reload->Plan(host, access, managers, tokens, position, int(tokens.size())-1);
            local = std::max(local, uint32_t(length));
        }
        // TP 在分配页前协商最短可恢复位置，Attention DP 的请求彼此独立。
        uint32_t commonGpu = gpu;
        uint32_t reused = PrefixMinimum(local, cancelled ? &commonGpu : nullptr);
        if (prepared) {
            paged->RestorePrepared(tokens, position, std::min(gpu, reused));
            Synchronize();
            if (reused > gpu) {
                reload->Start(reused, views);
                reload->Publish();
            }
            reload.reset();
        } else {
            const bool load = reused > gpu;
            const bool submitted = !load || reload->Start(reused, {}, 0, cancelled);

            // 只要有一个 Rank 需要回载，纯 GPU 命中的 Rank 也须参加同一次表决。
            // 在此之前没有绑定目标，取消时不会让部分 Rank 提前进入模型集合通信。
            if (cancelled && reused > commonGpu) {
                const uint32_t proceed = submitted && !cancelled() ? 1 : 0;
                if (!PrefixMinimum(proceed)) {
                    if (load) reload->Cancel();
                    reload.reset();
                    if (host) host->Count("cancelled_reloads");
                    throw Qwen3GenerationCancelled();
                }
            }
            if (load) {
                reload->Bind(views);
            } else {
                reload.reset();
                paged->Restore(tokens, position, reused);
            }
        }
        if (access) prefillBegin = std::chrono::steady_clock::now();

        ++prefixInfo.lookups;
        prefixInfo.hits += reused != 0;
        prefixInfo.reusedTokens += reused;
        prefixInfo.lastReusedTokens = reused;
        prefixInfo.lastComputedTokens = ids.size() - reused;
        return reused;
    }

    /** Prefill 完成后发布公共前缀，登记本 Rank 完整可搬运页。 */
    void SavePrefix(const std::vector<uint32_t> &ids, uint32_t position) {
        if (!prefixInfo.enabled) return;
        if (reload) {
            reload->Publish();
            reload.reset();
        }
        if (!access) {
            paged->Record(std::vector<int>(ids.begin(), ids.end()), position);
            return;
        }
        // 复用后的计时只涵盖后缀，还可能包含逐层等候回载的时间。
        // 仅用实际执行完整 Prompt 的 Prefill 标定重算速率，保留独立的 128 Token 输入。
        if (prefixInfo.lastReusedTokens == 0) {
            host->Observe(prefixInfo.lastComputedTokens, std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now()-prefillBegin).count());
        }
        paged->Record(history, position);
        hicache::SavePages(host, access, paged->Views(), history, position, promptSize, recorded);
    }

    /** 只追加本次已经过模型计算的输入，预测但尚未写入 KV 的 Token 留到下一步。 */
    void RecordDecode(uint32_t id) {
        if (!access || history.size()+1 != request.tokens) return;
        history.push_back(id);
        if (history.size() % paged->PageLen()) return;
        paged->Record(history, request.positionBegin);
        hicache::SavePages(host, access, paged->Views(), history, request.positionBegin, promptSize, recorded);
    }

    /** 在分配和算子执行前检查单层与完整 prefill 共用的布局约束。 */
    void Validate(uint32_t layer, uint32_t tokens, uint32_t hidden, uint32_t positionBegin,
                  Qwen3LayerStage stage) const {
        const auto &p = weights.Plan();
        if (!blas || layer >= p.layerCount || !tokens || tokens > kQwen3MaxPromptTokens || hidden != p.hiddenSize ||
            !hidden || hidden > 65536 || positionBegin > 1048576 ||
            uint32_t(stage) > 2 || p.headDim % 2 || p.headDim > 256 || !p.headDim ||
            (p.queryHeadCount + 2 * p.kvHeadCount) * p.headDim > 65536 || p.intermediateCount > 262144) {
            throw std::runtime_error("invalid/unsupported Qwen3 layer shape, stage or position");
        }
        if (!p.forwardUnsupportedReason.empty() || p.ropeTheta <= 1) {
            throw std::runtime_error("unsupported Qwen3 forward configuration: " + p.forwardUnsupportedReason);
        }
    }

    /** 按请求一次性分配工作区；同一模型各层复用，成功结束后统一释放。 */
    Workspace Prepare(uint32_t tokens, uint32_t hidden, Qwen3LayerStage stage, bool persistent = false) {
        const auto &p = weights.Plan();
        Workspace w;
        w.persistent = persistent;
        w.norm = static_cast<half*>(Allocate(size_t(tokens) * hidden * 2, persistent));
        w.partial = static_cast<float*>(Allocate(size_t(tokens) * hidden * 4, persistent));
        if (stage != Qwen3LayerStage::Mlp) {
            w.qkv = static_cast<half*>(Allocate(size_t(tokens) * (p.queryHeadCount + 2 * p.kvHeadCount) * p.headDim * 2, persistent));
            w.context = static_cast<half*>(Allocate(size_t(tokens) * p.queryHeadCount * p.headDim * 2, persistent));
            if (qkvLt) {
                const uint64_t widths[] = {p.queryHeadCount * p.headDim, p.kvHeadCount * p.headDim,
                                          p.kvHeadCount * p.headDim};
                for (int i = 0; i < 3; ++i) {
                    w.qkvParts[i] = static_cast<half*>(Allocate(size_t(tokens) * widths[i] * sizeof(half), persistent));
                }
                w.qkvLtWorkspace = Allocate(detail::MoeQkvLtPlan::kWorkspaceBytes, persistent);
            }
        }
        if (stage != Qwen3LayerStage::Attention && p.model == ShardModel::DenseQwen3) {
            w.gateup = static_cast<half*>(Allocate(size_t(tokens) * p.intermediateCount * 4, persistent));
            w.activated = static_cast<half*>(Allocate(size_t(tokens) * p.intermediateCount * 2, persistent));
        }
        return w;
    }

    /**
     * 执行 MoE 有偏置的独立 Q/K/V Lt 投影，再恢复现有 Attention 的 QKV 布局。
     *
     * 权重仍按行合并存储，仅切片读取；三个输出各自连续且独立 cudaMalloc 对齐。
     * 按形状和实际地址对齐缓存算法，临时与 Graph 缓存分开。Graph warmup 建立
     * 所有计划，捕获时缺计划直接失败；同 stream 复用 1 MiB 工作区，无中途同步。
     *
     * @param layer 层号，仅用于失败定位。
     * @param tokens Token 数，必须与 prepared 工作区行数相同。
     * @param weight 连续 FP16 [qWidth+2*kvWidth,hidden] 合并权重。
     * @param bias 连续 FP16 [qWidth+2*kvWidth] 合并偏置，非空。
     * @param prepared 当前 Eager 或 Graph 池拥有的缓冲；输入为 norm，输出为 qkv。
     */
    void ProjectMoeQkv(uint32_t layer, int tokens, const half *weight, const half *bias,
                       const Workspace &prepared) {
        const auto &p = weights.Plan();
        const int h = p.hiddenSize, qw = p.queryHeadCount * p.headDim, kw = p.kvHeadCount * p.headDim;
        const int widths[] = {qw, kw, kw}, offsets[] = {0, qw, qw + kw};
        auto &plans = prepared.persistent ? graphQkvPlans : qkvPlans;
        if (!qkvLt || !bias || !prepared.qkvLtWorkspace) {
            throw std::runtime_error("MoE QKV Lt workspace/handle/bias missing");
        }

        for (int i = 0; i < 3; ++i) {
            const auto partWeight = weight + size_t(offsets[i]) * h, partBias = bias + offsets[i];
            auto output = prepared.qkvParts[i];
            try {
                detail::MoeQkvLtPlan *plan = nullptr;
                for (const auto &candidate : plans) {
                    if (candidate->Matches(tokens, widths[i], h, prepared.norm, partWeight, output, partBias)) {
                        plan = candidate.get();
                        break;
                    }
                }
                if (!plan) {
                    cudaStreamCaptureStatus capture;
                    Cuda(cudaStreamIsCapturing(stream, &capture));
                    if (capture != cudaStreamCaptureStatusNone) {
                        throw std::runtime_error("QKV Lt plan missing during CUDA Graph capture");
                    }
                    plans.push_back(std::make_unique<detail::MoeQkvLtPlan>(qkvLt, tokens, widths[i], h,
                        prepared.norm, partWeight, output, partBias));
                    plan = plans.back().get();
                }
                plan->Run(qkvLt, stream, prepared.norm, partWeight, output, partBias, prepared.qkvLtWorkspace);
            } catch (const std::exception &error) {
                throw std::runtime_error("MoE layer=" + std::to_string(layer) + " projection=" +
                    std::string(1, "QKV"[i]) + ": " + error.what());
            }
        }

        const int count = tokens * (qw + 2 * kw);
        PackMoeQkv<<<(count+255)/256,256,0,stream>>>(prepared.qkvParts[0], prepared.qkvParts[1],
            prepared.qkvParts[2], prepared.qkv, count, qw, kw);
        Cuda(cudaGetLastError());
    }

    struct MoeWorkspace {
        half *logits = nullptr, *prob = nullptr, *shared = nullptr, *sharedGate = nullptr;
        int *ids = nullptr, *counts = nullptr;
        float *routed = nullptr;
        half *normalizedHiddenStates = nullptr, *gatheredHiddenStates = nullptr, *allProb = nullptr;
        half *packed = nullptr, *gateup = nullptr, *activated = nullptr, *expertOutput = nullptr;
        int *allIds = nullptr, *map = nullptr;
        half *contributions = nullptr, *localContributions = nullptr;
    };
    MoeWorkspace graphMoe;

    /**
     * 分配 FP16 激活、独立专家贡献及路由索引，不执行前向。
     *
     * 贡献布局为 [全组行数,Top-K,hidden]，每槽仅一个 owner 写入；本地接收
     * 同布局的 [capacity,Top-K,hidden]。routed 以 FP32 保存最终 FP16 累加值。
     * 所有缓冲计入当前执行器的工作区预算，Graph 使用固定地址且不在捕获中分配。
     * @param capacity 全组最大行数，至少一；等于一时使用设备路由专家内核。
     * @param persistent true 使用 Graph 固定地址池，false 使用本轮临时池。
     * @return 缓冲视图，生命周期由对应池管理；超出预算或分配失败抛异常。
     */
    MoeWorkspace PrepareMoe(int capacity, bool persistent = false) {
        const auto &p = weights.Plan();
        const int h = p.hiddenSize, e = p.expertCount, k = p.expertsPerToken;
        const int m = p.intermediateCount, sharedWidth = p.sharedIntermediateCount;
        const int rows = capacity * (p.model == ShardModel::Qwen2MoeTP ? 1 : p.worldSize);
        auto allocHalf = [&](size_t count) { return static_cast<half*>(Allocate(count * sizeof(half), persistent)); };
        auto normalizedHiddenStates = allocHalf(size_t(capacity) * h);
        auto gatheredHiddenStates = allocHalf(size_t(rows) * h);
        auto logits = allocHalf(size_t(capacity) * e);
        auto prob = allocHalf(size_t(capacity) * k);
        auto allProb = allocHalf(size_t(rows) * k);
        auto ids = static_cast<int*>(Allocate(size_t(capacity) * k * sizeof(int), persistent));
        auto allIds = static_cast<int*>(Allocate(size_t(rows) * k * sizeof(int), persistent));
        auto counts = static_cast<int*>(Allocate(size_t(e) * sizeof(int), persistent));
        auto map = static_cast<int*>(Allocate(size_t(e) * rows * sizeof(int), persistent));
        auto contributions = allocHalf(size_t(rows) * k * h);
        auto localContributions = allocHalf(size_t(capacity) * k * h);
        auto routed = static_cast<float*>(Allocate(size_t(capacity) * h * sizeof(float), persistent));
        const size_t channels = std::max(size_t(rows) * m, size_t(capacity) * sharedWidth);
        auto packed = allocHalf(size_t(rows) * h);
        auto gateup = allocHalf(2 * channels);
        auto activated = allocHalf(channels);
        auto expertOutput = allocHalf(size_t(rows) * h);
        auto shared = allocHalf(size_t(capacity) * h);
        auto sharedGate = allocHalf(capacity);

        return {logits, prob, shared, sharedGate, ids, counts, routed, normalizedHiddenStates, gatheredHiddenStates,
                allProb, packed, gateup, activated, expertOutput, allIds, map, contributions, localContributions};
    }

    /**
     * 复用工作区执行 MoE，单层、Eager 和 Graph 共用本计算及通信路径。
     * @param layer 模型层号。
     * @param tokens 本地 Token 数；Graph 固定为一并通过 meta 屏蔽空闲 rank。
     * @param capacity 整组共同的 padded 行数。
     * @param x FP16 [tokens,hidden] 隐藏状态，原地加残差。
     * @param prepared 可空的预分配空间；单层诊断为空时分配临时空间。
     * @param meta 可空的设备 [past,position,active]，用于 Graph 动态路由。
     * @param traceBlock 仅正式Eager Prefill第0层采集内部张量；不改变计算或通信。
     * @return 工作区视图；CUDA/NCCL 失败须退出 worker。
     */
    MoeWorkspace RunMoe(uint32_t layer, int tokens, int capacity, half *x,
                        const MoeWorkspace *prepared = nullptr, const uint32_t *meta = nullptr,
                        bool traceBlock = false) {
        const auto &p = weights.Plan();
        const int h = p.hiddenSize, e = p.expertCount, k = p.expertsPerToken;
        const bool tensorParallel = p.model == ShardModel::Qwen2MoeTP;
        const int m = p.intermediateCount, sharedWidth = p.sharedIntermediateCount;
        const int rows = capacity * (tensorParallel ? 1 : p.worldSize);
        const std::string prefix = "model.layers." + std::to_string(layer) + ".";
        auto w = prepared ? *prepared : PrepareMoe(capacity);
        auto normalizedHiddenStates = w.normalizedHiddenStates, gatheredHiddenStates = w.gatheredHiddenStates,
             logits = w.logits, prob = w.prob, allProb = w.allProb;
        auto packed = w.packed, gateup = w.gateup, activated = w.activated, expertOutput = w.expertOutput;
        auto shared = w.shared, sharedGate = w.sharedGate;
        auto ids = w.ids, allIds = w.allIds, counts = w.counts, map = w.map;
        auto contributions = w.contributions, localContributions = w.localContributions;
        auto routed = w.routed;

        Cuda(cudaMemsetAsync(normalizedHiddenStates, 0, size_t(capacity) * h * sizeof(half), stream));
        Cuda(cudaMemsetAsync(logits, 0, size_t(capacity) * e * sizeof(half), stream));
        Cuda(cudaMemsetAsync(contributions, 0, size_t(rows) * k * h * sizeof(half), stream));
        if (tokens) {
            Norm<<<tokens,256,0,stream>>>(x, Weight(prefix + "post_attention_layernorm.weight", {p.hiddenSize}),
                normalizedHiddenStates, h, h, 1, 0, p.rmsNormEps);
            Linear(normalizedHiddenStates, Weight(prefix + "mlp.gate.weight", {p.expertCount, p.hiddenSize}),
                   logits, tokens, e, h, false);
        }
        moe::Route<<<capacity,1,0,stream>>>(logits, ids, prob, tokens, capacity, e, k, p.normTopkProb, meta);
        if (tensorParallel) {
            // TP 各 rank 计算同一请求；专家按中间通道分片，不能按 EP 再次拼接 Token。
            Cuda(cudaMemcpyAsync(gatheredHiddenStates, normalizedHiddenStates, size_t(capacity) * h * sizeof(half),
                                 cudaMemcpyDeviceToDevice, stream));
            Cuda(cudaMemcpyAsync(allIds, ids, size_t(capacity) * k * sizeof(int), cudaMemcpyDeviceToDevice, stream));
            Cuda(cudaMemcpyAsync(allProb, prob, size_t(capacity) * k * sizeof(half), cudaMemcpyDeviceToDevice, stream));
        } else {
            Nccl(ncclAllGather(normalizedHiddenStates, gatheredHiddenStates, size_t(capacity) * h,
                              ncclHalf, comm, stream));
            Nccl(ncclAllGather(ids, allIds, size_t(capacity) * k, ncclInt32, comm, stream));
            Nccl(ncclAllGather(prob, allProb, size_t(capacity) * k, ncclHalf, comm, stream));
        }
        moe::Index<<<(e+255)/256,256,0,stream>>>(allIds, map, counts, rows, k, e);

        std::vector<int> hostCounts(e);
        auto *paging = weights.Paging();
        if (capacity > 1 || paging) {
            // Prefill 按实际 Token 数调用 GEMM；分页 Decode 也读取计数以选择驻留槽。
            Cuda(cudaMemcpyAsync(hostCounts.data(), counts, e * sizeof(int), cudaMemcpyDeviceToHost, stream));
            Synchronize();
        }
        detail::MoeBlockTrace *trace = nullptr;
        if (traceBlock) {
            if (layer != 0 || meta || capacity <= 1 || blockTraceDirectory.empty())
                throw std::runtime_error("MoE block trace requires layer zero Eager Prefill");
            blockTrace.reset(new detail::MoeBlockTrace(blockTraceDirectory, tokens, capacity, h, m,
                sharedWidth, e, k, p.rank, p.worldSize, hostCounts));
            blockTrace->Attach(Allocate(blockTrace->Bytes()));
            trace = blockTrace.get();
            if (tokens) trace->Capture("input", x, stream);
            trace->Capture("norm", normalizedHiddenStates, stream);
            trace->Capture("router_logits", logits, stream);
            trace->Capture("selected_experts", ids, stream);
            trace->Capture("routing_weights", prob, stream);
            trace->Capture("gathered_norm", gatheredHiddenStates, stream);
            trace->Capture("gathered_experts", allIds, stream);
            trace->Capture("gathered_weights", allProb, stream);
            trace->Capture("expert_counts", counts, stream);
        }

        const auto order = paging ? paging->Order(layer, hostCounts) : std::vector<int>{};
        size_t width = paging ? paging->Capacity(layer) : 0;
        for (int index = tensorParallel ? 0 : p.rank; index < (paging ? int(order.size()) : e);
             index += tensorParallel ? 1 : p.worldSize) {
            if (paging && size_t(index) % width == 0)
                paging->Prepare(layer, order, index, std::min(order.size(), size_t(index) + width));
            int expert = paging ? order[index] : index;
            if (capacity > 1 && !hostCounts[expert]) continue;
            std::string name = prefix + "mlp.experts." + std::to_string(expert) + ".";
            auto gate = Weight(name + "gateup_proj.weight", {uint64_t(2*m), p.hiddenSize});
            auto down = Weight(name + "down_proj.weight", {p.hiddenSize, uint64_t(m)});
            if (paging)
                paging->TraceUse(layer, expert, map + expert * rows, hostCounts[expert], k, gate, down);
            if (batchInvariant && weights.Offloaded() &&
                (reinterpret_cast<uintptr_t>(gate) % 16 || reinterpret_cast<uintptr_t>(down) % 16))
                throw std::runtime_error("batch-invariant expert weights require 16-byte alignment: " + name);
            if (batchInvariant && capacity == 1) {
                // 只替换专家计算节点；沿用 Index、工作区、stream 及既有捕获/回放生命周期。
                const int *indices = map + expert * rows;
                moe::PackMasked<<<(rows*h+255)/256,256,0,stream>>>(
                    gatheredHiddenStates, indices, counts + expert, packed, rows, h, k);
                Sm70ExpertGemm(packed, gate, nullptr, gateup, rows, 2*m, h, false, stream);
                Swiglu<<<(rows*m+255)/256,256,0,stream>>>(gateup, activated, rows*m, m);
                Sm70ExpertGemm(activated, down, nullptr, expertOutput, rows, h, m, false, stream);
                expertGemmSubmissions += 2;
                moe::ScatterMasked<<<(rows*h+255)/256,256,0,stream>>>(
                    expertOutput, indices, counts + expert, allProb, contributions, rows, h);
            } else if (capacity == 1) {
                moe::DecodeGate<<<(rows*m+255)/256,256,0,stream>>>(
                    gatheredHiddenStates, gate, allIds, activated, rows, h, m, k, expert);
                moe::DecodeDown<<<(rows*h+255)/256,256,0,stream>>>(activated, down, allIds, allProb, contributions, rows, h, m, k, expert);
            } else if (hostCounts[expert]) {
                int count = hostCounts[expert];
                const int *indices = map + expert * rows;
                const std::string entry = trace ? "expert_" + std::to_string(expert) + "_" : "";
                if (trace) trace->Capture(entry + "indices", indices, stream);
                moe::Pack<<<(count*h+255)/256,256,0,stream>>>(gatheredHiddenStates, indices, packed, count, h, k);
                if (trace) trace->Capture(entry + "packed", packed, stream);
                if (batchInvariant)
                    Sm70ExpertGemm(packed, gate, nullptr, gateup, count, 2*m, h, false, stream);
                else Linear(packed, gate, gateup, count, 2*m, h, false);
                if (trace) trace->Capture(entry + "gateup", gateup, stream);
                Swiglu<<<(count*m+255)/256,256,0,stream>>>(gateup, activated, count*m, m);
                if (trace) trace->Capture(entry + "activated", activated, stream);
                if (batchInvariant)
                    Sm70ExpertGemm(activated, down, nullptr, expertOutput, count, h, m, false, stream);
                else Linear(activated, down, expertOutput, count, h, m, false);
                if (batchInvariant) expertGemmSubmissions += 2;
                if (trace) trace->Capture(entry + "down", expertOutput, stream);
                moe::Scatter<<<(count*h+255)/256,256,0,stream>>>(expertOutput, indices, allProb, contributions, count, h);
            }
        }
        if (tensorParallel) {
            // 同一专家的中间通道产生部分输出；先合并 TP 部分结果，再按路由顺序求和。
            Nccl(ncclAllReduce(contributions, localContributions, size_t(capacity) * k * h,
                              ncclHalf, ncclSum, comm, stream));
        } else {
            // EP 每槽位仅一个 rank 写入有效值，不进行跨专家的浮点求和。
            Nccl(ncclReduceScatter(contributions, localContributions, size_t(capacity) * k * h,
                                   ncclHalf, ncclSum, comm, stream));
        }
        if (trace) trace->Capture("local_contributions", localContributions, stream);
        moe::OrderedSum<<<capacity,256,0,stream>>>(localContributions, ids, routed, h, k);
        if (trace) trace->Capture("routed", routed, stream);
        if (tokens) {
            std::string name = prefix + "mlp.shared_expert.";
            Linear(normalizedHiddenStates, Weight(name + "gateup_proj.weight", {uint64_t(2*sharedWidth), p.hiddenSize}),
                gateup, tokens, 2*sharedWidth, h, false);
            if (trace) trace->Capture("shared_gateup", gateup, stream);
            Swiglu<<<(tokens*sharedWidth+255)/256,256,0,stream>>>(gateup, activated, tokens*sharedWidth, sharedWidth);
            if (trace) trace->Capture("shared_activated", activated, stream);
            Linear(activated, Weight(name + "down_proj.weight", {p.hiddenSize, uint64_t(sharedWidth)}),
                shared, tokens, h, sharedWidth, false);
            if (tensorParallel)
                Nccl(ncclAllReduce(shared, shared, size_t(tokens) * h, ncclHalf, ncclSum, comm, stream));
            if (trace) trace->Capture("shared_down", shared, stream);
            Linear(normalizedHiddenStates, Weight(prefix + "mlp.shared_expert_gate.weight", {1, p.hiddenSize}),
                   sharedGate, tokens, 1, h, false);
            if (trace) trace->Capture("shared_gate", sharedGate, stream);
            moe::Finish<<<(tokens*h+255)/256,256,0,stream>>>(x, sharedGate, shared, routed, tokens*h, h, prob, k);
            if (trace) trace->Capture("shared_weighted", shared, stream);
            if (trace) trace->Capture("output", x, stream);
        }
        Cuda(cudaGetLastError());
        return w;
    }

    /**
     * 在 GPU 原地更新一层隐藏状态；单层检查与全模型共用此计算和通信路径。
     * @param layer 层号，调用方已验证。
     * @param tokens 序列长度，受位置范围限制。
     * @param positionBegin 连续位置起点。
     * @param stage 指定 Attention、MLP 或完整层。
     * @param x FP16 [tokens,hidden] 行主序输入/输出，不读回 CPU。
     * @param w 当前请求的 GPU 工作区，同 stream 顺序复用。
     * @param cached true 表示写入当前层 KV，并在 Attention 中读取有效历史。
     * @param decodeMeta Graph 的 GPU 动态位置，EP 另含第三项活动掩码；为空时沿用 Eager 的值参数。
     */
    void RunLayer(uint32_t layer, uint32_t tokens, uint32_t positionBegin, Qwen3LayerStage stage,
                  half *x, const Workspace &w, bool cached = false, const uint32_t *decodeMeta = nullptr,
                  const MoeWorkspace *experts = nullptr) {
        auto &r = *this;
        const auto &p = weights.Plan();
        const uint32_t hidden = p.hiddenSize;
        auto norm = w.norm, qkv = w.qkv, context = w.context, gateup = w.gateup, activated = w.activated;
        auto partial = w.partial;
        const int t = tokens, h = hidden, d = p.headDim, qh = p.queryHeadCount, kh = p.kvHeadCount;
        const int qw = qh * d, kw = kh * d, qkvWidth = qw + 2 * kw, m = p.intermediateCount;
        const std::string prefix = "model.layers." + std::to_string(layer) + ".";
        const bool attention = stage != Qwen3LayerStage::Mlp, mlp = stage != Qwen3LayerStage::Attention;
        if (attention) {
            Norm<<<t,256,0,r.stream>>>(x, r.Weight(prefix + "input_layernorm.weight", {hidden}), norm, h, h, 1, 0, p.rmsNormEps);
            const auto bias = r.Weight(prefix + "self_attn.mergeqkv.bias", {uint64_t(qkvWidth)}, true);
            const auto weight = r.Weight(prefix + "self_attn.mergeqkv.weight", {uint64_t(qkvWidth), hidden});
            if (bias && p.model != ShardModel::DenseQwen3) {
                r.ProjectMoeQkv(layer, t, weight, bias, w);
            } else {
                r.Linear(norm, weight, qkv, t, qkvWidth, h, false);
            }
            if (bias && p.model == ShardModel::DenseQwen3) {
                Bias<<<(t*qkvWidth+255)/256,256,0,r.stream>>>(qkv, bias, t*qkvWidth, qkvWidth);
            }
            if (p.model == ShardModel::DenseQwen3) {
                Norm<<<t*qh,256,0,r.stream>>>(qkv, r.Weight(prefix + "self_attn.q_norm.weight", {uint64_t(d)}), qkv, d, qkvWidth, qh, 0, p.rmsNormEps);
                Norm<<<t*kh,256,0,r.stream>>>(qkv, r.Weight(prefix + "self_attn.k_norm.weight", {uint64_t(d)}), qkv, d, qkvWidth, kh, qw, p.rmsNormEps);
            }
            Rope<<<t*(qh+kh),256,0,r.stream>>>(qkv, qh, kh, d, qkvWidth, positionBegin, p.ropeTheta, decodeMeta);
            if (reload && cached) {
                reload->Wait(2 * layer);
                reload->Wait(2 * layer + 1);
            }
            paged->Run(layer, t, qkv, context, cached, decodeMeta != nullptr);
            if (decodeMeta && p.model == ShardModel::Qwen2Moe)
                MaskIdleAttention<<<(qw+255)/256,256,0,r.stream>>>(context, qw, decodeMeta);
            r.Linear(context, r.Weight(prefix + "self_attn.o_proj.weight", {hidden, uint64_t(qw)}), partial, t, h, qw, true);
            if (auto bias = r.Weight(prefix + "self_attn.o_proj.bias", {hidden}, true)) {
                Bias<<<(t*h+255)/256,256,0,r.stream>>>(partial, bias, t*h, h);
            }
            Cuda(cudaGetLastError());
            if (p.model != ShardModel::Qwen2Moe) r.allReduce.Sum(partial, size_t(t) * h);
            Residual<<<(t*h+255)/256,256,0,r.stream>>>(x, partial, t*h);
        }
        if (mlp) {
            if (p.model == ShardModel::Qwen2MoeTP) {
                if (!experts) throw std::runtime_error("MoE TP requires prepared expert workspace");
                // 普通 TP 的 meta 仅有两项；所有 rank 均活跃，无需 EP 的第三项掩码。
                RunMoe(layer, t, t, x, experts);
                return;
            }
            Norm<<<t,256,0,r.stream>>>(x, r.Weight(prefix + "post_attention_layernorm.weight", {hidden}), norm, h, h, 1, 0, p.rmsNormEps);
            r.Linear(norm, r.Weight(prefix + "mlp.gateup_proj.weight", {uint64_t(2*m), hidden}), gateup, t, 2*m, h, false);
            Swiglu<<<(t*m+255)/256,256,0,r.stream>>>(gateup, activated, t*m, m);
            r.Linear(activated, r.Weight(prefix + "mlp.down_proj.weight", {hidden, uint64_t(m)}), partial, t, h, m, true);
            if (auto bias = r.Weight(prefix + "mlp.down_proj.bias", {hidden}, true)) {
                Bias<<<(t*h+255)/256,256,0,r.stream>>>(partial, bias, t*h, h);
            }
            Cuda(cudaGetLastError());
            r.allReduce.Sum(partial, size_t(t) * h);
            Residual<<<(t*h+255)/256,256,0,r.stream>>>(x, partial, t*h);
        }
        Cuda(cudaGetLastError());
    }

    /**
     * 提交完整 MoE 模型；激活始终留在设备，同层专家缓冲在各层复用。
     * @param ids GPU uint32[t] 输入，空闲 Eager 不读取。
     * @param x FP16 [max(t,1),hidden] 工作区。
     * @param attention 预分配 Attention 工作区。
     * @param experts 预分配整组 EP 工作区。
     * @param logits FP32 [vocab] 输出；空闲 Eager 不写。
     * @param t 本地计算行数；Graph 为一，空闲掩码来自 meta。
     * @param capacity 整组统一的 EP 行数。
     * @param position 本轮绝对位置。
     * @param meta 可空的 GPU [past,position,active]。
     * @param trace 可空的独立数值诊断快照；仅 Eager Begin 允许，逐阶段同 stream 复制。
     * @param sampled 普通 Eager 续算借用的本卡 FP32[1] 槽，图回放使用预先转换的固定输入。
     */
    void EnqueueMoe(const uint32_t *ids, half *x, const Workspace &attention,
                    const MoeWorkspace &experts, float *logits, int t, int capacity,
                    uint32_t position, const uint32_t *meta = nullptr,
                    detail::MoeForwardTrace *trace = nullptr, const float *sampled = nullptr) {
        const auto &p = weights.Plan();
        const int h = p.hiddenSize;
        if (t) Embed<<<(t*h+255)/256,256,0,stream>>>(ids,
            Weight("model.embed_tokens.weight", {p.vocabSize, p.hiddenSize}), x, t*h, h, sampled);
        if (trace) trace->Capture(x, size_t(t)*h, stream);
        weights.FinishLayer(-1);
        for (uint32_t layer = 0; layer < p.layerCount; ++layer) {
            weights.BeginLayer(layer);
            if (t) RunLayer(layer, t, position, Qwen3LayerStage::Attention, x, attention, true, meta);
            if (trace) trace->Capture(x, size_t(t)*h, stream);
            RunMoe(layer, t, capacity, x, &experts, meta, layer == 0 && !blockTraceDirectory.empty());
            weights.FinishLayer(layer);
            if (trace) trace->Capture(x, size_t(t)*h, stream);
            if (pdNotifyFd >= 0 && t) {
                // 一个 Attention 副本在交接协议中为 TP1，通知使用局部 rank 0。
                auto notice = new PDLayerNotice{pdNotifyFd, pdNotifyAddress, pdPrefillKey, 0, layer};
                auto error = cudaLaunchHostFunc(stream, PDNotify, notice);
                if (error != cudaSuccess) { delete notice; Cuda(error); }
            }
        }
        if (t) {
            Norm<<<1,256,0,stream>>>(x + size_t(t-1)*h, Weight("model.norm.weight", {p.hiddenSize}),
                attention.norm, h, h, 1, 0, p.rmsNormEps);
            if (trace) trace->Capture(attention.norm, h, stream);
            Linear(attention.norm, Weight("lm_head.weight", {p.vocabSize, p.hiddenSize}),
                   logits, 1, p.vocabSize, h, true);
        }
        weights.FinishLayer(-1);
        Cuda(cudaGetLastError());
    }

    /**
     * 提交全模型计算，供 Eager 与 Graph 共用；不分配、同步或读回 CPU。
     * @param ids GPU uint32[t] token ID。
     * @param x FP16 [t,hidden] 隐藏状态工作区。
     * @param workspace 与 stream 同生命周期的算子工作区。
     * @param logits FP32 [local_vocab] 最后一个 token 的分片 logits，非采样分块为空。
     * @param t 本轮 token 数；Graph 固定为 1。
     * @param positionBegin Eager 的绝对位置起点。
     * @param cached 是否读写请求 KV。
     * @param decodeMeta Graph 的 GPU uint32[2]={历史长度,绝对位置}，Eager 为空。
     * @param decodeToken 仅单步解码使用的本卡设备结果槽，捕获后地址不变。
     */
    void EnqueueTokens(const uint32_t *ids, half *x, const Workspace &workspace,
                       float *logits, int t, uint32_t positionBegin, bool cached,
                       const uint32_t *decodeMeta = nullptr, const MoeWorkspace *experts = nullptr,
                       const float *decodeToken = nullptr) {
        const auto &p = weights.Plan();
        const int h = p.hiddenSize;
        auto embedding = Weight("model.embed_tokens.weight", {p.vocabSize, p.hiddenSize});
        Embed<<<(t*h+255)/256,256,0,stream>>>(ids, embedding, x, t*h, h, decodeToken);
        Cuda(cudaGetLastError());
        weights.FinishLayer(-1);

        auto *trace = ForwardTrace();
        if (trace) *trace << positionBegin << ' ' << t << ' ';
        for (uint32_t layer = 0; layer < p.layerCount; ++layer) {
            weights.BeginLayer(layer);
            RunLayer(layer, t, positionBegin, Qwen3LayerStage::Full, x, workspace, cached, decodeMeta, experts);
            weights.FinishLayer(layer);
            if (trace) *trace << (layer ? "," : "") << layer << 'F';
            if (pdNotifyFd >= 0) {
                auto notice = new PDLayerNotice{pdNotifyFd, pdNotifyAddress, pdPrefillKey, uint32_t(p.rank), layer};
                auto error = cudaLaunchHostFunc(stream, PDNotify, notice);
                if (error != cudaSuccess) { delete notice; Cuda(error); }
            }
        }
        if (logits) {
            auto finalNorm = Weight("model.norm.weight", {p.hiddenSize});
            auto lmHead = Weight("lm_head.weight", {p.vocabCount, p.hiddenSize});
            Norm<<<1,256,0,stream>>>(x + size_t(t - 1) * h, finalNorm, workspace.norm,
                                    h, h, 1, 0, p.rmsNormEps);
            Linear(workspace.norm, lmHead, logits, 1, p.vocabCount, h, true);
            weights.FinishLayer(-1);
        }
        Cuda(cudaGetLastError());
        if (trace) *trace << '\n';
    }

    /** 销毁请求图后释放其固定地址；调用方须先同步 stream，失败由 worker 整组退出。 */
    void ReleaseGraph() {
        decodeGraph.Invalidate();
        graphQkvPlans.clear();
        if (!graphBuffers.empty()) {
            // SetStream 将 cuBLAS 的用户工作区恢复为默认值，避免释放后继续引用。
            Blas(cublasSetStream(blas, stream));
        }
        for (auto &buffer : graphBuffers) {
            Cuda(cudaFree(buffer));
            buffer = nullptr;
        }
        graphBuffers.clear();
        graphAllocated = 0;
        if (paged) paged->ReleaseGraphScratch();
        graphIds = graphMeta = nullptr;
        graphDecodeToken = nullptr;
        graphX = nullptr;
        graphLogits = nullptr;
        graphScores.reset();
        Cuda(*scoreStatus);
        graphWorkspace = {};
    }

    /** 同步当前 stream 并检查 NCCL 异步错误；失败交给 worker 整组退出。 */
    void Synchronize() {
        Cuda(cudaStreamSynchronize(stream));
        ncclResult_t asynchronous;
        Nccl(ncclCommGetAsyncError(comm, &asynchronous));
        Nccl(asynchronous);
    }

    void ReleaseBuffers() {
        Cuda(cudaStreamSynchronize(stream));
        forwardTrace.reset();
        blockTrace.reset();
        qkvPlans.clear();
        for (auto &buffer : buffers) {
            Cuda(cudaFree(buffer));
            buffer = nullptr;
        }
        buffers.clear();
        allocated = 0;
    }
};

Qwen3LayerExecutor::Qwen3LayerExecutor(const Qwen3DeviceWeights &weights, cudaStream_t stream, ncclComm_t comm,
                                         ProcessAllReduce &allReduce, bool cudaGraph, bool prefixCache,
                                         bool batchInvariant, const hicache::Runtime *cache, int pages,
                                         size_t workspaceLimit)
    : impl(new Impl{weights, stream, comm, allReduce}) {
    if (workspaceLimit && (pages <= 0 || cudaGraph || prefixCache || batchInvariant || cache ||
                           weights.Plan().model == ShardModel::Qwen2Moe || weights.Offloaded()))
        throw std::invalid_argument("scheduled workspace requires resident Eager TP");
    impl->batchWorkspaceLimit = workspaceLimit;
    if (!stream || !comm) {
        throw std::runtime_error("Qwen3 layer requires initialized stream/NCCL");
    }
    if (cudaGraph && weights.Offloaded()) throw std::runtime_error("CPU weight offload requires Eager execution");
    if (batchInvariant) {
        const auto &p = weights.Plan();
        if (p.model != ShardModel::Qwen2Moe || p.hiddenSize % 8 || p.intermediateCount % 8)
            throw std::runtime_error("batch-invariant requires Qwen2 MoE FP16 with 8-aligned expert K dimensions");
        ValidateSm70ExpertGemmDevice();
        for (uint32_t layer = 0; !weights.Offloaded() && layer < p.layerCount; ++layer) {
            for (uint32_t expert = p.rank; expert < p.expertCount; expert += p.worldSize) {
                const auto prefix = "model.layers." + std::to_string(layer) + ".mlp.experts." + std::to_string(expert) + ".";
                const auto gate = impl->Weight(prefix + "gateup_proj.weight", {2 * p.intermediateCount, p.hiddenSize});
                const auto down = impl->Weight(prefix + "down_proj.weight", {p.hiddenSize, p.intermediateCount});
                if (reinterpret_cast<uintptr_t>(gate) % 16 || reinterpret_cast<uintptr_t>(down) % 16)
                    throw std::runtime_error("batch-invariant expert weights require 16-byte alignment: " + prefix);
            }
        }
        impl->batchInvariant = true;
    }
    impl->graphInfo.enabled = cudaGraph;
    impl->prefixInfo.enabled = prefixCache;
    if (cache) impl->host = std::make_shared<hicache::Cache>(*cache);
    if (stream != cudaStreamPerThread) throw std::runtime_error("FT paged KV requires the worker thread default CUDA stream");
    const auto &p = weights.Plan();
    impl->paged.reset(new detail::ProcessPagedKV(p.layerCount, p.queryHeadCount, p.kvHeadCount,
                                                 p.headDim, pages < 0 ? weights.PagedKVPages() : pages));
    impl->prefixInfo.directoryVersion = 2;
    if (const char *trace = std::getenv("WEAVEINFER_MOE_TRACE_DIR")) {
        if (*trace) {
            if (weights.Plan().model != ShardModel::Qwen2Moe || cudaGraph || prefixCache) {
                throw std::runtime_error("MoE forward trace requires Eager with Prefix disabled");
            }
            impl->forwardTraceDirectory = trace;
        }
    }
    if (const char *trace = std::getenv("WEAVEINFER_MOE_BLOCK_TRACE_DIR")) {
        if (*trace) {
            if (weights.Plan().model != ShardModel::Qwen2Moe || cudaGraph || prefixCache ||
                !impl->forwardTraceDirectory.empty()) {
                throw std::runtime_error("MoE block trace requires Eager, no Prefix and no forward trace");
            }
            impl->blockTraceDirectory = trace;
        }
    }
    Blas(cublasCreate(&impl->blas));
    Blas(cublasSetStream(impl->blas, stream));
    Blas(cublasSetMathMode(impl->blas, CUBLAS_DEFAULT_MATH));
    if (weights.Plan().model != ShardModel::DenseQwen3) {
        for (const auto &tensor : weights.Plan().tensors) {
            if (tensor.name.find(".self_attn.mergeqkv.bias") != std::string::npos) {
                Blas(cublasLtCreate(&impl->qkvLt));
                break;
            }
        }
    }
}

void Qwen3LayerExecutor::ReserveMoeSampling(size_t bytes) {
    if (impl->weights.Plan().model != ShardModel::Qwen2Moe || impl->request.active ||
        impl->moeSamplingBytes || impl->graphAllocated || impl->allocated || !bytes || bytes >= (512ULL << 20))
        throw std::runtime_error("invalid MoE sampling reservation");
    impl->moeSamplingBytes = bytes;
}

/** 正常卸载由Clear释放；异常析构不调用可能阻塞的CUDA清理，由worker退出回收上下文。 */
Qwen3LayerExecutor::~Qwen3LayerExecutor() {
    if (impl) (void)impl->paged.release();
}

std::vector<float> Qwen3LayerExecutor::Forward(uint32_t layer, uint32_t tokens, uint32_t hidden,
        uint32_t positionBegin, Qwen3LayerStage stage, const std::vector<float> &input) {
    auto &r = *impl;
    if (r.weights.Plan().model != ShardModel::DenseQwen3) throw std::runtime_error("dense layer requires Qwen3 weights");
    r.Validate(layer, tokens, hidden, positionBegin, stage);
    if (input.size() != uint64_t(tokens) * hidden) {
        throw std::runtime_error("invalid Qwen3 layer input size");
    }
    std::vector<half> host(input.size());
    for (size_t i = 0; i < input.size(); ++i) {
        if (!std::isfinite(input[i]) || std::fabs(input[i]) > 65504) {
            throw std::runtime_error("Qwen3 layer input outside finite FP16 range");
        }
        host[i] = __float2half_rn(input[i]);
    }
    r.weights.BeginLayer(layer);
    // Find 会检查设备绑定；任何算子开始前先验证当前设备与权重一致。
    r.ValidateWeight("model.layers." + std::to_string(layer) + ".input_layernorm.weight", {hidden});
    auto x = static_cast<half*>(r.Allocate(input.size() * 2));
    auto workspace = r.Prepare(tokens, hidden, stage);
    Cuda(cudaMemcpyAsync(x, host.data(), host.size() * 2, cudaMemcpyHostToDevice, r.stream));
    r.RunLayer(layer, tokens, positionBegin, stage, x, workspace);
    r.weights.FinishLayer(layer);
    Cuda(cudaMemcpyAsync(host.data(), x, host.size() * 2, cudaMemcpyDeviceToHost, r.stream));
    r.Synchronize();
    std::vector<float> result(host.size());
    for (size_t i = 0; i < host.size(); ++i) {
        result[i] = __half2float(host[i]);
        if (!std::isfinite(result[i])) {
            throw std::runtime_error("Qwen3 layer produced nonfinite output");
        }
    }
    r.ReleaseBuffers();
    return result;
}

QwenMoeLayerResult Qwen3LayerExecutor::ForwardMoe(uint32_t layer, uint32_t tokens, uint32_t capacity,
        uint32_t positionBegin, Qwen3LayerStage stage, const std::vector<float> &input) {
    auto &r = *impl;
    const auto &p = r.weights.Plan();
    if (p.model != ShardModel::Qwen2Moe || tokens > capacity || input.size() != uint64_t(tokens) * p.hiddenSize ||
        r.request.active || r.graphInfo.enabled || r.prefixInfo.enabled) {
        throw std::runtime_error("invalid MoE layer model/input/state");
    }
    r.Validate(layer, capacity, p.hiddenSize, positionBegin, stage);
    const uint64_t responseElements = uint64_t(tokens) * (3*p.hiddenSize + p.expertCount + 2*p.expertsPerToken) + p.expertCount;
    r.weights.BeginLayer(layer);
    if (responseElements > (protocol::kMaxPayload - 40) / 4) throw std::runtime_error("MoE diagnostic response exceeds protocol limit");
    r.ValidateWeight("model.layers." + std::to_string(layer) + ".input_layernorm.weight", {p.hiddenSize});
    std::vector<half> host(input.size());
    for (size_t i = 0; i < input.size(); ++i) {
        if (!std::isfinite(input[i]) || std::fabs(input[i]) > 65504) throw std::runtime_error("invalid MoE FP16 input");
        host[i] = __float2half_rn(input[i]);
    }
    auto x = static_cast<half*>(r.Allocate(size_t(capacity) * p.hiddenSize * sizeof(half)));
    Cuda(cudaMemsetAsync(x, 0, size_t(capacity) * p.hiddenSize * sizeof(half), r.stream));
    if (tokens) Cuda(cudaMemcpyAsync(x, host.data(), host.size() * sizeof(half), cudaMemcpyHostToDevice, r.stream));
    if (tokens && stage != Qwen3LayerStage::Mlp) {
        auto w = r.Prepare(tokens, p.hiddenSize, Qwen3LayerStage::Attention);
        r.RunLayer(layer, tokens, positionBegin, Qwen3LayerStage::Attention, x, w);
    }
    QwenMoeLayerResult result;
    Impl::MoeWorkspace w{};
    if (stage != Qwen3LayerStage::Attention) {
        w = r.RunMoe(layer, tokens, capacity, x);
        result.allGatherCalls = 3;
        result.reduceScatterCalls = 1;
        result.indexedDecode = capacity == 1;
    }

    r.weights.FinishLayer(layer);
    // 所有诊断读回在同一计算流完成后进行，不参与后端选择或路由决策。
    auto readHalf = [&](const half *device, size_t count) {
        std::vector<half> values(count);
        if (count) Cuda(cudaMemcpyAsync(values.data(), device, count * sizeof(half), cudaMemcpyDeviceToHost, r.stream));
        r.Synchronize();
        std::vector<float> output;
        for (auto value : values) {
            float f = __half2float(value);
            if (!std::isfinite(f)) throw std::runtime_error("nonfinite MoE intermediate/output");
            output.push_back(f);
        }
        return output;
    };
    result.output = readHalf(x, input.size());
    if (stage != Qwen3LayerStage::Attention) {
        result.routerLogits = readHalf(w.logits, size_t(tokens) * p.expertCount);
        result.routingWeights = readHalf(w.prob, size_t(tokens) * p.expertsPerToken);
        result.sharedOutput = readHalf(w.shared, input.size());
        result.routedOutput.resize(input.size());
        result.selectedExperts.resize(size_t(tokens) * p.expertsPerToken);
        result.expertTokens.resize(p.expertCount);
        if (tokens) {
            Cuda(cudaMemcpyAsync(result.routedOutput.data(), w.routed, input.size() * sizeof(float), cudaMemcpyDeviceToHost, r.stream));
            Cuda(cudaMemcpyAsync(result.selectedExperts.data(), w.ids, result.selectedExperts.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost, r.stream));
        }
        Cuda(cudaMemcpyAsync(result.expertTokens.data(), w.counts, p.expertCount * sizeof(uint32_t), cudaMemcpyDeviceToHost, r.stream));
        r.Synchronize();
        for (size_t e = 0; e < result.expertTokens.size(); ++e) {
            if (e % p.worldSize != uint64_t(p.rank)) result.expertTokens[e] = 0;
        }
        for (float value : result.routedOutput) if (!std::isfinite(value)) throw std::runtime_error("nonfinite MoE routed output");
    }
    r.ReleaseBuffers();
    return result;
}

std::vector<float> Qwen3LayerExecutor::Prefill(const std::vector<uint32_t> &tokenIds,
                                             uint32_t positionBegin, std::shared_ptr<const void> *scores) {
    return RunTokens(tokenIds, positionBegin, false, scores);
}

void Qwen3LayerExecutor::AddContext(uint64_t context) {
    auto &r = *impl;
    if (r.request.active || r.graphInfo.enabled || r.prefixInfo.enabled || r.host || r.weights.Offloaded() ||
        (r.weights.Plan().model != ShardModel::DenseQwen3 && r.weights.Plan().model != ShardModel::Qwen2MoeTP))
        throw std::logic_error("unsupported scheduled TP context");
    r.paged->AddContext(context);
}

void Qwen3LayerExecutor::RemoveContext(uint64_t context) {
    impl->paged->RemoveContext(context);
}

void Qwen3LayerExecutor::AppendContext(uint64_t context, uint32_t start, const std::vector<uint32_t> &ids,
                                       const float *token, float *scores, const std::function<void()> &observe) {
    const auto limit = impl->weights.ContextLimit();
    if (!context || start >= limit || ids.size() > limit - start || (token && !scores))
        throw std::invalid_argument("invalid scheduled Qwen3 range");
    impl->paged->SelectContext(context, start);
    try {
        RunTokens(ids, start, true, nullptr, true, token, context, scores, observe);
    } catch (...) {
        impl->paged->DeselectContext();
        throw;
    }
    impl->paged->DeselectContext();
}

std::vector<float> Qwen3LayerExecutor::RunTokens(const std::vector<uint32_t> &tokenIds,
                                               uint32_t positionBegin, bool cached,
                                               std::shared_ptr<const void> *scores, bool deviceOnly,
                                               const float *decodeToken, uint64_t context, float *row,
                                               const std::function<void()> &observe) {
    auto &r = *impl;
    const auto &p = r.weights.Plan();
    const bool kvOnly = deviceOnly && !scores && !context;
    if ((kvOnly && (!cached || !r.awaitingPrefill || decodeToken)) ||
        (decodeToken && (!deviceOnly || !cached || tokenIds.size() != 1)))
        throw std::invalid_argument("invalid device score or decode slot");
    if (p.model == ShardModel::Qwen2Moe) throw std::runtime_error("EP generation requires the joint MoE step");
    if (tokenIds.empty() || tokenIds.size() > kQwen3MaxPromptTokens) {
        throw std::runtime_error("invalid Qwen3 prefill token count");
    }
    r.Validate(0, tokenIds.size(), p.hiddenSize, positionBegin, Qwen3LayerStage::Full);
    if (cached && !context && (!r.request.active || r.request.tokens > r.request.capacity ||
        tokenIds.size() > r.request.capacity - r.request.tokens ||
        positionBegin != r.request.positionBegin + r.request.tokens)) {
        throw std::runtime_error("invalid Qwen3 request cache append");
    }
    if (!p.vocabSize || p.vocabSize > 1048576 || !p.vocabCount ||
        p.vocabCount > (protocol::kMaxPayload - 24) / 4 ||
        p.vocabBegin > p.vocabSize || p.vocabCount > p.vocabSize - p.vocabBegin) {
        throw std::runtime_error("unsupported Qwen3 prefill vocabulary size/slice");
    }
    for (auto id : tokenIds) {
        if (id >= p.vocabSize) {
            throw std::runtime_error("Qwen3 prefill token ID outside vocabulary");
        }
    }

    // 在分配前验证权重绑定设备；共享提交路径内继续核对全部布局。
    r.ValidateWeight("model.embed_tokens.weight", {p.vocabSize, p.hiddenSize});
    const int t = tokenIds.size(), h = p.hiddenSize;
    auto ids = decodeToken ? nullptr : static_cast<uint32_t*>(r.Allocate(tokenIds.size() * sizeof(uint32_t)));
    auto x = static_cast<half*>(r.Allocate(size_t(t) * h * 2));
    auto workspace = r.Prepare(t, h, Qwen3LayerStage::Full);
    Impl::MoeWorkspace experts{};
    if (p.model == ShardModel::Qwen2MoeTP) experts = r.PrepareMoe(t);
    auto logits = context ? row : (kvOnly ? nullptr : r.AllocateScores(false, scores));

    if (!decodeToken)
        Cuda(cudaMemcpyAsync(ids, tokenIds.data(), tokenIds.size() * sizeof(uint32_t), cudaMemcpyHostToDevice, r.stream));
    r.EnqueueTokens(ids, x, workspace, logits, t, positionBegin, cached, nullptr,
                    p.model == ShardModel::Qwen2MoeTP ? &experts : nullptr, decodeToken);

    std::vector<float> result(deviceOnly ? 0 : p.vocabCount);
    if (!deviceOnly)
        Cuda(cudaMemcpyAsync(result.data(), logits, result.size() * sizeof(float), cudaMemcpyDeviceToHost, r.stream));
    r.Synchronize();
    for (float value : result) {
        if (!std::isfinite(value)) {
            throw std::runtime_error("Qwen3 prefill produced nonfinite logits");
        }
    }
    if (observe) observe();
    r.ReleaseBuffers();
    if (cached && !context) {
        r.request.tokens += tokenIds.size();
    }
    return result;
}

std::vector<float> Qwen3LayerExecutor::BeginRequest(const std::vector<uint32_t> &tokenIds,
                                                  uint32_t capacity, uint32_t positionBegin,
                                                  const std::function<bool()> &cancelled) {
    PrepareRequest(tokenIds, capacity, positionBegin, cancelled);
    return ExecutePrefill();
}

uint32_t Qwen3LayerExecutor::PrepareRequest(std::vector<uint32_t> tokenIds, uint32_t capacity,
                                             uint32_t positionBegin, const std::function<bool()> &cancelled) {
    auto &r = *impl;
    const auto &p = r.weights.Plan();
    if (r.request.active) {
        throw std::runtime_error("Qwen3 request already active");
    }
    if (!capacity || capacity > r.weights.ContextLimit() || tokenIds.empty() || tokenIds.size() > kQwen3MaxPromptTokens ||
        tokenIds.size() > capacity || positionBegin > 1048576 || capacity - 1 > 1048576 - positionBegin) {
        throw std::runtime_error("invalid Qwen3 request capacity/position");
    }
    r.Validate(0, tokenIds.size(), p.hiddenSize, positionBegin, Qwen3LayerStage::Full);
    r.ValidateWeight("model.embed_tokens.weight", {p.vocabSize, p.hiddenSize});
    for (auto id : tokenIds) {
        if (id >= p.vocabSize) {
            throw std::runtime_error("Qwen3 prefill token ID outside vocabulary");
        }
    }
    if (capacity > uint64_t(r.paged->PageLen()) * r.paged->MaxPages())
        throw std::runtime_error("Qwen3 request exceeds FT paged pool capacity");
    r.paged->End();
    r.request.active = true;
    r.request.capacity = capacity;
    r.request.positionBegin = positionBegin;
    r.awaitingPrefill = true;
    r.request.tokens = r.RestorePrefix(tokenIds, positionBegin, false, cancelled);
    if (r.request.tokens >= tokenIds.size()) throw std::runtime_error("invalid Qwen3 restored prefix");
    r.pendingPrompt = std::move(tokenIds);
    return r.request.tokens;
}

std::vector<float> Qwen3LayerExecutor::ExecutePrefill(std::shared_ptr<const void> *scores, bool deviceOnly) {
    if (deviceOnly && !scores) throw std::invalid_argument("missing device score owner");
    auto &r = *impl;
    if (!r.request.active || !r.awaitingPrefill || r.request.tokens >= r.pendingPrompt.size())
        throw std::runtime_error("Qwen3 prefill requires a prepared request");

    // 提交前取走输入，异常时禁止重放已经写过部分 KV 的同一后缀。
    std::vector<uint32_t> prompt;
    prompt.swap(r.pendingPrompt);
    std::vector<float> result;
    while (r.request.tokens < prompt.size()) {
        const size_t start = r.request.tokens;
        const size_t end = start + r.PrefillChunk(prompt.size() - start);
        const bool last = end == prompt.size();
        std::vector<uint32_t> block(prompt.begin() + start, prompt.begin() + end);
        // 每块同步成功后 RunTokens 才提交实际 KV 长度。仅末块投影和交付分数。
        result = RunTokens(block, r.request.positionBegin + start, true,
                           last ? scores : nullptr, !last || deviceOnly);
    }
    r.SavePrefix(prompt, r.request.positionBegin);
    r.awaitingPrefill = false;
    return result;
}

std::vector<float> Qwen3LayerExecutor::Decode(uint32_t tokenId, std::shared_ptr<const void> *scores,
                                               const float *decodeToken) {
    if (decodeToken && !scores) throw std::invalid_argument("missing device score owner");
    if (impl->awaitingPrefill) throw std::runtime_error("Qwen3 decode before prefill completion");
    if (impl->pdReceiveKey) throw std::runtime_error("PD KV not committed for computation");
    const auto &request = impl->request;
    if (!request.active) {
        throw std::runtime_error("Qwen3 decode requires active request");
    }
    if (request.tokens >= request.capacity) {
        throw std::runtime_error("Qwen3 request capacity exhausted");
    }
    if (tokenId >= impl->weights.Plan().vocabSize) {
        throw std::runtime_error("Qwen3 prefill token ID outside vocabulary");
    }
    if (impl->graphInfo.enabled) {
        auto result = DecodeGraph(tokenId, scores, decodeToken);
        impl->RecordDecode(tokenId);
        return result;
    }
    auto result = RunTokens({tokenId}, request.positionBegin + request.tokens, true, scores, decodeToken != nullptr, decodeToken);
    impl->RecordDecode(tokenId);
    ++impl->graphInfo.eagerDecodes;
    return result;
}

std::vector<float> Qwen3LayerExecutor::DecodeGraph(uint32_t tokenId, std::shared_ptr<const void> *scores,
                                                    const float *decodeToken) {
    auto &r = *impl;
    r.decodeGraph.RequireWritable(r.stream);
    if (r.decodeGraph.Active() && r.graphDecodeToken != decodeToken)
        throw std::runtime_error("changed Qwen3 graph decode slot");
    if (scores && r.decodeGraph.Active() && !r.graphScores)
        throw std::runtime_error("Qwen3 graph output unavailable");
    const auto &p = r.weights.Plan();
    const uint32_t meta[] = {r.request.tokens, r.request.positionBegin + r.request.tokens};
    r.paged->PrepareDecode(r.request.tokens);
    r.Validate(0, 1, p.hiddenSize, meta[1], Qwen3LayerStage::Full);
    r.ValidateWeight("model.embed_tokens.weight", {p.vocabSize, p.hiddenSize});

    if (!r.decodeGraph.Active()) {
        r.graphDecodeToken = decodeToken;
        if (!decodeToken) r.graphIds = static_cast<uint32_t*>(r.Allocate(sizeof(uint32_t), true));
        r.graphMeta = static_cast<uint32_t*>(r.Allocate(sizeof(meta), true));
        r.graphX = static_cast<half*>(r.Allocate(size_t(p.hiddenSize) * sizeof(half), true));
        r.graphWorkspace = r.Prepare(1, p.hiddenSize, Qwen3LayerStage::Full, true);
        if (p.model == ShardModel::Qwen2MoeTP) r.graphMoe = r.PrepareMoe(1, true);
        r.graphLogits = r.AllocateScores(true, scores ? &r.graphScores : nullptr);
        constexpr size_t blasWorkspaceBytes = 4 * 1024 * 1024;
        Blas(cublasSetWorkspace(r.blas, r.Allocate(blasWorkspaceBytes, true), blasWorkspaceBytes));
    }
    if (!decodeToken) Cuda(cudaMemcpyAsync(r.graphIds, &tokenId, sizeof(tokenId), cudaMemcpyHostToDevice, r.stream));
    Cuda(cudaMemcpyAsync(r.graphMeta, meta, sizeof(meta), cudaMemcpyHostToDevice, r.stream));

    if (!r.decodeGraph.Active()) {
        // 预热只覆盖当前 KV 槽位，不推进有效长度。捕获和回放沿用相同固定地址。
        r.decodeGraph.Capture(r.stream, [&] {
            r.EnqueueTokens(r.graphIds, r.graphX, r.graphWorkspace, r.graphLogits, 1, meta[1], true, r.graphMeta,
                            p.model == ShardModel::Qwen2MoeTP ? &r.graphMoe : nullptr, r.graphDecodeToken);
        }, [&] { r.Synchronize(); });
        ++r.graphInfo.warmups;
        ++r.graphInfo.captures;
    }

    r.decodeGraph.Launch(r.stream);
    std::vector<float> result(decodeToken ? 0 : p.vocabCount);
    if (!decodeToken)
        Cuda(cudaMemcpyAsync(result.data(), r.graphLogits, result.size() * sizeof(float), cudaMemcpyDeviceToHost, r.stream));
    r.Synchronize();
    for (float value : result) {
        if (!std::isfinite(value)) throw std::runtime_error("Qwen3 CUDA Graph produced nonfinite logits");
    }
    r.decodeGraph.Confirm();
    if (scores) *scores = r.decodeGraph.Borrow(r.graphScores);
    ++r.graphInfo.replays;
    ++r.request.tokens;
    return result;
}

std::vector<float> Qwen3LayerExecutor::StepMoe(const QwenMoeStep &step, bool graph,
                                               std::shared_ptr<const void> *scores, const float *decodeToken) {
    auto &r = *impl;
    const auto &p = r.weights.Plan();
    const bool begin = step.action == QwenMoeAction::Begin;
    const bool decode = step.action == QwenMoeAction::Decode;
    const bool prepared = step.action == QwenMoeAction::Prepared;
    Cuda(*r.scoreStatus);
    if (bool(scores) != bool(step.sampleStep) || bool(decodeToken) != (scores && decode && !step.forced) ||
        (scores && !begin && !decode) || p.vocabBegin || p.vocabCount != p.vocabSize)
        throw std::runtime_error("invalid MoE sampling slot or vocabulary");
    if ((!r.forwardTraceDirectory.empty() || !r.blockTraceDirectory.empty()) &&
        (decode || graph || (begin && step.positionBegin != 0))) {
        throw std::runtime_error("MoE forward trace supports only fresh Eager Begin at position zero");
    }
    if (p.model != ShardModel::Qwen2Moe || uint32_t(step.action) > 5 ||
        (graph && (!r.graphInfo.enabled || begin || prepared)) || p.vocabSize > (protocol::kMaxPayload - 4) / 4) {
        throw std::runtime_error("invalid MoE round mode/model/vocabulary");
    }
    r.Validate(0, 1, p.hiddenSize, step.positionBegin, Qwen3LayerStage::Attention);
    std::vector<uint32_t> ids = step.tokenIds;
    for (auto id : ids) if (id >= p.vocabSize) throw std::runtime_error("MoE token outside vocabulary");
    if ((!begin && !decode && !prepared && !ids.empty()) || (decode && ids.size() != 1)) {
        throw std::runtime_error("invalid MoE round token count");
    }
    const auto nextUuid = NextMoeIdentity(r.moeUuid, step);
    if (step.action == QwenMoeAction::End) EndRequest();
    if (step.action == QwenMoeAction::Idle && r.request.active) {
        throw std::runtime_error("active MoE request cannot silently idle");
    }

    if (begin) {
        if (r.request.active || ids.empty() || ids.size() > kQwen3MaxPromptTokens ||
            !step.capacity || step.capacity > r.weights.ContextLimit() || ids.size() > step.capacity ||
            step.positionBegin > 1048576 || step.capacity - 1 > 1048576 - step.positionBegin) {
            throw std::runtime_error("invalid MoE request admission");
        }
        if (step.capacity > uint64_t(r.paged->PageLen()) * r.paged->MaxPages())
            throw std::runtime_error("MoE request exceeds FT paged pool capacity");
        r.request.active = true;
        r.request.capacity = step.capacity;
        r.request.positionBegin = step.positionBegin;
        r.request.tokens = r.RestorePrefix(ids, step.positionBegin);
        ids.erase(ids.begin(), ids.begin() + r.request.tokens);
    }
    if (prepared) {
        if (!r.request.active || r.pdReceiveKey != step.transferKey || ids.size() != r.pdReceiveTokens ||
            ids.size() <= r.request.tokens || step.notifyPath.empty() ||
            step.notifyPath.size() >= sizeof(r.pdNotifyAddress.sun_path) || step.notifyPath.find('\0') != std::string::npos)
            throw std::runtime_error("invalid prepared MoE Prefill");
        r.pdNotifyAddress = {};
        r.pdNotifyAddress.sun_family = AF_UNIX;
        std::memcpy(r.pdNotifyAddress.sun_path, step.notifyPath.c_str(), step.notifyPath.size() + 1);
        r.pdNotifyFd = socket(AF_UNIX, SOCK_DGRAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
        if (r.pdNotifyFd < 0) throw std::runtime_error("cannot create MoE PD layer notification socket");
        r.pdPrefillKey = step.transferKey;
        r.paged->SetPreparedPrefill(true);
        ids.erase(ids.begin(), ids.begin() + r.request.tokens);
    }
    if (decode && (!r.request.active || r.pdReceiveKey || r.request.tokens >= r.request.capacity)) {
        throw std::runtime_error("MoE decode requires active request with capacity");
    }

    // 前缀命中后，各 rank 的后缀长度不同；统一集合通信尺寸，空闲 rank 也参与。
    const uint32_t local = ids.size();
    auto counts = static_cast<uint32_t*>(r.Allocate((p.worldSize + 1) * sizeof(uint32_t)));
    Cuda(cudaMemcpyAsync(counts, &local, sizeof(local), cudaMemcpyHostToDevice, r.stream));
    Nccl(ncclAllGather(counts, counts + 1, 1, ncclUint32, r.comm, r.stream));
    std::vector<uint32_t> peers(p.worldSize);
    Cuda(cudaMemcpyAsync(peers.data(), counts + 1, peers.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost, r.stream));
    r.Synchronize();
    r.ReleaseBuffers();
    const auto capacity = *std::max_element(peers.begin(), peers.end());
    if (!capacity) return {};
    if (capacity > kQwen3MaxPromptTokens || (graph && capacity != 1)) {
        throw std::runtime_error("invalid joint MoE capacity");
    }
    const uint32_t position = local ? r.request.positionBegin + r.request.tokens : 0;
    std::vector<float> result(local && !scores ? p.vocabSize : 0);

    if (graph) {
        // 捕获、预热及首次回放共用一次分配。Hold 可能持有在途接收页，不能推进。
        r.decodeGraph.RequireWritable(r.stream);
        r.paged->PrepareDecode(r.request.tokens, local != 0);
        const uint32_t token = local ? ids[0] : 0;
        const uint32_t meta[] = {local ? r.request.tokens : 0, position, local};
        if (!r.decodeGraph.Active()) {
            r.graphIds = static_cast<uint32_t*>(r.Allocate(sizeof(token), true));
            r.graphMeta = static_cast<uint32_t*>(r.Allocate(sizeof(meta), true));
            r.graphX = static_cast<half*>(r.Allocate(p.hiddenSize * sizeof(half), true));
            r.graphLogits = r.AllocateScores(true, &r.graphScores);
            r.graphWorkspace = r.Prepare(1, p.hiddenSize, Qwen3LayerStage::Attention, true);
            r.graphMoe = r.PrepareMoe(1, true);
            constexpr size_t bytes = 4 * 1024 * 1024;
            Blas(cublasSetWorkspace(r.blas, r.Allocate(bytes, true), bytes));
        }
        if (decodeToken) {
            PrepareMoeGraphId<<<1, 1, 0, r.stream>>>(r.graphIds, decodeToken);
            Cuda(cudaGetLastError());
        } else {
            Cuda(cudaMemcpyAsync(r.graphIds, &token, sizeof(token), cudaMemcpyHostToDevice, r.stream));
        }
        Cuda(cudaMemcpyAsync(r.graphMeta, meta, sizeof(meta), cudaMemcpyHostToDevice, r.stream));
        auto enqueue = [&]() {
            r.EnqueueMoe(r.graphIds, r.graphX, r.graphWorkspace, r.graphMoe,
                         r.graphLogits, 1, 1, 0, r.graphMeta);
        };
        if (!r.decodeGraph.Active()) {
            r.decodeGraph.Capture(r.stream, enqueue, [&] { r.Synchronize(); });
            ++r.graphInfo.warmups;
            ++r.graphInfo.captures;
        }
        r.decodeGraph.Launch(r.stream);
        if (!result.empty()) Cuda(cudaMemcpyAsync(result.data(), r.graphLogits, result.size() * sizeof(float),
                                                  cudaMemcpyDeviceToHost, r.stream));
        r.Synchronize();
        r.decodeGraph.Confirm();
        if (scores) *scores = r.decodeGraph.Borrow(r.graphScores);
        ++r.graphInfo.replays;
    } else {
        const size_t rows = std::max<uint32_t>(1, local);
        auto input = decodeToken ? nullptr : static_cast<uint32_t*>(r.Allocate(rows * sizeof(uint32_t)));
        auto x = static_cast<half*>(r.Allocate(rows * p.hiddenSize * sizeof(half)));
        auto logits = r.AllocateScores(false, scores);
        auto attention = r.Prepare(rows, p.hiddenSize, Qwen3LayerStage::Attention);
        auto experts = r.PrepareMoe(capacity);
        if (local && !r.forwardTraceDirectory.empty()) {
            r.forwardTrace.reset(new detail::MoeForwardTrace(r.forwardTraceDirectory, ids,
                                                           p.hiddenSize, p.layerCount, p.rank));
            r.forwardTrace->Attach(r.Allocate(r.forwardTrace->Bytes()));
        }
        if (local && !decodeToken)
            Cuda(cudaMemcpyAsync(input, ids.data(), ids.size() * sizeof(uint32_t), cudaMemcpyHostToDevice, r.stream));
        r.EnqueueMoe(input, x, attention, experts, logits, local, capacity, position, nullptr,
                     r.forwardTrace.get(), decodeToken);
        if (!result.empty()) Cuda(cudaMemcpyAsync(result.data(), logits, result.size() * sizeof(float),
                                                  cudaMemcpyDeviceToHost, r.stream));
        if (r.forwardTrace) r.forwardTrace->Readback(r.stream);
        if (r.blockTrace) r.blockTrace->Readback(r.stream);
        r.Synchronize();
        if (r.forwardTrace) r.forwardTrace->Save(++r.forwardTraceRound);
        if (r.blockTrace) r.blockTrace->Save(++r.blockTraceRound);
        r.ReleaseBuffers();
        if (decode) ++r.graphInfo.eagerDecodes;
    }
    for (float value : result) if (!std::isfinite(value)) throw std::runtime_error("nonfinite MoE logits");
    r.request.tokens += local;
    if (prepared) {
        r.paged->SetPreparedPrefill(false);
        close(r.pdNotifyFd);
        r.pdNotifyFd = -1;
        r.pdReceiveKey = 0;
    }
    if (begin || prepared) r.SavePrefix(step.tokenIds, r.request.positionBegin);
    if (decode) r.RecordDecode(step.tokenIds.front());
    r.moeUuid = nextUuid;
    return result;
}

std::map<std::string, uint64_t> Qwen3LayerExecutor::CacheStats() const {
    return impl->host ? impl->host->Stats() : std::map<std::string, uint64_t>{};
}

void Qwen3LayerExecutor::EndRequest() {
    auto &r = *impl;
    r.Synchronize();
    if (r.weights.Plan().model != ShardModel::Qwen2Moe) r.ReleaseGraph();
    r.reload.reset();
    r.access.reset();
    r.history.clear();
    if (r.paged) r.paged->End();
    r.pendingPrompt.clear();
    r.awaitingPrefill = false;
    r.request = {};
    r.moeUuid = {};
    r.pdReceiveKey = 0;
    r.pdReceiveTokens = 0;
}

std::vector<PDRegion> Qwen3LayerExecutor::PDStorage(const PDCommand &command) {
    auto &r = *impl;
    if (!command.key) throw std::runtime_error("PD storage key must be nonzero");
    const auto &p = r.weights.Plan();
    if (command.action == PDAction::Initialize) return {};
    if (command.action == PDAction::RestoreLocal) {
        if (!r.request.active || r.pdReceiveKey != command.key || command.tokenIds.size() != r.pdReceiveTokens)
            throw std::runtime_error("invalid local PD prefix restore");
        r.request.tokens = r.RestorePrefix(command.tokenIds, r.request.positionBegin, true);
        return {};
    }
    switch (command.action) {
        case PDAction::Prepare:
            if (r.request.active || !command.tokens || command.tokens > command.capacity ||
                command.capacity > r.weights.ContextLimit() || command.position > 1048576 ||
                command.capacity - 1 > 1048576 - command.position)
                throw std::runtime_error("invalid PD receive capacity/state");
            if (!r.paged->PrepareReceive(command.tokens)) return {};
            r.request.active = true;
            r.request.capacity = command.capacity;
            r.request.positionBegin = command.position;
            r.pdReceiveKey = command.key;
            r.pdReceiveTokens = command.tokens;
            return r.paged->Export(command.key, command.tokens, p.kvHeadBegin);
        case PDAction::Export:
            if (!r.request.active || command.tokens > r.request.tokens)
                throw std::runtime_error("PD export requires valid active KV");
            r.Synchronize();
            return r.paged->Export(command.key, command.tokens, p.kvHeadBegin);
        case PDAction::Commit:
            if (!r.request.active || r.pdReceiveKey != command.key || command.tokens > r.pdReceiveTokens)
                throw std::runtime_error("PD commit identity/range mismatch");
            r.paged->CommitReceive(command.tokens);
            r.request.tokens = command.tokens;
            if (r.access && r.history.size() >= command.tokens) {
                // D 端将重新计算末 Token。只登记已经提交的前缀，避免下一步重复追加。
                r.history.resize(command.tokens);
                r.paged->Record(r.history, r.request.positionBegin);
                hicache::SavePages(r.host, r.access, r.paged->Views(), r.history, r.request.positionBegin,
                                   r.promptSize, r.recorded);
            }
            r.pdReceiveKey = 0;
            return {};
        case PDAction::Release:
            r.paged->ReleaseExport(command.key);
            return {};
        case PDAction::RestorePrefix:
            if (!r.request.active || r.pdReceiveKey != command.key || command.tokens >= r.pdReceiveTokens)
                throw std::runtime_error("invalid PD restored prefix length");
            r.request.tokens = command.tokens;
            return {};
    }
    throw std::runtime_error("unknown PD storage operation");
}

void Qwen3LayerExecutor::PDPrefill(const std::vector<uint32_t> &tokens, uint64_t key, const std::string &notifyPath) {
    auto &r = *impl;
    if (!r.paged || !r.request.active || r.pdReceiveKey != key || tokens.size() != r.pdReceiveTokens ||
        notifyPath.empty() || notifyPath.size() >= sizeof(r.pdNotifyAddress.sun_path))
        throw std::runtime_error("invalid prepared PD Prefill");
    r.pdNotifyAddress = {};
    r.pdNotifyAddress.sun_family = AF_UNIX;
    std::memcpy(r.pdNotifyAddress.sun_path, notifyPath.c_str(), notifyPath.size() + 1);
    r.pdNotifyFd = socket(AF_UNIX, SOCK_DGRAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
    if (r.pdNotifyFd < 0) throw std::runtime_error("cannot create PD notification socket");
    r.pdPrefillKey = key;
    r.paged->SetPreparedPrefill(true);
    // RunTokens 成功返回时已同步该 stream，所有 host callback 都已执行。
    std::vector<uint32_t> suffix(tokens.begin() + r.request.tokens, tokens.end());
    RunTokens(suffix, r.request.positionBegin + r.request.tokens, true);
    close(r.pdNotifyFd);
    r.pdNotifyFd = -1;
    r.paged->SetPreparedPrefill(false);
    r.pdReceiveKey = 0;
    r.SavePrefix(tokens, r.request.positionBegin);
}

void Qwen3LayerExecutor::CheckScoreRelease() const {
    Cuda(*impl->scoreStatus);
}

Qwen3KVUsage Qwen3LayerExecutor::KVUsage() const {
    if (!impl->paged) throw std::runtime_error("KV pressure requires paged cache");
    return impl->paged->Usage();
}

Qwen3RequestInfo Qwen3LayerExecutor::RequestInfo() const {
    auto info = impl->request;
    info.graph = impl->graphInfo;
    info.graph.active = impl->decodeGraph.Active();
    if (!impl->paged) return info;
    info.graph.workspaceBytes = impl->graphAllocated + impl->paged->GraphBytes();
    info.prefix = impl->paged->Info(impl->prefixInfo);
    if (info.active) info.deviceBytes = impl->paged->RequestBytes();
    if (impl->weights.Plan().model == ShardModel::Qwen2Moe) {
        info.reservedKVBytes = info.prefix.poolBytes;
        info.freePages = impl->paged->Usage().freePages;
        info.contextLimit = impl->weights.ContextLimit();
    }
    info.expertGemmSubmissions = impl->expertGemmSubmissions;
    return info;
}

void Qwen3LayerExecutor::ClearPrefixCache(int layer) {
    auto &r = *impl;
    if (r.weights.Plan().model == ShardModel::Qwen2Moe && r.request.active) {
        throw std::runtime_error("cannot clear MoE prefix cache during an active request");
    }
    r.Synchronize();
    if (r.paged) r.paged->ClearPrefix(layer);
    if (r.prefixInfo.enabled) ++r.prefixInfo.clears;
}

void Qwen3LayerExecutor::Clear() {
    if (impl->paged && impl->paged->HasExports())
        throw std::runtime_error("cannot unload model with live PD exports");
    EndRequest();
    ClearPrefixCache();
    impl->ReleaseGraph();
    impl->paged.reset();
    impl->ReleaseBuffers();
    if (impl->prefixVote) {
        Cuda(cudaFree(impl->prefixVote));
        impl->prefixVote = nullptr;
    }
    if (impl->qkvLt) {
        Blas(cublasLtDestroy(impl->qkvLt));
        impl->qkvLt = nullptr;
    }
    if (impl->blas) {
        Blas(cublasDestroy(impl->blas));
        impl->blas = nullptr;
    }
}

} // namespace distributed
} // namespace weaveinfer

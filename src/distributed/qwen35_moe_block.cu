#include "qwen35_moe_block.h"
#include "worker_collective.h"
#include "worker_cuda.h"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <climits>
#include <stdexcept>

namespace weaveinfer::distributed::qwen35_moe {
namespace {

/** 工作区内各段的字节偏移。所有大小计算在启动任何内核和通信之前完成。 */
struct Layout {
    size_t bytes = 0;    ///< 含段间填充的总字节。
    size_t rows;         ///< 全组固定行数，包括各卡填充。
    size_t paths;        ///< 全组路由位置数，每个位置对应一个入选专家。
    size_t hidden;       ///< FP16 隐藏行交换区。
    size_t logits;       ///< 本卡 FP32 路由分数，选完后不再使用。
    size_t ids;          ///< 全组 int32 专家编号，按归属卡、Token 和选择顺序排列。
    size_t scores;       ///< 本卡 FP32 入选权重，始终留在归属卡。
    size_t mid;          ///< 本卡负责路径的 FP16 SwiGLU 中间值。
    size_t results;      ///< 全组各路径的 FP16 返回值，归并后只消费本卡连续区间。
    size_t shared;       ///< 本卡共享专家 FP16 中间值，未配置时占零字节。
    size_t scale;        ///< 本卡共享门控 FP32 分数，未配置时占零字节。

    /** 保证乘积可由设备索引和 CUDA 网格表示。 */
    static size_t Count(size_t a, size_t b) {
        if (b && a > INT_MAX / b) throw std::overflow_error("MoE workspace dimension overflow");
        return a * b;
    }

    /** 只为本次计算保留连续的对齐区间，不持有实际显存。 */
    size_t Take(size_t count, size_t item) {
        if (bytes > SIZE_MAX - 255) throw std::overflow_error("MoE workspace offset");
        const auto offset = (bytes + 255) & ~size_t(255);
        if (count > (SIZE_MAX - offset) / item) throw std::overflow_error("MoE workspace size");
        bytes = offset + count * item;
        return offset;
    }

    Layout(size_t n, int world, int h, int e, int k, int m, int s) {
        if (!n) throw std::invalid_argument("empty MoE capacity");
        rows = Count(n, world);
        paths = Count(rows, k);
        hidden = Take(Count(rows, h), sizeof(half));
        logits = Take(Count(n, e), sizeof(float));
        ids = Take(paths, sizeof(int));
        scores = Take(n * k, sizeof(float));
        mid = Take(Count(paths, m), sizeof(half));
        results = Take(Count(paths, h), sizeof(half));
        shared = Take(Count(n, s), sizeof(half));
        scale = Take(s ? n : 0, sizeof(float));
    }
};

/** 一个 warp 对一个投影行做固定顺序的 FP32 点积，首线程返回总和。 */
__device__ float Dot(const half *x, const half *w, int size) {
    float sum = 0;
    for (size_t i = threadIdx.x % 32; i < size_t(size); i += 32)
        sum = fmaf(__half2float(x[i]), __half2float(w[i]), sum);
    for (int delta = 16; delta; delta >>= 1) sum += __shfl_down_sync(0xffffffff, sum, delta);
    return sum;
}

/** 将本地有效行与已清零的填充行组成固定容量的 NCCL 输入。 */
__global__ void CopyRows(const half *input, half *local, size_t valid, size_t count) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) local[i] = i < valid ? input[i] : __float2half_rn(0);
}

/** 本卡路由器或共享门控的 FP16 线性投影。填充行不会参与有效路由。 */
__global__ void Project(const half *x, const half *w, float *logits, int n, int h, int e) {
    const size_t i = size_t(blockIdx.x) * 8 + threadIdx.x / 32;
    if (i >= size_t(n) * e) return;
    const auto value = Dot(x + i / e * h, w + i % e * h, h);
    if (threadIdx.x % 32 == 0) logits[i] = __half2float(__float2half_rn(value));
}

/** 按概率降序、相同分数按专家编号升序选取。保留无效行和数值故障的通信占位。 */
__global__ void Select(float *logits, int *ids, float *scores, int active, int e, int k,
                       bool normalize, uint32_t *failure) {
    const int row = blockIdx.x;
    auto *values = logits + size_t(row) * e;
    ids += size_t(row) * k;
    scores += size_t(row) * k;
    for (int j = 0; j < k; ++j) {
        ids[j] = -1;
        scores[j] = 0;
    }
    if (row >= active) return;
    float peak = -INFINITY;
    for (int j = 0; j < e; ++j) {
        if (!isfinite(values[j])) {
            atomicExch(failure, 1u);
            return;
        }
        peak = fmaxf(peak, values[j]);
    }

    float total = 0, kept = 0;
    for (int j = 0; j < e; ++j) {
        values[j] = expf(values[j] - peak);
        total += values[j];
    }
    for (int j = 0; j < k; ++j) {
        int best = 0;
        for (int i = 1; i < e; ++i) if (values[i] > values[best]) best = i;
        ids[j] = best;
        scores[j] = values[best];
        kept += values[best];
        values[best] = -1;
    }
    for (int j = 0; j < k; ++j) scores[j] /= normalize ? kept : total;
}

/** 只让持有选中专家的卡读取 Gate/Up。共享专家使用本卡输入及独立投影。 */
__global__ void Activate(const half *x, const int *ids, const half *gate, const half *up, half *mid,
                         size_t count, int h, int m, int k, int rank, int world, size_t stride) {
    const size_t i = size_t(blockIdx.x) * 8 + threadIdx.x / 32;
    if (i >= count) return;
    const int id = ids ? ids[i / m] : 0;
    if (id < 0 || id % world != rank) return;
    const auto *input = x + i / m / k * h;
    const auto offset = size_t(id / world) * stride + i % m * h;
    const float a = Dot(input, gate + offset, h);
    const float b = Dot(input, up + offset, h);
    if (threadIdx.x % 32 == 0) {
        const float value = __half2float(__float2half_rn(a));
        mid[i] = __float2half_rn(value / (1.f + expf(-value)) * __half2float(__float2half_rn(b)));
    }
}

/** 本卡负责的专家写真实值，其他位置显式写零。每条路由只有一个写入非零结果的 Rank。 */
__global__ void Down(const int *ids, const half *mid, const half *weights, half *out,
                     size_t count, int h, int m, int rank, int world, size_t stride) {
    const size_t i = size_t(blockIdx.x) * 8 + threadIdx.x / 32;
    if (i >= count) return;
    const int id = ids[i / h];
    float value = 0;
    if (id >= 0 && id % world == rank)
        value = Dot(mid + i / h * m, weights + size_t(id / world) * stride + i % h * m, m);
    if (threadIdx.x % 32 == 0) out[i] = __float2half_rn(value);
}

/** 在请求归属卡按路由顺序合并，并加上仅本地计算的共享专家结果。 */
__global__ void Combine(const half *returned, const float *scores, const half *shared, const half *down,
                        const float *scale, half *output, size_t count, int h, int k, int s, uint32_t *failure) {
    const size_t i = size_t(blockIdx.x) * 8 + threadIdx.x / 32;
    if (i >= count) return;
    const size_t row = i / h;
    const float local = s ? Dot(shared + row * s, down + i % h * s, s) : 0.f;
    if (threadIdx.x % 32) return;
    float value = 0;
    for (int j = 0; j < k; ++j) {
        const auto path = row * k + j;
        value = fmaf(scores[path], __half2float(returned[path * h + i % h]), value);
    }
    if (s) {
        if (!isfinite(scale[row])) atomicExch(failure, 1u);
        value += __half2float(__float2half_rn(local)) / (1.f + expf(-scale[row]));
    }
    output[i] = __float2half_rn(value);
    if (!isfinite(__half2float(output[i]))) atomicExch(failure, 1u);
}
} // namespace

Block::Block(const Qwen35MoeShardPlan &plan, const Qwen35MoeDeviceWeights &weights,
             size_t layer, int device, ncclComm_t comm, bool prediction)
    : group(WorkerCollective(device, plan.rank, plan.world, comm)), rank(plan.rank), world(plan.world),
      hidden(plan.hidden), experts(plan.experts), topK(plan.topK), width(plan.expertWidth),
      sharedWidth(plan.sharedWidth), normalize(plan.normalize) {
    if (hidden <= 0 || experts <= 0 || topK <= 0 || topK > experts || width <= 0 || width > INT_MAX / 2 || sharedWidth < 0)
        throw std::invalid_argument("invalid MoE block dimensions");
    if (prediction && (!plan.draftLimit || layer || world != 1))
        throw std::invalid_argument("invalid MoE prediction layer");
    const auto base = prediction ? "mtp.layers.0.mlp." : plan.prefix + "layers." + std::to_string(layer) + ".mlp.";
    auto matrix = [&](const std::string &suffix, uint64_t rows, uint64_t cols) {
        const auto &w = weights.At(base + suffix);
        if (w.fp32 || !w.data || w.shape != std::vector<uint64_t>{rows, cols})
            throw std::invalid_argument("invalid MoE matrix: " + base + suffix);
        return w.data;
    };
    router = matrix("gate.weight", experts, hidden);
    if (sharedWidth) {
        sharedGate = matrix("shared_expert.gate_proj.weight", sharedWidth, hidden);
        sharedUp = matrix("shared_expert.up_proj.weight", sharedWidth, hidden);
        sharedDown = matrix("shared_expert.down_proj.weight", hidden, sharedWidth);
        sharedScale = matrix("shared_expert_gate.weight", 1, hidden);
    }

    for (size_t id = rank; id < size_t(experts); id += world) {
        const auto prefix = "experts." + std::to_string(id) + ".";
        const auto *g = matrix(prefix + "gate_up_proj", 2 * width, hidden);
        const auto *d = matrix(prefix + "down_proj", hidden, width);
        const auto index = id / world;
        if (!index) {
            gateUp = g;
            down = d;
            continue;
        }
        const auto gateDistance = reinterpret_cast<uintptr_t>(g) - reinterpret_cast<uintptr_t>(gateUp);
        const auto downDistance = reinterpret_cast<uintptr_t>(d) - reinterpret_cast<uintptr_t>(down);
        if (index == 1) stride = gateDistance / sizeof(half);
        if (!stride || gateDistance != index * stride * sizeof(half) || downDistance != gateDistance)
            throw std::invalid_argument("nonuniform MoE expert stride");
    }
}

size_t Block::Workspace(size_t capacity) const {
    return Layout(capacity, world, hidden, experts, topK, width, sharedWidth).bytes;
}

Routes Block::Forward(const void *input, void *output, size_t active, size_t capacity,
                      void *workspace, size_t bytes, uint32_t *failure, cudaStream_t stream) const {
    const Layout l(capacity, world, hidden, experts, topK, width, sharedWidth);
    if (!workspace || reinterpret_cast<uintptr_t>(workspace) % 256 || bytes < l.bytes || !failure ||
        !stream || active > capacity || (active && (!input || !output)))
        throw std::invalid_argument("invalid MoE block buffers");
    auto *base = static_cast<uint8_t *>(workspace);
    auto *x = reinterpret_cast<half *>(base + l.hidden);
    auto *logits = reinterpret_cast<float *>(base + l.logits);
    auto *ids = reinterpret_cast<int *>(base + l.ids);
    auto *scores = reinterpret_cast<float *>(base + l.scores);
    auto *mid = reinterpret_cast<half *>(base + l.mid);
    auto *results = reinterpret_cast<half *>(base + l.results);
    auto *shared = reinterpret_cast<half *>(base + l.shared);
    auto *scale = reinterpret_cast<float *>(base + l.scale);
    const size_t localRows = capacity * hidden, localPaths = capacity * topK;
    auto *local = x + rank * localRows;
    auto *selected = ids + rank * localPaths;
    auto *returned = results + rank * localPaths * hidden;
    const auto blocks = [](size_t n) { return unsigned((n + 7) / 8); };

    CopyRows<<<(localRows + 255) / 256, 256, 0, stream>>>(static_cast<const half *>(input), local,
                                                       active * hidden, localRows);
    Project<<<blocks(capacity * experts), 256, 0, stream>>>(local, static_cast<const half *>(router),
                                                           logits, capacity, hidden, experts);
    Select<<<capacity, 1, 0, stream>>>(logits, selected, scores, active, experts, topK, normalize, failure);
    RequireWorkerCuda(cudaGetLastError(), "Qwen3.5 MoE route");

    if (group) {
        RequireNccl(ncclAllGather(local, x, localRows, ncclHalf, group, stream), "MoE hidden rows");
        RequireNccl(ncclAllGather(selected, ids, localPaths, ncclInt32, group, stream), "MoE expert ids");
    }
    const auto *gate = static_cast<const half *>(gateUp);
    const auto *up = gate ? gate + size_t(width) * hidden : nullptr;
    Activate<<<blocks(l.paths * width), 256, 0, stream>>>(x, ids, gate, up, mid, l.paths * width,
                                                        hidden, width, topK, rank, world, stride);
    Down<<<blocks(l.paths * hidden), 256, 0, stream>>>(ids, mid, static_cast<const half *>(down), results,
                                                      l.paths * hidden, hidden, width, rank, world, stride);
    RequireWorkerCuda(cudaGetLastError(), "Qwen3.5 MoE expert projections");
    if (group)
        RequireNccl(ncclReduceScatter(results, returned, localPaths * hidden, ncclHalf, ncclSum, group, stream),
                    "MoE return to owner");

    if (active) {
        if (sharedWidth) {
            Project<<<blocks(active), 256, 0, stream>>>(local, static_cast<const half *>(sharedScale), scale,
                                                       active, hidden, 1);
            Activate<<<blocks(active * sharedWidth), 256, 0, stream>>>(local, nullptr,
                static_cast<const half *>(sharedGate), static_cast<const half *>(sharedUp), shared,
                active * sharedWidth, hidden, sharedWidth, 1, 0, 1, 0);
        }
        Combine<<<blocks(active * hidden), 256, 0, stream>>>(returned, scores, shared,
            static_cast<const half *>(sharedDown), scale, static_cast<half *>(output), active * hidden,
            hidden, topK, sharedWidth, failure);
        RequireWorkerCuda(cudaGetLastError(), "Qwen3.5 MoE combine");
    }
    return {selected, scores, returned};
}

} // namespace weaveinfer::distributed::qwen35_moe

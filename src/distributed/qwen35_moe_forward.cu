#include "qwen35_moe_forward.h"
#include "qwen35_moe_math.cuh"
#include <algorithm>
#include <climits>

namespace weaveinfer::distributed::qwen35_moe {
namespace {

/** 由本轮共同容量决定的显存布局。当前层完成后才允许在同一流上复用临时区。 */
struct Layout {
    size_t stride;  ///< 单组 FP16 隐藏行的 256 字节对齐跨度。
    size_t work;    ///< 三组隐藏行之后的逐层复用区大小。

    Layout(const Model &model, uint32_t capacity) {
        const auto &c = model.Config();
        if (!capacity || !c.hidden || !c.vocab || c.layers.empty() || uint64_t(capacity) * c.hidden > INT_MAX)
            throw std::invalid_argument("invalid MoE forward dimensions");
        stride = (size_t(capacity) * c.hidden * sizeof(half) + 255) & ~size_t(255);
        work = std::max(FullBytes(c, capacity), LinearBytes(c, capacity));
        for (size_t i = 0; i < c.layers.size(); ++i) {
            const auto &layer = model.At(i);
            if (const auto *block = std::get_if<Block>(&layer.feedForward)) {
                work = std::max(work, block->Workspace(capacity));
            } else {
                const size_t count = size_t(capacity) * layer.plan.denseWidth;
                if (!count || count > INT_MAX) throw std::overflow_error("MoE local MLP dimension");
                work = std::max(work, count * 2 * sizeof(half));
            }
        }
        if (stride > (SIZE_MAX - work) / 3) throw std::overflow_error("MoE forward workspace");
    }

    size_t Bytes() const { return stride * 3 + work; }
};

/** 设备结果槽优先于占位编号。坏 ID 只读取安全行并标记失败，保证本轮其他卡仍可完成通信。 */
__global__ void Embed(const Position *positions, const half *table, half *hidden, int count, int width,
                      int vocab, uint32_t *failure) {
    const size_t i = size_t(blockIdx.x) * 256 + threadIdx.x;
    if (i >= size_t(count)) return;
    const auto row = positions[i / width];
    uint32_t id = row.id;
    if (row.local) {
        const auto token = *row.local;
        id = isfinite(token) && token >= 0 && token < float(vocab) && truncf(token) == token
             ? uint32_t(token) : UINT32_MAX;
    }
    if (id >= uint32_t(vocab)) {
        atomicExch(failure, 1u);
        id = 0;
    }
    hidden[i] = table[size_t(id) * width + i % width];
}

/** 每个 warp 在一行上归一化。末层只将待采样位置写入紧凑行，其余位置已更新缓存。 */
__global__ void Normalize(const half *x, const float *weight, half *out, int rows, int width, float epsilon,
                          const Position *selected, uint32_t *failure) {
    const size_t row = size_t(blockIdx.x) * 8 + threadIdx.x / 32;
    if (row >= size_t(rows)) return;
    const uint32_t dest = selected ? selected[row].sample : uint32_t(row);
    if (dest == UINT32_MAX) return;
    const int lane = threadIdx.x % 32;
    x += row * width;
    out += size_t(dest) * width;
    float squares = 0;
    for (size_t d = lane; d < size_t(width); d += 32) {
        const auto value = __half2float(x[d]);
        squares = fmaf(value, value, squares);
    }
    const float inv = rsqrtf(WarpSum(squares) / width + epsilon);
    for (size_t d = lane; d < size_t(width); d += 32)
        out[d] = CheckedHalf(__half2float(x[d]) * inv * (1.f + weight[d]), failure);
}

/** 投影后的 FP16 残差更新，非有限状态反馈给归属卡。 */
__global__ void Residual(half *hidden, const half *add, int count, uint32_t *failure) {
    const size_t i = size_t(blockIdx.x) * 256 + threadIdx.x;
    if (i < size_t(count))
        hidden[i] = CheckedHalf(__half2float(hidden[i]) + __half2float(add[i]), failure);
}

/** 本地稠密前馈例外层执行 SiLU(Gate) * Up，不参加专家交换。 */
__global__ void ActivateLocal(half *gate, const half *up, int count, uint32_t *failure) {
    const size_t i = size_t(blockIdx.x) * 256 + threadIdx.x;
    if (i < size_t(count)) {
        const auto value = __half2float(gate[i]);
        gate[i] = CheckedHalf(value / (1.f + expf(-value)) * __half2float(up[i]), failure);
    }
}

/** 拒绝发布非有限的词表分数，不改变有效分布。 */
__global__ void ValidateScores(const float *logits, size_t count, uint32_t *failure) {
    const size_t i = size_t(blockIdx.x) * 256 + threadIdx.x;
    if (i < count && !isfinite(logits[i])) atomicExch(failure, 1u);
}

} // namespace

size_t ForwardBytes(const Model &model, uint32_t capacity) {
    return Layout(model, capacity).Bytes();
}

void Forward(const Model &model, const BatchIndex &batch, uint32_t capacity, cublasHandle_t blas,
             void *scratch, size_t bytes, float *logits, size_t elements, uint32_t *failure) {
    const Layout layout(model, capacity);
    const auto &c = model.Config();
    const auto rows = batch.Rows(), samples = batch.Samples();
    const size_t scores = size_t(samples) * c.vocab;
    if (!batch.HasInput() || !batch.Compatible(c) || rows > capacity || !scratch || !failure ||
        reinterpret_cast<uintptr_t>(scratch) % 256 || bytes < layout.Bytes() ||
        scores > elements || scores > INT_MAX || (scores && !logits))
        throw std::invalid_argument("invalid MoE forward inputs");
    const auto stream = batch.Stream();
    CheckBlas(blas, stream);
    auto *base = static_cast<uint8_t *>(scratch);
    auto *hidden = reinterpret_cast<half *>(base);
    auto *normalized = reinterpret_cast<half *>(base + layout.stride);
    auto *projection = reinterpret_cast<half *>(base + 2 * layout.stride);
    auto *work = base + 3 * layout.stride;
    const auto count = rows * c.hidden;
    const auto blocks = [](size_t n) { return unsigned((n + 255) / 256); };
    RequireWorkerCuda(cudaMemsetAsync(failure, 0, sizeof(uint32_t), stream), "reset MoE forward status");
    if (rows) {
        Embed<<<blocks(count), 256, 0, stream>>>(batch.Positions(), static_cast<const half *>(model.Embedding()),
                                                hidden, count, c.hidden, c.vocab, failure);
        RequireWorkerCuda(cudaGetLastError(), "MoE embedding");
    }

    const auto norm = [&](const float *gain, const Position *selected = nullptr) {
        Normalize<<<(rows + 7) / 8, 256, 0, stream>>>(hidden, gain, normalized, rows, c.hidden, c.epsilon,
                                                      selected, failure);
        RequireWorkerCuda(cudaGetLastError(), "MoE RMSNorm");
    };
    const auto add = [&] {
        Residual<<<blocks(count), 256, 0, stream>>>(hidden, projection, count, failure);
        RequireWorkerCuda(cudaGetLastError(), "MoE residual");
    };

    for (size_t i = 0; i < c.layers.size(); ++i) {
        const auto &layer = model.At(i);
        if (rows) {
            norm(layer.before);
            const auto attention = layer.plan.full ? FullForward : LinearForward;
            attention(model, i, batch, blas, normalized, projection, work, layout.work, failure);
            add();
            norm(layer.after);
        }
        if (const auto *block = std::get_if<Block>(&layer.feedForward)) {
            block->Forward(normalized, projection, rows, capacity, work, layout.work, failure, stream);
        } else if (rows) {
            const auto &mlp = std::get<LocalMlp>(layer.feedForward);
            const auto width = layer.plan.denseWidth;
            const auto mid = rows * width;
            auto *gate = reinterpret_cast<half *>(work);
            auto *up = gate + mid;
            Multiply(blas, rows, width, c.hidden, normalized, mlp.gate, gate);
            Multiply(blas, rows, width, c.hidden, normalized, mlp.up, up);
            ActivateLocal<<<blocks(mid), 256, 0, stream>>>(gate, up, mid, failure);
            RequireWorkerCuda(cudaGetLastError(), "MoE local SiLU");
            Multiply(blas, rows, c.hidden, width, gate, mlp.down, projection);
        }
        if (rows) add();
    }

    if (samples) {
        norm(model.Norm(), batch.Positions());
        Multiply(blas, samples, c.vocab, c.hidden, normalized, model.Output(), logits, true);
        ValidateScores<<<blocks(scores), 256, 0, stream>>>(logits, scores, failure);
        RequireWorkerCuda(cudaGetLastError(), "MoE output projection");
    }
}

} // namespace weaveinfer::distributed::qwen35_moe

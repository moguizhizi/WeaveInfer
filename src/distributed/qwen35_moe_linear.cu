#include "qwen35_moe_attention.h"
#include "qwen35_moe_math.cuh"
#include <climits>

namespace weaveinfer::distributed::qwen35_moe {
namespace {

/**
 * 中间前缀按槽内环形顺序存放，当前活动区只保留最后一行状态。
 * @param base 活动区中本线程负责的通道或矩阵列。
 * @param span 该请求本层的实际位置及快照布局。
 * @param keep 本轮保留位置数，必须小于验证宽度。
 * @return 当前线程在对应前缀快照中的写入起点。
 */
__device__ inline half *Snapshot(half *base, const Span &span, uint32_t keep) {
    const auto bank = (span.bank + keep) % span.banks;
    return base + (int64_t(bank) - span.bank) * int64_t(span.stride);
}

/** 一线程维护一条请求的一个通道，窗口从左到右保存最近的原始 QKV 投影，首轮左侧补零。 */
__global__ void Convolve(const Span *spans, int requests, half *qkv, const float *weight, int width, int kernel,
                         uint32_t *failure) {
    const size_t i = size_t(blockIdx.x) * 256 + threadIdx.x;
    if (i >= size_t(requests) * width) return;
    const auto span = spans[i / width];
    const size_t channel = i % width;
    if (!span.count) {
        qkv[size_t(span.offset) * width + channel] = __float2half_rn(0.f);
        return;
    }
    auto *window = static_cast<half *>(span.state.conv) + channel * kernel;
    const auto *w = weight + channel * kernel;
    for (uint32_t j = 0; j < span.count; ++j) {
        auto *row = qkv + size_t(span.offset + j) * width + channel;
        float sum = 0;
        for (int d = 0; d < kernel - 1; ++d) {
            window[d] = window[d + 1];
            sum = fmaf(__half2float(window[d]), w[d], sum);
        }
        window[kernel - 1] = *row;
        if (span.banks && j + 1 < span.count) {
            auto *copy = Snapshot(window, span, j + 1);
            for (int d = 0; d < kernel; ++d) copy[d] = window[d];
        }
        sum = fmaf(__half2float(*row), w[kernel - 1], sum);
        *row = CheckedHalf(sum / (1.f + expf(-sum)), failure);
    }
}

/** 每个键头只归一化一次 Q、K，并为对应的每个值头计算 FP32 衰减率和更新率。 */
__global__ void Parameters(const half *qkv, const half *a, const half *b, const float *logA, const float *bias,
                           float *unit, float2 *rates, int rows, int keys, int values, int kd, int width,
                           float epsilon, uint32_t *failure) {
    const size_t i = size_t(blockIdx.x) * 8 + threadIdx.x / 32;
    if (i >= size_t(rows) * keys) return;
    const int lane = threadIdx.x % 32;
    const auto row = i / keys;
    const int group = values / keys;
    const auto *q = qkv + row * width + (i % keys) * kd;
    const auto *k = q + keys * kd;
    float qq = 0, kk = 0;
    for (int d = lane; d < kd; d += 32) {
        const float x = __half2float(q[d]), y = __half2float(k[d]);
        qq = fmaf(x, x, qq);
        kk = fmaf(y, y, kk);
    }
    const float scale = rsqrtf(float(kd));
    const float qi = rsqrtf(WarpSum(qq) / kd + epsilon) * scale * scale;
    const float ki = rsqrtf(WarpSum(kk) / kd + epsilon) * scale;
    auto *dst = unit + i * 2 * kd;
    for (int d = lane; d < kd; d += 32) {
        dst[d] = __half2float(q[d]) * qi;
        dst[kd + d] = __half2float(k[d]) * ki;
    }
    for (int j = lane; j < group; j += 32) {
        const size_t id = i * group + j;
        const int head = int(id % values);
        const float delta = __half2float(a[id]) + bias[head];
        const float beta = __half2float(b[id]);
        const float step = fmaxf(delta, 0.f) + log1pf(expf(-fabsf(delta)));
        const float decay = expf(-expf(logA[head]) * step);
        if (!isfinite(delta) || !isfinite(beta) || !isfinite(decay)) atomicExch(failure, 1u);
        rates[id] = make_float2(decay, 1.f / (1.f + expf(-beta)));
    }
}

/**
 * 一个 warp 独占一个请求、值头和输出列。S 的布局为 [值头, 键宽, 值宽]。
 * 依次更新 S = decay*S + k*(beta*(v - k^T*(decay*S)))，输出为 q^T*S。
 * 每步对下一位置使用的 S 做 FP16 舍入，使分块边界不额外改变递归精度。
 */
__global__ void Recur(const Span *spans, int requests, const half *qkv, const float *unit, const float2 *rates,
                      half *core, int keys, int values, int kd, int vd, int width, uint32_t *failure) {
    const size_t i = size_t(blockIdx.x) * 8 + threadIdx.x / 32;
    if (i >= size_t(requests) * values * vd) return;
    const auto span = spans[i / (values * vd)];
    const int lane = threadIdx.x % 32;
    const int column = int(i % vd), head = int(i / vd % values);
    if (!span.count) {
        // 空区间只写工作区，构造状态地址前退出，不能使用真实请求的卷积历史或递归矩阵。
        if (!lane) core[(size_t(span.offset) * values + head) * vd + column] = __float2half_rn(0.f);
        return;
    }
    const int key = head / (values / keys);
    auto *state = static_cast<half *>(span.state.state) + size_t(head) * kd * vd + column;
    float previous[8];
    for (int d = lane; d < kd; d += 32) previous[d / 32] = __half2float(state[size_t(d) * vd]);

    for (uint32_t j = 0; j < span.count; ++j) {
        const size_t row = span.offset + j;
        const size_t id = row * values + head;
        const auto *q = unit + (row * keys + key) * 2 * kd;
        const auto *k = q + kd;
        const auto rate = rates[id];
        float memory = 0;
        for (int d = lane; d < kd; d += 32) {
            previous[d / 32] *= rate.x;
            memory = fmaf(k[d], previous[d / 32], memory);
        }
        const float v = __half2float(qkv[row * width + 2 * keys * kd + head * vd + column]);
        const float diff = rate.y * (v - WarpSum(memory));
        float sum = 0;
        for (int d = lane; d < kd; d += 32) {
            const float updated = fmaf(k[d], diff, previous[d / 32]);
            previous[d / 32] = __half2float(CheckedHalf(updated, failure));
            sum = fmaf(q[d], updated, sum);
        }
        if (span.banks && j + 1 < span.count) {
            auto *copy = Snapshot(state, span, j + 1);
            for (int d = lane; d < kd; d += 32) copy[size_t(d) * vd] = __float2half_rn(previous[d / 32]);
        }
        const float result = WarpSum(sum);
        if (!lane) core[id * vd + column] = CheckedHalf(result, failure);
    }
    for (int d = lane; d < kd; d += 32) state[size_t(d) * vd] = __float2half_rn(previous[d / 32]);
}

/** 按值头做 RMSNorm，直接乘该层增益与 SiLU 门。此处的权重不加一。 */
__global__ void Gate(half *core, const half *z, const float *gain, int heads, int dim, float eps,
                     uint32_t *failure) {
    const size_t i = size_t(blockIdx.x) * 8 + threadIdx.x / 32;
    if (i >= size_t(heads)) return;
    const int lane = threadIdx.x % 32;
    core += i * dim;
    z += i * dim;
    float sum = 0;
    for (int d = lane; d < dim; d += 32) {
        const auto x = __half2float(core[d]);
        sum = fmaf(x, x, sum);
    }
    const float inv = rsqrtf(WarpSum(sum) / dim + eps);
    for (int d = lane; d < dim; d += 32) {
        const float g = __half2float(z[d]);
        core[d] = CheckedHalf(__half2float(core[d]) * inv * gain[d] * (g / (1.f + expf(-g))), failure);
    }
}

} // namespace

size_t LinearBytes(const Qwen35MoeText &c, uint32_t rows) {
    if (!rows || rows > INT_MAX || !c.hidden || c.hidden > INT_MAX || !c.keyDim || c.keyDim > 256 ||
        !c.keyHeads || !c.valueHeads || c.valueHeads % c.keyHeads || !c.valueDim || !c.kernel || c.kernel > INT_MAX)
        throw std::invalid_argument("unsupported MoE linear attention dimensions");
    const auto k = uint64_t(c.keyHeads) * c.keyDim, v = uint64_t(c.valueHeads) * c.valueDim;
    if (k > INT_MAX || v > INT_MAX || (2 * k + v) * rows > INT_MAX)
        throw std::overflow_error("MoE linear attention index");
    const auto stride = 2 * k * sizeof(float) + c.valueHeads * sizeof(float2) +
                        (2 * k + 3 * v + 2ull * c.valueHeads) * sizeof(half);
    if (stride > SIZE_MAX / rows) throw std::overflow_error("MoE linear attention scratch");
    return size_t(stride * rows);
}

void LinearForward(const Model &model, size_t layer, const BatchIndex &batch, cublasHandle_t blas,
                   const void *input, void *output, void *scratch, size_t bytes, uint32_t *failure) {
    const auto &c = model.Config();
    const auto &bound = model.At(layer);
    const auto &w = std::get<Linear>(bound.attention);
    const auto *spans = batch.Spans(bound.plan.state);
    const auto rows = batch.Rows();
    if (!rows) return;
    if (!input || !output || !scratch || !failure || !batch.Compatible(c) ||
        reinterpret_cast<uintptr_t>(scratch) % alignof(float2) || bytes < LinearBytes(c, rows))
        throw std::invalid_argument("invalid MoE linear attention buffers");
    const auto stream = batch.Stream();
    CheckBlas(blas, stream);
    const auto k = c.keyHeads * c.keyDim, v = c.valueHeads * c.valueDim;
    const auto width = 2 * k + v;
    auto *unit = static_cast<float *>(scratch);
    auto *rates = reinterpret_cast<float2 *>(unit + size_t(rows) * 2 * k);
    auto *qkv = reinterpret_cast<half *>(rates + size_t(rows) * c.valueHeads);
    auto *z = qkv + size_t(rows) * width;
    auto *a = z + size_t(rows) * v;
    auto *b = a + size_t(rows) * c.valueHeads;
    auto *core = b + size_t(rows) * c.valueHeads;

    Multiply(blas, rows, width, c.hidden, input, w.qkv, qkv);
    Multiply(blas, rows, v, c.hidden, input, w.z, z);
    Multiply(blas, rows, c.valueHeads, c.hidden, input, w.a, a);
    Multiply(blas, rows, c.valueHeads, c.hidden, input, w.b, b);
    const auto blocks = [](unsigned n) { return (n + 7) / 8; };
    const auto requests = batch.Requests();
    Convolve<<<(requests * width + 255) / 256, 256, 0, stream>>>(spans, requests, qkv, w.conv, width, c.kernel, failure);
    Parameters<<<blocks(rows * c.keyHeads), 256, 0, stream>>>(qkv, a, b, w.logA, w.delta, unit, rates, rows,
        c.keyHeads, c.valueHeads, c.keyDim, width, c.epsilon, failure);
    Recur<<<blocks(requests * v), 256, 0, stream>>>(spans, requests, qkv, unit, rates, core,
        c.keyHeads, c.valueHeads, c.keyDim, c.valueDim, width, failure);
    Gate<<<blocks(rows * c.valueHeads), 256, 0, stream>>>(core, z, w.norm, rows * c.valueHeads, c.valueDim,
        c.epsilon, failure);
    RequireWorkerCuda(cudaGetLastError(), "MoE gated delta attention");
    Multiply(blas, rows, c.hidden, v, core, w.output, output);
}

} // namespace weaveinfer::distributed::qwen35_moe

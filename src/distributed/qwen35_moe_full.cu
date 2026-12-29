#include "qwen35_moe_attention.h"
#include "qwen35_moe_math.cuh"
#include <climits>

namespace weaveinfer::distributed::qwen35_moe {
namespace {

/** 一组线程处理一个查询头或一个 KV 头。对 Q、K 做 RMSNorm 和部分旋转，V 保留原投影。 */
__global__ void Append(half *query, const half *key, const half *value, const float *qn, const float *kn,
                       const Position *positions, const Page *pages, int pageSize, int rows,
                       int queries, int kv, int dim, int rotary, float theta, float scale, float eps,
                       uint32_t *failure) {
    const int lane = threadIdx.x % 32;
    const size_t i = size_t(blockIdx.x) * 8 + threadIdx.x / 32;
    const size_t row = i / (queries + kv);
    if (row >= size_t(rows)) return;
    const int head = int(i % (queries + kv));
    const auto token = positions[row];
    if (token.pageBase == UINT32_MAX) return; // 整个 warp 跳过补齐行，不读写任何请求页。
    const bool isKey = head >= queries;
    const auto *gain = isKey ? kn : qn;
    half *dest;
    const half *src;
    if (isKey) {
        const auto page = pages[token.pageBase + token.position / pageSize];
        const size_t offset = (size_t(token.position % pageSize) * kv + (head - queries)) * dim;
        const size_t val = (row * kv + (head - queries)) * dim;
        dest = static_cast<half *>(page.key) + offset;
        src = key + val;
        for (int d = lane; d < dim; d += 32)
            (static_cast<half *>(page.value) + offset)[d] = CheckedHalf(__half2float(value[val + d]), failure);
    } else {
        dest = query + (row * queries + head) * (2 * dim);
        src = dest;
    }

    float squares = 0;
    for (int d = lane; d < dim; d += 32) {
        const float x = __half2float(src[d]);
        squares = fmaf(x, x, squares);
    }
    const float inv = rsqrtf(WarpSum(squares) / dim + eps);
    __syncwarp();
    for (int d = lane; d < rotary / 2; d += 32) {
        const int other = d + rotary / 2;
        const float a = __half2float(src[d]) * inv * (1 + gain[d]);
        const float b = __half2float(src[other]) * inv * (1 + gain[other]);
        const float angle = (float(token.position) / scale) * powf(theta, -2.f * d / rotary);
        float sine, cosine;
        sincosf(angle, &sine, &cosine);
        dest[d] = CheckedHalf(a * cosine - b * sine, failure);
        dest[other] = CheckedHalf(b * cosine + a * sine, failure);
    }
    for (int d = rotary + lane; d < dim; d += 32)
        dest[d] = CheckedHalf(__half2float(src[d]) * inv * (1 + gain[d]), failure);
}

/**
 * 每个 warp 沿本请求历史逐位置更新稳定 Softmax 的最大值、分母和加权值。
 * 同一块内允许多个请求，当前位置之后的 K、V 即使已写入也不可见。一次遍历不分配注意力分数矩阵。
 */
__global__ void Attend(const half *query, half *context, const Position *positions, const Page *pages,
                       int pageSize, int rows, int queries, int kv, int dim, uint32_t *failure) {
    const int lane = threadIdx.x % 32;
    const size_t i = size_t(blockIdx.x) * 8 + threadIdx.x / 32;
    if (i >= size_t(rows) * queries) return;
    const auto token = positions[i / queries];
    if (token.pageBase == UINT32_MAX) {
        for (int d = lane; d < dim; d += 32) context[i * dim + d] = __float2half_rn(0.f);
        return;
    }
    const int head = int(i % queries) / (queries / kv);
    const auto *q = query + i * (2 * dim);
    const float factor = rsqrtf(float(dim));
    float peak = -INFINITY, mass = 0;
    float weighted[8] = {};
    for (uint32_t j = 0; j <= token.position; ++j) {
        const auto page = pages[token.pageBase + j / pageSize];
        const size_t offset = (size_t(j % pageSize) * kv + head) * dim;
        const auto *k = static_cast<const half *>(page.key) + offset;
        const auto *v = static_cast<const half *>(page.value) + offset;
        float partial = 0;
        for (int d = lane; d < dim; d += 32)
            partial = fmaf(__half2float(q[d]), __half2float(k[d]), partial);
        const float score = WarpSum(partial) * factor;
        const float next = fmaxf(peak, score);
        const float prior = expf(peak - next), weight = expf(score - next);
        mass = mass * prior + weight;
        peak = next;
        for (int d = lane; d < dim; d += 32)
            weighted[d / 32] = fmaf(weight, __half2float(v[d]), prior * weighted[d / 32]);
    }
    for (int d = lane; d < dim; d += 32) {
        const float gate = 1.f / (1.f + expf(-__half2float(q[dim + d])));
        context[i * dim + d] = CheckedHalf(weighted[d / 32] / mass * gate, failure);
    }
}

} // namespace

size_t FullBytes(const Qwen35MoeText &c, uint32_t rows) {
    if (!rows || rows > INT_MAX || !c.headDim || c.headDim > 256 || !c.queries || !c.kv ||
        c.queries % c.kv || !c.rotary || c.rotary > c.headDim || c.rotary % 2 ||
        !c.hidden || c.hidden > INT_MAX || uint64_t(c.queries) * c.headDim * 2 > INT_MAX ||
        uint64_t(rows) * (c.queries + c.kv) > INT_MAX)
        throw std::invalid_argument("unsupported MoE full attention dimensions");
    const auto stride = (3ull * c.queries + 2ull * c.kv) * c.headDim * sizeof(half);
    if (stride > SIZE_MAX / rows) throw std::overflow_error("MoE full attention scratch");
    return size_t(stride * rows);
}

void FullForward(const Model &model, size_t layer, const BatchIndex &batch, cublasHandle_t blas,
                 const void *input, void *output, void *scratch, size_t bytes, uint32_t *failure) {
    const auto &c = model.Config();
    const auto &bound = model.At(layer);
    const auto &w = std::get<Full>(bound.attention);
    if (!batch.Compatible(c)) throw std::invalid_argument("invalid MoE full attention layout");
    RunFull(c, w, {batch.Positions(), batch.Pages(bound.plan.state), batch.PageSize(), batch.Rows(), batch.Stream()},
            blas, input, output, scratch, bytes, failure, false);
}

void RunFull(const Qwen35MoeText &c, const Full &w, FullInput batch, cublasHandle_t blas,
             const void *input, void *output, void *scratch, size_t bytes, uint32_t *failure, bool cacheOnly) {
    const auto rows = batch.rows;
    if (!rows) return;
    if (!input || !output || !scratch || !failure || !batch.positions || !batch.pages ||
        !batch.pageSize || bytes < FullBytes(c, rows))
        throw std::invalid_argument("invalid MoE full attention buffers");
    const auto stream = batch.stream;
    CheckBlas(blas, stream);
    const auto q = c.queries * c.headDim, k = c.kv * c.headDim;
    auto *query = static_cast<half *>(scratch);
    auto *key = query + size_t(rows) * 2 * q;
    auto *value = key + size_t(rows) * k;
    auto *context = value + size_t(rows) * k;

    Multiply(blas, rows, 2 * q, c.hidden, input, w.query, query);
    Multiply(blas, rows, k, c.hidden, input, w.key, key);
    Multiply(blas, rows, k, c.hidden, input, w.value, value);
    const auto blocks = [rows](unsigned heads) { return (rows * heads + 7) / 8; };
    Append<<<blocks(c.queries + c.kv), 256, 0, stream>>>(query, key, value, w.queryNorm, w.keyNorm,
        batch.positions, batch.pages, batch.pageSize, rows, c.queries, c.kv, c.headDim, c.rotary, c.theta,
        c.ropeType == "linear" ? c.ropeScale : 1.f, c.epsilon, failure);
    RequireWorkerCuda(cudaGetLastError(), "MoE QK norm and KV append");
    if (cacheOnly) return;
    Attend<<<blocks(c.queries), 256, 0, stream>>>(query, context, batch.positions, batch.pages, batch.pageSize,
        rows, c.queries, c.kv, c.headDim, failure);
    RequireWorkerCuda(cudaGetLastError(), "MoE causal attention");
    Multiply(blas, rows, c.hidden, q, context, w.output, output);
}

} // namespace weaveinfer::distributed::qwen35_moe

#include "executor_worker.h"
#include <cuda_runtime.h>
#include <math_constants.h>

namespace weaveinfer::distributed {
namespace {
/**
 * 单行贪心归约，非法输入通过保留 ID 报告给 Worker。
 * @param scores 本卡连续 FP32 有效分数，不含填充列。
 * @param vocab 有效列数。
 * @param output 本卡 FP32[1] 输出槽，写入嵌入层所需的精确整数 ID，非法值为 -1。
 */
__global__ void GreedyRow(const float *scores, uint32_t vocab, float *output) {
    __shared__ float maxima[256];
    __shared__ uint32_t ids[256];
    const auto lane = threadIdx.x;
    float best = -CUDART_INF_F;
    uint32_t id = UINT32_MAX;
    bool invalid = false;
    for (uint32_t col = lane; col < vocab; col += blockDim.x) {
        const float value = scores[col];
        invalid |= !isfinite(value);
        if (value > best) {
            id = col;
            best = value;
        }
    }
    maxima[lane] = best;
    ids[lane] = id;
    if (__syncthreads_or(invalid)) {
        if (lane == 0) *output = -1.0f;
        return;
    }

    for (int delta = 128; delta; delta /= 2) {
        if (lane < delta && (maxima[lane + delta] > maxima[lane] ||
            (maxima[lane + delta] == maxima[lane] && ids[lane + delta] < ids[lane]))) {
            maxima[lane] = maxima[lane + delta];
            ids[lane] = ids[lane + delta];
        }
        __syncthreads();
    }
    if (lane == 0) *output = float(ids[0]);
}

/** 设备错误交给 Worker，禁止继续使用未经确认的 ID。 */
void Check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
} // namespace

uint32_t SampleGreedy(const LogitsView &view, float *output, std::vector<float> *trace) {
    if (!output || view.rows.size() != 1 || !view.buffer.data || !view.vocabCount ||
        view.vocabBegin || view.vocabCount > 250000 || view.stride < view.vocabCount ||
        view.buffer.bytes < sizeof(float) * view.vocabCount)
        throw std::invalid_argument("invalid greedy logits layout");
    if (view.buffer.wait) view.buffer.wait();
    auto *scores = static_cast<const float*>(view.buffer.data.get());
    GreedyRow<<<1, 256, 0, cudaStreamPerThread>>>(scores, view.vocabCount, output);
    Check(cudaGetLastError());

    float id = -1.0f;
    Check(cudaMemcpyAsync(&id, output, sizeof(id), cudaMemcpyDeviceToHost, cudaStreamPerThread));
    if (trace) {
        trace->resize(view.vocabCount);
        Check(cudaMemcpyAsync(trace->data(), scores, sizeof(float) * view.vocabCount,
                              cudaMemcpyDeviceToHost, cudaStreamPerThread));
    }
    Check(cudaStreamSynchronize(cudaStreamPerThread));
    if (!(id >= 0 && id < view.vocabCount) || id != float(uint32_t(id)))
        throw std::runtime_error("invalid greedy result or nonfinite model logits");
    return uint32_t(id);
}
}

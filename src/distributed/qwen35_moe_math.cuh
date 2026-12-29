#pragma once

#include "worker_cuda.h"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>

namespace weaveinfer::distributed::qwen35_moe {

/** 核对本卡私有句柄的流与标量地址模式，不在执行期间重新绑定流或重置工作区。 */
inline void CheckBlas(cublasHandle_t blas, cudaStream_t stream) {
    cudaStream_t current = nullptr;
    cublasPointerMode_t mode;
    if (!stream || !blas || cublasGetStream(blas, &current) != CUBLAS_STATUS_SUCCESS || current != stream ||
        cublasGetPointerMode(blas, &mode) != CUBLAS_STATUS_SUCCESS || mode != CUBLAS_POINTER_MODE_HOST)
        throw std::invalid_argument("unexpected MoE BLAS context");
}

/** 行主序无偏置乘法 Y[M,N] = X[M,K] W[N,K]^T。输入 FP16，累加 FP32，输出默认 FP16。 */
inline void Multiply(cublasHandle_t blas, int m, int n, int k, const void *x, const void *w, void *y,
                     bool fp32 = false) {
    const float alpha = 1, beta = 0;
    const auto rc = cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, n, m, k, &alpha,
        w, CUDA_R_16F, k, x, CUDA_R_16F, k, &beta, y, fp32 ? CUDA_R_32F : CUDA_R_16F,
        n, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    if (rc != CUBLAS_STATUS_SUCCESS)
        throw ExecutorFailure({ExecutorCode::COMPUTE_FAILED, ErrorScope::Worker,
                               "MoE projection failed", std::nullopt, int(rc)});
}

/** 一个完整 warp 固定归约顺序，所有线程得到相同的和。 */
__device__ inline float WarpSum(float x) {
    for (int i = 16; i; i /= 2) x += __shfl_down_sync(0xffffffff, x, i);
    return __shfl_sync(0xffffffff, x, 0);
}

/** 以实际写入的 FP16 值检测溢出，保留错误标记直到本批次结束。 */
__device__ inline half CheckedHalf(float x, uint32_t *failure) {
    const auto h = __float2half_rn(x);
    if (!isfinite(__half2float(h))) atomicExch(failure, 1u);
    return h;
}

} // namespace weaveinfer::distributed::qwen35_moe

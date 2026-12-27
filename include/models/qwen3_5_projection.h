#pragma once

#include "utils.h"
#include "basellm.h"
#include "qwen3_cuda_common.h"
#include <functional>
#include <stdexcept>

namespace weaveinfer {
#ifdef USE_CUDA

/**
 * 稠密进程 TP 的行并行输出投影，先合并所有卡的局部乘积，再给本卡隐藏状态加一次残差。
 * 在同一执行流依次提交 Linear、SUM 和 AddTo，各卡只需持有本地输入列。当前仅支持无偏置 FP16。
 * @param runner 本 Worker 的本卡算子执行器。
 * @param input 本卡 FP16[B,T,K]，K 为本卡 Q、线性 V 或 MLP 通道宽度。
 * @param weight 本卡 FP16[H,K] 权重，H 为完整隐藏宽度。
 * @param bias 当前加载计划不含偏置，非空时拒绝执行，防止跨卡重复累加。
 * @param partial 独立工作区，先保存本卡部分和，规约后为完整 FP16[B,T,H]。
 * @param hidden 本卡 FP16[B,T,H]，输入为残差，输出为残差加上完整投影。
 * @param sum 进程执行器绑定的原地求和操作。失败时异常直接交还 Worker，禁止使用未合并结果。
 */
inline void Qwen35ProcessProjection(Qwen3CudaDirectRunner &runner, Data &input, Data &weight,
                                    const Data &bias, Data &partial, Data &hidden,
                                    const std::function<void(void *, size_t)> &sum) {
    auto local = [&](const Data &t) {
        if (!t.cudaData || t.dataDevice != DataDevice::CUDA || t.dataType != DataType::FLOAT16 ||
            t.dataDeviceIds.size() != 1 || t.dataDeviceIds.front() != runner.DeviceId() ||
            t.strides.size() != t.dims.size()) return false;
        uint64_t width = 1;
        for (size_t i = t.dims.size(); i-- > 0;) {
            if (t.dims[i] <= 0 || t.strides[i] != width || width > UINT64_MAX / t.dims[i]) return false;
            width *= t.dims[i];
        }
        return true;
    };
    if (!sum || !bias.dims.empty() || &partial == &hidden || &partial == &input || &partial == &weight ||
        (partial.cudaData && (partial.cudaData == hidden.cudaData || partial.cudaData == input.cudaData ||
                              partial.cudaData == weight.cudaData)) ||
        input.dims.size() != 3 || hidden.dims.size() != 3 || weight.dims.size() != 2 ||
        !local(input) || !local(hidden) || !local(weight) ||
        input.dims[0] != hidden.dims[0] || input.dims[1] != hidden.dims[1] ||
        weight.dims[0] != hidden.dims[2] || weight.dims[1] != input.dims[2] ||
        input.Count(0) > INT32_MAX || hidden.Count(0) > INT32_MAX)
        throw std::invalid_argument("invalid Qwen3.5 process projection");

    qwen3cuda::Qwen3CudaLinear(runner, input, weight, bias, partial);
    if (!local(partial) || partial.dims != hidden.dims || partial.cudaData == hidden.cudaData)
        throw std::runtime_error("invalid Qwen3.5 local projection output");
    sum(partial.cudaData, partial.Count(0));
    qwen3cuda::Qwen3CudaAddTo(runner, hidden, partial);
}

#endif
} // namespace weaveinfer

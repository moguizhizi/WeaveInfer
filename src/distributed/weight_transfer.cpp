#include "weight_transfer.h"
#include <cuda_fp16.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <type_traits>

namespace weaveinfer::distributed::checkpoint {
namespace {

/** 保留 CUDA 的原始错误原因，交由本卡加载者处理失败和资源销毁。 */
void CheckCopy(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(std::string("weight transfer: ") + cudaGetErrorString(status));
}

/**
 * 按 safetensors 小端字节解码单个浮点数，不进行别名重解释或未对齐读取。
 * @param data 已由调用方验证长度的 F16/BF16/F32 元素。
 * @param dtype 分片读取器验证过的数据类型。
 * @return FP32 数值，后续转换负责拒绝非有限值及 FP16 溢出。
 */
float Decode(const uint8_t *data, const std::string &dtype) {
    uint32_t bits = uint32_t(data[0]) | (uint32_t(data[1]) << 8);
    if (dtype == "F16") {
        uint16_t shortBits = static_cast<uint16_t>(bits);
        __half value;
        memcpy(&value, &shortBits, sizeof(shortBits));
        return __half2float(value);
    }
    if (dtype == "BF16") {
        bits <<= 16;
    } else if (dtype == "F32") {
        bits |= (uint32_t(data[2]) << 16) | (uint32_t(data[3]) << 24);
    } else {
        throw std::runtime_error("unsupported source dtype");
    }
    float value;
    memcpy(&value, &bits, sizeof(value));
    return value;
}

/** 仅接受公共读取器支持的浮点源，调用方与读取器共同核对转换后大小。 */
uint64_t OutputBytes(const ShardTensorPlan &tensor, bool fp32) {
    if (tensor.dtype != "F32" && tensor.dtype != "F16" && tensor.dtype != "BF16")
        throw std::invalid_argument("unsupported weight dtype: " + tensor.dtype);
    const size_t width = tensor.dtype == "F32" ? 4 : 2;
    const size_t target = fp32 ? 4 : 2;
    if (!tensor.bytes || tensor.bytes % width || tensor.bytes > SIZE_MAX ||
        tensor.bytes / width > SIZE_MAX / target)
        throw std::overflow_error("invalid weight size: " + tensor.name);
    return tensor.bytes / width * target;
}
} // namespace

uint64_t ReserveWeight(const std::string &model, const ShardTensorPlan &tensor, uint64_t used,
                       uint64_t sourceLimit, uint64_t deviceLimit, bool resident, bool fp32) {
    if (tensor.bytes > sourceLimit)
        throw std::runtime_error(model + " source tensor limit: " + tensor.name +
            "; tensor_bytes=" + std::to_string(tensor.bytes) + "; limit_bytes=" + std::to_string(sourceLimit));
    const uint64_t bytes = OutputBytes(tensor, fp32);
    if (!resident) return used;
    if (used > deviceLimit || bytes > deviceLimit - used)
        throw std::runtime_error(model + " device weight limit: " + tensor.name +
            "; planned_bytes=" + std::to_string(used) + "; tensor_bytes=" + std::to_string(bytes) +
            "; limit_bytes=" + std::to_string(deviceLimit));
    return used + bytes;
}

void CheckFreeMemory(const std::string &model, uint64_t required) {
    size_t available = 0, total = 0;
    CheckCopy(cudaMemGetInfo(&available, &total));
    if (required > available)
        throw std::runtime_error(model + " device weights exceed free GPU memory: required_bytes=" +
            std::to_string(required) + "; free_bytes=" + std::to_string(available) +
            "; total_bytes=" + std::to_string(total));
}

void Transfer(const ShardTensorPlan &tensor, const LoadedShardTensor &loaded, bool fp32, void *device,
              uint64_t capacity, cudaStream_t stream, const HostWriter &host) {
    if ((device != nullptr) == bool(host) || (device && !stream) || loaded.data.size() != tensor.bytes ||
        OutputBytes(tensor, fp32) > capacity)
        throw std::invalid_argument("invalid weight destination or size: " + tensor.name);

    const size_t width = tensor.dtype == "F32" ? 4 : 2;
    const size_t elements = loaded.data.size() / width;
    auto convert = [&](auto valueType) {
        using Value = decltype(valueType);
        std::vector<Value> block(std::min<size_t>(512 * 1024, elements));
        for (size_t begin = 0; begin < elements;) {
            const size_t count = std::min(block.size(), elements - begin);
            for (size_t i = 0; i < count; ++i) {
                const float value = Decode(loaded.data.data() + (begin + i) * width, tensor.dtype);
                if constexpr (std::is_same_v<Value, float>) {
                    if (!std::isfinite(value))
                        throw std::runtime_error("nonfinite FP32 value at element " + std::to_string(begin + i));
                    block[i] = value;
                } else {
                    if (!std::isfinite(value) || std::fabs(value) > 65504.0f)
                        throw std::runtime_error("nonfinite/out-of-range FP16 value at element " +
                                                 std::to_string(begin + i));
                    block[i] = __float2half_rn(value);
                }
            }
            const size_t offset = begin * sizeof(Value), bytes = count * sizeof(Value);
            if (host) {
                host(offset, block.data(), bytes);
            } else {
                CheckCopy(cudaMemcpyAsync(static_cast<uint8_t*>(device) + offset, block.data(), bytes,
                                          cudaMemcpyHostToDevice, stream));
                CheckCopy(cudaStreamSynchronize(stream));
            }
            begin += count;
        }
    };
    if (fp32) convert(float{});
    else convert(__half{});
}

} // namespace weaveinfer::distributed::checkpoint

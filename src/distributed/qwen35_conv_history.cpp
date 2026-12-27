#include "qwen35_conv_history.h"

#include <algorithm>
#include <cstdint>
#include <cuda_runtime_api.h>
#include <stdexcept>
#include <string>
#include <vector>

namespace weaveinfer::distributed::qwen35 {

bool ConvLayout::Valid(const Data &history) const {
    const uint64_t elements = uint64_t(channels) * window;
    return channels > 0 && window == 4 && history.isLinearAttention && !history.isPagedKVCache &&
           history.dataDevice == DataDevice::CUDA && history.cudaData && history.dataType == DataType::FLOAT16 &&
           history.dims.size() == 3 && history.dims[0] == 1 && history.dims[1] == channels &&
           history.dims[2] == window && history.strides.size() == 3 && history.strides[0] == elements &&
           history.strides[1] == uint64_t(window) && history.strides[2] == 1 &&
           history.GetBytes() == elements * sizeof(uint16_t) &&
           history.expansionSize == elements && history.expansionBytes == elements * sizeof(uint16_t);
}

void ConvLayout::Write(std::FILE *file, int layer, int count, const Data &merged,
                       const Data &history, bool fusedPrefill) const {
    if (!Valid(history) || count <= 0 || projection <= channels ||
        merged.dataType != DataType::FLOAT16 || merged.dataDevice != DataDevice::CUDA || !merged.cudaData ||
        merged.dims != std::vector<int>{1, count, projection} || merged.strides.size() != 3 ||
        merged.strides[1] != uint64_t(projection) || merged.strides[2] != 1)
        throw std::runtime_error("invalid Qwen3.5 convolution layout at layer " + std::to_string(layer));

    // 合并投影按 Token 排列。只取各行的 QKV，不读取门控和时间步参数。
    const int rows = std::min(count, window);
    const size_t pitch = sizeof(uint16_t) * channels;
    const auto *src = static_cast<const uint16_t *>(merged.cudaData) + size_t(count - rows) * projection;
    std::vector<uint16_t> data(size_t(rows + window) * channels);
    if (cudaStreamSynchronize(cudaStreamPerThread) != cudaSuccess ||
        cudaMemcpy2D(data.data(), pitch, src, sizeof(uint16_t) * projection,
                     pitch, rows, cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(data.data() + size_t(rows) * channels, history.cudaData,
                   history.expansionBytes, cudaMemcpyDeviceToHost) != cudaSuccess)
        throw std::runtime_error("cannot read Qwen3.5 convolution history at layer " + std::to_string(layer));

    // 两段原始数据分别为 [rows, channels] 和 [channels, window]，由检查器独立还原时间轴。
    const uint64_t header[] = {uint64_t(layer), uint64_t(channels), uint64_t(window), uint64_t(rows),
                               history.expansionBytes, uint64_t(fusedPrefill)};
    if (std::fwrite(header, sizeof(header), 1, file) != 1 ||
        std::fwrite(data.data(), sizeof(uint16_t), data.size(), file) != data.size())
        throw std::runtime_error("cannot write Qwen3.5 convolution history");
}

}  // namespace weaveinfer::distributed::qwen35

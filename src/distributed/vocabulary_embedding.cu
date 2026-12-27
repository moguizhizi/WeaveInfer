#include "vocabulary_embedding.h"
#include <cuda_runtime.h>
#include <stdexcept>

namespace weaveinfer::distributed {
namespace {
/**
 * 每个线程处理同一行中连续的一组 FP16 位模式，读取前先校验 ID，不访问填充行。
 * @param ids 连续 FP32 全局 ID，每个线程块负责一个位置。
 * @param weight 按 T 分组的本卡 FP16 表，T 为单个 16 位元素或八个元素。
 * @param output 同样分组的完整输出行。
 * @param width 每行的 T 元素数。
 * @param shard 本卡区间和有效词表大小。
 * @param error 映射到主机的故障标记，多个非法 ID 仅执行幂等置位。
 */
template<class T>
__global__ void LookupRows(const float *ids, const T *weight, T *output, uint32_t width,
                           VocabularyShard shard, uint32_t *error) {
    const uint32_t pos = blockIdx.x;
    const float value = ids[pos];
    const bool valid = value >= 0 && value < float(shard.total) && value == float(uint32_t(value));
    if (!valid && !threadIdx.x) atomicExch(error, 1u);

    const uint32_t token = valid ? uint32_t(value) : 0;
    const bool local = valid && token >= shard.begin && token - shard.begin < shard.count;
    const size_t base = size_t(pos) * width;
    for (uint32_t i = threadIdx.x; i < width; i += blockDim.x)
        output[base + i] = local ? weight[size_t(token - shard.begin) * width + i] : T{};
}
} // namespace

VocabularyEmbedding::VocabularyEmbedding(VocabularyShard shard, int device, uint32_t rank,
                                         uint32_t world, ncclComm_t comm) : shard(shard) {
    const auto expected = VocabularyShard::Plan(shard.total, rank, world, shard.rows);
    int current = -1;
    if (!shard.Valid() || shard.total > (1u << 24) || expected.begin != shard.begin ||
        expected.count != shard.count || cudaGetDevice(&current) != cudaSuccess || current != device)
        throw std::invalid_argument("invalid embedding device or vocabulary");
    if (world > 1 || comm) {
        int size = 0, index = -1, gpu = -1;
        if (!comm || ncclCommCount(comm, &size) != ncclSuccess || size != int(world) ||
            ncclCommUserRank(comm, &index) != ncclSuccess || index != int(rank) ||
            ncclCommCuDevice(comm, &gpu) != ncclSuccess || gpu != device)
            throw std::invalid_argument("invalid embedding communicator");
        if (world > 1) group = comm;
    }

    if (cudaHostAlloc(reinterpret_cast<void **>(&hostError), sizeof(uint32_t), cudaHostAllocMapped) != cudaSuccess)
        throw std::runtime_error("cannot allocate embedding status");
    if (cudaHostGetDevicePointer(reinterpret_cast<void **>(&deviceError), hostError, 0) != cudaSuccess) {
        cudaFreeHost(hostError);
        throw std::runtime_error("cannot map embedding status");
    }
    *hostError = 0;
}

VocabularyEmbedding::~VocabularyEmbedding() {
    cudaFreeHost(hostError);
}

void VocabularyEmbedding::Lookup(const float *ids, const void *weight, void *output,
                                 uint32_t tokens, uint32_t hidden) const {
    if (!ids || !weight || !output || output == ids || output == weight || !tokens || !hidden ||
        uintptr_t(ids) % alignof(float) || uintptr_t(weight) % alignof(uint16_t) ||
        uintptr_t(output) % alignof(uint16_t) ||
        uint64_t(tokens) * hidden > INT32_MAX)
        throw std::invalid_argument("invalid embedding buffers or shape");

    // 对齐时每次搬运八个 FP16。短行或非对齐视图按单元素复制，不跨行读取。
    if (!(hidden % 8) && !(uintptr_t(weight) % 16) && !(uintptr_t(output) % 16)) {
        LookupRows<<<tokens, 256, 0, cudaStreamPerThread>>>(ids, static_cast<const uint4 *>(weight),
            static_cast<uint4 *>(output), hidden / 8, shard, deviceError);
    } else {
        LookupRows<<<tokens, 256, 0, cudaStreamPerThread>>>(ids, static_cast<const uint16_t *>(weight),
            static_cast<uint16_t *>(output), hidden, shard, deviceError);
    }
    if (cudaGetLastError() != cudaSuccess) throw std::runtime_error("embedding lookup launch failed");
}

void VocabularyEmbedding::Sum(void *output, size_t elements) const {
    if (!output || !elements || elements > INT32_MAX) throw std::invalid_argument("invalid embedding output");
    if (group && ncclAllReduce(output, output, elements, ncclFloat16, ncclSum, group, cudaStreamPerThread) != ncclSuccess)
        throw std::runtime_error("embedding allreduce failed");
}

void VocabularyEmbedding::Check() const {
    if (*hostError) throw std::out_of_range("invalid device embedding token");
}
} // namespace weaveinfer::distributed

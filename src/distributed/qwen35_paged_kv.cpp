#include "qwen35_paged_kv.h"

#include <algorithm>
#include <unordered_set>
#include <cuda_runtime_api.h>
#include <stdexcept>

namespace weaveinfer::distributed::qwen35 {

bool KVLayout::ValidPool(const PagedCacheManager &pool) const {
    // 物理页按 [页号, 页内位置, 本卡头号, 头内通道] 连续存储。
    if (pageLen <= 0 || heads <= 0 || width <= 0 ||
        pool.type != PagedCacheManager::PAGED_CACHE_MANAGER_TYPE_KV_CACHE ||
        pool.dataDevice != DataDevice::CUDA || !pool.cudaData || pool.dataType != DataType::FLOAT16 ||
        pool.maxPages <= 0 || pool.pageLen != pageLen || pool.dims.size() != 4 ||
        pool.dims[0] != pool.maxPages || pool.dims[1] != pageLen ||
        pool.dims[2] != heads || pool.dims[3] != width || pool.strides.size() != 4 ||
        pool.strides[3] != 1 || pool.strides[2] != uint64_t(width) ||
        pool.strides[1] != uint64_t(heads) * width || pool.strides[0] != uint64_t(pageLen) * heads * width)
        return false;
    return true;
}

bool KVLayout::Valid(const Data &cache, int end) const {
    const auto *pool = cache.pagedKVCacheData;
    if (!pool || end <= 0 || pageLen <= 0 || heads <= 0 || width <= 0 ||
        !cache.isPagedKVCache || cache.isLinearAttention || cache.pageLen != pageLen ||
        cache.dataType != DataType::FLOAT16 || cache.dims.size() != 3 ||
        cache.dims[0] != heads || cache.dims[1] != end || cache.dims[2] != width ||
        cache.pageIndex.size() != size_t((end - 1) / pageLen + 1) ||
        cache.lastPageLen != (end - 1) % pageLen + 1) return false;

    if (!ValidPool(*pool)) return false;

    // 短页表避免额外分配，长页表避免按历史长度做平方次比较。
    std::unordered_set<int> seen;
    const bool large = cache.pageIndex.size() > 16;
    if (large) seen.reserve(cache.pageIndex.size());
    for (auto it = cache.pageIndex.begin(); it != cache.pageIndex.end(); ++it) {
        if (*it < 0 || *it >= pool->maxPages) return false;
        if (large ? !seen.insert(*it).second : std::find(cache.pageIndex.begin(), it, *it) != it) return false;
    }
    return true;
}

KVProbe::KVProbe(const std::string &path, KVLayout dims, int begin, int limit, bool verify)
    : layout(dims), start(begin), end(limit), verification(verify), file(std::fopen(path.c_str(), "wbx"), std::fclose),
      row(size_t(dims.heads) * dims.width) {
    if (!file) throw std::runtime_error("cannot create Qwen3.5 KV trace");
}

void KVProbe::Write(int layer, bool value, int position, int page, int offset, int capacity) {
    // 负页号表示未分页的参考输入。所有行按头号和通道号展开，保留原始 FP16 位。
    const int32_t header[] = {layer, value, position, page, offset, capacity, layout.heads, layout.width};
    if (std::fwrite(header, sizeof(header), 1, file.get()) != 1 ||
        std::fwrite(row.data(), sizeof(uint16_t), row.size(), file.get()) != row.size())
        throw std::runtime_error("cannot write Qwen3.5 KV trace");
}

void KVProbe::BeforeAppend(int layer, bool value, const Data &input) {
    const auto length = end - start;
    const uint64_t width = layout.width;
    const bool byToken = verification && input.dims == std::vector<int>{1, length, layout.heads, layout.width} &&
        input.strides.size() == 4 && input.strides[3] == 1 && input.strides[2] == width &&
        input.strides[1] == width * layout.heads && input.strides[0] == width * layout.heads * length;
    const bool byHead = input.dims == std::vector<int>{layout.heads, length, layout.width} &&
        input.strides.size() == 3 && input.strides[2] == 1 &&
        input.strides[1] == width && input.strides[0] == uint64_t(length) * width;
    if (input.dataDevice != DataDevice::CUDA || !input.cudaData || input.dataType != DataType::FLOAT16 ||
        (!byToken && !byHead))
        throw std::runtime_error("invalid pre-append Qwen3.5 KV layout");

    // 仅诊断模式在复用临时 K/V 前等待本卡计算。参考寻址不依赖分页实现或目标页号。
    if (cudaStreamSynchronize(cudaStreamPerThread) != cudaSuccess)
        throw std::runtime_error("Qwen3.5 KV input not ready");
    const size_t bytes = sizeof(uint16_t) * layout.width;
    const int first = verification ? start : std::max(start, layout.pageLen - 2);
    const int limit = verification ? end : std::min(end, layout.pageLen + 1);
    for (int pos = first; pos < limit; ++pos) {
        const auto *src = static_cast<const uint16_t *>(input.cudaData);
        // 参考读取按布局直接取整行或跨头收集，不复用写页内核的步长参数。
        const auto status = byToken
            ? cudaMemcpy(row.data(), src + size_t(pos - start) * row.size(), bytes * layout.heads, cudaMemcpyDeviceToHost)
            : cudaMemcpy2D(row.data(), bytes, src + size_t(pos - start) * layout.width, bytes * length,
                           bytes, layout.heads, cudaMemcpyDeviceToHost);
        if (status != cudaSuccess) throw std::runtime_error("cannot read pre-append Qwen3.5 KV");
        Write(layer, value, pos, byToken ? -2 : -1, pos - start, length);
    }
}

void KVProbe::AfterAppend(int layer, bool value, const Data &cache) {
    const auto *pool = cache.pagedKVCacheData;
    const int first = verification ? start : layout.pageLen - 2;
    const int limit = verification ? end : std::min(end, layout.pageLen + 1);
    for (int pos = first; pos < limit; ++pos) {
        const int page = cache.pageIndex.at(pos / layout.pageLen);
        const int offset = pos % layout.pageLen;
        const auto *src = static_cast<const uint16_t *>(pool->cudaData) +
                          (size_t(page) * layout.pageLen + offset) * row.size();
        if (cudaMemcpy(row.data(), src, row.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost) != cudaSuccess)
            throw std::runtime_error("cannot read Qwen3.5 KV page");
        Write(layer, value, pos, page, offset, pool->maxPages);
    }
}

void KVProbe::Finish() {
    if (std::fclose(file.release()) != 0) throw std::runtime_error("cannot close Qwen3.5 KV trace");
}

}  // namespace weaveinfer::distributed::qwen35

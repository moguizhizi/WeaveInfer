#include "distributed/qwen3_device_weights.h"
#include "weight_trace.h"

#include "weight_transfer.h"
#include "distributed/qwen3_limits.h"
#include "json11.hpp"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <cstring>
#include <cstdlib>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace weaveinfer {
namespace distributed {
namespace {
void CheckCuda(cudaError_t result) {
    if (result != cudaSuccess) {
        throw std::runtime_error(std::string("Qwen3 weights CUDA: ") + cudaGetErrorString(result));
    }
}

} // namespace

Qwen3DeviceWeights::Qwen3DeviceWeights(const Qwen3ShardLoader &loader, cudaStream_t stream,
        uint64_t maxTensorBytes, uint64_t maxDeviceBytes, int pageLen, int cacheTokens) : stream(stream) {
    if (!stream || !maxTensorBytes || !maxDeviceBytes) {
        throw std::invalid_argument("invalid Qwen3 device loading limits/stream");
    }
    CheckCuda(cudaGetDevice(&device));
    const auto &plan = loader.Plan();
    this->plan = plan;
    if (plan.tensors.empty() || plan.tensors.size() > std::numeric_limits<uint32_t>::max()) {
        throw std::runtime_error("invalid Qwen3 tensor count");
    }

    // 页池可容纳多条历史前缀。扩大页池不会放宽单请求上限。
    if (pageLen <= 0) throw std::invalid_argument("invalid KV page length");
    auto configurePool = [&](int requestedTokens) {
        const uint64_t tokens = requestedTokens > 0 ? uint32_t(requestedTokens) : contextLimit;
        contextLimit = std::min<uint64_t>(contextLimit, tokens);
        kvPages = int((tokens + pageLen - 1) / pageLen);
        const uint64_t capacity = uint64_t(kvPages) * pageLen;
        // 批量追加算子的元素下标使用 int，分配之前检查物理容量和字节乘法。
        if (!plan.kvHeadCount || !plan.headDim || !plan.layerCount ||
            capacity > uint64_t(std::numeric_limits<int>::max()) / plan.kvHeadCount / plan.headDim)
            throw std::overflow_error("paged KV index overflow");
        const uint64_t layerBytes = 4 * capacity * plan.kvHeadCount * plan.headDim;
        if (plan.layerCount > UINT64_MAX / layerBytes) throw std::overflow_error("paged KV byte size");
        return layerBytes * plan.layerCount;
    };
    uint64_t poolBytes = 0;
    int readerCount = 1;
    if (const char *config = std::getenv("WEAVEINFER_WORKER_WEIGHT_OFFLOAD")) {
        std::vector<OffloadParameter> params;
        std::vector<std::string> names = plan.remoteExpertNames;
        for (const auto &t : plan.tensors) {
            std::string layout = "f16";
            for (auto d : t.shape) layout += "/" + std::to_string(d);
            params.push_back({t.name, t.bytes / (t.dtype == "F32" ? 4 : 2) * 2, layout});
            names.push_back(t.name);
        }
        std::string error;
        auto cfg = json11::Json::parse(config, error);
        if (!error.empty()) throw std::invalid_argument("invalid CPU weight offload configuration: " + error);
        if (cfg["readers"].is_number()) readerCount = cfg["readers"].int_value();
        if (readerCount < 1 || readerCount > 32) throw std::invalid_argument("invalid weight reader count");
        if (cfg["mode"].string_value() == "paged") {
            if (plan.worldSize != 1 || plan.model == ShardModel::DenseQwen3)
                throw std::invalid_argument("--enable-paged-experts requires a single-GPU MoE model");
            if (plan.modelContext) contextLimit = std::min<uint64_t>(contextLimit, plan.modelContext);
            int requested = cfg["context"].int_value();
            if (requested > 0) contextLimit = std::min(contextLimit, uint32_t(requested));
            int tokens = cfg["tokens"].int_value();
            if (tokens > 0 && cacheTokens > 0 && tokens != cacheTokens)
                throw std::invalid_argument("conflicting paged KV capacities");
            poolBytes = configurePool(tokens > 0 ? tokens : cacheTokens);
            paging.reset(new PagedExpertWeights(config, params, plan.layerCount, plan.expertCount,
                                                plan.expertsPerToken, poolBytes, stream));
            deviceBytes = paging->DeviceBytes();
        } else {
            offload.reset(new WeightOffload(config, params, names, plan.rank, stream));
            deviceBytes = offload->PoolBytes();
        }
    }

    if (!paging && plan.model == ShardModel::Qwen2Moe) {
        if (plan.modelContext) contextLimit = std::min<uint64_t>(contextLimit, plan.modelContext);
        poolBytes = configurePool(cacheTokens);
    }

    const uint64_t allocatedPool = deviceBytes;
    if (allocatedPool > maxDeviceBytes) throw std::runtime_error("GPU offload pool exceeds device weight limit");
    // cudaMemGetInfo 已扣除预取及专家槽，只需再容纳其余常驻权重。
    for (const auto &tensor : plan.tensors) {
        const bool resident = !(offload && offload->Host(tensor.name)) && !(paging && paging->Contains(tensor.name));
        deviceBytes = checkpoint::ReserveWeight("Qwen3", tensor, deviceBytes, maxTensorBytes, maxDeviceBytes, resident);
    }
    checkpoint::CheckFreeMemory("Qwen3", deviceBytes - allocatedPool);

    // 每个张量有唯一写入者；先固定目标序号，再并发读取和转换各 rank 的分片。
    tensors.resize(plan.tensors.size());
    const auto readOrder = readerCount > 1 && plan.model == ShardModel::DenseQwen3
        ? loader.ParallelReadOrder() : std::vector<size_t>{};
    auto load = [&](size_t index) -> uint64_t {
        CheckCuda(cudaSetDevice(device));
        const auto &tensor = plan.tensors[index];
        try {
            const bool paged = paging && paging->Contains(tensor.name);
            auto &target = tensors[index];
            target = {tensor.name, tensor.shape, nullptr, tensor.bytes / (tensor.dtype == "F32" ? 4 : 2) * 2};
            if (paged && paging->Restored()) return 0;
            auto source = loader.LoadTensor(tensor.name, maxTensorBytes);
            auto *host = offload ? static_cast<uint8_t*>(offload->Host(target.name)) : nullptr;
            checkpoint::HostWriter writer;
            if (paged || host) {
                writer = [&](size_t offset, const void *data, size_t bytes) {
                    if (paged) paging->Store(target.name, offset, data, bytes);
                    else std::memcpy(host + offset, data, bytes);
                };
            } else {
                CheckCuda(cudaMalloc(&target.data, static_cast<size_t>(target.bytes)));
            }
            checkpoint::Transfer(tensor, source, false, target.data, target.bytes, stream, writer);
            return source.bytesRead;
        } catch (const std::exception &error) {
            throw std::runtime_error("Qwen3 tensor " + tensor.name + ": " + error.what());
        }
    };

    try {
        sourceBytesRead = checkpoint::LoadParallel(tensors.size(), readerCount, readOrder, load);
        if (offload) offload->Start();
        if (paging) paging->Start();

        // 手动指定专家槽位时也必须在真实权重常驻后核对整池容量。
        if (poolBytes) {
            size_t freeBytes = 0, totalBytes = 0;
            CheckCuda(cudaMemGetInfo(&freeBytes, &totalBytes));
            if (poolBytes > freeBytes)
                throw std::runtime_error("paged KV pool exceeds free GPU memory: required_bytes=" +
                    std::to_string(poolBytes) + "; free_bytes=" + std::to_string(freeBytes));
        }

        // PD 的不同服务可能在不同拓扑上启动。仅对显式点名的张量读回实际存储取证。
        if (const char *selected = std::getenv("WEAVEINFER_WEIGHT_OFFLOAD_CHECK_WEIGHTS")) {
            std::istringstream input(selected);
            // 可选的逐字节验收只消费本 rank 持有的张量，按点名顺序拼接，不含对齐填充。
            const char *directory = std::getenv("WEAVEINFER_WEIGHT_OFFLOAD_REFERENCE_DIR");
            std::ifstream reference;
            uint64_t compared = 0;
            size_t count = 0;
            if (directory) {
                reference.open(std::string(directory) + "/rank-" + std::to_string(plan.rank) + ".bin",
                               std::ios::binary);
                if (!reference) throw std::runtime_error("cannot open rank weight reference");
            }
            std::string name;
            while (std::getline(input, name, ',')) {
                const auto *tensor = Find(name);
                if (!tensor) continue; // EP 的其他 rank 可能持有该专家。
                uint64_t digest = 14695981039346656037ULL;
                uint32_t index = static_cast<uint32_t>(tensor - tensors.data());
                for (uint64_t offset = 0; offset < tensor->bytes;) {
                    uint32_t bytes = std::min<uint64_t>(1 << 20, tensor->bytes - offset);
                    auto actual = Read(index, offset, bytes);
                    if (directory) {
                        std::vector<uint8_t> expected(bytes);
                        if (!reference.read(reinterpret_cast<char *>(expected.data()), bytes) || actual != expected) {
                            throw std::runtime_error("rank weight reference mismatch: " + name +
                                                     " at chunk offset " + std::to_string(offset));
                        }
                        compared += bytes;
                    }
                    for (auto byte : actual)
                        digest = (digest ^ byte) * 1099511628211ULL;
                    offset += bytes;
                }
                const char *placement = tensor->data ? "gpu" : (paging ? "paged" : "cpu");
                WriteWeightTrace("[weight-check] rank=%d name=%s place=%s bytes=%llu fnv1a=%016llx\n",
                                 plan.rank, name.c_str(), placement, static_cast<unsigned long long>(tensor->bytes),
                                 static_cast<unsigned long long>(digest));
                ++count;
            }
            if (directory) {
                if (reference.peek() != std::ifstream::traits_type::eof() || reference.bad() || !count)
                    throw std::runtime_error("invalid rank weight reference length");
                WriteWeightTrace("[weight-compare] rank=%d bytes=%llu tensors=%zu\n", plan.rank,
                                 static_cast<unsigned long long>(compared), count);
            }
        }
    } catch (...) {
        // 所有读取线程已退出，权重对象构造失败时也须释放已分配的常驻显存。
        for (auto &tensor : tensors) if (tensor.data) cudaFree(tensor.data);
        throw;
    }
}

const void *Qwen3DeviceWeights::ExecutionPointer(const Qwen3DeviceTensor &tensor) const {
    if (tensor.data) return tensor.data;
    return paging ? paging->Device(tensor.name) : offload->Acquire(tensor.name);
}

void Qwen3DeviceWeights::CheckDevice() const {
    int current;
    CheckCuda(cudaGetDevice(&current));
    if (current != device) {
        throw std::runtime_error("Qwen3 weight device migration is not supported");
    }
}

const Qwen3DeviceTensor &Qwen3DeviceWeights::Tensor(uint32_t index) const {
    CheckDevice();
    if (index >= tensors.size()) {
        throw std::runtime_error("Qwen3 tensor index out of range");
    }
    return tensors[index];
}

std::vector<uint8_t> Qwen3DeviceWeights::Read(uint32_t index, uint64_t offset, uint32_t bytes) const {
    const auto &tensor = Tensor(index);
    if (!bytes || bytes > 1024 * 1024 || bytes % 2 || offset % 2 ||
        offset > tensor.bytes || bytes > tensor.bytes - offset) {
        throw std::runtime_error("Qwen3 weight readback out of range");
    }
    std::vector<uint8_t> result(bytes);
    if (paging && paging->Contains(tensor.name)) {
        paging->Read(tensor.name, offset, result.data(), bytes);
        return result;
    }
    if (offload) {
        if (auto *host = static_cast<const uint8_t*>(offload->Host(tensor.name))) {
            std::memcpy(result.data(), host + offset, bytes);
            return result;
        }
    }
    CheckCuda(cudaMemcpyAsync(result.data(), static_cast<const uint8_t*>(tensor.data) + offset,
                              bytes, cudaMemcpyDeviceToHost, stream));
    CheckCuda(cudaStreamSynchronize(stream));
    return result;
}

const Qwen3DeviceTensor *Qwen3DeviceWeights::Find(const std::string &name) const {
    CheckDevice();
    for (const auto &tensor : tensors) {
        if (tensor.name == name) {
            return &tensor;
        }
    }
    return nullptr;
}

void Qwen3DeviceWeights::Clear() {
    CheckDevice();
    CheckCuda(cudaStreamSynchronize(stream));
    for (auto &tensor : tensors) {
        if (tensor.data) CheckCuda(cudaFree(tensor.data));
        tensor.data = nullptr;
    }
    paging.reset();
    offload.reset();
    tensors.clear();
    deviceBytes = sourceBytesRead = 0;
}

} // namespace distributed
} // namespace weaveinfer

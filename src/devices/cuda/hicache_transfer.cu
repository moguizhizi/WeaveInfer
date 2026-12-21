#include "hicache_store.h"
#include <cuda_runtime.h>
#include <cstring>
#include <stdexcept>

namespace weaveinfer {
namespace hicache {
namespace {

/** 将运行时失败交回本批调用方，禁止强制路径静默回退。 */
void Check(cudaError_t value) {
    if (value != cudaSuccess) throw std::runtime_error(std::string("HiCache CUDA: ") + cudaGetErrorString(value));
}

/** 多设备请求结束后恢复调用线程原设备。 */
struct DeviceGuard {
    int original; // 构造线程当前设备。
    DeviceGuard() { Check(cudaGetDevice(&original)); }
    ~DeviceGuard() { cudaSetDevice(original); }
};

/** 内核参数按值提交，避免异步提交后访问主机栈上的分段表。 */
struct Tile {
    Copy sections[64]; // 同一设备，host 已换成设备可访问的映射。
};

/** 每个区段由多个 CTA 分担，对齐时按 16 字节读写，末尾按字节精确复制。 */
__global__ void Move(Tile tile, bool reload) {
    Copy part = tile.sections[blockIdx.y];
    auto from = reload ? part.host : part.device;
    auto to = reload ? part.device : part.host;
    const size_t step = size_t(gridDim.x) * blockDim.x;
    const size_t id = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t aligned = 0;
    if (((uintptr_t(from) | uintptr_t(to)) & 15) == 0) {
        aligned = part.bytes / 16;
        for (size_t i = id; i < aligned; i += step)
            reinterpret_cast<uint4*>(to)[i] = reinterpret_cast<const uint4*>(from)[i];
    }
    for (size_t i = aligned * 16 + id; i < part.bytes; i += step) to[i] = from[i];
}

/** 单设备的传输流和完成事件。提交中途抛错也必须等已提交区段停止访问。 */
struct Flight {
    int gpu; // 创建流的设备。
    cudaStream_t stream = nullptr; // 各批次独享，不参与计算图捕获。
    cudaEvent_t ready = nullptr; // 源写入完成。
    cudaEvent_t done = nullptr; // 本批所有区段完成。
    bool complete = false; // 已确认完成，析构不再等待。
    explicit Flight(int device) : gpu(device) {}
    ~Flight() {
        int saved = 0;
        cudaGetDevice(&saved);
        cudaSetDevice(gpu);
        if (stream && !complete) cudaStreamSynchronize(stream);
        if (ready) cudaEventDestroy(ready);
        if (done) cudaEventDestroy(done);
        if (stream) cudaStreamDestroy(stream);
        cudaSetDevice(saved);
    }
};

} // namespace

HostPool::Allocation Pinned(size_t bytes) {
    void *ptr = nullptr;
    auto result = cudaHostAlloc(&ptr, bytes, cudaHostAllocMapped | cudaHostAllocPortable);
    if (result == cudaErrorMemoryAllocation) {
        cudaGetLastError();
        throw std::bad_alloc();
    }
    Check(result);
    return HostPool::Allocation(static_cast<uint8_t*>(ptr), [](uint8_t *p) { cudaFreeHost(p); });
}

Completion Transfer(const std::vector<Copy> &copies, bool reload, const std::string &backend,
                    std::string *selected) {
    DeviceGuard guard;
    std::map<int, std::vector<Copy>> byDevice;
    for (auto part : copies) {
        if (!part.bytes || !part.device || !part.host) throw std::invalid_argument("invalid HiCache copy");
        if (part.gpu < 0) {
            if (backend == "kernel") throw std::runtime_error("HiCache kernel requires GPU memory");
            std::memcpy(reload ? part.device : part.host, reload ? part.host : part.device, part.bytes);
            continue;
        }
        byDevice[part.gpu].push_back(part);
    }

    std::vector<std::shared_ptr<Flight>> work;
    for (auto &device : byDevice) {
        Check(cudaSetDevice(device.first));
        auto flight = std::make_shared<Flight>(device.first);
        work.push_back(flight);
        Check(cudaStreamCreateWithFlags(&flight->stream, cudaStreamNonBlocking));
        Check(cudaEventCreateWithFlags(&flight->ready, cudaEventDisableTiming));
        Check(cudaEventCreateWithFlags(&flight->done, cudaEventDisableTiming));
        Check(cudaEventRecord(flight->ready, cudaStreamPerThread));
        Check(cudaStreamWaitEvent(flight->stream, flight->ready, 0));

        auto &parts = device.second;
        bool kernel = backend == "kernel";
        if (backend == "auto" && reload && parts.size() >= 8) {
            int mapped = 0;
            Check(cudaDeviceGetAttribute(&mapped, cudaDevAttrCanMapHostMemory, device.first));
            kernel = mapped && std::all_of(parts.begin(), parts.end(), [](const Copy &p) {
                return p.bytes <= 65536 && ((uintptr_t(p.device) | uintptr_t(p.host) | p.bytes) & 15) == 0;
            });
        }
        if (kernel) {
            std::vector<Copy> mapped = parts;
            for (auto &part : mapped) {
                void *address = nullptr;
                auto result = cudaHostGetDevicePointer(&address, part.host, 0);
                if (result != cudaSuccess) {
                    if (backend == "kernel") Check(result);
                    cudaGetLastError();
                    kernel = false;
                    break;
                }
                part.host = static_cast<uint8_t*>(address);
            }
            if (kernel) {
                for (size_t i = 0; i < mapped.size(); i += 64) {
                    size_t count = std::min<size_t>(64, mapped.size() - i);
                    Tile tile{};
                    size_t largest = 0;
                    for (size_t j = 0; j < count; ++j) {
                        tile.sections[j] = mapped[i+j];
                        largest = std::max(largest, mapped[i+j].bytes);
                    }
                    dim3 grid(unsigned(std::min<size_t>(128, 1 + (largest-1)/4096)), unsigned(count));
                    Move<<<grid, 256, 0, flight->stream>>>(tile, reload);
                    Check(cudaGetLastError());
                }
            }
        }
        if (!kernel) {
            for (auto &part : parts) {
                Check(cudaMemcpyAsync(reload ? part.device : part.host, reload ? part.host : part.device,
                    part.bytes, reload ? cudaMemcpyHostToDevice : cudaMemcpyDeviceToHost, flight->stream));
            }
        }
        if (selected) *selected = kernel ? "kernel" : "direct";
        Check(cudaEventRecord(flight->done, flight->stream));
    }
    return [work](bool wait) {
        DeviceGuard guard;
        for (auto &flight : work) {
            if (flight->complete) continue;
            Check(cudaSetDevice(flight->gpu));
            auto result = wait ? cudaEventSynchronize(flight->done) : cudaEventQuery(flight->done);
            if (!wait && result == cudaErrorNotReady) return false;
            Check(result);
            flight->complete = true;
        }
        return true;
    };
}

} // namespace hicache
} // namespace weaveinfer

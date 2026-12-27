#pragma once

#include "worker_budget.h"
#include <cuda_runtime_api.h>

namespace weaveinfer::distributed {

/** 单卡 Worker 的 CUDA Runtime 接口。只操作绑定设备，指针和分配记录由显存管理器持有。 */
class CudaMemoryDriver {
public:
    explicit CudaMemoryDriver(int device) : device(device) {}

    void CheckDevice() const {
        int current = -1;
        Check(cudaGetDevice(&current));
        if (current != device) throw std::runtime_error("worker GPU is not available");
    }

    DeviceMemoryInfo Info() const {
        DeviceMemoryInfo info;
        Check(cudaMemGetInfo(&info.free, &info.total));
        return info;
    }

    void *Allocate(size_t bytes) const {
        void *address = nullptr;
        Check(cudaMalloc(&address, bytes));
        return address;
    }

    void Release(void *address) const { Check(cudaFree(address)); }

private:
    int device; ///< Worker 创建时绑定的 CUDA 逻辑设备号，整个生命周期不变。

    static void Check(cudaError_t status) {
        if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
    }
};

using WorkerMemory = WorkerMemoryManager<CudaMemoryDriver>;
}

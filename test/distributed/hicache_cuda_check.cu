#include "hicache_store.h"
#include <cuda_runtime.h>
#include "json11.hpp"
#include <chrono>
#include <cstring>
#include <iostream>
#include <stdexcept>

using namespace weaveinfer::hicache;
namespace {

/** 将 CUDA 错误转换为非零退出状态。 */
void Check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

/** 在真实设备上驱动正式传输接口。区段之间保留哨兵，防止错位读写被往返抵消。 */
void Run(const std::string &backend, size_t bytes, size_t count, int layout, int iterations) {
    if (!count || count > 256 || !bytes || bytes > (1u << 25) || iterations <= 0 || layout < 0 || layout > 3 ||
        (backend != "auto" && backend != "direct" && backend != "kernel"))
        throw std::invalid_argument("invalid transfer case");
    int device, version;
    cudaDeviceProp props{};
    Check(cudaGetDevice(&device));
    Check(cudaGetDeviceProperties(&props, device));
    Check(cudaRuntimeGetVersion(&version));
    // 0 双端连续，1 双端离散且反序，2 仅主机离散，3 仅设备离散。
    const size_t gpuStride = bytes + (layout == 1 || layout == 3 ? 32 : 0);
    const size_t hostStride = bytes + (layout == 1 || layout == 2 ? 32 : 0);
    const size_t total = gpuStride * count, hostSize = hostStride * count;
    uint8_t *raw = nullptr;
    Check(cudaMalloc(&raw, total));
    std::unique_ptr<uint8_t, decltype(&cudaFree)> memory(raw, &cudaFree);
    auto pinned = Pinned(hostSize);
    std::vector<uint8_t> input(total, 0x6b), expected(hostSize, 0xcc), result(total), restored(total, 0xa5);
    std::vector<Copy> parts;
    for (size_t i = 0; i < count; ++i) {
        size_t src = gpuStride * i, dst = hostStride * (layout == 1 ? count - i - 1 : i);
        for (size_t j = 0; j < bytes; ++j)
            input[src+j] = restored[src+j] = expected[dst+j] = uint8_t(i * 29 + j * 13);
        parts.push_back({raw + src, pinned.get() + dst, bytes, device});
    }
    Check(cudaMemcpy(raw, input.data(), total, cudaMemcpyHostToDevice));
    std::memset(pinned.get(), 0xcc, hostSize);

    json11::Json::object report;
    report["gpu"] = props.name;
    report["cuda"] = version;
    report["architecture"] = std::to_string(props.major) + std::to_string(props.minor);
    report["bytes"] = double(bytes * count);
    report["segments"] = int(count);
    report["gpu_stride"] = double(gpuStride);
    report["host_stride"] = double(hostStride);
    report["layout"] = layout;
    for (bool reload : {false, true}) {
        std::string key = reload ? "h2d" : "d2h", path;
        if (reload) Check(cudaMemset(raw, 0xa5, total));
        Check(cudaDeviceSynchronize());
        Transfer(parts, reload, backend, &path)(true);
        if (backend != "auto" && path != backend) throw std::runtime_error("backend mismatch");
        report[key] = path;
        json11::Json::array samples;
        for (int r = 0; r < 5; ++r) {
            auto begin = std::chrono::steady_clock::now();
            for (int i = 0; i < iterations; ++i) Transfer(parts, reload, backend)(true);
            samples.emplace_back(std::chrono::duration<double, std::micro>(
                std::chrono::steady_clock::now() - begin).count() / iterations);
        }
        report[key + "_us"] = samples;
        if (reload) {
            Check(cudaMemcpy(result.data(), raw, total, cudaMemcpyDeviceToHost));
            if (result != restored) throw std::runtime_error("device byte or sentinel mismatch");
        } else if (std::memcmp(expected.data(), pinned.get(), hostSize)) {
            throw std::runtime_error("host byte or sentinel mismatch");
        }
    }
    std::cout << json11::Json(report).dump() << '\n';
}
} // namespace

int main(int argc, char **argv) {
    if (argc != 6) return 2;
    try {
        Run(argv[1], std::stoull(argv[2]), std::stoull(argv[3]), std::stoi(argv[4]), std::stoi(argv[5]));
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}

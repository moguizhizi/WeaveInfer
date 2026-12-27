#include "distributed/worker_collective.h"

#include <exception>
#include <iostream>
#include <set>
#include <thread>
#include <vector>

namespace {
using weaveinfer::distributed::FirstInsufficientSlotRank;

/** 设备操作失败时不发布通过记录。 */
void Check(cudaError_t result) {
    if (result != cudaSuccess) throw std::runtime_error(cudaGetErrorString(result));
}

/** 保留组初始化、归约及销毁的原始错误。 */
void Check(ncclResult_t result) {
    if (result != ncclSuccess) throw std::runtime_error(ncclGetErrorString(result));
}

/**
 * 复用启动阶段的实际裁决，只有获准的组才继续下一次设备归约。
 * @param device 当前可见设备号。
 * @param rank 本次组内编号。
 * @param world 参与卡数。
 * @param comm 主线程持有的测试通信组，单卡为空。
 * @param blocked 当前卡是否因固定槽位预算不足而不能参与预热。
 * @param first 返回实际裁决的首个不足编号或卡数。
 * @param sum 返回后续集合通信的结果，未执行时保持零。
 */
void Probe(int device, uint32_t rank, uint32_t world, ncclComm_t comm, bool blocked,
           uint32_t &first, uint32_t &sum) {
    Check(cudaSetDevice(device));
    first = FirstInsufficientSlotRank(device, rank, world, comm, blocked);
    if (first != world) return;

    uint32_t input = rank + 1;
    void *buffer = nullptr;
    Check(cudaMalloc(&buffer, sizeof(input)));
    Check(cudaMemcpyAsync(buffer, &input, sizeof(input), cudaMemcpyHostToDevice, cudaStreamPerThread));
    if (comm) Check(ncclAllReduce(buffer, buffer, 1, ncclUint32, ncclSum, comm, cudaStreamPerThread));
    Check(cudaMemcpyAsync(&sum, buffer, sizeof(sum), cudaMemcpyDeviceToHost, cudaStreamPerThread));
    Check(cudaStreamSynchronize(cudaStreamPerThread));
    Check(cudaFree(buffer));
}

/**
 * 一次进程仅检查一种 TP 规模及槽位不足分布，逐卡保存实际裁决和后续计算值。
 * @param argc 参数个数。
 * @param argv 第一个参数按低位到高位标识各卡不足，随后依次为设备编号。
 * @return 任一卡异常或未正确参加后续归约时报错。
 */
int Run(int argc, char **argv) {
    if (argc != 3 && argc != 4 && argc != 6) throw std::invalid_argument("expected mask and 1/2/4 GPUs");
    const uint32_t world = argc - 2;
    const auto mask = std::stoul(argv[1]);
    if (mask >= (1u << world)) throw std::invalid_argument("invalid insufficient mask");
    std::vector<int> devices;
    for (int i = 2; i < argc; ++i) devices.push_back(std::stoi(argv[i]));
    const std::set<int> unique(devices.begin(), devices.end());
    if (unique.size() != world || *unique.begin() < 0) throw std::invalid_argument("invalid visible GPUs");

    std::vector<ncclComm_t> groups(world);
    if (world > 1) Check(ncclCommInitAll(groups.data(), int(world), devices.data()));
    std::vector<std::thread> threads;
    std::vector<std::exception_ptr> errors(world);
    std::vector<uint32_t> first(world, UINT32_MAX), sums(world);
    for (uint32_t r = 0; r < world; ++r) {
        threads.emplace_back([&, r] {
            try {
                Probe(devices[r], r, world, groups[r], mask & (1u << r), first[r], sums[r]);
            } catch (...) {
                errors[r] = std::current_exception();
            }
        });
    }
    for (auto &thread : threads) thread.join();
    for (const auto &error : errors) if (error) std::rethrow_exception(error);
    uint32_t expected = 0;
    while (expected < world && !(mask & (1u << expected))) ++expected;
    for (uint32_t r = 0; r < world; ++r) {
        Check(cudaSetDevice(devices[r]));
        if (groups[r]) Check(ncclCommDestroy(groups[r]));
        if (first[r] != expected || sums[r] != (mask ? 0u : world * (world + 1) / 2))
            throw std::runtime_error("wrong warmup slot result at rank " + std::to_string(r));
    }

    int version = 0;
    Check(cudaRuntimeGetVersion(&version));
    std::cout << "{\"status\":\"PASS\",\"backend\":\"process/warmup-slots\",\"cuda_runtime\":" << version
              << ",\"world\":" << world << ",\"mask\":" << mask << ",\"ranks\":[";
    for (uint32_t r = 0; r < world; ++r)
        std::cout << (r ? ", " : "") << "[" << r << "," << first[r] << "," << sums[r] << "]";
    std::cout << "]}\n";
    return 0;
}
} // namespace

int main(int argc, char **argv) {
    try {
        return Run(argc, argv);
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}

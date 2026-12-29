#pragma once

#include "distributed/worker_cuda.h"
#include "distributed/worker_nccl.h"
#include <chrono>
#include <filesystem>
#include <fstream>
#include <thread>

namespace weaveinfer::distributed::moe_test {
namespace fs = std::filesystem;

/** 只在测试进程组启动时交换 NCCL 身份，每个进程绑定一个逻辑设备。 */
inline void Connect(int rank, int world, ncclComm_t &comm) {
    RequireWorkerCuda(cudaSetDevice(rank), "select EP device");
    if (world == 1) return;
    ncclUniqueId id{};
    if (!rank) {
        RequireNccl(ncclGetUniqueId(&id), "EP bootstrap");
        std::ofstream file("nccl.tmp", std::ios::binary);
        file.write(reinterpret_cast<const char *>(&id), sizeof(id));
        file.close();
        if (!file) throw std::runtime_error("write group id");
        fs::rename("nccl.tmp", "nccl.bin");
    } else {
        const auto start = std::chrono::steady_clock::now();
        while (!fs::exists("nccl.bin")) {
            if (std::chrono::steady_clock::now() - start > std::chrono::seconds(30))
                throw std::runtime_error("missing group id");
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
        std::ifstream file("nccl.bin", std::ios::binary);
        if (!file.read(reinterpret_cast<char *>(&id), sizeof(id))) throw std::runtime_error("read group id");
    }
    RequireNccl(ncclCommInitRank(&comm, world, id, rank), "EP init");
}

} // namespace weaveinfer::distributed::moe_test

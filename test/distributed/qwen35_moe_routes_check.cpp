#include "distributed/qwen35_moe_model.h"
#include "distributed/worker_cuda.h"
#include "distributed/worker_nccl.h"
#include <chrono>
#include <fstream>
#include <iostream>
#include <thread>

namespace {
using namespace weaveinfer::distributed;
namespace fs = std::filesystem;

/** 只在测试进程组启动时交换 NCCL 身份，每个进程绑定一个逻辑设备。 */
void Connect(int rank, int world, ncclComm_t &comm) {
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

/** 检查进程独占的一块临时设备区。执行结束后回收，不参与权重计费。 */
struct Buffer {
    void *data = nullptr; ///< 当前逻辑卡上的 CUDA 地址，随本次用例销毁。
    explicit Buffer(size_t size) { RequireWorkerCuda(cudaMalloc(&data, size), "test allocation"); }
    ~Buffer() { cudaFree(data); }
    Buffer(const Buffer &) = delete;
    Buffer &operator=(const Buffer &) = delete;
};

/** 按顺序保存设备侧实际编号、权重、各专家结果、合并结果及回读输入。 */
void Save(std::ofstream &file, const void *data, size_t bytes) {
    std::vector<uint8_t> host(bytes);
    RequireWorkerCuda(cudaMemcpy(host.data(), data, bytes, cudaMemcpyDeviceToHost), "read EP output");
    file.write(reinterpret_cast<const char *>(host.data()), bytes);
}

/** 本卡无活动行时也要参加路由，非活动行的输出应保留原有字节。 */
void Run(int rank, int world, size_t active, ncclComm_t comm) {
    const Qwen35MoeShardLoader loader("model", rank, world);
    const auto &plan = loader.Plan();
    const qwen35_moe::Model model(loader, rank, comm, 2, SIZE_MAX, SIZE_MAX);
    if (!model.Norm() || !model.Embedding() || !model.Output() || !model.WeightBytes() ||
        (model.Embedding() == model.Output()) != (plan.output != "lm_head.weight"))
        throw std::runtime_error("invalid MoE vocabulary binding");
    const auto prefix = std::to_string(rank);
    std::ofstream bindings(prefix + ".layers");
    for (size_t i = 0; i < model.Config().layers.size(); ++i) {
        const auto &layer = model.At(i);
        if (!layer.before || !layer.after) throw std::runtime_error("missing MoE norms");
        bindings << i << ' ' << (std::holds_alternative<qwen35_moe::Full>(layer.attention) ? "F" : "L")
                 << ' ' << layer.plan.state << ' ' << layer.plan.denseWidth << ' '
                 << (std::holds_alternative<qwen35_moe::Block>(layer.feedForward) ? "S" : "D") << '\n';
    }
    bindings.close();
    if (!bindings) throw std::runtime_error("write MoE bindings");
    constexpr size_t capacity = 3;
    if (plan.hidden != 8 || plan.topK != 2 || active > capacity) throw std::runtime_error("fixture dimensions");
    const auto &block = std::get<qwen35_moe::Block>(model.At(0).feedForward);
    const auto size = block.Workspace(capacity);
    const size_t bytes = capacity * plan.hidden * 2;
    std::vector<uint8_t> host(bytes);
    std::ifstream source(prefix + ".input", std::ios::binary);
    if (!source.read(reinterpret_cast<char *>(host.data()), bytes)) throw std::runtime_error("missing input");
    Buffer input(bytes), output(bytes), workspace(size), failure(sizeof(uint32_t));
    const auto stream = cudaStreamPerThread;
    RequireWorkerCuda(cudaMemcpyAsync(input.data, host.data(), bytes, cudaMemcpyHostToDevice, stream), "input");
    RequireWorkerCuda(cudaMemsetAsync(output.data, 0x5a, bytes, stream), "guards");
    RequireWorkerCuda(cudaMemsetAsync(failure.data, 0, sizeof(uint32_t), stream), "failure");
    auto submit = [&](size_t available) {
        return block.Forward(active ? input.data : nullptr, active ? output.data : nullptr, active, capacity,
                             workspace.data, available, static_cast<uint32_t *>(failure.data), stream);
    };
    try {
        submit(size - 1);
        throw std::runtime_error("accepted short workspace");
    } catch (const std::invalid_argument &) {
        // 所有卡都在进入第一条集合通信之前拒绝。
    }
    const auto routes = submit(size);
    RequireWorkerCuda(cudaStreamSynchronize(stream), "EP completion");
    if (comm) ConfirmWorkerCollective(comm);

    std::ofstream file(prefix + ".output", std::ios::binary);
    Save(file, failure.data, sizeof(uint32_t));
    Save(file, routes.ids, capacity * plan.topK * sizeof(int));
    Save(file, routes.scores, capacity * plan.topK * sizeof(float));
    Save(file, routes.routed, bytes * plan.topK);
    Save(file, output.data, bytes);
    Save(file, input.data, bytes);
    file.close();
    if (!file) throw std::runtime_error("write EP output");
    std::cout << "complete " << rank << " " << world << " " << active << " " << size << '\n';
}
} // namespace

/** 每张卡一个独立进程。通信错误终止本组，不以空输出替代成功。 */
int main(int argc, char **argv) {
    ncclComm_t comm = nullptr;
    try {
        if (argc != 4) throw std::invalid_argument("expected RANK WORLD ACTIVE");
        const int rank = std::stoi(argv[1]), world = std::stoi(argv[2]);
        if (rank < 0 || rank >= world || world > 4) throw std::invalid_argument("invalid test group");
        Connect(rank, world, comm);
        Run(rank, world, std::stoul(argv[3]), comm);
        if (comm) RequireNccl(ncclCommDestroy(comm), "EP destroy");
        return 0;
    } catch (const std::exception &error) {
        if (comm) ncclCommAbort(comm);
        std::cerr << error.what() << '\n';
        return 1;
    }
}

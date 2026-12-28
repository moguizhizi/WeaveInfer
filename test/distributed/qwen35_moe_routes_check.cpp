#include "distributed/qwen35_moe_model.h"
#include "distributed/qwen35_moe_cache.h"
#include "distributed/worker_cuda.h"
#include "distributed/worker_nccl.h"
#include <algorithm>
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

/** 仅在测试边界检查非法操作确实被拒绝，不接受其他类别的失败。 */
template<class Error, class Action>
void Reject(Action action) {
    try {
        action();
    } catch (const Error &) {
        return;
    }
    throw std::runtime_error("accepted invalid MoE cache access");
}

/** 在所有层的首个 KV 页和两个线性状态区写入或核对独立字节。仅在回读时等待本卡流。 */
void Mark(qwen35_moe::Cache &cache, const Qwen35MoeText &cfg, const BatchItem &item, cudaStream_t stream,
          uint8_t tag, bool write, std::ostream &out) {
    auto visit = [&](void *base, size_t bytes, uint8_t value) {
        if (write) {
            RequireWorkerCuda(cudaMemsetAsync(base, value, bytes, stream), "mark MoE cache");
            return;
        }
        std::vector<uint8_t> copy(bytes);
        RequireWorkerCuda(cudaMemcpyAsync(copy.data(), base, bytes, cudaMemcpyDeviceToHost, stream), "read MoE cache");
        RequireWorkerCuda(cudaStreamSynchronize(stream), "check MoE cache");
        if (!std::all_of(copy.begin(), copy.end(), [value](auto v) { return v == value; }))
            throw std::runtime_error("modified MoE request cache");
        out << ' ' << unsigned(copy.front());
    };
    for (size_t i = 0; i < cfg.fullLayers && tag; ++i) {
        const auto kv = cache.KV(item, i);
        const auto bytes = 128 * cfg.kv * cfg.headDim * 2;
        visit(static_cast<uint8_t *>(kv.key) + kv.keys.at(0) * bytes, bytes, tag + 4 * i);
        visit(static_cast<uint8_t *>(kv.value) + kv.values.at(0) * bytes, bytes, tag + 4 * i + 1);
    }
    for (size_t i = 0; i < cfg.linearLayers; ++i) {
        const auto linear = cache.LinearState(item, i);
        const auto bytes = qwen35_moe::Cache::Storage(cfg, 128, 1, 1);
        visit(linear.conv, bytes.convolution / cfg.linearLayers, tag ? tag + 4 * i + 2 : 0);
        visit(linear.state, bytes.recurrent / cfg.linearLayers, tag ? tag + 4 * i + 3 : 0);
    }
}

/** 把实际专家通信放在第二轮写入期间。测试请求只提供缓存归属标记，不作为模型前向输入。 */
template<class Submit>
auto CheckCache(int rank, const Qwen35MoeText &cfg, cudaStream_t stream, Submit submit) {
    using qwen35_moe::Cache;
    const auto storage = Cache::Storage(cfg, 128, 4, 3);
    const auto budget = storage.kvPool + storage.convolution + storage.recurrent;
    Reject<std::length_error>([&] { Cache shortPool(cfg, rank, 128, 4, 3, budget - 1); });
    Cache cache(cfg, rank, 128, 4, 3, budget);
    std::ofstream out(std::to_string(rank) + ".cache");
    out << storage.kvPool << ' ' << storage.convolution << ' ' << storage.recurrent;
    auto acquire = [&](uint8_t id, uint32_t count, uint64_t generation) {
        BatchItem item{};
        item.key.uuid[0] = id;
        item.key.generation = generation;
        item.context = cache.Acquire(item.key, 512);
        item.count = count;
        return item;
    };
    auto a = acquire(1, 127, 1), b = acquire(2, 1, 1), c = acquire(3, 257, 1);
    Reject<std::logic_error>([&] { cache.Reserve({a, a}); });
    Reject<std::length_error>([&] { cache.Reserve({a, b, c}); });
    cache.Release(c.key, c.context);
    cache.Reserve({a, b});
    cache.Rollback(a);
    cache.Rollback(b);
    out << ' ' << cache.ReadyPages();

    auto finish = [&](const BatchItem &item, bool success) {
        if (!cache.Complete(item, success)) throw std::runtime_error("missing MoE completion");
        const auto status = cache.Query(item.key, item.context);
        if (status.busy) throw std::runtime_error("busy after completion");
        out << ' ' << status.slot << ' ' << status.completed << ' ' << status.pages;
    };
    cache.Reserve({a, b});
    for (auto &item : {a, b}) {
        cache.Start(item, stream);
        Mark(cache, cfg, item, stream, 16 * item.key.uuid[0] + rank, true, out);
        cache.Record(item);
    }
    RequireWorkerCuda(cudaStreamSynchronize(stream), "complete initial MoE append");
    finish(a, true);
    finish(b, true);

    a.start = a.count;
    a.count = 2;
    b.start = b.count;
    cache.Reserve({b, a});
    for (auto &item : {b, a}) {
        cache.Start(item, stream);
        Reject<std::logic_error>([&] { cache.Release(item.key, item.context); });
        Mark(cache, cfg, item, stream, 16 * item.key.uuid[0] + rank, false, out);
    }
    const auto routes = submit();
    for (auto &item : {b, a}) {
        Mark(cache, cfg, item, stream, 16 * item.key.uuid[0] + rank, false, out);
        cache.Record(item);
        Reject<std::logic_error>([&] { cache.Release(item.key, item.context); });
    }
    RequireWorkerCuda(cudaStreamSynchronize(stream), "complete reordered MoE append");
    finish(b, true);
    finish(a, true);
    out << ' ' << cache.ReadyPages();
    cache.Release(a.key, a.context);

    auto next = acquire(1, 1, 2);
    if (next.context == a.context) throw std::runtime_error("reused MoE context");
    Reject<std::invalid_argument>([&] { cache.Release(a.key, a.context); });
    Reject<std::invalid_argument>([&] { cache.Release(a.key, next.context); });
    cache.Reserve({next});
    cache.Start(next, stream);
    Mark(cache, cfg, next, stream, 0, false, out);
    cache.Record(next);
    RequireWorkerCuda(cudaStreamSynchronize(stream), "complete failed MoE append");
    finish(next, false);
    Reject<std::logic_error>([&] { cache.Reserve({next}); });
    cache.Release(next.key, next.context);
    cache.Release(b.key, b.context);
    out << ' ' << cache.ReadyPages() << '\n';
    out.close();
    if (!out) throw std::runtime_error("write MoE cache evidence");
    return routes;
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
    const auto routes = CheckCache(rank, model.Config(), stream, [&] { return submit(size); });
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

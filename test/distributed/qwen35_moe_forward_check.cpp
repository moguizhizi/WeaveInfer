#include "distributed/qwen35_moe_forward.h"
#include "qwen35_moe_group.h"
#include <iostream>

namespace {
using namespace weaveinfer::distributed;
using namespace weaveinfer::distributed::qwen35_moe;

/** 每个子进程独占一套流上临时区，在测试边界确认所有访问完成后释放。 */
struct Buffers {
    cudaStream_t stream = cudaStreamPerThread; ///< 进程本线程的运行时流。
    cublasHandle_t blas = nullptr;             ///< 仅用于该卡所有层的投影。
    void *scratch = nullptr;                   ///< 该卡最大行容量对应的设备工作区。
    uint32_t *failure = nullptr;               ///< 本轮数值或输入异常。
    float *logits = nullptr;                   ///< FP32 [2, 16]，每条请求至多取一个位置。
    float *deviceIds = nullptr;                ///< 两个本卡标量槽，按请求编号读取。

    void Init(size_t bytes) {
        if (cublasCreate(&blas) != CUBLAS_STATUS_SUCCESS || cublasSetStream(blas, stream) != CUBLAS_STATUS_SUCCESS)
            throw std::runtime_error("MoE test BLAS setup");
        RequireWorkerCuda(cudaMalloc(&scratch, bytes), "forward scratch");
        RequireWorkerCuda(cudaMalloc(reinterpret_cast<void **>(&failure), 4), "forward status");
        RequireWorkerCuda(cudaMalloc(reinterpret_cast<void **>(&logits), 32 * sizeof(float)), "forward logits");
        RequireWorkerCuda(cudaMalloc(reinterpret_cast<void **>(&deviceIds), 2 * sizeof(float)), "decode slots");
    }

    ~Buffers() {
        cudaStreamSynchronize(stream);
        if (blas) cublasDestroy(blas);
        cudaFree(deviceIds);
        cudaFree(logits);
        cudaFree(failure);
        cudaFree(scratch);
    }
};

/** 本卡按输入文件重放多轮计划。无本地请求的轮次必须实际参与所有稀疏层。 */
void Run(int rank, int world, int rounds, ncclComm_t comm) {
    const auto prefix = std::to_string(rank);
    std::ifstream plan(prefix + ".plan");
    std::ofstream out(prefix + ".logits", std::ios::binary);
    Qwen35MoeShardLoader loader("model", rank, world);
    Model model(loader, rank, comm, 2, SIZE_MAX, SIZE_MAX);
    if (model.Config().vocab != 16) throw std::runtime_error("invalid test vocabulary");
    Cache cache(model.Config(), rank, 4, 16, 2, SIZE_MAX);
    BatchIndex index(cache, 16);
    Buffers gpu;
    gpu.Init(ForwardBytes(model, 16));
    BatchItem slots[2]{};

    for (int step = 0; step < rounds; ++step) {
        uint32_t capacity, n;
        if (!(plan >> capacity >> n) || !capacity || capacity > 16 || n > 2)
            throw std::runtime_error("invalid batch");
        std::vector<BatchItem> items;
        std::vector<uint32_t> tokens;
        float local[2]{};
        for (unsigned j = 0; j < n; ++j) {
            unsigned id, count, sample, decode;
            if (!(plan >> id >> count >> sample >> decode) || id >= 2 || !count || count > capacity ||
                sample > 1 || decode > 1 || (decode && count != 1))
                throw std::runtime_error("invalid item");
            auto &slot = slots[id];
            if (!slot.context) {
                slot.key.uuid[0] = rank + 1;
                slot.key.uuid[1] = id + 1;
                slot.key.generation = 1;
                slot.context = cache.Acquire(slot.key, 32);
            }
            auto item = slot;
            item.offset = uint32_t(tokens.size());
            item.count = count;
            if (sample) item.sampleStep = step + 1;
            for (unsigned i = 0; i < count; ++i) {
                uint32_t token;
                if (!(plan >> token) || token >= 16) throw std::runtime_error("invalid test token");
                if (decode) {
                    item.phase = Phase::Decode;
                    item.decodeToken = gpu.deviceIds + id;
                    local[id] = float(token);
                    token = UINT32_MAX;
                }
                tokens.push_back(token);
            }
            items.push_back(item);
        }
        cache.Reserve(items);
        for (auto &item : items) cache.Start(item, gpu.stream);
        RequireWorkerCuda(cudaMemcpyAsync(gpu.deviceIds, local, sizeof(local), cudaMemcpyHostToDevice, gpu.stream),
                          "device input");
        RequireWorkerCuda(cudaMemsetAsync(gpu.logits, 0, 32 * sizeof(float), gpu.stream), "clear score rows");
        index.Prepare(items, gpu.stream, &tokens);
        const auto bytes = ForwardBytes(model, capacity);
        try {
            Forward(model, index, capacity, gpu.blas, gpu.scratch, bytes - 1, gpu.logits, 32, gpu.failure);
            throw std::runtime_error("accepted short forward workspace");
        } catch (const std::invalid_argument &) {}
        Forward(model, index, capacity, gpu.blas, gpu.scratch, bytes, gpu.logits, 32, gpu.failure);
        for (auto &item : items) cache.Record(item);
        RequireWorkerCuda(cudaStreamSynchronize(gpu.stream), "MoE round");
        if (comm) ConfirmWorkerCollective(comm);

        uint32_t failed;
        float scores[32];
        RequireWorkerCuda(cudaMemcpy(&failed, gpu.failure, sizeof(failed), cudaMemcpyDeviceToHost), "model status");
        RequireWorkerCuda(cudaMemcpy(scores, gpu.logits, sizeof(scores), cudaMemcpyDeviceToHost), "model logits");
        if (failed) throw std::runtime_error("MoE numerical failure");
        for (const auto &item : items) {
            if (!cache.Complete(item, true)) throw std::runtime_error("pending MoE append");
            slots[item.key.uuid[1] - 1].start += item.count;
        }
        const uint32_t record[] = {index.Rows(), index.Samples(), slots[0].start, slots[1].start, cache.ReadyPages()};
        out.write(reinterpret_cast<const char *>(record), sizeof(record));
        out.write(reinterpret_cast<const char *>(scores), sizeof(scores));
    }

    for (auto &item : slots) if (item.context) cache.Release(item.key, item.context);
    out.close();
    std::string extra;
    if (!out || (plan >> extra) || cache.ReadyPages() != 16) throw std::runtime_error("incomplete MoE forward");
    std::cout << "complete " << rank << ' ' << world << ' ' << rounds << " forward\n";
}
} // namespace

int main(int argc, char **argv) {
    ncclComm_t comm = nullptr;
    try {
        if (argc != 4) throw std::invalid_argument("expected RANK WORLD ROUNDS");
        const int rank = std::stoi(argv[1]), world = std::stoi(argv[2]), rounds = std::stoi(argv[3]);
        if (rank < 0 || rank >= world || world > 4 || rounds <= 0 || rounds > 16)
            throw std::invalid_argument("invalid test group");
        moe_test::Connect(rank, world, comm);
        Run(rank, world, rounds, comm);
        if (comm) RequireNccl(ncclCommDestroy(comm), "destroy EP group");
        return 0;
    } catch (const std::exception &e) {
        if (comm) ncclCommAbort(comm);
        std::cerr << e.what() << '\n';
        return 1;
    }
}

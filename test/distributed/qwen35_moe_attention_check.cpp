#include "distributed/qwen35_moe_attention.h"
#include "distributed/worker_cuda.h"
#include <fstream>
#include <iostream>

namespace {
using namespace weaveinfer::distributed;
using namespace weaveinfer::distributed::qwen35_moe;

/** 单卡测试使用与模型相同的流和矩阵乘接口。发生异常时先排空在途访问，再释放临时区。 */
struct RunBuffers {
    cudaStream_t stream = cudaStreamPerThread; ///< 本进程执行线程独占，运行时持有。
    cublasHandle_t blas = nullptr;             ///< 整个用例绑定同一流。
    void *input = nullptr;                     ///< FP16 [16, 8] 已归一化输入。
    void *output = nullptr;                    ///< FP16 [16, 8] 输出投影。
    void *scratch = nullptr;                   ///< 各轮共用临时区。
    uint32_t *failure = nullptr;               ///< 每轮清零，回读后核实。

    void Init(size_t bytes) {
        if (cublasCreate(&blas) != CUBLAS_STATUS_SUCCESS || cublasSetStream(blas, stream) != CUBLAS_STATUS_SUCCESS)
            throw std::runtime_error("cannot create MoE BLAS context");
        RequireWorkerCuda(cudaMalloc(&input, 256), "input");
        RequireWorkerCuda(cudaMalloc(&output, 256), "output");
        RequireWorkerCuda(cudaMalloc(&scratch, bytes), "scratch");
        RequireWorkerCuda(cudaMalloc(reinterpret_cast<void **>(&failure), sizeof(uint32_t)), "failure");
    }

    ~RunBuffers() {
        cudaStreamSynchronize(stream);
        if (blas) cublasDestroy(blas);
        cudaFree(input);
        cudaFree(output);
        cudaFree(scratch);
        cudaFree(failure);
    }
};

/** 回读连续 FP16 区间。每次保存前已在用例边界等待流完成。 */
void Save(std::ofstream &file, const void *source, size_t elements) {
    std::vector<uint16_t> host(elements);
    RequireWorkerCuda(cudaMemcpy(host.data(), source, elements * 2, cudaMemcpyDeviceToHost), "attention readback");
    file.write(reinterpret_cast<const char *>(host.data()), elements * 2);
}

/** 用两个上下文重放变长批次，保存输出和每条请求的有效 KV 历史或线性状态。 */
void Check(bool linear) {
    RequireWorkerCuda(cudaSetDevice(0), "select attention device");
    const Qwen35MoeShardLoader loader("model", 0, 1);
    const Model model(loader, 0, nullptr, 2, SIZE_MAX, SIZE_MAX);
    const auto &c = model.Config();
    if (c.hidden != 8 || c.kv != 1 || c.headDim != 4 || c.fullLayers != 1 || c.linearLayers != 1)
        throw std::runtime_error("unexpected attention fixture dimensions");
    Cache cache(c, 0, 4, 16, 2, SIZE_MAX);
    BatchIndex index(cache, 16);
    RunBuffers gpu;
    const auto required = linear ? LinearBytes : FullBytes;
    gpu.Init(required(c, 16));
    BatchItem slots[2]{};
    for (unsigned i = 0; i < 2; ++i) {
        slots[i].key.uuid[0] = i + 1;
        slots[i].key.generation = 1;
        slots[i].context = cache.Acquire(slots[i].key, 32);
    }

    std::ifstream batches("batches.txt"), source("input.bin", std::ios::binary);
    std::ofstream file("observed.bin", std::ios::binary);
    int n, rounds = 0;
    while (batches >> n) {
        if (n < 1 || n > 2) throw std::runtime_error("invalid request count");
        std::vector<BatchItem> items;
        uint32_t rows = 0;
        for (int i = 0; i < n; ++i) {
            unsigned id, count;
            if (!(batches >> id >> count) || id > 1 || !count || count > 16 - rows)
                throw std::runtime_error("invalid request");
            auto item = slots[id];
            item.count = count;
            item.offset = rows;
            rows += count;
            items.push_back(item);
        }
        uint16_t x[128];
        if (!source.read(reinterpret_cast<char *>(x), rows * 16)) throw std::runtime_error("missing input");
        cache.Reserve(items);
        for (const auto &item : items) cache.Start(item, gpu.stream);
        auto invalid = items;
        invalid.front().offset = 1;
        try {
            index.Prepare(invalid, gpu.stream);
            throw std::runtime_error("accepted wrong request offset");
        } catch (const std::invalid_argument &) {}
        index.Prepare(items, gpu.stream);
        RequireWorkerCuda(cudaMemcpyAsync(gpu.input, x, rows * 16, cudaMemcpyHostToDevice, gpu.stream), "input rows");
        RequireWorkerCuda(cudaMemsetAsync(gpu.failure, 0, 4, gpu.stream), "reset failure");
        const auto run = [&](size_t bytes) {
            const auto forward = linear ? LinearForward : FullForward;
            forward(model, linear ? 0 : 1, index, gpu.blas, gpu.input, gpu.output, gpu.scratch, bytes, gpu.failure);
        };
        try {
            run(required(c, rows) - 1);
            throw std::runtime_error("accepted short scratch");
        } catch (const std::invalid_argument &) {}
        run(required(c, rows));
        RequireWorkerCuda(cudaStreamSynchronize(gpu.stream), "attention completion");
        uint32_t failure;
        RequireWorkerCuda(cudaMemcpy(&failure, gpu.failure, 4, cudaMemcpyDeviceToHost), "read failure");
        if (failure) throw std::runtime_error("nonfinite attention");
        Save(file, gpu.output, rows * 8);

        for (const auto &item : items) {
            if (linear) {
                const auto view = cache.LinearState(item, 0);
                const auto storage = Cache::Storage(c, 4, 1, 1);
                Save(file, view.conv, storage.convolution / 2);
                Save(file, view.state, storage.recurrent / 2);
            } else {
                const auto kv = cache.KV(item, 0);
                for (uint32_t j = 0; j < item.start + item.count; ++j) {
                    const auto row = [j](void *base, int page) {
                        return static_cast<uint8_t *>(base) + (page * 4 + j % 4) * 8;
                    };
                    Save(file, row(kv.key, kv.keys.at(j / 4)), 4);
                    Save(file, row(kv.value, kv.values.at(j / 4)), 4);
                }
            }
            cache.Record(item);
        }
        RequireWorkerCuda(cudaStreamSynchronize(gpu.stream), "confirm append");
        for (auto &item : items) {
            if (!cache.Complete(item, true)) throw std::runtime_error("unfinished attention");
            slots[item.key.uuid[0] - 1].start += item.count;
        }
        ++rounds;
    }
    for (const auto &item : slots) cache.Release(item.key, item.context);
    file.close();
    if (!rounds || !batches.eof() || source.peek() != EOF || !file || cache.ReadyPages() != 16)
        throw std::runtime_error("incomplete attention evidence");
    std::cout << "attention rounds " << rounds << '\n';
}
} // namespace

int main(int argc, char **argv) {
    try {
        if (argc > 2 || (argc == 2 && std::string(argv[1]) != "linear"))
            throw std::invalid_argument("expected optional linear mode");
        Check(argc == 2);
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}

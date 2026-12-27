// 按本卡实际跨度上传分片，在正式汇总和设备采样之间不插入主机回读。
#include "distributed/executor_sampling.h"
#include "distributed/vocabulary_logits.h"

#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <thread>
#include <vector>

namespace {
using namespace weaveinfer::distributed;
namespace fs = std::filesystem;

/** CUDA 失败保留原始错误并停止当前用例。 */
void Check(cudaError_t code) {
    if (code != cudaSuccess) throw std::runtime_error(cudaGetErrorString(code));
}

/** 建组或清理失败也计入用例结果。 */
void Check(ncclResult_t code) {
    if (code != ncclSuccess) throw std::runtime_error(ncclGetErrorString(code));
}

/**
 * 每线程代表一个 Rank，在同一工作区顺序汇总多行，保留每行的分数及真实采样 ID。
 * @param dir 本次用例的分片文件和逐卡输出目录。
 * @param vocab 全局有效词表长度。
 * @param rows 顺序处理的行数。
 * @param pad 本地物理行尾额外填充的元素数。
 * @param mode 贪心、固定抽样位置或预期拒绝的非法输入。
 * @param device 可见设备编号。
 * @param rank 本线程在通信组中的编号。
 * @param world 通信组规模。
 * @param comm 主线程持有的通信组，单卡为空。
 */
void Verify(const fs::path &dir, uint32_t vocab, uint32_t rows, uint32_t pad, const std::string &mode,
            int device, uint32_t rank, uint32_t world, ncclComm_t comm) {
    Check(cudaSetDevice(device));
    VocabularyLogits op(vocab, device, rank, world, comm);
    const auto stride = op.Local().count + pad;
    const auto suffix = "_" + std::to_string(rank) + ".bin";
    const auto path = dir / ("input" + suffix);
    const size_t bytes = sizeof(float) * size_t(rows) * stride;
    std::vector<float> host(size_t(rows) * stride);
    std::ifstream input(path, std::ios::binary);
    if (fs::file_size(path) != bytes || !input.read(reinterpret_cast<char *>(host.data()), bytes))
        throw std::runtime_error("bad local logits shape");

    const auto plan = PlanSampling(vocab);
    void *local = nullptr, *gather = nullptr, *scratch = nullptr, *result = nullptr;
    Check(cudaMalloc(&local, bytes));
    if (op.Bytes()) Check(cudaMalloc(&gather, op.Bytes()));
    Check(cudaMalloc(&scratch, plan.Bytes()));
    Check(cudaMalloc(&result, sizeof(float)));
    Check(cudaMemcpy(local, host.data(), bytes, cudaMemcpyHostToDevice));

    const bool reject = mode == "short_stride" || mode == "short_workspace";
    const auto *first = static_cast<const float *>(local);
    if (reject) {
        try {
            op.Gather(first, mode == "short_stride" ? op.Local().count - 1 : stride, gather,
                      mode == "short_workspace" ? op.Bytes() - 1 : op.Bytes());
            throw std::runtime_error("invalid logits input accepted");
        } catch (const std::invalid_argument &) {}
    } else {
        std::ofstream output(dir / ("result" + suffix), std::ios::binary);
        const bool greedy = mode == "greedy";
        const auto params = greedy ? SamplingParameters{} : SamplingParameters{1.0, 3, 0.61, 42};
        for (uint32_t row = 0; row < rows; ++row) {
            const auto *source = first + size_t(row) * stride;
            const auto *scores = op.Gather(source, stride, gather, op.Bytes());
            if ((world == 1) != (scores == source)) throw std::runtime_error("unexpected logits alias");

            DeviceBuffer buffer{std::shared_ptr<const void>(scores, [](const void *) {}), sizeof(float) * vocab, {}};
            LogitsView single{std::move(buffer), vocab, 0, vocab, {SampleRow{{{1}, 1}, row + 1}}};
            std::vector<float> trace;
            const auto id = SampleDeviceRow(single, static_cast<float *>(result), params, greedy ? 0 : 0.78,
                                            plan, scratch, &trace);
            output.write(reinterpret_cast<const char *>(&id), sizeof(id));
            output.write(reinterpret_cast<const char *>(trace.data()), trace.size() * sizeof(float));
        }
        output.close();
        if (!output) throw std::runtime_error("cannot save sampled scores");
    }
    Check(cudaFree(result));
    Check(cudaFree(scratch));
    if (gather) Check(cudaFree(gather));
    Check(cudaFree(local));
}

/** 运行一组独立设备线程，任一卡失败即由外层记录为功能失败。 */
int Run(int argc, char **argv) {
    if (argc != 7 && argc != 8 && argc != 10) throw std::invalid_argument("expected dir vocab rows pad mode GPUs");
    const int world = argc - 6;
    const int vocab = std::stoi(argv[2]), rows = std::stoi(argv[3]), pad = std::stoi(argv[4]);
    const std::string mode = argv[5];
    if (vocab < world || vocab > 250000 || rows < 1 || rows > 16 || pad < 0 || pad > 256 ||
        (mode != "greedy" && mode != "top_p" && mode != "short_stride" &&
         !(mode == "short_workspace" && world > 1)))
        throw std::invalid_argument("invalid vocabulary test input");

    std::vector<int> devices;
    for (int i = 6; i < argc; ++i) devices.push_back(std::stoi(argv[i]));
    std::vector<ncclComm_t> groups(world);
    if (world > 1) Check(ncclCommInitAll(groups.data(), world, devices.data()));
    std::vector<std::thread> threads;
    std::vector<std::exception_ptr> errors(world);
    for (int r = 0; r < world; ++r) {
        threads.emplace_back([&, r] {
            try {
                Verify(argv[1], vocab, rows, pad, mode, devices[r], r, world, groups[r]);
            } catch (...) {
                errors[r] = std::current_exception();
            }
        });
    }
    for (auto &thread : threads) thread.join();
    for (const auto &error : errors) if (error) std::rethrow_exception(error);
    if (world > 1) {
        for (int r = 0; r < world; ++r) {
            Check(cudaSetDevice(devices[r]));
            Check(ncclCommDestroy(groups[r]));
        }
    }
    int version = 0;
    Check(cudaRuntimeGetVersion(&version));
    std::cout << "{\"status\":\"PASS\",\"backend\":\"process/vocabulary-logits\",\"world\":" << world
              << ",\"mode\":\"" << mode << "\",\"cuda_runtime\":" << version << "}\n";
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

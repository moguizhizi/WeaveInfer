// 按本卡实际跨度上传分片，在正式汇总和设备采样之间不插入主机回读。
#include "distributed/executor_sampling.h"
#include "distributed/process_sampling.h"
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

/** 只在此专项使用独立的请求身份验证非有限分数后的同组复用。 */
bool FailureMode(const std::string &mode) {
    return mode == "broadcast_failure_greedy" || mode == "broadcast_failure_random" ||
           mode == "broadcast_failure_cpu";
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
    const bool mtp = mode == "mtp";
    const bool broadcast = mtp || mode.rfind("broadcast_", 0) == 0;
    const bool recordGroup = (!mtp && broadcast) || mode == "independent_resume";
    // 只在检查器中显式比较独立采样路径，正式 Worker 仍选未经验证时的默认路径。
    const bool cpu = mode == "broadcast_failure_cpu";
    const SamplingGroup group({device, rank, world}, comm, !broadcast, cpu);
    if (group.CpuReference() != (cpu && rank == 0)) throw std::runtime_error("unexpected CPU sampler");
    const auto stride = op.Local().count + pad;
    const auto suffix = "_" + std::to_string(rank) + ".bin";
    const auto path = dir / ("input" + suffix);
    const size_t bytes = sizeof(float) * size_t(rows) * stride;
    std::vector<float> host(size_t(rows) * stride);
    std::ifstream input(path, std::ios::binary);
    if (fs::file_size(path) != bytes || !input.read(reinterpret_cast<char *>(host.data()), bytes))
        throw std::runtime_error("bad local logits shape");

    const auto plan = group.Samples() ? PlanSampling(vocab, mtp ? 2 : 0) : SamplingWorkspace{vocab};
    void *local = nullptr, *gather = nullptr, *scratch = nullptr, *result = nullptr;
    Check(cudaMalloc(&local, bytes));
    if (op.Bytes()) Check(cudaMalloc(&gather, op.Bytes()));
    if (plan.Bytes()) Check(cudaMalloc(&scratch, plan.Bytes()));
    Check(cudaMalloc(&result, world * sizeof(float)));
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
        std::ofstream evidence;
        if (recordGroup) evidence.open(dir / ("sampler" + suffix), std::ios::binary);
        const bool failure = FailureMode(mode);
        const bool greedy = mode == "greedy" || mode == "broadcast_greedy" || mode == "broadcast_failure_greedy";
        auto params = greedy ? SamplingParameters{} : SamplingParameters{1.0, 3, 0.61, 42};
        // 两种有限输入在重复惩罚后才变为无穷。第二个请求沿用系数但没有首个请求的历史。
        const bool overflow = failure && (vocab == 21 || vocab == 23);
        if (overflow) params.repeatPenalty = vocab == 21 ? 2.0 : 0.5;
        if (mode == "penalty") params.repeatPenalty = 2.0;
        const uint32_t accepted = mode == "independent_resume" || mode == "broadcast_resume" ? 7 : 0;
        std::optional<RequestSamplingStream> stream;
        if (recordGroup && !failure && group.NeedsDraw(params)) stream.emplace(params.seed, accepted);

        for (uint32_t row = 0; row < rows; ++row) {
            // 各卡同一请求使用不同槽号。先以非法 ID 覆盖，漏写结果不能沿用上一行。
            Check(cudaMemsetAsync(result, 0xff, world * sizeof(float), cudaStreamPerThread));
            const auto *source = first + size_t(row) * stride;
            MtpSamplingRow verification{};
            if (mtp) {
                // 用上一行提议，当前行验证。两槽轮换，强制覆盖不同分布支持集。
                const auto *proposal = op.Gather(row ? source - stride : source, stride, gather, op.Bytes());
                const double draw = group.Samples() ? (row == 4 ? 0.75 : 0.25) : 0.0;
                const auto candidate = SampleDraftToken(group, proposal, static_cast<float *>(result) + rank,
                                                        params, draw, plan, scratch, {}, row % 2);
                constexpr uint32_t expected[] = {0, 0, 16, 8, 8};
                if (candidate != expected[row]) throw std::runtime_error("wrong proposal");
                if (group.Samples()) verification = {plan.Draft(scratch, row % 2), candidate, row == 1 ? 0.4 : 0.9};
                Check(cudaMemsetAsync(result, 0xff, world * sizeof(float), cudaStreamPerThread));
            }
            const auto *scores = op.Gather(source, stride, gather, op.Bytes());
            if ((world == 1) != (scores == source)) throw std::runtime_error("unexpected logits alias");

            DeviceBuffer buffer{std::shared_ptr<const void>(scores, [](const void *) {}), sizeof(float) * vocab, {}};
            // 故障专项的两行分别属于两个请求。第一行失败后不允许沿原请求继续抽样。
            const uint64_t step = failure ? 1 : accepted + row + 1;
            const RequestKey key{{uint8_t(failure ? row + 1 : 1)}, 1};
            if (failure && group.NeedsDraw(params)) stream.emplace(params.seed);
            LogitsView single{std::move(buffer), vocab, 0, vocab, {SampleRow{key, step}}};
            std::vector<float> trace;
            const auto uniform = stream ? stream->Draw(step) : (greedy || recordGroup || !group.Samples() ? 0.0 : 0.78);
            RepeatHistory history;
            // 固定历史使每行都走排序键还原分数的正式路径，原始行仍要逐位不变。
            if (mode == "penalty" || (overflow && !row)) history.Push(vocab - 1);
            const bool workspace = group.Samples() && (group.NeedsDraw(params) || history.count);
            uint32_t id{};
            bool rejected = false;
            try {
                id = SampleDeviceRow(group, single, static_cast<float *>(result) + rank, params,
                                     uniform, plan, workspace ? scratch : nullptr, &trace, history, verification);
            } catch (const NonfiniteLogits &) {
                // 只把正式采样器的专用异常写为无效 ID，其他 CUDA 或通信错误仍由检查器上抛。
                if (!failure || row || (world > 1 && !group.Broadcasts())) throw;
                rejected = true;
                id = UINT32_MAX;
            }
            if (failure && ((row == 0) != rejected))
                throw std::runtime_error("unexpected nonfinite sample outcome");
            if (recordGroup) {
                const uint64_t values[] = {step, group.Samples(), plan.Bytes(), rank, id,
                    stream ? uint64_t(uniform * 9007199254740992.0) : UINT64_MAX};
                evidence.write(reinterpret_cast<const char *>(values), sizeof(values));
            }
            output.write(reinterpret_cast<const char *>(&id), sizeof(id));
            output.write(reinterpret_cast<const char *>(trace.data()), trace.size() * sizeof(float));
        }
        if (recordGroup) {
            evidence.close();
            if (!evidence) throw std::runtime_error("cannot save sampling group evidence");
        }
        output.close();
        if (!output) throw std::runtime_error("cannot save sampled scores");
    }
    Check(cudaFree(result));
    if (scratch) Check(cudaFree(scratch));
    if (gather) Check(cudaFree(gather));
    Check(cudaFree(local));
}

/** 运行一组独立设备线程，任一卡失败即由外层记录为功能失败。 */
int Run(int argc, char **argv) {
    if (argc != 7 && argc != 8 && argc != 10) throw std::invalid_argument("expected dir vocab rows pad mode GPUs");
    const int world = argc - 6;
    const int vocab = std::stoi(argv[2]), rows = std::stoi(argv[3]), pad = std::stoi(argv[4]);
    const std::string mode = argv[5];
    const bool groupMode = mode == "broadcast_greedy" || mode == "broadcast_initial" ||
                           mode == "broadcast_resume" || mode == "independent_resume";
    if (vocab < world || vocab > 250000 || rows < 1 || rows > 16 || pad < 0 || pad > 256 ||
        (mode != "greedy" && mode != "top_p" && mode != "penalty" && mode != "short_stride" &&
         !(mode == "short_workspace" && world > 1) && !(groupMode && world > 1) &&
         !(mode == "mtp" && vocab == 17 && rows == 5) && !(FailureMode(mode) && rows == 2)))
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

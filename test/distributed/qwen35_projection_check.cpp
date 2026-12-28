#include "distributed/fp16_sum.h"
#include "models/qwen3_5_projection.h"
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <thread>
#include <vector>

namespace {
using namespace weaveinfer;
namespace fs = std::filesystem;

/** 将设备运行时错误保留为该用例的失败原因。 */
void Check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

/** 组创建和销毁失败均不得记录为正常运行。 */
void Check(ncclResult_t status) {
    if (status != ncclSuccess) throw std::runtime_error(ncclGetErrorString(status));
}

/**
 * 读取一份指定精度的夹具并上传到当前设备，输入文件必须恰好覆盖张量。
 * @param path 当前卡的矩阵或所有卡相同的残差文件。
 * @param data 本线程独占的 FP16 或 FP32 张量，调用前已经设定逻辑形状。
 * @param device 当前卡的可见编号。
 */
void Load(const fs::path &path, Data &data, int device) {
    const auto size = data.GetBytes();
    if (!size || size > (64u << 20) || size != fs::file_size(path))
        throw std::invalid_argument("projection input size mismatch: " + path.string());
    std::vector<char> bytes(size);
    std::ifstream file(path, std::ios::binary);
    if (!file.read(bytes.data(), size)) throw std::runtime_error("cannot read " + path.string());
    data.directMemory = true;
    data.dataDevice = DataDevice::CUDA;
    data.dataDeviceIds = {device};
    data.Allocate(false);
    Check(cudaMemcpy(data.cudaData, bytes.data(), size, cudaMemcpyHostToDevice));
}

/** 设备完成后保留逐卡求和结果和残差输出，供 Python 分别核对。 */
void Save(const fs::path &path, const Data &data) {
    std::vector<char> bytes(data.GetBytes());
    Check(cudaMemcpy(bytes.data(), data.cudaData, bytes.size(), cudaMemcpyDeviceToHost));
    std::ofstream file(path, std::ios::binary);
    file.write(bytes.data(), bytes.size());
    file.close();
    if (!file) throw std::runtime_error("cannot save " + path.string());
}

/**
 * 每张卡一个提交线程，复用进程后端的投影、通信及残差操作。仅最后回读时等待设备。
 * @param dir 共享输入和独立结果目录。
 * @param tokens 本次输入位置数。
 * @param hidden 完整输出宽度。
 * @param width 本卡权重列数。
 * @param device 当前卡可见编号。
 * @param rank 本次通信组中的卡序。
 * @param world 参与本次投影的卡数。
 * @param comm 由用例主线程持有至全部回读结束的通信组。
 */
void Project(const fs::path &dir, int tokens, int hidden, int width, int device,
             uint32_t rank, uint32_t world, ncclComm_t comm) {
    Check(cudaSetDevice(device));
    distributed::ProcessFp16Sum sum(device, rank, world, comm);
    Qwen3CudaDirectRunner runner(device);
    const auto suffix = "_" + std::to_string(rank) + ".bin";
    Data input(DataType::FLOAT16, {1, tokens, width}), weight(DataType::FLOAT16, {hidden, width});
    Data residual(DataType::FLOAT16, {1, tokens, hidden}), partial, bias;
    Load(dir / ("input" + suffix), input, device);
    Load(dir / ("weight" + suffix), weight, device);
    Load(dir / "residual.bin", residual, device);

    Qwen35ProcessProjection(runner, input, weight, bias, partial, residual, sum);
    Check(cudaGetLastError());
    Check(cudaStreamSynchronize(cudaStreamPerThread));
    Save(dir / ("sum" + suffix), partial);
    Save(dir / ("output" + suffix), residual);
}

/**
 * 使用独立设备输入验证本卡 Gate/Up 的拒绝边界，不执行普通生成。
 * @param dir 仅供此用例读取的 FP16 或 FP32[1,1,8] 输入与 FP16[4,8] 或 [3,8] 权重目录。
 * @param fault 指定一个非法维度、精度、偏置或独占缓冲区冲突。
 * @return 仅匹配布局拒绝且输入未被改写时返回零，其他异常由检查器报告。
 */
int RejectGateUp(const fs::path &dir, const std::string &fault) {
    Check(cudaSetDevice(0));
    Qwen3CudaDirectRunner runner(0);
    Data input(fault == "reject_fp32" ? DataType::FLOAT32 : DataType::FLOAT16, {1, 1, 8});
    Data weight(DataType::FLOAT16, {fault == "reject_odd" ? 3 : 4, 8});
    Load(dir / "input.bin", input, 0);
    Load(dir / "weight.bin", weight, 0);
    Data middle, output, bias;
    if (fault == "reject_bias") bias.Resize({4});
    else if (fault == "reject_stride") weight.strides[0] += 1;
    else if (fault == "reject_shape") weight.Reshape({8, 4});
    else if (fault != "reject_fp32" && fault != "reject_odd" && fault != "reject_input" && fault != "reject_workspace")
        throw std::invalid_argument("unknown Gate/Up fault");

    auto &target = fault == "reject_input" ? input : (fault == "reject_workspace" ? middle : output);
    try {
        Qwen35ProcessGateUp(runner, input, weight, bias, middle, target);
    } catch (const std::invalid_argument &e) {
        if (std::string(e.what()) != "invalid Qwen3.5 process Gate/Up layout" || output.cudaData || middle.cudaData)
            throw;
        Save(dir / "after.bin", input);
        std::cout << "{\"status\":\"PASS\",\"backend\":\"process/reject-gate-up\",\"reason\":\""
                  << e.what() << "\"}\n";
        return 0;
    }
    throw std::runtime_error("Gate/Up accepted an invalid layout");
}

/**
 * 为一个投影用例创建临时通信组，每卡独立调用正式算子。异常向上传播并由外层超时保护。
 * @param argc 目录和形状后按卡成对提供设备号与本卡列数。
 * @param argv 本轮检查器参数。
 * @return 只在所有卡完成且证据写入成功后返回零。
 */
int Run(int argc, char **argv) {
    if (argc != 8 && argc != 12) throw std::invalid_argument("expected directory tokens hidden (gpu width)...");
    const fs::path dir = argv[1];
    const int tokens = std::stoi(argv[2]), hidden = std::stoi(argv[3]);
    const int world = (argc - 4) / 2;
    if (tokens < 1 || tokens > 2048 || hidden < 1 || hidden > 4096)
        throw std::invalid_argument("bad projection output dimensions");

    std::vector<int> devices, widths;
    for (int i = 4; i < argc; i += 2) {
        devices.push_back(std::stoi(argv[i]));
        widths.push_back(std::stoi(argv[i + 1]));
        if (widths.back() < 1 || widths.back() > 4096)
            throw std::invalid_argument("bad local width");
    }
    std::vector<ncclComm_t> comm(world);
    Check(ncclCommInitAll(comm.data(), world, devices.data()));
    std::vector<std::thread> threads;
    std::vector<std::exception_ptr> errors(world);
    threads.reserve(world);
    for (int r = 0; r < world; ++r) {
        threads.emplace_back([&, r] {
            try {
                Project(dir, tokens, hidden, widths[r], devices[r], r, world, comm[r]);
            } catch (...) {
                errors[r] = std::current_exception();
            }
        });
    }
    for (auto &thread : threads) thread.join();
    for (const auto &error : errors) if (error) std::rethrow_exception(error);
    for (int r = 0; r < world; ++r) {
        Check(cudaSetDevice(devices[r]));
        Check(ncclCommDestroy(comm[r]));
    }
    int runtime = 0;
    Check(cudaRuntimeGetVersion(&runtime));
    std::cout << "{\"status\":\"PASS\",\"backend\":\"process/fp16-projection\",\"cuda_runtime\":" << runtime
              << ",\"world\":" << world << "}\n";
    return 0;
}
} // namespace

int main(int argc, char **argv) {
    try {
        if (argc == 4 && std::string(argv[1]) == "--reject-gate-up")
            return RejectGateUp(argv[2], argv[3]);
        return Run(argc, argv);
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}

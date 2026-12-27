// 只验证进程后端正式 FP16 查表和 SUM，不执行整模型前向。
#include "distributed/vocabulary_embedding.h"
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace weaveinfer::distributed;
namespace fs = std::filesystem;

/** 设备错误保留原始原因，由本次用例进程报告失败。 */
void Check(cudaError_t result) {
    if (result != cudaSuccess) throw std::runtime_error(cudaGetErrorString(result));
}

/** 任何建组、提交或销毁错误都不能作为正常结果。 */
void Check(ncclResult_t result) {
    if (result != ncclSuccess) throw std::runtime_error(ncclGetErrorString(result));
}

/**
 * 读取固定精度的原始夹具，禁止尾部截断。
 * @param path 每个用例独立保存的输入文件。
 * @return 未转换的元素序列，空文件或读失败时抛出异常。
 */
template<class T>
std::vector<T> Read(const fs::path &path) {
    const auto size = fs::file_size(path);
    if (!size || size % sizeof(T) || size > (64u << 20)) throw std::invalid_argument("invalid tensor size");
    std::vector<T> data(size / sizeof(T));
    std::ifstream file(path, std::ios::binary);
    if (!file.read(reinterpret_cast<char *>(data.data()), size)) throw std::runtime_error("cannot read input");
    return data;
}

/**
 * 在当前设备分配并复制一份输入，由用例进程持有至 SUM 和回读完成。
 * @param data 主机侧实际有效的完整数组。
 * @return 当前卡的缓冲区，调用方在本次用例结束前释放。
 */
template<class T>
T *Upload(const std::vector<T> &data) {
    void *ptr = nullptr;
    Check(cudaMalloc(&ptr, data.size() * sizeof(T)));
    Check(cudaMemcpy(ptr, data.data(), data.size() * sizeof(T), cudaMemcpyHostToDevice));
    return static_cast<T *>(ptr);
}

/** 每个 Rank 独立持有本次用例的输入、权重和结果，测试进程在设备访问结束后释放。 */
struct RankData {
    std::unique_ptr<VocabularyEmbedding> op; ///< 正式操作，借用当前卡通信组。
    float *ids{};         ///< 设备 FP32[T]，各卡相同。
    uint16_t *weight{};   ///< 本卡 FP16[rows,H]，可能包含非零填充。
    uint16_t *output{};   ///< 本卡 FP16[T,H]，先记录局部结果，再被原地规约覆盖。
    bool rejected{};     ///< 仅在完成确认后观察到非法 ID 时置位。

    /** 将设备输出原样记录到当前用例目录，越界故障也要保留输出。 */
    void Save(const fs::path &path, size_t count) {
        Check(cudaStreamSynchronize(cudaStreamPerThread));
        try {
            op->Check();
        } catch (const std::out_of_range &) {
            rejected = true;
        }
        std::vector<uint16_t> bytes(count);
        Check(cudaMemcpy(bytes.data(), output, count * 2, cudaMemcpyDeviceToHost));
        std::ofstream file(path, std::ios::binary);
        file.write(reinterpret_cast<const char *>(bytes.data()), count * 2);
        file.close();
        if (!file) throw std::runtime_error("cannot save embedding output");
    }
};

/** 逐行核对本卡内外的归属，特别检查填充行没有全局编号。 */
void CheckRows(const VocabularyShard &shard) {
    for (uint32_t id = 0; id < shard.total; ++id) {
        const auto row = shard.LocalRow(id);
        if (row.has_value() != (id >= shard.begin && id < shard.begin + shard.count) ||
            (row && shard.GlobalId(*row) != id)) throw std::runtime_error("incorrect row mapping");
    }
    for (uint32_t row = shard.count; row <= shard.rows; ++row) {
        try {
            shard.GlobalId(row);
            throw std::runtime_error("padding mapped to a token");
        } catch (const std::out_of_range &) {}
    }
}

/**
 * 在一个独立用例进程中驱动全部 Rank，每卡使用正式算子和线程默认流。
 * @param argc 参数数，至少一张卡。
 * @param argv 依次为目录、词表大小、隐藏维度、实际行数及设备序列。
 * @return 全部设备完成、证据写入并销毁通信组后返回零，数值交给独立参考检查。
 */
int Run(int argc, char **argv) {
    if (argc < 6 || argc > 9) throw std::invalid_argument("expected directory vocab hidden rows devices...");
    const fs::path dir = argv[1];
    const uint32_t total = std::stoul(argv[2]), hidden = std::stoul(argv[3]), rows = std::stoul(argv[4]);
    const uint32_t world = argc - 5;
    const auto ids = Read<float>(dir / "ids.bin");
    const size_t count = ids.size() * hidden;
    if (!total || total > 250000 || rows > 250000 || !hidden || count > (1u << 24))
        throw std::invalid_argument("invalid embedding case");

    std::vector<int> devices;
    for (int i = 5; i < argc; ++i) devices.push_back(std::stoi(argv[i]));
    std::vector<ncclComm_t> comm(world);
    Check(ncclCommInitAll(comm.data(), world, devices.data()));
    std::vector<RankData> ranks(world);
    for (uint32_t r = 0; r < world; ++r) {
        Check(cudaSetDevice(devices[r]));
        const auto shard = VocabularyShard::Plan(total, r, world, rows);
        CheckRows(shard);
        auto &card = ranks[r];
        card.op = std::make_unique<VocabularyEmbedding>(shard, devices[r], r, world, comm[r]);
        const auto table = Read<uint16_t>(dir / ("weight_" + std::to_string(r) + ".bin"));
        if (table.size() != size_t(shard.rows) * hidden) throw std::invalid_argument("wrong local table size");
        card.weight = Upload(table);
        card.ids = Upload(ids);
        card.output = Upload(std::vector<uint16_t>(count, 0x7e00));
        card.op->Lookup(card.ids, card.weight, card.output, ids.size(), hidden);
        card.Save(dir / ("local_" + std::to_string(r) + ".bin"), count);
    }

    // 重新发起查表，验证正式路径从提交查表到原地规约之间不需要主机同步。
    for (uint32_t r = 0; r < world; ++r) {
        Check(cudaSetDevice(devices[r]));
        auto &card = ranks[r];
        card.op->Lookup(card.ids, card.weight, card.output, ids.size(), hidden);
    }
    Check(ncclGroupStart());
    for (uint32_t r = 0; r < world; ++r) {
        Check(cudaSetDevice(devices[r]));
        ranks[r].op->Sum(ranks[r].output, count);
    }
    Check(ncclGroupEnd());

    uint32_t rejected = 0;
    for (uint32_t r = 0; r < world; ++r) {
        Check(cudaSetDevice(devices[r]));
        auto &card = ranks[r];
        card.Save(dir / ("sum_" + std::to_string(r) + ".bin"), count);
        rejected += card.rejected;
        card.op.reset();
        Check(cudaFree(card.output));
        Check(cudaFree(card.weight));
        Check(cudaFree(card.ids));
    }
    for (uint32_t r = 0; r < world; ++r) {
        Check(cudaSetDevice(devices[r]));
        Check(ncclCommDestroy(comm[r]));
    }
    int version = 0;
    Check(cudaRuntimeGetVersion(&version));
    std::cout << "{\"status\":\"PASS\",\"backend\":\"process/fp16-embedding\",\"cuda_runtime\":" << version
              << ",\"rejected_ranks\":" << rejected << ",\"world\":" << world << "}\n";
    return 0;
}
} // namespace

int main(int argc, char **argv) {
    try {
        return Run(argc, argv);
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}

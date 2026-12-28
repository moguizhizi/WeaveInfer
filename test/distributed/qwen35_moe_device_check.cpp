#include "distributed/qwen35_moe_weights.h"
#include <cuda_runtime_api.h>
#include <fstream>
#include <iostream>
#include <stdexcept>

namespace {
using namespace weaveinfer::distributed;
namespace fs = std::filesystem;

/** 确认显存上限或转换失败后，同一设备可独立重新加载有效权重。 */
void Reject(const fs::path &path, int rank, int world, size_t readers,
            uint64_t host, uint64_t device, const std::string &reason) {
    const Qwen35MoeShardLoader loader(path.string(), rank, world);
    try {
        Qwen35MoeDeviceWeights weights(loader, 0, readers, host, device);
    } catch (const std::exception &error) {
        if (std::string(error.what()).find(reason) == std::string::npos) throw;
        std::cout << "rejected " << error.what() << '\n';
        return;
    }
    throw std::runtime_error("accepted invalid weights or budget");
}

/** 按实际设备视图逐项回读，记录行主序维度、地址偏移和独立输出绑定。 */
void Dump(const Qwen35MoeDeviceWeights &weights, const fs::path &out, const std::string &embedding) {
    if (!fs::create_directory(out)) throw std::runtime_error("existing dump");
    std::ofstream meta(out / "targets.txt");
    const auto &input = weights.At(embedding);
    const auto &output = weights.At("lm_head.weight");
    meta << weights.SourceBytes() << ' ' << weights.DeviceBytes() << ' ' << (input.data == output.data) << '\n';
    const auto base = reinterpret_cast<uintptr_t>(input.data) - input.offset;
    for (const auto &[name, tensor] : weights.Tensors()) {
        if (!tensor.data || reinterpret_cast<uintptr_t>(tensor.data) != base + tensor.offset ||
            tensor.offset % 256 || tensor.offset >= weights.DeviceBytes() ||
            tensor.bytes > weights.DeviceBytes() - tensor.offset || &weights.At(name) != &tensor)
            throw std::runtime_error("bad MoE weight view " + name);
        std::vector<uint8_t> payload(tensor.bytes);
        if (cudaMemcpy(payload.data(), tensor.data, payload.size(), cudaMemcpyDeviceToHost) != cudaSuccess)
            throw std::runtime_error("device read failed " + name);
        std::ofstream file(out / (name + ".bin"), std::ios::binary);
        file.write(reinterpret_cast<const char *>(payload.data()), payload.size());
        file.close();
        if (!file) throw std::runtime_error("cannot write " + name);
        meta << name << ' ' << tensor.offset << ' ' << tensor.bytes << ' ' << tensor.fp32;
        for (const auto n : tensor.shape) meta << ' ' << n;
        meta << '\n';
    }
    meta.close();
    if (!meta) throw std::runtime_error("cannot write MoE weight metadata");
}
} // namespace

/** 依次验证加载、预算边界、卸载和复用。只用当前进程的逻辑设备零，不启动集合通信。 */
int main(int argc, char **argv) {
    try {
        if (argc != 6) throw std::invalid_argument("expected CASE WORLD RANK READERS MODE");
        const fs::path directory(argv[1]);
        const auto world = std::stoi(argv[2]), rank = std::stoi(argv[3]);
        const auto readers = std::stoul(argv[4]);
        const std::string mode(argv[5]);
        if (cudaSetDevice(0) != cudaSuccess) throw std::runtime_error("missing GPU");
        const auto model = directory / "model";
        const Qwen35MoeShardLoader loader(model.string(), rank, world);
        if (mode == "nan") Reject(directory / "broken", rank, world, readers, SIZE_MAX, SIZE_MAX, "nonfinite");
        if (mode == "source") Reject(model, rank, world, readers, 1, SIZE_MAX, "source tensor limit");

        Qwen35MoeDeviceWeights first(loader, 0, readers, SIZE_MAX, SIZE_MAX);
        const size_t budget = first.DeviceBytes();
        first.Release();
        first.Release();
        if (first.DeviceBytes() || first.SourceBytes() || !first.Tensors().empty())
            throw std::runtime_error("weight view retained after release");
        if (mode == "limit") Reject(model, rank, world, readers, SIZE_MAX, budget - 1, "device weight limit");
        Qwen35MoeDeviceWeights second(loader, 0, readers, SIZE_MAX, budget);
        Dump(second, directory / "out", loader.Plan().prefix + "embed_tokens.weight");
        second.Release();
        std::cout << "released " << budget << '\n';
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}

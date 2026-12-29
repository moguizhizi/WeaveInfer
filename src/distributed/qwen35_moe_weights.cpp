#include "qwen35_moe_weights.h"
#include "weight_transfer.h"
#include "worker_memory.h"
#include <algorithm>
#include <stdexcept>

namespace weaveinfer::distributed {
namespace {
constexpr const char *kModel = "Qwen3.5 MoE";

/** 设备传输期间的单源任务。任务与读取计划同序，互不重叠，读取线程返回后即销毁。 */
struct Copy {
    size_t offset; ///< 源片在转换后常驻块内的字节起点。
    size_t bytes;  ///< 仅供本片写入的目标字节数。
    bool fp32;     ///< 由目标语义决定的设备精度。
};

/** 判断权重语义后缀，不将路由器门控误当作专家矩阵。 */
bool Ends(const std::string &name, const std::string &suffix) {
    return name.size() >= suffix.size() && name.compare(name.size() - suffix.size(), suffix.size(), suffix) == 0;
}

/**
 * 统一打包和分离专家的设备视图。Gate 和 Up 直接写入同一目标的前后半段。
 * @param plan 已经过完整形状和专家归属校验的只读计划。
 * @param sourceLimit 每个源张量的主机暂存字节上限。
 * @param limit 本卡显存上限，含每个目标开始前的对齐开销。
 * @param tensors 按本卡前向名称组织的视图，稍后填入基地址。
 * @param copies 与源计划一一对应的传输范围。
 * @return 单卡全部常驻字节数，预算不足在读取和设备分配前失败。
 */
size_t Layout(const Qwen35MoeShardPlan &plan, uint64_t sourceLimit, uint64_t limit,
              std::map<std::string, Qwen35MoeWeight> &tensors, std::vector<Copy> &copies) {
    uint64_t total = 0;
    for (const auto &part : plan.tensors) {
        auto name = part.name;
        auto shape = part.shape;
        const bool expert = name.find(".mlp.experts.") != std::string::npos;
        const bool gate = expert && Ends(name, ".gate_proj.weight");
        const bool up = expert && Ends(name, ".up_proj.weight");
        if (gate || up) {
            name.replace(name.rfind(gate ? "gate_proj.weight" : "up_proj.weight"),
                         std::string::npos, "gate_up_proj");
            shape[0] *= 2;
        } else if (expert && Ends(name, ".down_proj.weight")) {
            name.erase(name.rfind(".weight"));
        } else if (expert && shape.size() == 3 && shape[0] == 1) {
            shape.erase(shape.begin());
        }
        const bool fp32 = Ends(name, "norm.weight") || Ends(name, ".conv1d.weight") ||
                          name == "mtp.pre_fc_norm_embedding.weight" || name == "mtp.pre_fc_norm_hidden.weight" ||
                          Ends(name, ".A_log") || Ends(name, ".dt_bias");
        if (!up) {
            if (total > SIZE_MAX - 255) throw std::overflow_error("MoE weight alignment");
            total = (total + 255) & ~uint64_t(255);
        }
        const auto end = checkpoint::ReserveWeight(kModel, part, total, sourceLimit,
                                                   std::min<uint64_t>(limit, SIZE_MAX), true, fp32);
        const auto bytes = size_t(end - total);
        if (up) {
            auto &target = tensors.at(name);
            if (target.offset + target.bytes != total || target.bytes != bytes || target.shape != shape)
                throw std::logic_error("noncontiguous MoE gate/up: " + name);
            target.bytes += bytes;
        } else if (!tensors.emplace(name, Qwen35MoeWeight{shape, fp32, bytes, size_t(total), nullptr}).second) {
            throw std::logic_error("duplicate MoE target: " + name);
        }
        copies.push_back({size_t(total), bytes, fp32});
        total = end;
    }
    return size_t(total);
}
} // namespace

Qwen35MoeDeviceWeights::Qwen35MoeDeviceWeights(const Qwen35MoeShardLoader &loader, int device, size_t readers,
                                             uint64_t sourceLimit, uint64_t deviceLimit)
    : device(device), output(loader.Plan().output) {
    if (!readers || readers > 32) throw std::invalid_argument("invalid MoE weight reader count");
    const auto &plan = loader.Plan();
    std::vector<Copy> copies;
    bytes = Layout(plan, sourceLimit, deviceLimit, tensors, copies);
    const CudaMemoryDriver driver(device);
    driver.CheckDevice();
    checkpoint::CheckFreeMemory(kModel, bytes);
    storage = static_cast<uint8_t *>(driver.Allocate(bytes));

    try {
        read = checkpoint::LoadParallel(copies.size(), readers, loader.ParallelReadOrder(), [&](size_t i) {
            const auto &part = plan.tensors[i];
            const auto &copy = copies[i];
            const auto loaded = loader.LoadTensor(part.name, sourceLimit);
            if (cudaSetDevice(device) != cudaSuccess) throw std::runtime_error("invalid MoE weight device");
            try {
                checkpoint::Transfer(part, loaded, copy.fp32, storage + copy.offset, copy.bytes, cudaStreamPerThread);
            } catch (const std::exception &error) {
                throw std::runtime_error(part.name + ": " + error.what());
            }
            return loaded.bytesRead;
        });
        if (read != plan.tensorBytes) throw std::runtime_error("incomplete MoE weight transfer");
        for (auto &[name, tensor] : tensors) tensor.data = storage + tensor.offset;
    } catch (...) {
        Release();
        throw;
    }
}

const Qwen35MoeWeight &Qwen35MoeDeviceWeights::At(const std::string &name) const {
    return tensors.at(name == "lm_head.weight" ? output : name);
}

void Qwen35MoeDeviceWeights::Release() {
    if (!storage) return;
    const CudaMemoryDriver driver(device);
    driver.CheckDevice();
    driver.Release(storage);
    storage = nullptr;
    tensors.clear();
    bytes = read = 0;
}

Qwen35MoeDeviceWeights::~Qwen35MoeDeviceWeights() {
    if (!storage) return;
    int current = -1;
    if (cudaGetDevice(&current) != cudaSuccess) return;
    if (current != device && cudaSetDevice(device) != cudaSuccess) return;
    cudaFree(storage);
    if (current != device) cudaSetDevice(current);
}

} // namespace weaveinfer::distributed

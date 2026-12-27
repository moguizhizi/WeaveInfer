#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <map>
#include <string>
#include <vector>

namespace weaveinfer::distributed {

/** Worker 对一个行主序原张量的矩形读取任务。行、列均为半开区间，列展平首维以外各轴。 */
struct ShardSlice {
    std::string source;       ///< 分片索引中的完整源张量名。
    uint64_t rowBegin = 0;    ///< 首行，三维卷积按通道计。
    uint64_t rowEnd = 0;      ///< 末行后一行。
    uint64_t columnBegin = 0; ///< 行内起点，以元素计。
    uint64_t columnEnd = 0;   ///< 行内终点，一维向量固定为 1。
};

/** 本卡原始精度的读取计划。模型层决定切片，公共模块验证后在加载期间只读。 */
struct ShardTensorPlan {
    std::string name;                 ///< 本卡逻辑张量名，多个来源可合并为一个目标。
    std::string dtype;                ///< safetensors 的 F16、BF16 或 F32。
    std::vector<uint64_t> shape;      ///< 本卡拼接后的逻辑形状，保留卷积的三个维度。
    std::vector<ShardSlice> slices;    ///< 按目标行顺序存放的源区间，读取时不得重排。
    uint64_t bytes = 0;               ///< 本卡转换前的字节数，不包含其他卡的切片。
    bool zeroFill = false;            ///< 行并行偏置等仅主卡读取，其他卡生成同形状零张量。
};

/** 读取任务独占的主机暂存区。转换和设备复制完成后即可释放。 */
struct LoadedShardTensor {
    std::vector<uint8_t> data; ///< 行主序、原始小端浮点字节。
    uint64_t bytesRead = 0;    ///< 实际请求的权重字节数，不含元数据，零填充为 0。
};

namespace checkpoint {
/** 文件头校验通过的源张量位置。索引不持有文件句柄，所有读取线程共享同一份只读快照。 */
struct SourceTensor {
    std::filesystem::path file;  ///< 所在分片的绝对路径。
    std::string dtype;           ///< 文件内浮点存储类型，与设备计算精度独立。
    std::vector<uint64_t> shape; ///< 未切分的原始形状。
    uint64_t offset = 0;         ///< 从文件起点计算的首字节偏移。
    uint64_t bytes = 0;          ///< 当前张量连续数据区的字节数。
    uint64_t fileSize = 0;       ///< 建立索引时的文件字节数，读取前再次核对。
};
using Sources = std::map<std::string, SourceTensor>;

/**
 * 检查本次新增常驻权重能否放入当前设备，不占用或预留任何显存。
 * @param model 诊断用的模型名称。
 * @param required 本次需要的字节数，绑定的张量只计一次。
 * @param available 同一次查询得到的可用字节数。
 * @param total 当前设备的总字节数。容量不足或统计不可信时抛出异常。
 */
void CheckWeightCapacity(const std::string &model, uint64_t required, uint64_t available, uint64_t total);

/**
 * 校验目标维度和各段矩形范围，生成行主序读取计划。
 * @param sources 本卡模型的源权重索引。
 * @param name 本地目标名称。
 * @param shape 拼接后形状，支持向量、矩阵和按通道划分的三维卷积。
 * @param slices 由模型指定的顺序，各段同精度、等行宽。
 * @param zero 是否校验后只填零。
 * @return 完整计划，非法维度、范围、精度或字节数抛异常。
 */
ShardTensorPlan MakeTensor(const Sources &sources, std::string name, std::vector<uint64_t> shape,
                           std::vector<ShardSlice> slices, bool zero = false);

/**
 * 在分配前复核字节预算，只从文件读取目标区间。
 * @param sources 与计划同时建立的文件索引。
 * @param tensor 经模型确认的本卡计划。
 * @param limit 单个目标允许暂存的源字节上限。
 * @param rank 仅用于读取诊断。
 * @return 独占的本地主机缓冲，文件变化、越界或短读时抛异常。
 */
LoadedShardTensor ReadTensor(const Sources &sources, const ShardTensorPlan &tensor, uint64_t limit, int rank);

/** 按首片文件交替派发，保留文件内相对顺序。单文件返回空排列，表示按原顺序执行。 */
std::vector<size_t> ReadOrder(const Sources &sources, const std::vector<ShardTensorPlan> &tensors);

/**
 * 每个目标由一个线程完整处理，首个异常后停止领取任务，所有线程结束才允许清理。
 * @param count 本卡目标数量。
 * @param readers 并发读取上限，取值 1 到 32。
 * @param order 空或完整的目标下标排列。
 * @param load 只写指定下标，返回实际读取字节数。调用方负责设备和流的选择。
 * @return 成功读取的总字节数，失败时抛出任务异常。
 */
uint64_t LoadParallel(size_t count, size_t readers, const std::vector<size_t> &order,
                      const std::function<uint64_t(size_t)> &load);
} // namespace checkpoint
} // namespace weaveinfer::distributed

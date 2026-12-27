#pragma once
#include "distributed/model_executor.h"
#include "distributed/weight_loading.h"

namespace weaveinfer::distributed::qwen35 {

/** 稠密文本模型的一份只读配置。Worker 在加载期解析，模型卸载时随实例释放，不跨进程传输。 */
struct DenseConfig {
    uint32_t vocab{};       ///< 有效词表行数，不含填充。
    uint32_t hidden{};      ///< 词向量和残差的通道数。
    uint32_t mlp{};         ///< Gate、Up 的全局输出通道数。
    uint32_t maxPositions{}; ///< 模型位置上限，独立于本次分配的 KV 容量。
    uint32_t qHeads{};      ///< 全注意力 Q 头数，每头另带一个同宽门控。
    uint32_t kvHeads{};     ///< 全注意力 KV 头数。
    uint32_t headDim{};     ///< 全注意力单头通道数。
    uint32_t keyHeads{};    ///< 线性注意力 Q、K 各自的头数。
    uint32_t valueHeads{};  ///< 线性注意力 V 头数，按 K 头成组划分。
    uint32_t keyDim{};      ///< 每个线性 Q、K 头的通道数。
    uint32_t valueDim{};    ///< 每个线性 V 头的通道数。
    uint32_t kernel{};      ///< 线性注意力因果卷积的核宽。
    bool tied{};            ///< 明确绑定时允许缺少独立输出投影。
    std::string layers;     ///< 依照模型层号保存 F（全注意力）或 L（线性注意力）。
    double normEps{};       ///< RMSNorm 防止除零的正数，缺省值与同版本前向一致。
    double theta{};         ///< RoPE 频率基数。
    double rotaryFactor{};  ///< 全注意力每个头中参与旋转的维度比例。
    uint32_t rotaryDim{};   ///< 实际旋转通道数，正偶数。
    std::string ropeType;   ///< 同版模型支持的 default、linear 或 dynamic。
    double ropeScale{};     ///< 位置缩放因子，默认 1。
    std::array<uint32_t, 3> sections{}; ///< 三个位置轴分用的旋转对数，合计为 rotaryDim / 2。
};

/** 原始张量一个轴上的半开区间，单位为该轴元素，和文件字节偏移无关。 */
struct Slice {
    uint32_t begin{}; ///< 本卡第一个有效元素的全局下标。
    uint32_t count{}; ///< 本卡连续取用的元素数，不含填充。
};

/** Worker 已经核对的一个原始张量。只持有加载元数据，不持有权重或文件句柄。 */
struct TensorPlan {
    uint32_t axis{};                 ///< 0 按行或通道读取，1 按输入列读取。
    std::vector<Slice> ranges;       ///< 按本卡拼接顺序排列，线性 QKV 和卷积包含三段。
};

/** 本卡前向使用的一个目标权重。同一目标的各段由一个读取线程按顺序转换并写入。 */
struct DenseTarget {
    std::string name;                    ///< 前向所用名称，独立于文件中的文本前缀。
    std::vector<uint64_t> shape;         ///< 本卡维度，融合时按输出通道顺序拼接。
    bool fp32{};                         ///< 卷积、状态参数和归一化保留 FP32，其余使用 FP16。
    bool hostNorm{};                     ///< 需在首次前向执行加一的归一化参数，预热前由 CPU 持有。
    std::vector<ShardTensorPlan> parts;  ///< 各段独立保留源精度，不要求融合矩阵的源类型相同。
};

/** 稠密执行器每次成功加载独占的本卡计划，公共协调器只接收 ModelInfo。 */
struct DenseLayout {
    uint32_t rank{};                          ///< 创建计划的组内编号，供本卡加载诊断使用。
    checkpoint::Sources sources;              ///< 只保留参与文本前向的文件索引，供各读取线程共享。
    std::vector<DenseTarget> targets;         ///< 预先确定的目标布局，所有读取任务结束前不可变更。
    DenseConfig config;                       ///< 与权重索引核对过的文本结构与层序。
    std::string prefix;                       ///< 来自实际输入权重名的文本前缀。
    std::string output;                       ///< 输出投影的源张量名，绑定且无独立输出时指向输入词表。
    std::map<std::string, TensorPlan> tensors; ///< 按原始张量名索引，每个源仅列一次。
};

/**
 * 只解析模型配置，不打开分片，也不依赖设备运行时。
 * @param p 模型类型与本地目录由 Worker 传入。
 * @return 独立的稠密文本配置，遇到不兼容或矛盾字段抛出异常。
 */
DenseConfig ReadDenseConfig(const LoadParams &p);

/**
 * 在读取权重内容前核对文件区间和逐层形状，按 TP 规模与本卡编号规划各张量读取范围。
 * @param p 执行器收到的加载指令，目录指向本地 HF 快照。
 * @param layout 成功后整体替换，失败时保持原值。
 * @return 与本卡读取范围一致的公共模型信息，布局非法时抛出带上下文的异常。
 */
ModelInfo ReadPlan(const LoadParams &p, DenseLayout &layout);

/** 写入器只在当前回调内借用读取结果，参数为目标下标、转换后字节偏移、分段计划和原始数据。 */
using DenseWriter = std::function<void(size_t, uint64_t, const ShardTensorPlan &, const LoadedShardTensor &)>;

/**
 * 多线程执行本卡计划。不同目标可同时写入，同一目标的各段按前向所需顺序写入。
 * @param layout 已完成形状和来源校验的本卡布局。
 * @param readers 读取线程数上限，1 到 32。
 * @param limit 每段原始数据的暂存字节上限。
 * @param write 由调用者提供的写入器，异常时等待全部读取线程退出再向上传递。
 * @return 实际读取的源字节数，不含索引、文件头和重复绑定的输出权重。
 */
uint64_t LoadDense(const DenseLayout &layout, size_t readers, uint64_t limit, const DenseWriter &write);
} // namespace weaveinfer::distributed::qwen35

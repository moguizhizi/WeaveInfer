#pragma once

#include "distributed/weight_loading.h"

namespace weaveinfer::distributed {

/** MoE 执行器的一层配置。按模型层号排列，两类注意力的状态下标分别从零递增。 */
struct Qwen35MoeLayer {
    bool full = false;          ///< 全注意力使用 KV 页，线性注意力使用卷积窗口和递归矩阵。
    size_t state = 0;           ///< 当前类型的本卡状态数组下标，不随请求或批次顺序改变。
    uint32_t denseWidth = 0;    ///< 非零表示本层配置了稠密 MLP，零表示稀疏专家前馈。
};

/** 本卡 MoE 模型的文本执行参数。加载时从配置解析，独立于文件索引和读取器的生命周期。 */
struct Qwen35MoeText {
    static constexpr uint32_t maxDrafts = 4; ///< 本版 MoE 每槽最多保留四个中间前缀，公共调度器读取实际能力。
    uint32_t hidden = 0;          ///< 每个 Token 的隐藏维度。
    uint32_t vocab = 0;           ///< 完整输出词表行数。
    uint32_t positions = 0;       ///< 模型配置的最大位置数。
    uint32_t queries = 0;         ///< 全注意力查询头数，每头另有同宽输出门控。
    uint32_t kv = 0;              ///< 每层完整 K、V 头数。
    uint32_t headDim = 0;         ///< 全注意力每头通道数。
    uint32_t keyHeads = 0;        ///< 线性注意力 Q、K 头数。
    uint32_t valueHeads = 0;      ///< 线性注意力 V 头数。
    uint32_t keyDim = 0;          ///< 每个线性注意力 K 头的通道数。
    uint32_t valueDim = 0;        ///< 每个线性注意力 V 头的通道数。
    uint32_t kernel = 0;          ///< 因果卷积核宽度，单位 Token。
    uint32_t rotary = 0;          ///< 全注意力每头执行位置旋转的通道数，正偶数。
    float theta = 10000.f;        ///< 文本 RoPE 的频率基数。
    float epsilon = 1e-6f;        ///< RMSNorm 分母的稳定项。
    std::string ropeType;         ///< 配置声明的位置缩放类型，未配置时为 default。
    float ropeScale = 1.f;        ///< 位置缩放因子，默认不缩放。
    uint32_t draftLimit = 0;     ///< 加载时核准的单卡候选上限，零表示不加载预测层和快照。
    size_t fullLayers = 0;        ///< 每个请求需要的独立 KV 层数。
    size_t linearLayers = 0;      ///< 每个请求需要的独立卷积和递归状态层数。
    std::vector<Qwen35MoeLayer> layers; ///< 按执行顺序排列的完整层计划。
};

/** Qwen3.5 MoE 文本模型在 Attention TP=1 下的单卡权重计划。由读取器独占，建成后只读。 */
struct Qwen35MoeShardPlan : Qwen35MoeText {
    int rank = 0;                           ///< 本卡在 EP 组内的编号，与物理设备号无关。
    int world = 1;                          ///< 当前 EP 组的卡数，1 表示本地持有所有专家。
    uint64_t experts = 0;                   ///< 每个稀疏层的全局路由专家数，不含共享专家。
    uint64_t topK = 0;                      ///< 单个 Token 选择的路由专家数。
    uint64_t expertWidth = 0;               ///< 单个路由专家的中间维度，不拆分通道。
    uint64_t sharedWidth = 0;               ///< 共享专家的中间维度，0 表示未配置。
    bool normalize = true;                  ///< 选择 Top-K 后是否在入选专家间重新归一化。
    std::string prefix;                     ///< 从输入 Embedding 识别的文本权重前缀。
    std::string output;                     ///< 词表输出权重名，绑定时可直接指向输入 Embedding。
    std::vector<uint64_t> localExperts;     ///< 本卡各稀疏层共用的全局专家编号，递增排列。
    std::vector<ShardTensorPlan> tensors;   ///< 本卡目标和来源区间，打包专家每次保留首轴的一行。
    uint64_t tensorBytes = 0;               ///< 本卡实际读取字节总数，不含其他卡的独占权重。
};

/** 进程后端 Qwen3.5 MoE 专用读取器。只共享公共文件索引和字节读取，独立校验模型布局。 */
class Qwen35MoeShardLoader {
public:
    /**
     * 核对全模型元数据，只为本卡构造读取任务。缺失、重复或非法布局抛出异常。
     * @param directory 本地未量化 HF 模型目录，文件在读取期间必须保持不变。
     * @param rank 组内编号，范围 [0, world)。
     * @param world EP 组大小，Attention TP 固定为 1。
     * @param mtp 用户要求的候选数上限。单卡按本执行器的实际快照能力截断。
     */
    Qwen35MoeShardLoader(const std::string &directory, int rank, int world, uint32_t mtp = 0);

    /** @return 与本读取器同生命周期的只读计划。 */
    const Qwen35MoeShardPlan &Plan() const { return plan; }

    /**
     * Worker 上报本卡已逐项核实的权重区间。单卡保留原格式，EP 路由专家以 [起点:上限:步长] 标识。
     * @return 本卡加载顺序下的区间。专家编号断裂、维度变化或重复源抛出异常。
     */
    std::vector<ShardSlice> WeightReport() const { return WeightReport(plan.rank, plan.world); }

    /**
     * 协调器从全量源索引复算目标卡应有的加载回执，不读取张量数据或重新打开索引。
     * @param rank 目标卡在本次 EP 组内的编号。
     * @param world 本次 EP 组大小，Attention TP 固定为 1。
     * @return 有序区间。分片计划只能核对自身，不能据此推断其他卡。
     */
    std::vector<ShardSlice> WeightReport(int rank, int world) const;

    /** @return 按源文件交替派发的任务下标，单文件为空，目标物理布局不受读取次序影响。 */
    std::vector<size_t> ParallelReadOrder() const { return checkpoint::ReadOrder(sources, plan.tensors); }

    /**
     * 读取一份完整的本地目标，原始形状及精度由计划给出。
     * @param name 计划中的目标权重名，禁止按其他卡的专家编号读取。
     * @param maxBytes 本次允许的最大主机暂存字节数。
     * @return 本次独占的原始字节，超预算、未知目标或文件变化抛出异常。
     */
    LoadedShardTensor LoadTensor(const std::string &name, uint64_t maxBytes) const;

private:
    Qwen35MoeShardPlan plan;                   ///< 构造时生成，后续并行读取不修改。
    checkpoint::Sources sources;               ///< 文件位置与形状，不持有张量数据。
    std::map<std::string, size_t> positions;   ///< 本卡逻辑名到计划下标，建立后不可变。
};

} // namespace weaveinfer::distributed

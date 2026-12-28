#pragma once

#include "distributed/weight_loading.h"

namespace weaveinfer::distributed {

/** Qwen3.5 MoE 文本模型在 Attention TP=1 下的单卡权重计划。由读取器独占，建成后只读。 */
struct Qwen35MoeShardPlan {
    int rank = 0;                           ///< 本卡在 EP 组内的编号，与物理设备号无关。
    int world = 1;                          ///< 当前 EP 组的卡数，1 表示本地持有所有专家。
    uint64_t hidden = 0;                    ///< 文本隐藏维度。
    uint64_t vocab = 0;                     ///< 每个副本完整持有的有效词表行数。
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
     */
    Qwen35MoeShardLoader(const std::string &directory, int rank, int world);

    /** @return 与本读取器同生命周期的只读计划。 */
    const Qwen35MoeShardPlan &Plan() const { return plan; }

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

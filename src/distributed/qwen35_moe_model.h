#pragma once

#include "qwen35_moe_block.h"
#include <optional>
#include <variant>

namespace weaveinfer::distributed::qwen35_moe {

/** 本卡全注意力层的设备参数。矩阵均为行主序 FP16，按头取值，归一化参数为 FP32 原始增量。 */
struct Full {
    const void *query;       ///< [2 * Q * D, H]，每个头的查询后紧跟等宽门控。
    const void *key;         ///< [KV * D, H] 键投影。
    const void *value;       ///< [KV * D, H] 值投影。
    const void *output;      ///< [H, Q * D] 头合并后的输出投影。
    const float *queryNorm;  ///< [D] 所有 Q 头共用的归一化增量。
    const float *keyNorm;    ///< [D] 所有 K 头共用的归一化增量。
};

/** 本卡线性注意力参数。定义矩阵维度时 K、V 分别表示所有键头和值头的通道总数。 */
struct Linear {
    const void *qkv;       ///< FP16 [2*K+V, H]，卷积前 Q、K、V 连续排列。
    const void *z;         ///< FP16 [V, H]，输出门控。
    const void *a;         ///< FP16 [值头数, H]，计算递归衰减。
    const void *b;         ///< FP16 [值头数, H]，计算更新权重。
    const float *conv;     ///< FP32 [2*K+V, 1, 核宽]，每通道独立因果卷积。
    const float *logA;     ///< FP32 [值头数]，衰减参数的对数。
    const float *delta;    ///< FP32 [值头数]，步长偏置。
    const float *norm;     ///< FP32 [值头宽度]，直接参与归一化，不加一。
    const void *output;    ///< FP16 [H, V]，线性注意力输出投影。
};

/** MoE 模型配置中显式保留的本地稠密 MLP。独立于共享专家，不参与专家通信。 */
struct LocalMlp {
    const void *gate;    ///< FP16 [中间维度, H]，门控投影。
    const void *up;      ///< FP16 [中间维度, H]，升维投影。
    const void *down;    ///< FP16 [H, 中间维度]，降维投影。
};

/** 绑定一层的只读设备地址和执行路径。生命周期受本卡模型约束，不保存请求的页号或状态槽。 */
struct Layer {
    Qwen35MoeLayer plan;                      ///< 层类别、缓存下标和前馈布局。
    const float *before;                      ///< FP32 [H]，注意力前的 RMSNorm 增量。
    const float *after;                       ///< FP32 [H]，前馈前的 RMSNorm 增量。
    std::variant<Full, Linear> attention;     ///< 本层唯一的注意力参数。
    std::variant<LocalMlp, Block> feedForward; ///< 本地稠密投影或本层独立的稀疏执行入口。
};

/** 单卡预测层。所有设备参数由本卡权重对象持有，与主模型共用输入词表和输出头。 */
struct Prediction {
    const void *fusion;        ///< FP16 [H, 2H]，左半输入为词向量，右半为上一步隐藏态。
    const float *embedding;    ///< FP32 [H]，融合前的词向量归一化增量。
    const float *hidden;       ///< FP32 [H]，融合前的隐藏态归一化增量。
    const float *norm;         ///< FP32 [H]，预测输出归一化增量。
    Layer layer;               ///< 独立的全注意力、共享及路由专家，不加入主网络层序。
};

/** 单卡 Qwen3.5 MoE 文本模型。持有全部投影和层计划，EP 通信组由 Worker 提供并保持到卸载完成。 */
class Model {
public:
    /**
     * 在发布前建立全部设备绑定。构造失败不发布半份模型，已分配权重随对象清理。
     * @param loader 本卡模型读取器，构造后即可销毁。
     * @param device 当前 CUDA 逻辑设备号。
     * @param comm 已建立的 EP 组，单卡可为空。
     * @param readers 并行读取线程上限。
     * @param sourceLimit 单个源片允许占用的主机暂存字节。
     * @param deviceLimit 本卡常驻权重字节上限。
     */
    Model(const Qwen35MoeShardLoader &loader, int device, ncclComm_t comm, size_t readers,
          uint64_t sourceLimit, uint64_t deviceLimit);

    const Qwen35MoeText &Config() const { return config; }
    const Layer &At(size_t i) const { return layers.at(i); }
    const Prediction &Draft() const { return prediction.value(); }
    const void *Embedding() const { return embedding; }
    const float *Norm() const { return norm; }
    const void *Output() const { return output; }
    size_t WeightBytes() const { return weights.DeviceBytes(); }

private:
    Qwen35MoeText config;               ///< 从本卡计划复制的前向参数，不保留源文件索引。
    Qwen35MoeDeviceWeights weights;     ///< 所有视图指向的常驻块，在逐层对象之后释放。
    const void *embedding;              ///< FP16 [词表, H]，本卡完整词表。
    const float *norm;                  ///< FP32 [H]，末层归一化增量。
    const void *output;                 ///< FP16 [词表, H]，可以和输入词表共享地址。
    std::optional<Prediction> prediction; ///< 仅 MTP 开启时绑定，随本卡模型卸载。
    std::vector<Layer> layers;          ///< 按原始模型顺序保存，建成后不变。
};

} // namespace weaveinfer::distributed::qwen35_moe

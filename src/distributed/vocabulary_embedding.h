#pragma once
#include "distributed/vocabulary.h"
#include <cuda_runtime_api.h>
#include <nccl.h>

namespace weaveinfer::distributed {

/**
 * 进程 Worker 的 FP16 词表查表与归约。模型加载时绑定本卡区间和通信组，
 * 单线程按前向顺序提交，不持有权重、输入或输出。卸载前由调用者确认设备访问结束。
 */
class VocabularyEmbedding {
public:
    /**
     * 核对本卡分片与通信组并准备越界标记，初始化不执行集合通信。
     * @param shard 本卡有效词表范围和实际权重行数。
     * @param device 已绑定的可见 CUDA 设备编号。
     * @param rank 当前进程的 TP 组内编号。
     * @param world 本副本 TP 组大小，单卡不发起规约。
     * @param comm 借用到本模型卸载的通信组，仅单卡允许为空。
     */
    VocabularyEmbedding(VocabularyShard shard, int device, uint32_t rank, uint32_t world, ncclComm_t comm);
    ~VocabularyEmbedding();
    VocabularyEmbedding(const VocabularyEmbedding &) = delete;
    VocabularyEmbedding &operator=(const VocabularyEmbedding &) = delete;

    /**
     * 在当前线程默认流提交本卡查表，非本卡 ID 写零，非法 ID 写零并留下故障标记。
     * @param ids 连续设备 FP32[tokens]，每个 ID 必须为可精确表示的整数。
     * @param weight 本卡连续 FP16[rows, hidden]，末尾可有无效的对齐行。
     * @param output 本卡连续 FP16[tokens, hidden]，独立于输入、权重。
     * @param tokens 实际输入位置数。
     * @param hidden 每行完整隐藏维度。
     */
    void Lookup(const float *ids, const void *weight, void *output, uint32_t tokens, uint32_t hidden) const;

    /**
     * 在查表所在流原地合并各卡贡献，后续同流计算直接消费结果。
     * @param output 查表写入的本卡 FP16 矩阵。
     * @param elements 全组相同的元素数，等于 tokens 乘 hidden。
     */
    void Sum(void *output, size_t elements) const;

    /** 在前向原有的完成确认后调用，非法 ID 使当前模型失效，禁止复用错误结果。 */
    void Check() const;

private:
    VocabularyShard shard;       ///< 模型加载期确定的只读本卡区间。
    ncclComm_t group{};          ///< 多卡借用 Worker 的通信组，单卡置空。
    uint32_t *hostError{};       ///< 本实例独占的映射页锁定标记，初始化为零，故障置一后保持至卸载。
    uint32_t *deviceError{};     ///< 同一标记在本卡的设备地址，仅越界时由设备写入。
};
} // namespace weaveinfer::distributed

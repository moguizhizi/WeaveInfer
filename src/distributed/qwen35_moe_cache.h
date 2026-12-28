#pragma once

#include "distributed/model_executor.h"
#include "distributed/qwen35_moe_shard_loader.h"
#include <cuda_runtime_api.h>

namespace weaveinfer::distributed::qwen35_moe {

/** 本卡某请求的一层 KV 页映射。指针借用公共页池，页号序列仅在该请求持有期间有效。 */
struct KVView {
    void *key;                     ///< FP16 [页数, 页长, KV 头数, 头宽]，K 池起点。
    void *value;                   ///< 同布局 V 池起点，独立分配。
    const std::vector<int> &keys;  ///< K 池物理页号，按逻辑位置排列。
    const std::vector<int> &values; ///< V 池物理页号，独立于 K 池。
};

/** 本卡一个活动槽在一层线性注意力上的状态。设备地址在归还前固定，不随批次换序改变。 */
struct LinearView {
    void *conv;      ///< FP16 [卷积通道, 核宽]，按时间从旧到新。
    void *state;     ///< FP16 [值头数, 键头宽度, 值头宽度]，供该层独占更新。
};

/** 本卡缓存使用情况。完成进度只在事件成功后改变，未完成期间占用包括本轮预领的页。 */
struct Occupancy {
    uint32_t slot;        ///< 可复用的槽号，不能用作请求身份。
    uint32_t completed;   ///< 本代次已完成的连续位置数。
    uint32_t pages;       ///< 每个 K 或 V 池的占用，不按层重复计算。
    bool busy;            ///< 已预留或仍有在途访问时为真。
};

/** Qwen3.5 MoE 本卡请求缓存。由 Worker 执行线程管理，外部先停止设备访问，再卸载整个实例。 */
class Cache {
public:
    /**
     * 在本卡分别准备各层公共 K、V 池和模型专有的两个状态池。
     * @param config 已验证的混合层布局。
     * @param device 当前逻辑卡。
     * @param pageTokens 每个物理页容纳的位置数。
     * @param pages 每个 K 或 V 池的页数。
     * @param slots 本卡最大请求数。
     * @param budget 三类常驻池可用字节上限，不含前缀快照和临时计算区。
     */
    Cache(const Qwen35MoeText &config, int device, uint32_t pageTokens, uint32_t pages,
          uint32_t slots, uint64_t budget);
    ~Cache();

    /** 逐层核算设备容量。非法参数或字节溢出时抛异常。 */
    static CacheStorage Storage(const Qwen35MoeText &config, uint32_t pageTokens, uint32_t pages, uint32_t slots);
    /** 领取一个新槽，返回实例内不会重复分配的非零句柄。首次写入前清理旧线性状态。 */
    ContextRef Acquire(const RequestKey &key, uint32_t capacity);
    /** 整个批次先检查再领页，未提交前允许撤销。每个请求只出现一次。 */
    void Reserve(const std::vector<BatchItem> &items);
    /** 仅撤销本轮尚未提交的增量，不改变已完成位置和原有页。 */
    void Rollback(const BatchItem &item);
    /** 进入设备访问期。必须在本请求任何写入前调用，后续访问和结束事件沿用同一流。 */
    void Start(const BatchItem &item, cudaStream_t stream);
    /** 在最后一次设备访问之后记录该请求的完成事件。 */
    void Record(const BatchItem &item);
    /** 事件完成后才能确认进度。失败时冻结该代次，仍可安全收尾。 */
    bool Complete(const BatchItem &item, bool success);
    /** 只在没有在途设备访问时归还本代次所持的槽和页面。 */
    void Release(const RequestKey &key, ContextRef context);
    /** 读取本卡当前可直接领取的最小页数。 */
    uint32_t ReadyPages() const;
    /** 核实代次和上下文再读取占用。 */
    Occupancy Query(const RequestKey &key, ContextRef context) const;
    /** 只在提交期借用该请求拥有的全注意力页，参数为全注意力内部层号。 */
    KVView KV(const BatchItem &item, size_t state) const;
    /** 只在提交期借用成对的线性状态，参数为线性注意力内部层号。 */
    LinearView LinearState(const BatchItem &item, size_t state) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl; ///< 独占本卡页池、状态区和每槽事件，通信层不持有这些地址。
};

} // namespace weaveinfer::distributed::qwen35_moe

#pragma once

#include "distributed/model_executor.h"
#include "distributed/qwen35_moe_shard_loader.h"
#include <cuda_runtime_api.h>

namespace weaveinfer::hicache { struct Runtime; }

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

    /** 仅在加载期间预热全部结束、没有请求时替换物理池。外部的批次索引仍绑定同一个缓存对象。 */
    void Expand(const Qwen35MoeText &config, int device, uint32_t pages, uint64_t budget);

    /** 逐层核算设备容量。非法参数或字节溢出时抛异常。 */
    static CacheStorage Storage(const Qwen35MoeText &config, uint32_t pageTokens, uint32_t pages, uint32_t slots);
    /**
     * 领取独立请求槽，绑定本代前缀访问记录。首次前向负责清理未恢复的状态。
     * @param key 请求标识和资源代次。
     * @param capacity 本代最大位置数。
     * @param prompt 原始提示长度，排除重算时追加的已接受输出。未启用主机层时可省略。
     * @return 实例内唯一的非零句柄，分配失败抛出异常。
     */
    ContextRef Acquire(const RequestKey &key, uint32_t capacity, uint32_t prompt = 0);
    /** 预热和扩池结束后，在最终物理池上建立本加载实例独占的分层目录。 */
    void EnableHost(const hicache::Runtime &runtime);
    static constexpr uint32_t snapshotLimit = 8; ///< 单卡每个模型实例预留的混合状态快照数。
    /** 加载时启用本卡 GPU 前缀索引，预分配不可变快照。间隔使用实际位置数，零表示默认策略。 */
    void EnablePrefixes(uint32_t tokens, uint32_t pages);
    /** 在新槽内引用匹配的完整页，复制对应状态并回报实际恢复位置、共享来源和容量。 */
    void Restore(BeginInfo &info, const RestorePlan &plan, const std::vector<uint32_t> &input, cudaStream_t stream);
    /**
     * 仅在主模型确认进度后记入真实输入，按完整页冻结共享引用并复制当前线性状态。
     * @param item 原始批次项，验证时保留完整候选数，必须已完成接受或回退。
     * @param input 本代原始输入，仅在 Prefill 时使用。
     * @param stream 当前槽绑定的前向流，快照复制完成后才能复用该槽。
     * @param candidates 本轮全部候选，只发布已保留位置覆盖的连续前缀，不含下一次输入。
     */
    void Publish(const BatchItem &item, const std::vector<uint32_t> &input, cudaStream_t stream,
                 const std::vector<uint32_t> &candidates = std::vector<uint32_t>());
    /** 按本代冻结范围区分解除引用和归还私有页，核对仍由其他活动请求使用的页数。 */
    void DescribeRelease(ReleaseInfo &info, ContextRef context, const char *pool) const;
    /** 返回所有池中立即可用、安全回收后可用的最小页数，仅用于已启用前缀的实例。 */
    std::pair<uint32_t, uint32_t> PageRoom() const;
    /** 清除本卡全部索引和快照，保留活动请求已领取的引用。 */
    size_t ClearPrefixes();
    /** 返回当前 Prefill 到下一快照边界的长度，未启用或非 Prefill 时保留原长度。 */
    uint32_t SegmentCount(const BatchItem &item) const;
    /** 整批预检，在跨快照分段写入前一次确认所需容量并完成必要淘汰，不增加请求引用。 */
    bool PrepareBatch(const std::vector<BatchItem> &items);
    /** 未启用前缀时按各池独立页号预检，启用时同时检查共享页及安全淘汰顺序。 */
    bool TryReserve(const std::vector<BatchItem> &items);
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
    /**
     * 等待设备确认后，按主模型接受长度选择线性状态快照并归还多余的整页。
     * @param item 完成验证的原始请求，必须匹配身份、代次、起点和验证宽度。
     * @param end 首个未保留的绝对位置，至少保留输入 X。
     * @return 各主模型 KV 池在本请求下实际持有的页数，重复确认抛异常。
     */
    uint32_t Retain(const BatchItem &item, uint32_t end);
    /** 只在没有在途设备访问时归还本代次所持的槽和页面。 */
    void Release(const RequestKey &key, ContextRef context);
    /**
     * 登记失败后只读核对槽表与句柄索引。无需新建容器或访问设备。
     * @param uuid 不能仍有本卡上下文的请求 UUID。
     * @param retained 执行器仍持有的请求数，不含本次失败的登记。
     * @return 空槽无残留页、其他槽与索引双向一致且该请求不占槽时为真。
     */
    bool RegistrationCleared(const RequestId &uuid, size_t retained) const;
    /**
     * 在预热和扩池完成后读取本卡各层物理上限。
     * @param config 构建本实例的文本层计划，只为全注意力层报告页池。
     * @return 与实际分配顺序对应的独立快照，层数或容量不一致时抛出异常。
     */
    KVPoolReport PoolReport(const Qwen35MoeText &config) const;
    /** 读取本卡当前可直接领取的最小页数。 */
    uint32_t ReadyPages() const;
    /** 核实代次和上下文再读取占用。 */
    Occupancy Query(const RequestKey &key, ContextRef context) const;
    /** 在安全回收前复制逻辑页标识，首个 K 池的页号唯一代表一组分层页。 */
    std::vector<int> RetirementPages(const RequestKey &key, ContextRef context) const;
    /** 只在提交期借用该请求拥有的全注意力页，参数为全注意力内部层号。 */
    KVView KV(const BatchItem &item, size_t state) const;
    /** 只在提交期借用成对的线性状态，参数为线性注意力内部层号。 */
    LinearView LinearState(const BatchItem &item, size_t state) const;

private:
    friend class BatchIndex;
    struct Impl;
    std::unique_ptr<Impl> impl; ///< 独占本卡页池、状态区和每槽事件，通信层不持有这些地址。
};

/** 展平的 Token 位置。所有全注意力层共享逻辑映射，实际 K、V 页按层独立解析。 */
struct Position {
    uint32_t pageBase;  ///< 本请求首个逻辑页下标，UINT32_MAX 为图补齐行，禁止访问 KV。
    uint32_t position;  ///< 请求内绝对位置，用于因果掩码和位置编码。
    uint32_t id;        ///< 主机输入 ID，有本卡采样引用时忽略。
    uint32_t sample;    ///< 本行应输出的分数行号，无采样时为 UINT32_MAX。
    const float *local; ///< 可选的本卡 FP32 标量 ID，调用方保持到本批访问结束。
};

/** 一对已解析的物理页首地址，仅本卡设备使用。 */
struct Page {
    void *key;    ///< FP16 [页长, KV 头数, 头宽] 的 K 页。
    void *value;  ///< 同布局 V 页，不要求两个物理页号相同。
};

/** 一条请求在本批次内的连续行及本层独占的可写线性状态。 */
struct Span {
    LinearView state;  ///< 借用当前请求所属槽的卷积历史和递归矩阵。
    uint32_t offset;   ///< 首个有效行的零起始下标。
    uint32_t count;    ///< 真实请求连续追加的行数。零为单行图补齐，状态指针均为空。
    uint32_t bank;     ///< 起始状态所在的快照编号，全接受时原地更新该份。
    uint32_t banks;    ///< 仅验证时非零，包含活动状态和所有可回退快照。
    size_t stride;     ///< 同一槽相邻快照的 FP16 元素间距，跨过全部线性层。
};

/**
 * 一份在途批次的本卡位置映射。调用方保留缓存和本对象直到批次完成，才能重用或销毁。
 * EP 只打包本卡有效行。单卡 Decode 图的补齐行仅占映射和工作区，不持有请求、页面或状态。
 */
class BatchIndex {
public:
    /** 绑定本卡缓存，预先分配主机锁页缓冲区和同容量的设备区。 */
    BatchIndex(const Cache &cache, uint32_t maxRows, bool graph = false);
    ~BatchIndex();
    BatchIndex(const BatchIndex &) = delete;
    BatchIndex &operator=(const BatchIndex &) = delete;

    /**
     * 校验各请求的提交阶段、流和位置范围，在本批次首层执行前仅传输一次映射。
     * @param items 实际参与的请求，零行卡传空数组。
     * @param stream 本批次所有投影和专家通信使用的本卡流。
     * @param tokens 每行一个输入编号，设备采样位置保留占位。为空仅用于已有激活的单层调用。
     * @param graphRequests 捕获时的请求数，零表示 Eager。仅普通 Decode 可多于实际请求数。
     */
    void Prepare(const std::vector<BatchItem> &items, cudaStream_t stream,
                 const std::vector<uint32_t> *tokens = nullptr, uint32_t graphRequests = 0);
    uint32_t Samples() const { return samples; }
    bool HasInput() const { return hasInput; }
    /** 在读写前核对层数、每页宽度和线性状态字节，防止不兼容的缓存布局越界。 */
    bool Compatible(const Qwen35MoeText &config) const;
    const Position *Positions() const { return reinterpret_cast<const Position *>(device); }
    const Page *Pages(size_t layer) const;
    const Span *Spans(size_t layer) const;
    uint32_t Rows() const { return rows; }
    uint32_t Requests() const { return requests; }
    uint32_t PageSize() const { return pageSize; }
    size_t DeviceBytes() const { return bytes; }
    cudaStream_t Stream() const { return stream; }

private:
    const Cache &cache;             ///< 只借用本实例的页和槽，禁止跨模型复用。
    uint32_t capacity;              ///< 本卡最大有效 Token 行数。
    uint32_t pageSize;              ///< 单页 Token 容量，由创建页池时的设置确定。
    uint32_t mapStride = 0;        ///< 图使用每层固定跨度，Eager 使用本批实际页数。
    uint32_t mapCapacity;           ///< 每层逻辑页对数上限，同一物理前缀可出现在多条请求映射中。
    size_t bytes;                   ///< 两端各自持有的最大字节数。
    uint8_t *host = nullptr;        ///< 锁页主机映射，提交后直到批次完成保持不变。
    uint8_t *device = nullptr;      ///< 本卡映射，依次为位置、分层 KV 页对和线性区间。
    uint32_t rows = 0;              ///< 本次前向的物理行数，含图补齐行，空闲卡为零。
    uint32_t samples = 0;           ///< 工作区分数行数，图的补齐行位于尾部，不交付采样。
    bool hasInput = false;          ///< 仅显式附带逐行输入时允许整模型前向。
    uint32_t requests = 0;          ///< 每层区间表跨度，图回放含没有状态的补齐区间。
    uint32_t pages = 0;             ///< 每层已提交的页对数，包含历史页。
    cudaStream_t stream = nullptr;  ///< 唯一消费映射的流，准备失败时为空。
};

} // namespace weaveinfer::distributed::qwen35_moe

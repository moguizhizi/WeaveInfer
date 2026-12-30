#pragma once
#include "decode_graph_plan.h"
#include "executor_batch.h"
#include "executor_pending.h"
#include "executor_sampling.h"
#include "prefix_participation.h"
#include "sampling_agreement.h"
#include "worker_memory.h"
#include "vocabulary_logits.h"
#include <functional>
#include <nccl.h>

namespace weaveinfer::hicache { struct Runtime; }
namespace weaveinfer::distributed {
class ProcessAllReduce;

/** 单卡 Worker 持有的公共执行服务。模型计算不接触控制连接、会话或请求主状态。 */
class ExecutorWorker {
public:
    /** 随当前 Worker 创建和销毁的主机预读任务，仅由本卡控制线程移交。 */
    struct Startup;

    /**
     * 绑定本卡后，在主机侧异步准备权重。不会访问尚未创建的通信组。
     * @param hint 启动时收到的模型身份和本卡分片信息。
     * @return 交给本卡执行器的预读任务，注册键不支持时抛出异常。
     */
    static std::shared_ptr<Startup> Prepare(const LoadParams &hint);

    /**
     * 在通信组初始化后建立本卡执行服务。
     * @param parallel 进程启动时确定的设备与组内编号，加载指令不能改写。
     * @param comm 借用至最后一次模型卸载，组的销毁仍由 Worker 负责。
     * @param host 可选的本进程主机缓存预算，寿命覆盖注册表和模型实例。
     * @param startup 本卡可选的预读任务，首次加载移交后不再复用旧数据。
     * @param graph 本进程组的图选项，决定是否要求执行器在启动时捕获。
     * @param padding 是否允许为非精确规格预留本地隔离资源。
     * @param expertParallel 显式选择 Attention TP=1 的专家组，采样仅使用本地词表。
     * @param auditSampling 普通 TP 诊断组逐卡计算、逐步核对，不能用该模式测量部署性能。
     * @param reduce 兼容模型借用的本卡层内归约服务，寿命覆盖本次模型加载与卸载。
     * @param benchmark 仅固定输入对照时由协调器指定，独立计时须逐卡核对预热结果。
     */
    ExecutorWorker(ParallelConfig parallel, ncclComm_t comm, const hicache::Runtime *host = nullptr,
                   std::shared_ptr<Startup> startup = nullptr, bool graph = false, bool padding = true,
                   bool expertParallel = false, bool auditSampling = false, ProcessAllReduce *reduce = nullptr,
                   SamplingBenchmark benchmark = SamplingBenchmark::Disabled);
    ExecutorWorker(const ExecutorWorker &) = delete;
    ExecutorWorker &operator=(const ExecutorWorker &) = delete;

    /** 解码并提交单条公共命令。空字节串表示有在途计算、初始化或归还，禁止按成功应答发送。 */
    std::vector<uint8_t> Dispatch(const std::vector<uint8_t> &payload,
                                  const std::function<void()> &prefetch = nullptr,
                                  const std::function<uint32_t()> &revoked = nullptr);
    /** 区分未完成的初始化、批次与独立跟踪的普通归还。 */
    bool PendingExecution() const { return pending.Pending(); }
    /** 非阻塞推进原始提交，返回空值时继续保留本次提交映射。 */
    std::optional<std::vector<uint8_t>> PollExecution();
    /** 检查已启动的本卡归还。空值表示尚未结束，失败时由上层隔离本 Worker。 */
    std::optional<std::vector<uint8_t>> PollRelease();
    /** 通过模型归还记录核实原回执，不修改活动表、资源及采样槽。 */
    std::vector<uint8_t> QueryRelease(const ExecutorCommand &original) const;
    /** 在显式卸载或通信组关闭时解除本卡模型借用。在途归还或活动请求存在时拒绝销毁。 */
    void Unload();
    /** 仅在完全卸载后允许切回旧协议。 */
    bool Loaded() const { return executor != nullptr; }

private:
    const ParallelConfig parallel;               ///< 当前进程绑定的设备和模型并行身份。
    ncclComm_t comm;                            ///< 由 Worker 持有至退出，EP 只用于专家通信。
    const bool expertParallel;                  ///< 启动时显式指定，拒绝在同一组混用 TP 计划与 EP 计划。
    const ParallelConfig vocabularyGroup;       ///< EP 每卡为独立词表和采样源，普通 TP 沿用组内身份。
    const bool graphRequested;                   ///< 进程组创建后保持不变，重载时需再次确认图规格。
    const bool graphPadding;                     ///< 创建时确定，关闭后拒绝所有含补齐行的批次。
    const bool auditSampling;                   ///< 仅协调器为整个诊断组指定。确认所有卡结果一致前不得提交或续算。
    const SamplingBenchmark benchmark;          ///< 全组一并选择，只允许普通稠密多卡 Eager 对照。
    SamplingWarmup warmup;                      ///< 仅独立计时使用的本卡预热结果，卸载时清空。
    const SamplingGroup group;                  ///< 本组固定的计算和广播职责，不随批次更换。
    std::optional<VocabularyLogits> vocabulary;   ///< 预热时建立，加载后核对本卡词表，卸载时清空。
    bool greedyFirstLoad{};                      ///< 仅设备准入验收中首个加载不分配本卡随机采样空间，卸载重载时恢复。
    bool traceLifetime{};                        ///< 仅在显式验收时逐卡记录工厂调用和接口边界，随本 Worker 固定。
    ExecutorRegistry registry;                   ///< 启动时注册的模型类型。
    std::unique_ptr<IModelExecutor> executor;     ///< 成功加载后持有至卸载确认。
    uint32_t mtpLimit{};                         ///< 本卡加载时确认的预测上限，卸载时清零。
    DecodeGraphs graphs;                         ///< 当前实例实际预热的本卡图，卸载后清空。
    ModelInfo model;                             ///< 实际词表和容量。
    PrefixParticipation prefixVote;             ///< 当前加载实例的前缀求交记录和预留的拒绝标记，卸载时释放。
    sync_worker::ActiveRequests active;          ///< 本卡请求索引，不依赖本轮批次的位置。
    std::optional<sync_worker::ReleaseWatch> releasing; ///< 仅控制线程检查，模型卸载前必须完成。
    bool traceDecodeSlots{};                    ///< 仅诊断时逐卡记录已核对的本代槽位和实际采样结果，随 Worker 固定。
    std::string sampleTraceDir;                  ///< 会话诊断目录，TP 广播仅根卡，独立核对按卡分目录，EP 按物理卡区分文件。空时不额外拷贝。
    std::string vocabularyTraceDir;              ///< 显式核对词表分片时各卡按 Rank 分文件保存本地行，关闭时不回读。
    WorkerMemory memory;                         ///< 本 Worker 独占，托管采样存储。
    uint64_t gathered{};                         ///< 多卡单行汇总区编号。前缀协商、候选和最终采样依次独占，单卡或卸载后为零。
    uint64_t output{};                           ///< 本卡 FP32 结果区编号。每个请求槽占一项，启用 MTP 后尾部追加一项临时候选，卸载后归零。
    SamplingWorkspace sampling{};                ///< 单行排序区和可选的随机 MTP 候选分布布局，仅接收的卡只保留词表长度。
    uint64_t scratch{};                          ///< 排序区与候选分布共用的显存登记编号，仅接收的卡为零，卸载时归还。
    sync_worker::PendingExecution pending;       ///< 仅控制线程持有，回执编码结束后才释放映射和分数引用。

    std::vector<uint8_t> Begin(ExecutorCommand cmd);
    const float *DraftScores(const float *shard, uint32_t columns);
    void BindRandomDraft(BatchItem &item);
    void IntersectPrefix(uint8_t *flags, size_t count);
    std::vector<uint8_t> Execute(std::vector<ExecutorCommand> plans, const std::function<void()> &prefetch,
                                 std::vector<ExecutorCommand> original, uint32_t skipped, uint32_t graphRows,
                                 uint32_t expertRows = 0);
    std::vector<ExecutorReply> Finish(const std::vector<ExecutorCommand> &plans, const BatchInput &submitted,
                                      const sync_worker::SampleBindings &bindings, BatchReport report,
                                      const std::optional<LogitsView> &logits);
};

}

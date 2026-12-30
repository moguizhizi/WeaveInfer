#pragma once
#include "distributed/generation_budget.h"
#include "distributed/context_limit.h"
#include "distributed/prefix_references.h"
#include "distributed/process_group.h"
#include "distributed/process_sampling.h"
#include "distributed/request_lifecycle.h"
#include "distributed/startup_schedule.h"
#include <exception>
#include <map>
#include <memory>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace weaveinfer::distributed {

struct KVCapacityExceeded;

/**
 * 正式续算路径的可选测量证据。控制线程按请求累计，随最终结果交付，不写入 GPU 指令。
 * 次数按逻辑请求行统计。试排可能被放弃，只有实际收到有效前向回执的提前行才计入完成数。
 */
struct ContinuationEvidence {
    uint64_t queuedNs{};      ///< 交付时读取累计等待时间，单位纳秒，含抢占后重新排队，不含运行和释放时间。
    uint64_t drafted{};       ///< 试排出非空后续计算范围的次数。
    uint64_t adopted{};       ///< 通过复核并复用候选或成功交给提前提交窗口的次数。
    uint64_t ahead{};         ///< 提前批次已确认执行的行数，跳过的行不计，后续撤销不影响已执行的事实。
    uint64_t sharedDecode{};  ///< 在多行非拆分批次中确认执行的本请求 Decode 行数。
};

/** 请求结束且资源归还确认后输出的结果。 */
struct GenerationResult {
    std::vector<uint32_t> tokenIds; ///< 最后一个 Token 不再送入 Decode。
    std::string finishReason;       ///< 生命周期首次裁决的原因，包括超时和取消。
    bool admitted = true;           ///< 初次等待期间已结束时为假。抢占后仍保留首次准入事实。
    uint32_t restoredTokens{}; ///< 最近一次实际准入确认的前缀长度，包含抢占前已接受并用于重建的输入。
    uint64_t interruptedGeneration{}; ///< 非零表示该代在组故障时终止，不得重放已经交付的输出。
    uint64_t cleanupGeneration{}; ///< 非零表示该代进入收尾后组失效，原原因保留，清理另报。
    std::shared_ptr<const KVCapacityExceeded> kvRejection; ///< 仅排队复查超限时保留本次裁决快照，随结果移交。
    uint64_t rejectedGeneration{}; ///< 非零表示曾准入但无输出的请求在重建后被拒绝，记录被终止的等待代次。
    std::optional<size_t> growthOwner{}; ///< 仅 EP 生成增长超限时保留本代逻辑 Rank，供归还后核实页池上限。
    ContinuationEvidence continuation{}; ///< 仅显式开启续算测量时有效，普通响应不传递。
};

/** 调度性能对照只限制常规续算计划的最早准备与提交时间。会话内固定，均保留异步收件和撤销。 */
enum class ContinuationMode {
    Serial,  ///< 等本轮回执确认后再构建下轮计划。
    Prepare, ///< 在途时可试排，按真实进度复核后方可提交。
    Submit   ///< 默认策略。满足完整依赖检查时最多提前提交一轮，否则沿用普通组批。
};

/**
 * 解析服务启动时的续算对照模式。显式空值或拼写错误须中止启动，防止错误标注测量路径。
 * @param value 由协调进程读取的环境变量，空指针表示没有指定模式。
 * @return 本次会话使用的策略。
 */
inline ContinuationMode ParseContinuationMode(const char *value) {
    if (!value || std::string_view(value) == "submit") return ContinuationMode::Submit;
    if (std::string_view(value) == "prepare") return ContinuationMode::Prepare;
    if (std::string_view(value) == "serial") return ContinuationMode::Serial;
    throw std::invalid_argument("invalid WEAVEINFER_BENCH_CONTINUATION");
}

/** 服务控制线程在一轮内借用的回调。按连接序号定位原消息，不持有或修改调度器的请求记录。 */
struct GenerationEvents {
    /** 整批占页更新后仅通知实际执行的请求。预检拒绝行只在归还后报告完成，不触发运行负载。 */
    std::function<void(uint32_t)> resident;
    std::function<bool(uint32_t)> cancelled; ///< 从通信线程读取本次提交的取消标记。
    std::function<bool(uint32_t)> trace;     ///< 是否需要额外回传完整词表供本请求诊断。
    /** 交付一个已确认的输出。分数仅在本次回调期间有效，普通生成传空向量。 */
    std::function<void(uint32_t, uint32_t, const std::vector<float> &)> token;
    /** 未分配或确认归还后交付一次结果，含首次准入前取消。返回即完成移交，不能保留参数引用。 */
    std::function<void(uint32_t, const GenerationResult &, const std::string &)> done;
    /** 归还失败时单独通知原请求，错误字符串仅表示归还前的异常。通知后会话必须退出。 */
    std::function<void(uint32_t, const std::string &)> cleanupFailed;
    /** 可选的同步预算观察器。按阶段、会话内通信序号交付只读快照，零号表示整批提交前的最终复核。 */
    std::function<void(BudgetPoint, uint32_t, AdmissionRoom)> budget;
    std::shared_ptr<SchedulerWake> wake; ///< 常驻服务的副本交接区。与 wait 配套使用，独立同步调用留空。
    /** 控制线程等待本次事务、服务消息或绝对期限。服务消息、单卡归还或到期返回 false，只有事务就绪才返回 true。 */
    std::function<bool(const WorkerReceipt &, AdmissionTicket::Clock::time_point)> wait;
    /** 按会话序号同步观察续算候选。末参数为真表示已按真实进度复核并采用，仍可能在提交前撤回。 */
    std::function<void(uint32_t, const ExecutorCommand &, bool)> continuation;
    std::function<bool()> groupFailed; ///< 控制线程读取本地已公布的进程组故障，不发起 Worker 查询。
    std::function<bool(uint32_t)> noOutput; ///< 仅启用重建时提供。核对服务侧提交从未交付 Token，未知时禁止重算。
    /** 控制线程已登记单卡最终归还。只供诊断，不能据此交付请求或增加副本可用额度。 */
    std::function<void(const RequestKey &, size_t)> rankReleased;
    /** 控制线程已确认本代停止新提交且仍有在途访问。只供诊断，不改变额度和结束原因。 */
    std::function<void(const RequestKey &, size_t)> rankDraining;
    /** 仅在控制线程核对早到的逐卡进度时调用，回调不拥有事件，不得提交公共结果。 */
    std::function<void(const RankBatchProgress &)> rankProgress;
    bool measureContinuation{}; ///< 显式对照会话在所有轮次保持开启，普通生成不收集续算计数。
    ContinuationMode continuationMode{ContinuationMode::Submit}; ///< 由控制线程在建立会话时设置，不能放宽后端的执行限制。

    /**
     * 组故障时核对已准入请求能否从原输入重算。先查本地进度，再向服务确认尚未交付。
     * @param sequence 原服务连接上的提交号，仅用于查询对应请求的交付证据。
     * @param request 旧组尚未清理的生命周期记录，保留执行阶段及已确认进度。
     * @param inputTokens 调度器实际持有的原始输入长度，不含已生成的 Token。
     * @param result 控制线程已接收的结果，可能尚未对外发送。
     * @return 失败时返回静态的中断错误文本。空指针表示保留重算资格，新组仍须重新准入。
     */
    const char *PrefillRestartError(uint32_t sequence, const RequestLifecycle &request, size_t inputTokens,
                                    const GenerationResult &result) const;
};

/** 协调器独占的重建等待快照。只复制控制信息，不持有输入、GPU 资源或交付回调。 */
struct RecoveryRequest {
    uint32_t sequence{};      ///< 原服务连接提交号，标识故障前已经登记且尚未交付的请求。
    uint64_t generation{};    ///< 失效组内最后的资源代次，首次等待时为尚未分配的第一代。
    bool admitted{};          ///< 是否曾获准执行，抢占退回等待后此值仍为真。
    size_t generated{};       ///< 故障前已接受的输出步数，不能作为成功交付结果。
    std::string kind;         ///< waiting、prefill 可等待恢复。interrupted 和 cleanup 已终止执行。
    std::string finishReason; ///< 清理故障保留原裁决。其余请求在重建最终失败时按错误反馈。
};

/** 协调器报告的收尾故障快照。仅在请求归还失败后生成，独立于原始生成异常。 */
struct GenerationCleanupFailure {
    std::string uuid;        ///< 协调器内部请求 UUID 的 32 位十六进制表示，含独立 CLI 分配的 UUID。
    uint64_t generation;     ///< 收尾命令所属资源代次，禁止用该故障恢复其他代次的资源。
    std::string finishReason; ///< 首次进入收尾时选定的原因，不随归还失败变化。
    std::string error;       ///< 收尾阶段的异常说明，不能替换取消或推理失败信息。
};

/**
 * 在正式抢占后同步归还本代分配，保留逻辑请求及其输出进度。
 * @param group 具备独立释放能力、与该请求参与卡数一致的原进程组。
 * @param request 已在等待队列中的原请求。通信或回执异常时隔离本代占用并向上抛错。
 */
void ReleasePreemptedAllocation(ProcessGroup &group, RequestLifecycle &request);

/**
 * 为独立初始化协议构造本代唯一一次历史输入。复用原分配时禁止再次创建上下文。
 * @param request 正在首次申请执行资格或已重新准入且尚未提交分配的请求。
 * @param prompt 首次接收的提示词 ID。
 * @param accepted 该请求按生成顺序保存的已接受输出，包含尚未送入模型的最后一个 Token。
 * @param capacity 原请求允许输入模型的位置总数，不随重算增加。
 * @param sampling 本次请求的固定采样参数，重新准入沿用原值。
 * @return 交给 Worker 的初始化指令。进度、长度或分配状态不一致时抛异常。
 */
ExecutorCommand PlanGenerationBegin(const RequestLifecycle &request, const std::vector<uint32_t> &prompt,
                                    const std::vector<uint32_t> &accepted, uint32_t capacity,
                                    SamplingParameters sampling = SamplingParameters{});

/**
 * 在已确认的输入边界规划下一段普通生成，重算历史时不重复采样。
 * @param request 正在运行的请求记录，历史输入由本代初始化提供。
 * @param chunkSize 本轮可用于该请求的最大预填充位置数，必须为正。
 * @param trace 是否在产生新输出时请求完整分数。
 * @return 单段执行计划，不修改请求状态。未准入或仍有待确认计划时抛异常。
 */
ExecutorCommand PlanGenerationStep(const RequestLifecycle &request, uint32_t chunkSize, bool trace);

/** 入队前或排队复查时已确认输入本身超限。只保存可交付的数值证据，不借用请求或模型资源。 */
struct KVCapacityExceeded final : std::invalid_argument {
    const uint32_t inputTokens;  ///< 套用模板后的实际输入长度，不含最大生成量。
    const uint64_t requiredPages; ///< 完成整个输入所需的最低同时驻留页数，含共享前缀。
    const ResidentKVLimit limit; ///< 与需求对应的同一页池上限快照。

    KVCapacityExceeded(uint32_t tokens, uint64_t required, ResidentKVLimit pool)
        : std::invalid_argument("kv_cache_capacity_exceeded"), inputTokens(tokens), requiredPages(required),
          limit(pool) {}
};

/** 取消探针命中时终止后续计算，由调用者区分普通取消与故障。 */
class GenerationCancelled : public std::runtime_error {
public:
    GenerationCancelled() : std::runtime_error("generation cancelled") {}
};

/** 仅在一次同步提交期间借用的输入，不改变公共执行指令的线上格式。 */
struct GenerationInput {
    std::optional<uint32_t> previous; ///< 主机采样路径上一步选中的 ID，首轮为空。
    int cancelFd = -1;               ///< 当前会话的取消通知句柄，负值禁用回载中断。
    std::function<bool()> cancelled; ///< 借用本次请求的取消探针，适配层不得跨提交保存。
    SamplingParameters sampling{};   ///< 合并首批的设备采样参数，独立初始化路径仍随 BeginRequest 下发。
};

/**
 * 加载前绑定的进程通信和采样能力。回调借用对应的进程组，调用方保证其长于会话。
 * 下层负责校验应答身份及各卡分片，只有全组确认的结果才能交付协调器。
 */
struct GenerationBackend {
    size_t ranks{};                    ///< 单个请求持有状态的卡数，专家并行 TP=1 时仅归属卡持有。
    bool fusedPrefill{};               ///< 首批执行同时创建请求，要求整段提示词一次提交。
    /** 空值仅表示首批回载已确认取消，仍需收尾。无法确认的通信错误必须抛异常。 */
    std::function<std::optional<ExecutorReply>(const ExecutorCommand &, const GenerationInput &)> submit;
    /** 提交前检查长度、采样参数及可用的词表信息。旧协议首次计算前词表大小为零。 */
    std::function<void(const std::vector<uint32_t> &, const GenerationOptions &, uint32_t)> validate;
    /** 可选的主机采样函数，接收完整 FP32 词表、本步均匀随机数和当前请求的历史。空时沿用 Worker 采样 ID。 */
    std::function<uint32_t(const std::vector<float> &, const GenerationOptions &, double, const RepeatHistory &)> sample;
    uint32_t residentPageTokens{}; ///< 已知完整历史常驻协议的页长，单位 Token。旧协议无上报时为零。
    /** 一次提交同一副本的一轮计划。传输层按 UUID、代次和步号核对并按原顺序返回。 */
    std::function<std::vector<ExecutorReply>(const std::vector<ExecutorCommand> &)> batch;
    /** 常驻服务可在等待整轮结果时接收新消息。入队后由通信线程保存计划副本并发布一次完成通知。 */
    std::function<std::future<std::vector<ExecutorReply>>(const std::vector<ExecutorCommand> &,
                                                         std::shared_ptr<WorkerReceipt>)> batchAsync;
    /** 仅支持设备端续算的后端提供。首轮和追加的一轮分别发布回执。 */
    std::function<std::future<BatchWindow::Tail>(const std::vector<ExecutorCommand> &,
                                                  std::shared_ptr<BatchWindow>)> windowAsync;
    /** 仅用于归还。通知表示本次事务已结束，仍须核实资源回执才可复用。 */
    std::function<std::future<ExecutorReply>(const ExecutorCommand &, std::shared_ptr<WorkerReceipt>)> releaseAsync;
    /** 常驻服务初始化时交接排队、到期与取消事件。整组回执校验前不能使用任何已恢复状态。 */
    std::function<std::future<ExecutorReply>(const ExecutorCommand &, std::shared_ptr<WorkerReceipt>)> beginAsync;
    /** 多卡常驻路径借用独立请求和可选的从零重算首块。入队时复制两条指令，完成通知覆盖两次组内通信。 */
    std::function<std::future<RestoreBatchReply>(const ExecutorCommand &, const std::vector<ExecutorCommand> &,
                                                 std::shared_ptr<WorkerReceipt>)> restoreBatchAsync;
    /** 普通归还与每一批独立续算分别发布整组结果。仅支持逐卡进度的常驻后端设置。 */
    std::function<std::future<void>(const ExecutorCommand &, const std::vector<ExecutorCommand> &,
                                    std::shared_ptr<ReleaseBatchWindow>)> releaseBatchAsync;
    size_t expertWorld{}; ///< 参与专家交换的物理卡数，零表示普通 TP 或单卡。
};

/** 协调进程内的常驻生成会话。控制线程独占本副本的等待队列、生成进度和各卡回收记录。 */
class ProcessGeneration {
public:
    /** 使用 Worker 内注册的模型加载器，等待实际容量确认。 */
    ProcessGeneration(ProcessGroup &group, const std::string &directory, const std::string &type,
                      uint32_t chunkSize = kDefaultProcessChunk, double utilization = kDefaultGpuMemoryUtilization,
                      ScheduleCandidate budget = ScheduleCandidate{1, 2048},
                      AdmissionPolicy policy = AdmissionPolicy{}, std::optional<PrefixOptions> prefix = std::nullopt,
                      uint32_t mtp = 0, uint32_t context = kLegacyContext, uint32_t cacheTokens = 0);
    /** 按指定适配层加载模型，统一管理所有参与卡的生成和收尾。 */
    ProcessGeneration(GenerationBackend backend, const std::string &directory, const std::string &type,
                      uint32_t chunkSize = kDefaultProcessChunk, double utilization = kDefaultGpuMemoryUtilization,
                      ScheduleCandidate budget = ScheduleCandidate{1, 2048},
                      AdmissionPolicy policy = AdmissionPolicy{}, std::optional<PrefixOptions> prefix = std::nullopt,
                      uint32_t mtp = 0, uint32_t context = kLegacyContext, uint32_t cacheTokens = 0);
    /** 仅供兼容入口借用已加载的进程组，提交前由适配层核对原活动请求。 */
    explicit ProcessGeneration(GenerationBackend backend);
    ProcessGeneration(const ProcessGeneration &) = delete;
    ProcessGeneration &operator=(const ProcessGeneration &) = delete;
    /**
     * 执行一次独立生成，按实际位置推进请求。
     * @param prompt 全局词表 ID，初始化时只传输一次。
     * @param options 固定参数，按所选采样能力校验。
     * @param uuid 服务生成的内部 UUID 十六进制串，独立 CLI 为空时在本地生成。
     * @param trace 设备采样时仅诊断要求返回完整分数。
     * @param observer 有效采样结果的同步通知。
     * @param cancelled 每次提交前和处理结果前检查。
     * @param cancelFd 可选独立取消通道，交由支持中途取消的通信适配层监听。
     * @return 已确认释放后的输出。取消或异常保留原错误，禁止重试已执行计算。
     */
    GenerationResult Generate(const std::vector<uint32_t> &prompt, const GenerationOptions &options,
                              const std::string &uuid, bool trace,
                              const std::function<void(uint32_t, const std::vector<float>&)> &observer,
                              const std::function<bool()> &cancelled, int cancelFd = -1);
    /**
     * 在控制线程校验并登记普通生成请求。排队期间只持有主机输入，不申请 Worker 资源。
     * @param sequence 本次连接的生成消息序号，仅关联应答和取消。
     * @param uuid 在服务端分配的请求标识。通信层已排除同时活动的重复 UUID。
     * @param prompt 全局词表 Token ID，成功接收后由队列持有。
     * @param options 本次提交的固定生成参数。
     * @param priority 服务已验证的优先级，FCFS 只接受零。
     * @param deadline 同主机单调时钟下的原始截止时间。连续组批适用，缺省不设请求时限。
     * @return 副本内首次入队序号，从 1 开始。入队前拒绝不消耗序号。
     */
    uint64_t Enqueue(uint32_t sequence, const std::string &uuid, std::vector<uint32_t> prompt, GenerationOptions options,
                     RequestPriority priority = RequestPriority{},
                     AdmissionTicket::Clock::time_point deadline = AdmissionTicket::Clock::time_point::max());
    /** 取普通排序队首的通信序号。空队列返回 0，等待保护只在整轮规划中判定。 */
    uint32_t NextWaiting() const { return waiting.empty() ? 0 : waiting.at(queue.First()).sequence; }
    /**
     * 取消尚未准入或抢占后排队的请求。提供结束回调时先同步交付结果，未提供时由返回值通知调用方。
     * @param sequence 原消息序号。
     * @param events 控制线程借用的事件，缺省不触发回调。
     * @return 成功取消返回真。假表示当前不在等待队列，不代表运行中的请求已经结束。
     */
    bool CancelWaiting(uint32_t sequence, const GenerationEvents *events = nullptr);
    /** 一次调度只推进一轮。仅在等待或运行集合非空时调用，失败时隔离未确认的资源。 */
    void Advance(const GenerationEvents &events);
    /** 仅已确认进程组故障、并完整保留请求与交付记录时允许进入重建。 */
    bool Interrupted() const { return interrupted; }
    /** 列出仍依赖当前故障组的原提交，不改变资源记录、队列顺序或已锁定的结束原因。 */
    std::vector<RecoveryRequest> RecoveryRequests() const;
    /**
     * 在进程组确认旧成员全部退出后，按原取消标记和绝对时限处理等待恢复的请求。
     * @param events 控制线程的取消查询和终止回执，不能包含新计算或资源分配。
     * @return 尚可恢复的最近请求时限，未指定时返回最大时刻。
     */
    AdmissionTicket::Clock::time_point PollRecovery(const GenerationEvents &events);
    /**
     * 核对新组能否沿用旧组的输入、采样和分块约束。只使用加载时已确认的信息。
     * @param old 故障组原会话。空闲重建和带队列恢复都须在宣布就绪前检查。
     * @return 执行约束相同时为真。允许页数变化，调用方仍须检查启动保障并复查等待请求。
     */
    bool MatchesExecution(const ProcessGeneration &old) const;

    /**
     * 在旧组回收和新组加载全部通过后接收原控制线程保管的请求，不重发旧批次。
     * @param old 已完成故障分类的旧会话。转交一次后不可再使用。
     * @param events 新组的服务回调，按原提交序号交付已终止请求。
     */
    void RecoverFrom(ProcessGeneration &old, const GenerationEvents &events);
    /** 包含本轮未选中的运行请求。等待与收尾不占运行名额。 */
    size_t RunningCount() const {
        return std::count_if(running.begin(), running.end(), [](const auto &entry) {
            return entry.second.request.Status() == RequestLifecycle::State::Running;
        });
    }
    /**
     * 沿用排队时已建立的请求记录，执行并收尾当前队首。
     * @param sequence 已选队首的通信序号，用于核对调用方响应上下文。
     * @param trace 是否返回完整词表分数。
     * @param observer 采样后同步交付 Token 和可选分数。
     * @param cancelled 本次运行的取消探针。
     * @param cancelFd 可中止通信监听的通知描述符。
     * @param collect 在控制线程的计算步边界接收其他提交和取消，不在 Worker 通信线程调用。
     * @return 已确认资源归还的结果，计算或收尾失败时抛异常。
     */
    GenerationResult GenerateNext(uint32_t sequence, bool trace,
                                  const std::function<void(uint32_t, const std::vector<float>&)> &observer,
                                  const std::function<bool()> &cancelled, int cancelFd,
                                  const std::function<void()> &collect);
    /** 返回加载时确认的静态上限，不能用于计算本轮实际空闲容量。 */
    ResidentKVLimit ResidentLimit() const { return pools.Common(); }

    /** 获取指定参与卡启动时确认的单池容量，不合并不同卡或不同层的页数。 */
    uint64_t ResidentCapacity(size_t rank) const {
        return pools.Capacity(rank);
    }
    /** 当前副本已确认的每个同布局页池的活动占用。共享前缀只计一次，不扣除下一轮增长预算。 */
    uint64_t ActivePages() const;
    /** EP 按本代归属统计各卡已确认活动页，普通 TP 沿用同布局单池占用。 */
    uint64_t WorkerPages(size_t rank) const;

    /** 返回当前副本绑定的 Worker 数。卸载后仍用于校验本次退出回执。 */
    size_t Participants() const { return backend.expertWorld ? backend.expertWorld : backend.ranks; }

    /** 加载完成后可供本副本使用的共同能力，旧适配器无上报时为空。 */
    const FeatureSet &Features() const { return features; }
    /** 获取本次配置与每卡预测能力共同允许的上限。 */
    uint32_t MtpLimit() const { return mtpLimit; }
    /** 本次模型加载的逐卡原始声明，按 Rank 排列，随模型卸载失效。 */
    const std::vector<FeatureSet> &RankFeatures() const { return rankFeatures; }
    /** 无活动请求时清理可复用前缀。 */
    void Clear();
    /** 显式卸载实例，保留通信组。 */
    void Unload();
    /** 核对最近一次确认的请求占用，无需追加同步状态查询。 */
    void RequireIdle() const;
    /** 返回当前被隔离请求的收尾故障。成功归还或未执行收尾时为空。 */
    std::optional<GenerationCleanupFailure> CleanupFailure() const;
private:
    /** 副本内的生成请求。在等待和运行集合之间迁移同一记录，抢占后保留首次入队顺序和输出。 */
    struct Waiting {
        uint32_t sequence;            ///< 本连接用于交付该请求应答的消息序号，独立于副本排队顺序。
        RequestLifecycle request;     ///< 入队时建立的 UUID、代次和进度，排队期间无设备分配。
        std::vector<uint32_t> prompt; ///< 尚未传给 Worker 的输入 Token。
        GenerationOptions options;    ///< 校验通过的固定采样参数，取消时随记录销毁。
        AdmissionTicket ticket{};     ///< 保留原始优先级、首次顺序和时限。运行期间只暂停累计排队时长。
        GenerationResult result{};    ///< 已确认的输出历史。重算时作为输入，不产生重复输出。
        uint64_t admission{};         ///< 最近一次实际准入的次序，首次准入前为零。
        uint32_t residentTokens{};    ///< 本代各卡已证实占页的输入位置数。迟到计算也计入，撤销未执行行不计，抢占归还后清零。
        std::string error{};          ///< 取消、超时或输出交付异常的原因，归还成功后随结果交付。
        std::optional<size_t> expertOwner; ///< 初始化回执确认的归属卡，抢占后清空，重新准入时重新绑定。
        uint32_t nextDraftLimit{}; ///< 最近确认的预测额度，按请求代次保存。普通回执也须刷新，抢占后清零。
    };
    bool interrupted{}; ///< 仅在故障分类完成后置位，移交至新组时清除，旧会话始终禁止执行。
    AdmissionTicket::Clock::time_point interruptedAt{}; ///< 进入等待重建的时刻，用于累计可重算请求的等待时长。
    void InterruptRound(const GenerationEvents &events);
    static void ConfirmRetired(RequestLifecycle &request);
    void RestartWaiting(uint64_t order, Waiting &item, AdmissionTicket::Clock::time_point since);
    AdmissionQueue queue; ///< 等待集合的策略与时间索引，不持有请求正文。
    using Requests = std::map<uint64_t, Waiting>;
    Requests waiting; ///< 按副本首次入队号查找唯一请求记录。
    std::map<uint32_t, uint64_t> positions; ///< 通信序号到排队序号的反查索引，取消或准入时移除。
    uint64_t lastOrder{}; ///< 本副本最近一次分配的入队序号，取消或取出后不回退。
    Requests running; ///< 按原顺序持有活动记录和当前申请中的候选。首次申请确认后才允许该请求参与计算。
    bool slotsBlocked{}; ///< 全组预检确认无空槽时暂停准入，现有请求继续执行，首次确认归还后解除。
    std::optional<Requests::node_type> delivery; ///< 同步结束回调借用的唯一终态记录。移交失败时保留至会话退出。
    uint64_t lastAdmission{}; ///< 副本实际准入序号，抢占后重新准入分配新值。
    uint64_t prefillCursor{}; ///< 上次首先获得续算机会的 Prefill 原入队号，下一轮从后继开始。
    /**
     * 控制线程为下一轮保存的续算候选。只持有位置和身份副本，不持有请求对象、真实 Token 或资源。
     * 全部活动请求均有一项，未取得本轮预算的项也参与复核。正式选取或故障时整份失效。
     */
    struct Continuation {
        uint64_t order;      ///< 本副本首次入队序号，用于在重新排序后查找活动记录。
        uint64_t generated;  ///< 预计已接受的输出数。真实步数必须以本轮采样回执为准。
        uint32_t allowance;  ///< 按候选顺序试算的块长上限。零表示未选中，只核对该请求的占用。
        ExecutorCommand cmd; ///< 已绑定 UUID、代次和下一输入起点，零额度项不得提交。
    };
    std::vector<Continuation> nextRound; ///< 只准备一轮。未复核前不能据此发送指令或推进轮转游标。
    uint32_t mtpLimit{}; ///< 本次加载确认的副本候选上限，零沿用普通解码，逐轮缩小不改变此值。
    uint32_t contextLimit{kMaxProcessPositions}; ///< 已加载副本的逻辑上限，独立于单轮预算。借用的兼容组由其后端校验。
    ScheduleCandidate budget{1, 2048}; ///< 启动实测通过的每副本运行名额和单轮 Token 上限。
    std::optional<PrefixOptions> prefix; ///< 加载时确定，未设置时禁止请求持有跨请求快照。
    uint64_t sharedPages{}; ///< 当前逻辑页数超出实际占用的部分，只在确认领取或解除引用后调整。
    std::optional<uint32_t> readyPages; ///< 控制线程在整组批次或归还确认后更新的直接可用页数。清缓存或卸载后撤销。
    std::optional<uint32_t> safePages; ///< 最近完整回执中各卡安全回收后余量最小值，缺少新版证据时为空。
    std::vector<uint32_t> rankSafePages; ///< 与上项同一快照，按卡保留供抢占试算。仅多卡新版回执使用。
    PrefixReferences prefixRefs; ///< 前缀启用时，按卡跟踪本副本活动代次共享的整页，随归还回执移除。
    /** TP=1 的专家组仅在归属卡复用前缀。由调度控制线程维护，清缓存或重建组时丢弃快照。 */
    struct ExpertPrefix {
        PrefixReferences refs; ///< 本卡每个活动代次的完整页来源，编号空间仅含本卡。
        uint64_t shared{}; ///< 本卡多个上下文引用同一页产生的重复占用，确认归还后再扣减。
        std::optional<uint32_t> ready; ///< 本卡最近回执中的空闲栈页数。未启用或未上报时为空。
        std::optional<uint32_t> safe; ///< 同一回执中本卡空闲及可安全淘汰的总页数。
    };
    std::vector<ExpertPrefix> expertPrefixes; ///< 仅 EP 启用设备前缀时按物理 Rank 分开保存，不参与普通 TP 求交。
    /**
     * EP 在提交前限制单行至下一快照边界，避免某卡自行增加一次专家通信。
     * @param start 已确认或试算的输入起点。
     * @param end 本代 Prefill 终点。
     * @param count 调度预算允许的输入长度。
     * @return 分块后的输入长度。非 EP 前缀路径和 Decode 保持原值。
     */
    uint32_t ExpertChunk(uint32_t start, uint32_t end, uint32_t count) const;
    GenerationBackend backend;     ///< 绑定当前进程组的协议和采样方式，请求期间不可切换。
    uint32_t chunkSize;           ///< 每次执行的提示词 Token 数上限，末块按剩余长度缩小。
    std::optional<RequestLifecycle> last; ///< 同步入口在途对象或异常隔离记录，结果或异常就绪且确认归还后立即清除。
    std::exception_ptr cleanupError; ///< 仅在收尾异常时保存。会话同时隔离，不再接受新请求。
    ResidentKVPools pools;         ///< 仅加载成功后建立逐卡上限，卸载成功后失效。计算回执不覆盖。
    PrefillLimits prefill{};      ///< 已确认的分块能力，独立保存，后续控制和计算应答不会覆盖。
    FeatureSet features;                  ///< 仅在加载时写入的组内能力交集，不被后续的计算回执覆盖。
    std::vector<FeatureSet> rankFeatures;  ///< 本次加载的逐卡能力，与进程组顺序一致。
    ExecutorReply confirmed;       ///< 最后一次完整确认，不把通信超时视为已释放。
    bool loaded{};                 ///< 只有加载成功且未卸载时才允许提交。
    bool uncertain{};              ///< 在途或通信异常时不得报告空闲。
    bool receiving{};              ///< 仅在控制线程交接在途事件期间允许新请求登记到等待队列，禁止启动新事务。
    /** 两种入口共用校验和生命周期登记，禁止在通信结果不明时接收新请求。 */
    RequestLifecycle Prepare(const std::vector<uint32_t> &prompt, const GenerationOptions &options,
                             const std::string &uuid, bool enqueue = false) const;
    /** 借用本次输入执行已入队请求，所有路径共用原有取消、采样和归还检查。 */
    GenerationResult Execute(RequestLifecycle request, const std::vector<uint32_t> &prompt,
                             const GenerationOptions &options, bool trace,
                             const std::function<void(uint32_t, const std::vector<float>&)> &observer,
                             const std::function<bool()> &cancelled, int cancelFd, const std::function<void()> &collect);
    /** 根据已确认进度生成本轮计划，只有末块和 Decode 才携带采样步号。 */
    ExecutorCommand Plan(const std::vector<uint32_t> &prompt, uint32_t capacity, bool trace) const;
    /** 完整校验应答后解除在途标记。仅在首批回载已确认取消时返回 false。 */
    bool Run(const ExecutorCommand &cmd, const GenerationInput &input = GenerationInput{},
             const GenerationOptions *options = nullptr);
    void CheckPrediction(const ExecutorCommand &cmd, const ExecutorReply &reply,
                         const GenerationOptions &options) const;
    /** 同一批次的预测扣账记录。仅诊断启用时按请求序号保存本轮余量，发布后立即销毁。 */
    using PredictionCharges = std::vector<std::pair<uint32_t, AdmissionRoom>>;
    PredictionCharges ExpandPredictions(std::vector<ExecutorCommand> &plans, const std::vector<uint64_t> &orders,
                                        GenerationBudget &room, const GenerationEvents &events) const;
    /** 无法确认执行结果时隔离本次所有参与卡，禁止重发和复用。 */
    void Isolate(const RequestKey &key);
    /** 在允许更新空闲量的回执边界核对所有卡的本次证据。 */
    void ObserveReadyPages(const ExecutorReply &reply, uint64_t occupied = 0);
    /** 入队前和重建后复查的静态上限。普通 TP 取交集，EP 允许任一可独立容纳完整历史的卡。 */
    ResidentKVLimit InputLimit() const {
        auto limit = ResidentLimit();
        const auto &pages = pools.Capacities();
        if (backend.expertWorld && !pages.empty()) limit.pages = *std::max_element(pages.begin(), pages.end());
        return limit;
    }

    /** 加载时各卡已核对模型状态容量与所请求的名额一致。两者独立计量，运行请求逐一登记。 */
    GenerationBudget NewBudget() const {
        static const std::vector<uint64_t> noExperts;
        GenerationBudget room{ResidentLimit(), budget.maxBatch, budget.maxBatchedTokens, budget.maxBatch, chunkSize,
                              sharedPages, readyPages, prefill, safePages,
                              backend.expertWorld ? pools.Capacities() : noExperts};
        for (size_t rank = 0; rank < expertPrefixes.size(); ++rank) {
            const auto &local = expertPrefixes[rank];
            room.ExpertRoom(rank, local.ready, local.safe, local.shared);
        }
        return room;
    }
    /** 按实际或预计输入位置排列续算请求，保持 Decode 优先和 Prefill 跨轮轮转。 */
    std::vector<uint64_t> ContinuationOrder(bool projected) const;
    /** 在当前单帧批次提交后，只用私有预算准备续算项，禁止推进真实生命周期或发出指令。 */
    void PrepareNext(const GenerationEvents &events, const std::vector<ExecutorCommand> &current);
    /** 核对候选覆盖的整个运行集合。成员、代次或已确认进度变化时重新排序和规划。 */
    bool MatchesNext() const;
    /** 在已确认的边界选取运行请求和新请求，准入和组批共同更新本轮预算。 */
    std::vector<uint64_t> SelectRound(const GenerationEvents &events, std::vector<ExecutorCommand> &commands,
                                      GenerationBudget &room);
    /** 核对暂停边界与重算所需的完整历史，防止把无法再次准入的请求放回等待队列。 */
    bool CanRebuildHistory(const Waiting &item) const;
    /** 副本内逐卡试算完整名单。没有能继续执行的保留请求时返回空。 */
    std::vector<uint64_t> PreemptionPlan() const;
    /**
     * 按已确认的常驻上限区分临时缺页和无法继续的单请求增长。
     * @param peersSelected 已有其他请求可以推进时，仅检查整个副本都无法容纳的增长。
     *                      全部停滞时，在抢占试算无解后核实各自实际归属池。
     */
    void DiagnoseKVBlockage(bool peersSelected);
    /** 在完整方案中执行第一项，归还确认后重建预算并复核是否还需要抢占。 */
    void PreemptOne(uint64_t order, const GenerationEvents &events);
    /** 只在协调器区分两种停止事件，Worker 仅需知道哪些 Token 后不得续算。 */
    static FinishReason TokenReason(const GenerationOptions &options, uint32_t token);
    static std::vector<uint32_t> GuardTokens(const GenerationOptions &options);
    /** 在每个下发和结果交付边界统一裁决取消、时限和生成结束事件。 */
    static bool Stopped(Waiting &item, const GenerationEvents &events,
                        FinishReason reason = FinishReason::NONE, bool length = false);
    /** 核对本代归还进度。EP 逐条核对物理归属后映射到唯一参与槽，TP 保留逐卡槽位。 */
    void CollectReleases(const GenerationEvents &events, const WorkerReceipt &receipt, Waiting &item);
    /** 在途时交接服务消息、时限和等待保护，事务结果由提交方核实。 */
    void Await(const GenerationEvents &events, const WorkerReceipt &receipt, BatchWindow *window = nullptr,
               Waiting *reclaiming = nullptr);
    /** 提前一轮需复核整批身份、未决范围、各卡占用和副本预算。 */
    bool SubmitNext(const GenerationEvents &events, BatchWindow &window);
    /** 验证整批回执与提交计划一致，不推进请求也不交付 Token。 */
    void CheckRoundProgress(const std::vector<ExecutorCommand> &plans, const std::vector<uint64_t> &orders,
                            const std::vector<ExecutorReply> &replies, bool standalone = false) const;
    /** 核对全部已执行项后依次提交进度和输出，终止项仅排空回执。 */
    void AcceptRound(const GenerationEvents &events, const std::vector<ExecutorCommand> &plans,
                     const std::vector<uint64_t> &orders, const std::vector<ExecutorReply> &replies,
                     bool split, bool ahead, bool ordinary = false, uint64_t excludedPages = 0);
    /** 在控制线程交接安全点处理到期请求，收到服务事件或持有续算窗口时同时复核活动请求取消。 */
    AdmissionTicket::Clock::time_point RefreshDeadlines(const GenerationEvents &events, bool checkActive = false,
                                                        bool awaiting = false);
    /** 结束尚未准入或已抢占归还的请求。等待期间无设备占用，不额外发送归还。 */
    void FinishWaiting(uint64_t order, FinishReason reason, const GenerationEvents *events);
    /** 脱离调度集合，持有原对象直至同步通知完成，禁止重复交付或重新释放资源。 */
    void Deliver(Requests &source, uint64_t order, const GenerationEvents *events);
    /** 按同一套资源条件检查初始化和归还，常驻服务等待期间可处理排队与取消。 */
    ExecutorReply Control(const ExecutorCommand &cmd, const GenerationEvents &events,
                          Waiting *reclaiming = nullptr);
    /** 按已确认的本卡资源登记实际提交的计算范围。 */
    void SubmitRow(Waiting &item, const ExecutorCommand &cmd);
    /**
     * 显式 Token 间隔从首份快照起生效。按页配置允许首份快照只对齐整页。
     * @param restored 本代实际恢复的位置数，零表示未命中。不能用尝试恢复的上限替代。
     */
    void CheckSnapshotInterval(uint32_t restored) const {
        if (prefix && prefix->tokens && restored % prefix->tokens)
            throw std::runtime_error("restored prefix outside snapshot interval");
    }
    /** 校验控制回执后才更新共享页数。交错窗口按控制帧产生时可确认的占用核对余量。 */
    void ConfirmControl(const ExecutorCommand &cmd, const ExecutorReply &reply, const Waiting *reclaiming = nullptr,
                        std::optional<uint64_t> priorPages = std::nullopt);
    /** 确认重新分配和可独立执行的首批，返回空值表示本轮已经提交了该请求的重算首块。 */
    std::optional<ExecutorReply> BeginRound(uint64_t order, const ExecutorCommand &begin, const GenerationEvents &events,
                                            std::vector<ExecutorCommand> &commands, std::vector<uint64_t> &orders,
                                            GenerationBudget &room, const AdmissionRoom &available);
    /** 按请求归还已结束的分配。返回是否已在本次收尾中执行一批独立续算。 */
    bool FinishRound(const GenerationEvents &events, bool allowBatch = false);
    /** 按最近已核实的进度重做本轮预算，追加时交接失败不得修改已提交范围。 */
    bool PlanDuringRelease(uint64_t order, const GenerationEvents &events, BatchWindow *slot,
                           std::vector<uint64_t> &orders, std::vector<ExecutorCommand> &plans);
    /** 归还方的页和槽位全程计入预算。只在前批已核实且通信线程开放交接时追加。 */
    bool ReleaseAndAdvance(uint64_t order, const ExecutorCommand &end, const GenerationEvents &events,
                           bool &released);
    /** 在新代分配转为可用前，核对已交付历史和实际需要重算的尾段。 */
    void ConfirmReentry(const Waiting &item, const ExecutorCommand &begin, uint32_t restored) const;
    /** 统一记录普通生成和连续批处理的已确认进度。 */
    static void TraceCounts(const char *event, const RequestLifecycle &request, const ExecutorCommand &cmd,
                            int64_t token = -1);
    /** 只读转换已经裁决的结束原因。 */
    static const char *ReasonText(FinishReason reason);
};
}

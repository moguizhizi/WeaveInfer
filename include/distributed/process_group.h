#ifndef WEAVEINFER_DISTRIBUTED_PROCESS_GROUP_H
#define WEAVEINFER_DISTRIBUTED_PROCESS_GROUP_H
#include "distributed/pd_native.h"
#include "distributed/batch_window.h"
#include "distributed/release_window.h"
#include "distributed/scheduler_wake.h"
#include "distributed/executor_command.h"
#include "distributed/control_retry.h"

#include <cstdint>
#include <functional>
#include <future>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace weaveinfer {
namespace distributed {

enum class ProcessGroupState { Stopped, Starting, Ready, Failed, Stopping };

/** 协调进程在创建进程组时复制的启动配置，整个组运行期间固定使用同一份。 */
struct ProcessGroupOptions {
    std::string workerPath; ///< 本地 Worker 可执行文件路径。
    // CUDA_VISIBLE_DEVICES 生效后的逻辑设备编号，顺序决定 rank。
    std::vector<int> devices;
    bool controlOnly = false; ///< 仅检查协议，不绑定设备或创建通信组。
    int startupTimeoutMs = 60000; ///< 全组启动超时，毫秒。
    int operationTimeoutMs = 10000; ///< 普通指令超时，毫秒。
    int shutdownTimeoutMs = 3000; ///< 退出确认超时，毫秒。
    int heartbeatIntervalMs = 1000; ///< 两次存活探测的间隔，毫秒。
    // 组内全部 worker 使用相同 Decode Graph 模式；不支持与 controlOnly 组合。
    bool cudaGraph = false;
    bool customAllReduce = false; // 严格要求双卡 P2P；大消息显式走 NCCL。
    bool prefixCache = false; // TP 组或独立 Attention 副本复用 FT 完整页。
    bool batchInvariant = false; // 固定 SM70 专家 GEMM，组生命周期内不可切换。
    uint32_t pageSize = 0, cacheTokens = 0; // 0 沿用默认页长和容量，EP 默认按上下文上限建池。
    bool reportDeviceMemory = false; ///< 启动规划需要逐卡总量时启用 Hello 扩展，不影响旧入口。
    ControlRetryPolicy releaseRetry{}; ///< 普通 EndRequest 的回执重试。保持关闭直至明确传入评估参数。
    ControlRetryPolicy queryRetry{};   ///< 定向只读查询的独立配置，不适用于批次及其他控制命令。
    std::string startupModelType; ///< 允许异步预读的执行器注册键，空值表示等待正式加载。
    std::string startupModelDir;  ///< 与注册键一起传给本组及重建组的本地快照绝对路径。
    bool graphPadding = true; ///< 普通执行器仅可向上补齐到所有卡都确认隔离的规格。关闭后只精确选图。
    bool expertParallel = false; ///< 显式创建 Attention TP=1 的专家组，普通 TP 和独立 DP 副本保持关闭。
    bool expertRoundRobin = false; ///< EP 默认按已分配请求数选择归属卡，同分轮转。显式轮转时忽略负载。
    bool auditSampling = false; ///< 仅显式多卡诊断时由协调器固定。各卡独立采样并在提交结果前核对一致性。
    SamplingBenchmark samplingBenchmark{}; ///< 仅固定输入的稠密 TP 性能对照启用。与逐步诊断互斥，整组同一模式。
    bool reportCompatFeatures = false; ///< 普通 TP 或联合 EP 生成组启动时固定，要求加载回执携带本次模型能力。权重诊断沿用旧帧。
    uint32_t legacyContext = 0; ///< 旧接口模型的单请求上限，零表示由 Worker 解析。统一执行器使用加载帧。
};

/** 协调器核对进程身份后保存的启动快照，仅在当前进程组内有效。 */
struct ProcessWorkerInfo {
    int rank;                    ///< 该 Worker 在当前组内的编号。
    int device;                  ///< Worker 绑定的可见 CUDA 设备编号。
    int pid;                     ///< 当前子进程的本机 PID，重启后重新分配。
    int cudaRuntimeVersion = 0;  ///< 设备绑定后取得的 CUDA Runtime 版本，控制模式为零。
    int ncclVersion = 0;         ///< Worker 使用的 NCCL 版本，控制模式为零。
    std::string deviceName;      ///< CUDA 设备名称或控制模式说明。
    uint64_t deviceTotal{};      ///< 按需上报的单卡总显存字节数，未请求时为零。
};

/**
 * 协调器对故障会话内单个 Worker 的终止及回收记录。
 * 按会话与 Rank 关联，快照不占有子进程或通信句柄，不能据此判定设备资源已可复用。
 */
struct WorkerStopInfo {
    uint64_t session;                 ///< 创建本组时生成的会话号，区别同一副本的重建前后。
    int rank;                         ///< 故障会话内的组员编号。
    int device;                       ///< 创建时指定的可见设备编号，握手未完成时也可用。
    int pid;                          ///< 本次创建的子进程标识，只用于记录，不能据此补发信号。
    std::optional<int> signalError;   ///< 未尝试时为空，零表示通过 pidfd 发出信号，正数为失败的 errno。
    bool reaped;                      ///< 已确认进程退出且不再持有待回收的子进程。
    std::optional<int> waitStatus;    ///< waitpid 原始状态，未回收或外部已回收时为空。
    bool timedOut;                    ///< 曾超过强制回收期限，后续即使回收成功也不得自动重建。
};

/** 兼容加载时单个 Worker 的权重与能力快照。按组内编号返回，卸载后不可用于新模型。 */
struct ProcessModelInfo {
    uint32_t tensorCount = 0; ///< 本卡成功绑定的权重张量数。
    uint64_t deviceBytes = 0; ///< 本卡实际驻留的权重字节数，完整卸载到主机时可能为零。
    uint64_t sourceBytesRead = 0; ///< 本卡本次读取的源权重字节数。
    bool batchInvariant = false; ///< 仅收到专家批次不变性确认后为真。
    std::vector<uint32_t> batchInvariantConfig; ///< 已逐项核对的专家矩阵乘配置，未启用时为空。
    FeatureSet enabled{}; ///< 兼容生成入口的加载能力，独立权重检查不协商。EP 仅在已建本卡采样槽后报告 GPU 采样。
};

/** 最紧张的单层K/V页池；尚未建立页池时两项均为0，不包含可回收前缀页。 */
struct Qwen3KVUsage {
    uint32_t totalPages = 0, freePages = 0;
};

/** 单模型执行证据；dense 请求结束释放图，MoE 图跨请求复用，卸载模型清零。 */
struct Qwen3GraphInfo {
    bool enabled = false, active = false;
    uint64_t captures = 0, replays = 0, warmups = 0, eagerDecodes = 0, workspaceBytes = 0;
};

/** 通信组生命周期的 GPU 执行计数；模型卸载不释放 IPC 或清零。 */
struct ProcessAllReduceInfo {
    bool enabled = false, active = false;
    uint64_t customCalls = 0, ncclCalls = 0, workspaceBytes = 0;
};

/** 模型生命周期的前缀缓存证据；清空索引保留计数，卸载模型全部清零。 */
struct Qwen3PrefixInfo {
    bool enabled = false;
    uint32_t entries = 0;
    uint64_t deviceBytes = 0, lookups = 0, hits = 0, reusedTokens = 0;
    uint64_t lastReusedTokens = 0, lastComputedTokens = 0, evictions = 0, clears = 0;
    // 原生实际有效的前缀目录（v1快照，v2完整页）：(RoPE起点, Prompt Token ID)。不暴露或共享GPU指针。
    std::vector<std::pair<uint32_t, std::vector<uint32_t>>> snapshots;
    uint32_t directoryVersion = 1, pageLen = 0, maxPages = 0;
    uint64_t poolBytes = 0, activePages = 0, cachedPages = 0;
    std::string backend;
};

/** worker 返回的请求及资源状态，物理页和导出引用仍由 worker 持有。 */
struct Qwen3RequestInfo {
    bool active = false;
    uint32_t tokens = 0, capacity = 0, positionBegin = 0;
    uint64_t deviceBytes = 0;
    Qwen3GraphInfo graph;
    ProcessAllReduceInfo allReduce;
    Qwen3PrefixInfo prefix;
    // 兼容原有 EP 监控字段，等于物理页池字节数，不重复计费。
    uint64_t reservedKVBytes = 0;
    uint32_t freePages = 0; // EP 最紧张的单层 K/V 池可用页，含可淘汰前缀。
    uint32_t contextLimit = 0; // EP 单请求实际 Token 上限，未加载时为零。
    uint64_t expertGemmSubmissions = 0; // 主机实际提交数，包含Graph捕获，不冒充回放次数。
};

/** 一轮联合调度的本地操作；Idle 仍参加专家通信，End 在轮次边界释放活动状态。 */
enum class QwenMoeAction : uint32_t { Idle = 0, Begin = 1, Decode = 2, End = 3, Prepared = 4, Hold = 5 };

/** 协调器下发给一个 Attention 副本的本轮动作，专家组的每个成员都收到同一份有序列表。 */
struct QwenMoeStep {
    QwenMoeAction action = QwenMoeAction::Idle; ///< 空闲卡仍参与专家通信，不产生本地输出。
    uint32_t capacity = 0; ///< 首轮分配的最大 KV 位置数，后续轮次为零。
    uint32_t positionBegin = 0; ///< 首轮起始位置，其余动作不修改。
    std::vector<uint32_t> tokenIds; ///< 当前输入，结束及空闲动作必须为空。
    uint64_t transferKey = 0; ///< 仅 P/D 预备动作携带传输键，独立于服务请求身份。
    std::string notifyPath; ///< 预备动作完成时的本机通知地址。
    RequestId uuid{}; ///< 由服务分配，首次计算到收尾均不变。旧帧、空闲和 P/D 路径置零。
    uint32_t sampleStep{}; ///< 本请求从 1 开始的设备采样步，旧帧、P/D 及不生成的动作置零。
    SamplingParameters sampling{}; ///< 仅在设备采样首步发送，后续由本卡独占到 End。
    bool trace{}; ///< 设备采样同时读回未经重复惩罚的分数，诊断时按轮开启。
    bool forced{}; ///< 诊断 Decode 显式给定输入 ID，不读取上一步设备槽。
};

/** 单卡执行回执。协调器核对整轮 UUID、步号和词表后才交付任何请求结果。 */
struct QwenMoeResult {
    uint32_t vocab{}; ///< 设备采样回报本卡完整词表宽度，旧帧由分数数量确定。
    std::optional<uint32_t> token; ///< 仅设备采样的 Begin 和 Decode 持有结果，零也是有效 ID。
    std::vector<float> logits; ///< 完整 FP32 [vocab]，仅诊断、旧帧或 P/D 计算返回。
};

/**
 * 常驻 EP 服务独占的逐卡轮次状态。新会话从空表开始，整轮校验成功才替换上一轮快照。
 * 所有字段均为主机副本，不持有设备资源或页引用，独立 P/D 操作不使用该表。
 */
struct QwenMoeRoundState {
    std::vector<Qwen3RequestInfo> ranks; ///< 按本次进程组的卡号保存最近一次确认的状态，供下一轮核对进度。
    bool inlineReply{}; ///< 真表示全部状态随本轮结果返回。旧协议或超帧时经独立查询确认。
};

/** 仅允许三种非空请求动作携带服务 UUID，旧帧不调用此校验。 */
inline void CheckMoeIdentityField(const QwenMoeStep &step) {
    if ((step.uuid[6] >> 4) != 4 || (step.uuid[8] >> 6) != 2 ||
        (step.action != QwenMoeAction::Begin && step.action != QwenMoeAction::Decode &&
         step.action != QwenMoeAction::End))
        throw std::invalid_argument("invalid MoE request UUID");
}

/**
 * 检查联合轮次的本地动作能否作用于当前请求。协调器和 Worker 均在改变状态前调用。
 * @param active 当前 Attention 槽的请求 UUID，未绑定时全零。
 * @param step 当前卡的单个动作。既有带标识请求不得中途退回无标识帧。
 * @return 成功完成动作后的绑定值。异常时不得更新原槽或交付结果。
 */
inline RequestId NextMoeIdentity(const RequestId &active, const QwenMoeStep &step) {
    if (step.uuid == RequestId{} && active == RequestId{}) return {};
    CheckMoeIdentityField(step);
    if (step.action == QwenMoeAction::Begin && active == RequestId{}) return step.uuid;
    if (step.uuid == active && step.action == QwenMoeAction::Decode) return active;
    if (step.uuid == active && step.action == QwenMoeAction::End) return {};
    throw std::invalid_argument("MoE request UUID does not match active slot");
}

enum class Qwen3LayerStage : uint32_t { Full = 0, Attention = 1, Mlp = 2 };

/** 单个 Attention rank 的单层输入；空 input 表示本轮只参与 EP 通信。 */
struct QwenMoeLayerInput {
    uint32_t positionBegin = 0;
    std::vector<float> hidden;
};

/** 单层实际输出及计算中间量；诊断读回发生在计算完成后，不是性能接口。 */
struct QwenMoeLayerResult {
    std::vector<float> output, routerLogits, routingWeights, routedOutput, sharedOutput;
    std::vector<uint32_t> selectedExperts, expertTokens;
    uint32_t allGatherCalls = 0, reduceScatterCalls = 0;
    bool indexedDecode = false;
};

/**
 * Linux 单机控制面。每个进程组独占一个 Worker 通信线程和一组连接。
 * Ready 表示握手完成，模型是否已加载由加载结果确定。同步调用只等待本次提交的结果。
 */
class ProcessGroup {
public:
    ProcessGroup();
    ~ProcessGroup();
    ProcessGroup(const ProcessGroup&) = delete;
    ProcessGroup &operator=(const ProcessGroup&) = delete;

    /**
     * 启动每卡一个独立进程并建立通信组。
     *
     * 使用 posix_spawn 执行独立 worker，不在继承的 CUDA 上下文中运行代码。
     * 组内全部握手成功后才返回；失败会终止整组并抛出 std::runtime_error。
     * 重启前必须调用 Stop；controlOnly 只检查控制面，不初始化 CUDA/NCCL。
     * @param options 可执行文件、逻辑设备列表及各阶段超时，所有超时必须为正。
     */
    void Start(const ProcessGroupOptions &options);

    /**
     * 验证所有 worker 对同一序号的控制消息作出响应。
     * @return 正常返回表示整组响应成功；超时或协议错误抛异常并终止整组。
     */
    void Ping();

    /**
     * 向本组的通信线程提交一次心跳，不等待其他事务返回。
     * 普通 TP 多卡批次中已回复的卡可先探测，所有卡通过同一序号校验才完成本次心跳。
     * @return 整组应答的完成事件。停止后拒绝新提交，尚未下发的任务通过事件报告取消。
     */
    std::future<void> PingAsync();

    /**
     * 向本副本提交一条公共模型命令并核对所有参与卡的应答。多卡按需查询使用 QueryWorker。
     * @param command 模型或请求操作，按值编码，设备引用留在 Worker 内。
     * @return 本副本确认的进度。协议或设备故障时终止组，禁止重放计算。
     */
    ExecutorReply ExecuteModel(const ExecutorCommand &command);

    /**
     * 提交一条独立持有输入的公共指令。编码失败时不入队。
     * @param command 当前会话的指令，按值交接后不再借用调用线程的数据。
     * @param receipt 可选的本次事务唤醒凭据。事务入队后由通信线程持有到结果就绪。
     * @return 本条指令的应答或错误。放弃读取结果不会撤销已经提交的操作。
     */
    std::future<ExecutorReply> ExecuteModelAsync(ExecutorCommand command,
                                                 std::shared_ptr<WorkerReceipt> receipt = nullptr);

    /**
     * 由本组通信线程向指定 Worker 发送只读查询，其他卡无需回传状态。
     * @param rank 当前副本内的编号，不是 CUDA 可见设备号。
     * @param query 仅接受 QueryState，可指定请求及代次或查询本卡资源。
     * @return 本卡确认的快照。请求不存在或代次不匹配由 RequestQueryError 报告。
     */
    ExecutorReply QueryWorker(size_t rank, const ExecutorCommand &query);

    /**
     * 将初始化、抢占归还或结束操作只提交给请求归属卡。普通查询使用 QueryWorkerAsync。
     * @param rank 指定归属卡，留空时首次准入自动选择，后续操作查已确认的归属。
     * @param receipt 结果或故障就绪后通知调度线程，可为空。
     * @param command 单个请求的控制指令，禁止通过此入口提交前向。
     * @return 归属卡确认的回执。非确定失败时隔离整个通信组。
     */
    std::future<ExecutorReply> ExecuteExpertControlAsync(std::optional<size_t> rank, ExecutorCommand command,
                                                          std::shared_ptr<WorkerReceipt> receipt = nullptr);

    /** 读取本次启动选择的拓扑，构造调度后端时调用一次，不用于逐轮查询。 */
    bool ExpertParallel() const;

    /**
     * 按本代已确认归属分发调度器的混合批次，所有卡完成后按原请求顺序交付。
     * @param plans 公共调度器的实际行，不含空闲卡占位行。
     * @param receipt 可选的完成通知，禁止借用调用者的栈对象。
     * @return 一项输入对应一项输出，缺卡或丢行时整轮失败。
     */
    std::future<std::vector<ExecutorReply>> ExecuteRoutedBatchAsync(std::vector<ExecutorCommand> plans,
                                                                   std::shared_ptr<WorkerReceipt> receipt = nullptr);

    /**
     * 在同一轮对所有卡下发不同本地请求，不向其他卡复制 Token、采样参数或请求资源。
     * @param plans 按连接编号排列的本地批次，空闲卡传空向量。
     * @return 按原卡和原行排列的真实结果，所有空闲卡完成后对应向量仍为空。
     */
    std::future<std::vector<std::vector<ExecutorReply>>> ExecuteExpertBatchAsync(
        std::vector<std::vector<ExecutorCommand>> plans);

    /**
     * 提交一次定向诊断，控制线程可继续处理不依赖查询结果的操作。
     * 普通多卡批次、归还和归还期间的独立计算中，队首查询可在目标卡的相关回执
     * 全部校验后独立收发，无需等待其余卡。在途归还通知不算最终回执。
     * 启用查询补发或使用提前续算窗口时仍按事务顺序执行。
     * @param rank 当前副本内的目标编号，其他卡不参与收发。
     * @param query 按值持有查询范围、请求 UUID 及代次。
     * @param receipt 与本次通信关联的可选通知，结果或异常就绪后发布一次。
     * @return 仅本卡的查询结果。无论是否补发，调用者只观察一次完成。
     */
    std::future<ExecutorReply> QueryWorkerAsync(size_t rank, ExecutorCommand query,
                                                std::shared_ptr<WorkerReceipt> receipt = nullptr);

    /**
     * 显式诊断本组各卡对同一代次的持有情况，复用只读查询，不参与正常推理和回收确认。
     * @param key 待核查的请求 UUID 和非零资源代次。
     * @param receipt 可选的通信事务完成通知。诊断期间可继续处理无关调度。
     * @return 按 Rank 排列的逐卡证据。任一卡无法核实则整次查询异常并隔离，不返回部分结论。
     */
    std::future<std::vector<RequestReference>> QueryRequestReferencesAsync(
        RequestKey key, std::shared_ptr<WorkerReceipt> receipt = nullptr);

    /**
     * 向本副本所有 Worker 提交同一轮有序的公共执行计划。
     * 提交前的单项范围或阶段错误抛出 RequestPlanError，附带原请求键。此时整批均未发送，
     * 调用方可对故障请求收尾并为其他请求重新制定计划。发送后仅单卡普通多项批次允许
     * 通过 rejectedInput 报告已证明未执行的 Prefill 越界、普通 Decode 容量耗尽或独占历史缺失。该行须另行收尾，不得读取 token。
     * 多请求的非有限分数经全组核实后抛出 BatchSamplingFailure，仅能按原代次归还这一批。
     * @param plans 各请求的计算指令，每个 UUID 最多出现一次。
     * @return 按计划顺序核对后的逐请求结果，通信或设备异常时隔离进程组。
     */
    std::vector<ExecutorReply> ExecuteModelBatch(const std::vector<ExecutorCommand> &plans);

    /**
     * 将整轮执行计划作为一个有序事务交给通信线程，入队前检查计划是否合法。
     * @param plans 调用方交付的批次副本，返回后可以立即准备下一轮。
     * @param receipt 可选的本次事务唤醒凭据。异常也触发通知，调用方仍须核对 future。
     * @return 成功时逐行检查 rejectedInput。整批采样失效时 future 抛出 BatchSamplingFailure。
     *         未发送或无法核实完整占用时禁止按已隔离的批次故障处理。
     */
    std::future<std::vector<ExecutorReply>> ExecuteModelBatchAsync(
        std::vector<ExecutorCommand> plans, std::shared_ptr<WorkerReceipt> receipt = nullptr);

    /** 每张卡确认收到归还后即可接收独立计划。整组归还确认与批次结果分别交付。 */
    std::future<void> ExecuteReleaseBatchAsync(ExecutorCommand end, std::vector<ExecutorCommand> plans,
                                                std::shared_ptr<ReleaseBatchWindow> window);

    /** 多卡重新准入时，各卡确认本地分配后即可接收独立请求或重算首块。 */
    std::future<RestoreBatchReply> ExecuteRestoreBatchAsync(
        ExecutorCommand begin, std::vector<ExecutorCommand> plans, std::shared_ptr<WorkerReceipt> receipt);

    /** 交付首轮计划。控制线程可在首轮回执前向窗口追加一次续算。 */
    std::future<BatchWindow::Tail> ExecuteWindowAsync(
        std::vector<ExecutorCommand> plans, std::shared_ptr<BatchWindow> window);

    /**
     * 执行通信自检，经生产 Sum 路径规约 FP32[count]，按 rank 拼接读回。
     *
     * 此接口用于底座验收，不替代模型推理或性能测试；不支持 controlOnly。
     * @param count 元素数 1..131072；默认标量保持 rank+1 的输入。
     * @param salt 固定输入偏移 0..1024，输入为 (rank+1)*(1+(i%257)/8+salt/4)。
     * @return 各 rank 的 count 个求和值；运行失败抛异常并终止整组。
     */
    std::vector<float> CheckAllReduce(uint32_t count = 1, uint32_t salt = 0);

    /**
     * 让各 worker 独立读取本 rank 的普通 TP 权重并以 FP16 驻留 GPU。
     *
     * 只加载权重，不执行前向、不创建 KV。重复加载必须先卸载；任一 worker
     * 失败会终止整组，不能继续使用其他 rank 的部分结果。支持 Qwen3 与 Qwen2 MoE；
     * 默认不设固定 GiB 配额，由各 worker 在读取权重前检查本卡实际空闲显存。
     * @param directory 本机各 worker 可访问的 HF 模型目录，调用时固定为绝对路径。
     * @param maxTensorBytes 单个源分片的 CPU 缓冲上限，必须大于零。
     * @param maxDeviceBytes 每个 rank 的 FP16 权重总字节上限，必须大于零；默认 UINT64_MAX
     *                       表示不另设固定配额，实际显存检查始终生效，不包含 KV 或工作区预算。
     * @param timeoutMs 整组加载截止时间；与短控制消息超时独立。
     * @return 按 rank 排列的权重计数与实际读取字节；失败抛异常。
     */
    std::vector<ProcessModelInfo> LoadQwen3(const std::string &directory,
        uint64_t maxTensorBytes = 1073741824ULL,
        uint64_t maxDeviceBytes = std::numeric_limits<uint64_t>::max(),
        int timeoutMs = 300000);

    /**
     * 加载 Attention TP=1 的 Qwen2 MoE，复用有界读取与 FP16 上传路径。
     * @param directory 本地 HF 目录；非专家权重复制，路由专家按 ID 取模分配。
     * @param maxTensorBytes 单个源张量 CPU 上限。
     * @param maxDeviceBytes 每 rank GPU 权重上限，必须大于零；默认 UINT64_MAX 表示
     *                       不另设固定配额，仍检查本卡空闲显存，不含工作区/KV 预算。
     * @param timeoutMs 整组截止时间；任一失败终止全部 worker。
     * @return 各 rank 的实际张量数和读取/驻留字节；卸载和读回复用现有接口。
     */
    std::vector<ProcessModelInfo> LoadQwenMoe(const std::string &directory,
        uint64_t maxTensorBytes = 1073741824ULL,
        uint64_t maxDeviceBytes = std::numeric_limits<uint64_t>::max(),
        int timeoutMs = 300000);

    /**
     * 联合执行一个无历史 KV 的 MoE Decoder 层，各 rank 可接收不同长度的序列。
     * @param layer 层号。
     * @param hidden 模型隐藏维度；输入为有限 FP32 [T,hidden]，计算转为 FP16。
     * @param stage Full/Attention/Mlp；单阶段仍使用相同正式算子。
     * @param inputs 按 rank 排列的输入；允许空 rank 和整组空闲，T 受位置和消息长度约束。
     * @param timeoutMs 整组截止时间；控制消息总量不超过 1 MiB，失败终止组。
     * @return 各 rank 实际输出、路由和通信证据；本阶段不创建请求 KV 或执行生成。
     */
    std::vector<QwenMoeLayerResult> ForwardQwenMoeLayer(uint32_t layer, uint32_t hidden,
        Qwen3LayerStage stage, const std::vector<QwenMoeLayerInput> &inputs, int timeoutMs = 60000);

    /**
     * 下发完整 MoE 联合轮次，按动作返回设备采样结果或兼容路径分数。
     * @param steps 有序的每卡操作，设备续算仅传步号和请求身份。
     * @param graph 是否整组使用 Decode Graph。
     * @param timeoutMs 整轮截止毫秒数。
     * @param states 常驻生成传入本组的上轮状态，成功后更新。旧调用和 P/D 传空指针，沿用原帧。
     * @return 逐卡核验后的结果，任一确认失败即隔离整组。
     */
    std::vector<QwenMoeResult> RunQwenMoeRound(const std::vector<QwenMoeStep> &steps,
                                              bool graph, int timeoutMs, QwenMoeRoundState *states = nullptr);

    /**
     * 按共同轮次执行完整 MoE 模型，各 Attention rank 独立持有请求及 KV。
     * @param steps 每 rank 一个操作；Begin 可以与其他 rank 的 Decode 混合。
     * @param graph 本轮是否整组使用 Decode Graph；包含 Begin 时必须为 false。
     * @param timeoutMs 包含所有 worker 的整轮截止时间。
     * @return 各 rank 的完整 FP32 词表 logits；Idle/End 返回空数组，失败终止整组。
     */
    std::vector<std::vector<float>> StepQwenMoe(const std::vector<QwenMoeStep> &steps,
        bool graph = false, int timeoutMs = 60000);

    /**
     * 从指定 worker 的真实 GPU 权重读回连续字节，用于加载正确性验收。
     * @param rank 组内 rank。
     * @param tensorIndex 分片计划中的张量序号。
     * @param offset FP16 字节偏移，必须按两个字节对齐。
     * @param bytes 精确读取字节数，必须为正偶数且不超过 1 MiB，不允许越界。
     * @return 小端 FP16 行主序数据；worker 拒绝或通信失败时终止整组并抛异常。
     */
    std::vector<uint8_t> ReadQwen3Weight(int rank, uint32_t tensorIndex, uint64_t offset, uint32_t bytes);

    /**
     * 同步各 worker 的执行 stream 并释放所有模型权重，可重复调用。
     * 不销毁 NCCL 组；完成后允许重新加载。失败终止整组并抛异常。
     */
    void UnloadQwen3();

    /**
     * 执行已加载模型的单个 Decoder 层，返回所有 rank 的实际输出。
     *
     * 单请求完整 causal prefill，无历史 KV；所有 rank 接收相同 hidden states。
     * 内部 FP16 激活、FP32 GEMM 累加及 NCCL SUM，结果转回 FP32 仅用于控制面传输。
     * Full 执行 Attention+残差和 MLP+残差；另外两个阶段复用相同生产算子。
     * @param layer 从零开始的层号。
     * @param tokens 输入 token 数，须在可用位置范围内。
     * @param hidden 隐藏维度，必须匹配模型。
     * @param positionBegin 连续 RoPE 位置起点，最大 1048576，不表示已有 KV。
     * @param stage 执行阶段。
     * @param input 行主序 [tokens, hidden] FP32 输入，必须可表示为有限 FP16。
     * @param timeoutMs 整组计算和读回的截止时间，默认 60 秒。
     * @return 按 rank 排列的 [tokens, hidden] 输出；请求超过 1 MiB 或无效时拒绝。
     *         worker 失败终止整组；不执行采样，不创建或更新 KV。
     */
    std::vector<std::vector<float>> ForwardQwen3Layer(uint32_t layer, uint32_t tokens, uint32_t hidden,
        uint32_t positionBegin, Qwen3LayerStage stage, const std::vector<float> &input, int timeoutMs = 60000);

    /**
     * 执行完整 Qwen3 causal prefill，拼接各 rank 的词表分片得到末 token logits。
     *
     * Embedding、全部 Decoder 层、最终 RMSNorm 和分片 lm_head 均在 worker GPU 执行。
     * 激活保持 FP16，末层投影输出 FP32；不建立 KV cache、不采样、不返回所有 token。
     * @param tokenIds 单请求 token ID，长度非零；每个 ID 必须小于模型词表大小。
     * @param positionBegin 连续位置起点，范围 0..1048576，不表示已有 KV。
     * @param timeoutMs 包括通信与读回的整组截止时间，必须为正。
     * @return 按全局词表顺序排列的有限 FP32 logits；分片不连续或 worker 出错终止整组。
     */
    std::vector<float> PrefillQwen3(const std::vector<uint32_t> &tokenIds,
        uint32_t positionBegin = 0, int timeoutMs = 300000);

    /**
     * 开始唯一活动请求，执行 Prefill 并保留各层 rank-local FP16 K/V。
     *
     * 绑定各 rank 共同命中的完整页，仅计算后缀。至少重算末 Token 以取得 logits。
     * 请求结束调用 EndQwen3Request 解除引用，模型卸载后释放物理页池。
     * 每 rank 的页池独立于临时工作区，任一 worker 失败终止整组。
     * @param tokenIds Prompt ID，长度非零，不能超过 capacity。
     * @param capacity Prompt 加后续输入 token 的总容量，须在可用位置范围内。
     * @param positionBegin RoPE 起点，整个容量的位置必须不超过 1048576。
     * @param timeoutMs 整组截止时间，必须为正。
     * @param cancelFd 借用会话取消通道，仅在本次等待期间监听，-1 表示禁用。
     * @param cancelled 通信线程在通道可读时调用，仅命中当前请求才返回 true，不得重入本组通信。
     * @return Prompt 末 token 的完整 FP32 logits。已转发取消时返回空，仍须调用 End。
     */
    std::vector<float> BeginQwen3Request(const std::vector<uint32_t> &tokenIds,
        uint32_t capacity = kLegacyContext, uint32_t positionBegin = 0, int timeoutMs = 300000,
        int cancelFd = -1, const std::function<bool()> &cancelled = {});

    /**
     * 向唯一活动请求追加一个 token，读取历史 K/V 并返回下一 token 的 logits。
     * @param tokenId 调用者选择的输入 token；本接口不执行采样或 EOS 停止。
     * @param timeoutMs 整组截止时间，必须为正。
     * @return 完整 FP32 词表；无请求、容量不足或非法 ID 会使 worker 拒绝并终止整组。
     */
    std::vector<float> DecodeQwen3(uint32_t tokenId, int timeoutMs = 300000);

    /**
     * 向已确认支持请求身份的 Qwen3 稠密组下发合并首批或单步 Decode。
     * @param plan 含 UUID、代次及本次计算范围的公共执行行。
     * @param previous 首批为空，Decode 传上一步选出的 Token。
     * @param cancelFd 首批回载的取消通知描述符，负值禁用。
     * @param cancelled 仅在首批回载期间使用的取消探针。
     * @return 按 Rank 拼接的完整分数，已确认回载取消时返回空向量。
     */
    std::vector<float> ExecuteQwen3Plan(const ExecutorCommand &plan, std::optional<uint32_t> previous,
                                      int cancelFd, const std::function<bool()> &cancelled);

    /**
     * 普通 TP 的设备采样兼容入口。首批携带参数，续算由各卡读取自己的结果槽。
     * @param plan 协调器已登记的单项计算计划。
     * @param sampling 首批的请求参数，后续不重复发送。
     * @param cancelFd 回载取消通知，负值禁用。
     * @param cancelled 仅首批回载期间使用的取消探针。
     * @return 已核对的整组进度与根卡结果。已确认取消返回空，协议异常隔离整组。
     */
    std::optional<ExecutorReply> SampleCompatPlan(const ExecutorCommand &plan, const SamplingParameters &sampling,
                                                int cancelFd, const std::function<bool()> &cancelled);

    /** 同步释放活动请求的全部 KV，允许重复调用；失败终止整组。 */
    void EndQwen3Request();
    /** 同步收尾并返回按 Rank 排列的已校验状态，供协调器直接生成报告。 */
    std::vector<Qwen3RequestInfo> EndQwen3RequestWithState();
    /** 按公共结束指令核对请求代次、传递已裁决的原因并复用各卡收尾快照。 */
    std::vector<Qwen3RequestInfo> EndQwen3RequestWithState(const ExecutorCommand &end);

    /** 同组调用已授权的 PD 本地存储接口；返回每个 rank 的真实 IPC 描述，失败终止整组。 */
    std::vector<std::vector<PDRegion>> PDStorage(const PDCommand &command);
    /** 在已准备的 KV 位置执行 Prefill，逐层就绪通过独立本地数据报通知服务。 */
    void PDPrefill(const std::vector<uint32_t> &tokens, uint64_t key, const std::string &notifyPath);

    /**
     * 同步清空前缀索引，保留累计计数及活动请求KV；worker失败时终止整组。
     * @param rank -1清理全部rank；其他值只使指定rank的索引失效，适用于dense分页缓存。
     * @param layer -1清理全部层；其他值只使指定层K/V索引失效，保留活动页面引用。
     */
    void ClearQwen3PrefixCache(int rank = -1, int layer = -1);

    /** @return 各 rank 的请求 KV、Graph、规约和分页前缀证据；无活动请求时仅请求 KV 为零。失败终止整组。 */
    std::vector<Qwen3RequestInfo> Qwen3Requests();

    /** 查询各worker的真实页池压力；仅读CPU计数，不同步GPU或枚举前缀目录。 */
    std::vector<Qwen3KVUsage> Qwen3KVUsages();

    /**
     * 拒绝新提交，通知未下发的任务终止，等待当前事务结束后由通信线程关闭并回收 Worker。
     *
     * 正常退出超时后发送 SIGKILL，在限定时间内轮询回收，不无限 waitpid。
     * 可重复调用；退出异常保留在 LastError，未能回收的进程阻止再次 Start。
     * @return 全部进程已回收时正常返回；仍有进程未回收时抛异常。
     */
    void Stop();

    /**
     * 为当前会话登记一个隔离通知，已发布故障时立即通知。正常停止不触发。
     * 隔离后禁止向旧组提交。通知可能早于进程退出，自动重建前仍须调用 StopForRebuild 核实回收。
     * @param receipt 本组控制线程新建的凭据，不能复用其他组的事务或再次登记。
     */
    void WatchFailure(std::shared_ptr<WorkerReceipt> receipt);

    /**
     * 自动重建前关闭旧会话并核实回收。已强制回收超时的会话即使稍后退出也要上报隔离。
     * 下一次 Start 先用独立进程核验原设备 UUID 和新显存读写，之后由正式组重新确认可用容量。
     * @return 全部退出、收齐状态且未发生强制回收超时才返回，任何设备检查失败都会阻止重试。
     */
    void StopForRebuild();

    ProcessGroupState State() const;
    std::string LastError() const;
    std::vector<ProcessWorkerInfo> Workers() const;

    /** 当前会话最后一次强制回收的逐卡快照。正常关闭为空，停止后仍可读，下一次启动时清空。 */
    std::vector<WorkerStopInfo> ForcedStops() const;

private:
    void StopSession(bool rebuilding);
    /** 统一加载事务；模型类型必须由公开入口明确选择，失败终止通信组。 */
    std::vector<ProcessModelInfo> LoadModel(const std::string &directory,
        uint64_t maxTensorBytes, uint64_t maxDeviceBytes, int timeoutMs, bool moe);
    struct Impl;
    std::unique_ptr<Impl> impl; ///< 独占进程组状态，析构前先停止通信线程。
};

} // namespace distributed
} // namespace weaveinfer
#endif

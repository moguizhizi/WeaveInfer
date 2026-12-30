#pragma once
#include "distributed/model_executor.h"
#include "distributed/sampling_parameters.h"

#include <algorithm>
#include <initializer_list>
#include <stdexcept>
#include <utility>

namespace weaveinfer::distributed {

/** 当前普通 TP 控制协议的请求数上限，独立于预热后确定的本卡页池容量。 */
inline constexpr uint32_t kMaxLocalRequests = 16;

/** 每次进程模型加载时固定的本卡前缀规则。缺少此配置表示关闭，空配置表示启用默认规则。 */
struct PrefixOptions {
    uint32_t tokens{}; ///< 优先按 Token 指定间隔，正数必须与实际页长对齐。
    uint32_t pages{};  ///< 兼容按页指定，两个字段不能同时非零。

    /**
     * 将已校验的快照配置转换为本轮调度和设备执行共用的间隔。
     * @param pageSize 每页包含的位置数。
     * @return 快照间隔的 Token 数。按页配置的缺省间隔为 16 页。
     */
    uint32_t Interval(uint32_t pageSize) const {
        return tokens ? tokens : (pages ? pages : 16u) * pageSize;
    }

    /** 校验间隔可由分块接口表示。两字段均为零时使用模型默认值。 */
    bool Valid(uint32_t pageSize) const {
        return pageSize && !(tokens && pages) && tokens <= INT32_MAX && tokens % pageSize == 0 &&
               pages <= INT32_MAX / pageSize;
    }
};

/** 各卡独立按总显存计算引擎上限，默认留出 10%。 */
inline constexpr double kDefaultGpuMemoryUtilization = 0.90;

/** 只接受正比例，比较同时排除非有限值。 */
inline bool ValidGpuMemoryUtilization(double value) {
    return value > 0 && value <= 1;
}

/** 公共模型指令。控制帧内固定使用这些编号，模型专有名称不参与分发。 */
enum class ExecutorOp : uint32_t {
    LoadModel = 1, BeginRequest, ExecuteBatch, EndRequest, QueryState, ClearCache, UnloadModel
};

/** 由通信层核对过的执行失败来源。只关联原指令，不充当成功回执或资源归还证明。 */
struct ExecutorOrigin {
    uint64_t session;   ///< 进程组本次启动的会话号，重建后旧号失效。
    uint64_t sequence;  ///< 原始执行指令序号，异步归还沿用首次提交号。
    uint32_t rank;      ///< 报告错误的连接所属组内编号。
    ExecutorOp op;      ///< 原公共操作类型，不携带模型专属指令。
};

/**
 * 将模型局部失败保留到协调器的异步调用方。复制错误详情，不借用设备对象。
 * 作用域只描述已知影响，通信中断或执行状态不可信时仍需隔离进程组。
 */
class ExecutorFailure : public std::runtime_error {
    /** 保留已有诊断格式供运维查看。调用方通过结构字段决定处置。 */
    static std::string Describe(const ExecutorError &detail, const std::optional<ExecutorOrigin> &origin) {
        const char *scope = "Unknown";
        switch (detail.scope) {
            case ErrorScope::Operation: scope = "Operation"; break;
            case ErrorScope::Request: scope = "Request"; break;
            case ErrorScope::Batch: scope = "Batch"; break;
            case ErrorScope::Worker: scope = "Worker"; break;
            case ErrorScope::Group: scope = "Group"; break;
        }
        std::string text;
        if (origin) text = "rank " + std::to_string(origin->rank) + ": process TP worker: ";
        return text + "executor error " + std::to_string(int(detail.code)) + " scope=" + scope + " " + detail.message;
    }
public:
    const ExecutorError detail;                 ///< 本地执行器确认的错误码、最小范围和可选证据。
    const std::optional<ExecutorOrigin> origin; ///< 本地解包失败时为空，协调器核验错误帧后填入。

    explicit ExecutorFailure(ExecutorError error, std::optional<ExecutorOrigin> source = std::nullopt)
        : std::runtime_error(Describe(error, source)), detail(std::move(error)), origin(source) {}
};

/**
 * 模型加载或卸载在修改本卡状态前被拒绝，原执行器及活动请求仍然有效。
 * 仅全部连接确认操作未开始后才允许协调器继续使用该模型。
 */
class ModelBusy final : public ExecutorFailure {
public:
    const size_t confirmedRanks; ///< 协调器收齐的拒绝数，本地预检时为零。来源保留第一个 Rank 的诊断。

    explicit ModelBusy(std::string reason, std::optional<ExecutorOrigin> source = std::nullopt, size_t ranks = 0)
        : ExecutorFailure({ExecutorCode::BUSY, ErrorScope::Operation, std::move(reason)}, source),
          confirmedRanks(ranks) {}
};

/** 不支持缓存清理，执行器在修改资源前拒绝本次操作。仅全组一致拒绝后可继续使用原组。 */
class CacheClearRejected final : public ExecutorFailure {
public:
    const size_t confirmedRanks; ///< 本卡预检时为零，协调器逐连接校验后写入已确认的卡数。

    explicit CacheClearRejected(std::string reason, std::optional<ExecutorOrigin> source = std::nullopt,
                                size_t ranks = 0)
        : ExecutorFailure({ExecutorCode::UNSUPPORTED, ErrorScope::Operation, std::move(reason)}, source),
          confirmedRanks(ranks) {}
};

/**
 * 首代初始化被预检拒绝，或新代申请私有元数据失败且本次增量已清零。只证明本条指令没有遗留占用，
 * 不代表同名的既有请求已归还。单卡只报告本地拒绝，按卡归还证据由协调器保留。
 */
class BeginRejected final : public std::runtime_error {
public:
    const RequestKey key;           ///< 本次初始化的 UUID 和资源代次，重入必须逐卡匹配当前代。
    const ExecutorCode code;        ///< 初始化失败原因，不能由普通执行异常或超时推断。
    const size_t confirmedRanks;    ///< 协调器核验的连接数，本地拒绝时为零。
    const std::optional<ResourceUsage> usage; ///< 仅私有分配失败携带本次增量的显式零值，预检拒绝不填。
    const std::vector<uint8_t> released; ///< 仅部分成功时按 Rank 保存最终归还凭据，1 为已归还，0 为明确未分配。

    BeginRejected(RequestKey request, ExecutorCode status, const std::string &message, size_t ranks = 0,
                  std::optional<ResourceUsage> residual = std::nullopt,
                  std::vector<uint8_t> rollback = std::vector<uint8_t>())
        : std::runtime_error(message), key(request), code(status), confirmedRanks(ranks), usage(residual),
          released(std::move(rollback)) {}

    /** 申请失败必须逐项证明无遗留资源。预检错误不能捎带占用信息。 */
    static bool Supported(const RequestKey &request, ExecutorCode status, const std::optional<ResourceUsage> &residual) {
        if (!request.generation || request.uuid == RequestId{}) return false;
        if (status == ExecutorCode::RESOURCE_EXHAUSTED)
            return residual && !residual->pages && !residual->slots && !residual->bytes;
        // 重入不能用槽位忙、旧代冲突等预检错误推断当前代没有资源。
        return request.generation == 1 && !residual &&
               (status == ExecutorCode::INVALID_ARGUMENT || status == ExecutorCode::REQUEST_EXISTS ||
                status == ExecutorCode::GENERATION_MISMATCH || status == ExecutorCode::BUSY);
    }

    /** 仅在全组证据通过后判断是否等待已有请求归还槽位。 */
    bool SlotsBusy() const { return code == ExecutorCode::BUSY; }

    /** 只接受本代新申请。部分成功必须既有拒绝卡又有已归还卡，不能将未核实的分配解释为零占用。 */
    bool Confirmed(const RequestKey &request, size_t ranks) const {
        if (!ranks || confirmedRanks != ranks || !(key == request) || !Supported(key, code, usage)) return false;
        if (released.empty()) return true;
        return code == ExecutorCode::RESOURCE_EXHAUSTED && released.size() == ranks &&
               std::all_of(released.begin(), released.end(), [](uint8_t flag) { return flag <= 1; }) &&
               std::find(released.begin(), released.end(), 1) != released.end() &&
               std::find(released.begin(), released.end(), 0) != released.end();
    }
};

/** 提前续算或多 Token 验证的固定停止条件。初始化时传一次，由本代 Worker 保留到归还。 */
struct ContinuationGuard {
    uint64_t deadlineNs{}; ///< 同主机单调时钟的绝对纳秒值，零表示无时限。
    std::vector<uint32_t> eos; ///< 模型 EOS 与请求指定停止 ID 的并集。仅用于阻止续算和截断验证，具体原因由协调器裁决。
};

/** 协调进程的文本命令。公共 TP 帧按操作编码，兼容适配层把首批计划转换成原启动帧。 */
struct ExecutorCommand {
    ExecutorOp op;                      ///< 指令名。
    RequestKey key{};                   ///< 初始化、执行、结束时指定，查询时可选。
    std::string modelDir;               ///< 仅加载时提供本机目录。
    std::string modelType;              ///< 精确注册键。
    std::vector<uint32_t> prompt;       ///< 初始化传输一次，重算时为原提示词及已接受输出，兼容协议合并到首批计划。
    uint32_t capacity{};                ///< 请求逻辑位置上限。
    uint32_t start{};                   ///< 本次执行的请求内起点。
    uint32_t count{};                   ///< 单项批次执行长度。
    Phase phase{Phase::Prefill};        ///< 本次计算阶段。
    uint64_t step{};                    ///< 初始化时为已接受的输出步数。计算时为本段采样步号，零表示不采样。
    bool trace{};                       ///< 只有显式诊断才回传 FP32 分数。
    FinishReason reason{FinishReason::NONE}; ///< 结束时附带不可变原因。
    uint32_t requestSlots{1};             ///< 仅加载时配置本卡活动请求上限，默认保持单请求帧。
    std::optional<ReleasePoint> release{}; ///< 仅 ExecuteBatch 可单独归还本代分配，不携带计算或结束原因。
    bool memoryStats{};                   ///< 仅 QueryState 的本卡资源查询可请求显存统计，默认沿用原帧。
    double gpuMemoryUtilization{kDefaultGpuMemoryUtilization}; ///< 仅加载时传递，每卡总显存中允许引擎使用的比例。
    uint32_t prefillLimit{}; ///< 加载时确定的单请求最大 Prefill 块长，单位 Token。零沿用原帧及执行器默认值。
    std::optional<ContinuationGuard> guard{}; ///< 仅 BeginRequest 可携带，无此字段时禁止提前续算。
    SamplingParameters sampling{}; ///< 本代固定参数，仅 BeginRequest 可设置，后续批次按请求键查找。
    std::optional<PrefixOptions> prefix{}; ///< 仅加载时指定，未设置时沿用原帧。
    uint32_t restoreLimit{}; ///< 初始化时最多可恢复的整页 Token 数，零表示本次不领取。
    uint32_t restorePages{}; ///< 允许领取的原零引用页数，剩余页留给本轮的实际输入。
    uint32_t retryPrefix{}; ///< 仅协调器内部缩短恢复时携带，单位 Token。非零表示撤销本代上次选中的位置。
    uint32_t mtp{}; ///< 本次加载要求的每请求候选上限。零关闭，非零须确认执行器支持，不代表实际验证数。
    uint32_t draftCount{}; ///< 本次 Decode 计划验证的候选数 K，正数时 count 必须为 K+1。与加载上限及最终接受数独立。
    std::vector<uint32_t> expertRestorePages{}; ///< 组批时逐卡预留首块后可领取的零引用页上限。选卡后仅编码本卡额度。
    std::vector<bool> expertEligible{}; ///< 本次完整历史能常驻且首块可调度的候选卡，仅传给协调器通信线程，不写入 Worker 消息。
    uint32_t contextLimit{kLegacyContext}; ///< 仅加载帧传递，按请求计的逻辑位置上限。
    uint32_t cacheTokens{}; ///< 仅加载帧传递，零自动评估本卡页池，非零按页向上取整。

    /**
     * 判断初始化是否涉及前缀页占用变化。重试到零页时仅撤销旧引用，不再查询快照。
     * @return 成功回执可携带本卡最新页容量时为真。拒绝回执不能发布余量。
     */
    bool CanReportRestoreRoom() const {
        return op == ExecutorOp::BeginRequest && (restoreLimit || retryPrefix);
    }
};

/**
 * 协调器按本次加载的整组能力交集检查请求。仅保存判定结果，卸载后不再引用旧模型报告。
 * 旧适配器没有能力报告时仍由原后端验证参数。公共执行器在确认加载时已拒绝空报告。
 */
class SamplingCapability final {
public:
    SamplingCapability() = default;

    /**
     * 从本次模型加载结果提取采样能力，不保留原列表的引用。
     * @param features 已确认的公共能力，任一卡缺少随机采样支持都会从交集中移除。
     */
    explicit SamplingCapability(const FeatureSet &features)
        : unavailable(!features.empty() &&
                      std::find(features.begin(), features.end(), "random_sampling") == features.end()) {}

    /**
     * 在占用排队序号或提交设备指令前拒绝不支持的正温度请求，保留贪心路径。
     * @param temperature 已由请求入口检查取值的采样温度。
     */
    void Require(double temperature) const {
        if (unavailable && temperature > 0)
            throw std::invalid_argument("unsupported model feature: random_sampling");
    }

    /**
     * 检查直接下发和抢占后重新准入的固定参数。后续计算与归还沿用已创建的上下文。
     * @param command 尚未分配通信序号的指令。
     */
    void CheckBegin(const ExecutorCommand &command) const {
        if (command.op == ExecutorOp::BeginRequest) Require(command.sampling.temperature);
    }

private:
    bool unavailable{}; ///< 仅在已确认的报告明确缺少随机采样时置位。
};

/**
 * 检查本代初始化和首个重算分块是否可以在同一条连接上连续下发。
 * @param begin 抢占后重新分配，必须明确从零重算，不能包含任何待协商的恢复范围。
 * @param cmd 同一代的首块，只在覆盖所有历史位置时允许产生下一步新输出。
 * @return 两条指令在身份、输入范围与采样步号上相容。完整帧校验仍由协议层执行。
 */
inline bool IsRecomputeStart(const ExecutorCommand &begin, const ExecutorCommand &cmd) {
    return begin.op == ExecutorOp::BeginRequest && begin.key.generation > 1 && !begin.restoreLimit &&
           !begin.restorePages && !begin.retryPrefix && begin.step < begin.prompt.size() &&
           cmd.op == ExecutorOp::ExecuteBatch && cmd.key == begin.key && !cmd.release && !cmd.trace &&
           cmd.phase == Phase::Prefill && !cmd.start && cmd.count && cmd.count <= begin.prompt.size() &&
           cmd.step == (cmd.count == begin.prompt.size() ? begin.step + 1 : 0);
}

/**
 * 协调进程提交前发现的单请求计划错误。持有值拷贝，脱离原批次后仍能定位故障代次。
 * 仅当整个批次尚未发送且身份唯一时使用。不能据此重试已提交的工作。
 */
struct RequestPlanError final : std::invalid_argument {
    const RequestKey key;  ///< 本次计划中的 UUID 和资源代次，收尾时须与活动请求匹配。
    explicit RequestPlanError(RequestKey request)
        : std::invalid_argument("invalid request computation range or phase"), key(request) {}
};

/**
 * 按需查询未命中。只有 Worker 与执行器一致确认目标不存在或代次不符时才返回。
 * 这项诊断不提供任何资源归还证据，不能用于释放原请求或覆盖当前代次。
 */
struct RequestQueryError final : std::runtime_error {
    const RequestKey key;    ///< 原查询的 UUID 和指定代次。零代次表示只按 UUID 查询。
    const ExecutorCode code; ///< 仅 REQUEST_NOT_FOUND 或 GENERATION_MISMATCH，作用域限于本次操作。

    RequestQueryError(RequestKey requested, ExecutorCode status)
        : std::runtime_error(status == ExecutorCode::REQUEST_NOT_FOUND ?
                             "query request not found" : "query generation mismatch"),
          key(requested), code(status) {}
};

/** 协调器按卡保留的只读查询结论。缺失或损坏的应答直接报错，不产生未命中结论。 */
enum class RequestPresence {
    Held,               ///< 该 UUID 和代次仍持有请求上下文，即使尚未占用 KV 页也算持有。
    Absent,             ///< 本卡活动表和执行器均未找到该 UUID，不等同于已收到归还回执。
    DifferentGeneration ///< 同一 UUID 对应其他代次，本次查询不读取或修改它的进度。
};

/** 按需核查指定请求的本卡引用。值由通信线程复制给调用方，仅描述本次查询时刻。 */
struct RequestReference {
    RequestKey key;           ///< 查询目标的 UUID 和资源代次，始终保留调用方指定的身份。
    size_t rank;              ///< 来源连接在当前组中的编号，独立于响应先后。
    RequestPresence presence; ///< 本卡是否仍持有目标代次，不改变调度器的资源账目。
    uint32_t computed{};      ///< 仅持有时有效，单位为已确认的 Token 数。
    ResourceUsage usage{};    ///< 仅持有时有效，页数包含该请求引用的共享前缀，不能跨请求或跨卡相加。
};

/** GPU Worker 按需返回的本卡只读快照。所有值以字节计，驱动读数含其他进程影响。 */
struct WorkerMemoryStats {
    uint64_t deviceTotal{}; ///< 本次 CUDA 查询取得的设备总量。
    uint64_t deviceFree{};  ///< 同次查询的设备可用量，不代表本实例的预算。
    uint64_t managed{};     ///< 已登记且底层尚未归还的托管分配。
    uint64_t remaining{};   ///< 本卡托管分配上限扣除在用量后的余额，不叠加设备可用量。
    CacheStorage storage;   ///< 模型持有的专用存储，不含驱动及其他分配器的额外保留。

    /** 按独立来源逐项扣除，避免损坏的长度相加溢出。 */
    bool Valid() const {
        if (!deviceTotal || deviceFree > deviceTotal || managed > deviceTotal ||
            remaining > deviceTotal - managed) return false;
        auto left = deviceTotal - managed;
        for (auto bytes : {storage.kvPool, storage.convolution, storage.recurrent}) {
            if (bytes > left) return false;
            left -= bytes;
        }
        return true;
    }
};

/** 已完成前缀恢复的预测验证结果。仅根卡在控制帧中发送实际 Token。 */
struct MtpOutput {
    uint32_t accepted{}; ///< 与主模型连续匹配且交付的候选数。命中停止词时允许没有额外输出。
    std::vector<uint32_t> prefix; ///< 交付顺序中末个 Token 之前的全部 ID。末个 ID 始终由原 token 字段携带。
};

/** 已确认的单卡结果或适配层汇总结果。公共帧核对请求键与步号，旧帧核对会话、指令序号和各卡分片。 */
struct ExecutorReply {
    uint32_t vocab{};             ///< 实际词表大小，旧协议在首次计算前未知，取零。
    uint32_t computed{};          ///< 已确认位置，结束时归零。
    uint32_t token{};             ///< 有采样任务时的全局 ID。普通 TP 汇总只采信组内 Rank 0，零也是合法 ID。
    ResourceUsage usage{};        ///< 本卡占用。普通 TP 批次汇总保留 Rank 0 的值，逻辑页数不跨卡相加。
    std::vector<float> logits;    ///< 主机采样或显式诊断时返回的完整 FP32 词表行。
    std::vector<ShardSlice> weights; ///< 仅加载应答使用，Rank 由连接确定，不传文件路径、权重数据或设备地址。
    std::optional<WorkerMemoryStats> memory{}; ///< 仅显式本卡统计应答携带，不影响请求占用和调度进度。
    uint64_t kvPages{}; ///< 单卡加载时为本卡页数。普通 TP 汇总时为各卡同等需求下的共同上限。旧单卡帧零表示未上报。
    std::vector<ResourceUsage> rankUsage; ///< 协调器聚合多卡控制或计算回执时按编号保存各卡独立占用，不回写控制帧。
    std::vector<uint64_t> rankKVPages; ///< 仅多卡加载汇总时按组内编号保存各卡同规格池上限，交给本副本调度器。

    uint32_t sharedPages{}; ///< 初始化或收尾时与其他活动请求重合的逻辑页数。逐卡核对，不传物理地址。
    std::vector<RequestKey> sharedWith{}; ///< 仅初始化共享时有效。本卡回复一个来源键，汇总后按 Rank 保存。
    uint32_t declinedPrefix{}; ///< 仅单卡初始化应答。已确认失效或已撤销分配的前缀位置，单位 Token。非零时禁止使用本次结果。
    std::optional<uint32_t> readyPages{}; ///< 仅前缀初始化、批末或首次归还确认后更新。本卡可直接使用的页数，组内汇总取最小值。
    std::vector<uint32_t> rankReadyPages{}; ///< 仅在多卡汇总后按 Rank 保存各卡空闲量，供调度器逐卡核对上限。
    std::optional<PrefillLimits> prefill{}; ///< 仅加载回执。单卡声明或整组交集，旧帧缺失时沿用普通文本规则。
    FeatureSet enabled{}; ///< 仅加载时有效。单卡为本次实际可用能力，整组汇总后为所有参与卡的交集。
    std::vector<FeatureSet> rankFeatures{}; ///< 仅协调器按 Rank 保存各卡加载报告，不随本卡二进制帧重复发送。
    std::string rejectedInput{}; ///< 非空表示本行在提交前被独立拒绝，保留错误说明，不含采样及新进度。

    std::optional<uint32_t> safePages{}; ///< 与空闲量同帧，已含立即可用页的安全回收后总量，旧帧为空。
    std::vector<uint32_t> rankSafePages{}; ///< 本副本逐卡安全总量。仅协调器汇总时填入，不能与其他卡相加。

    uint32_t failedSample{}; ///< 零表示无批次采样故障。非零为失败请求在原计划中的一基序号，全批只允许收尾。

    std::optional<MtpOutput> verified{}; ///< 仅验证行携带。computed 已扣除未接受的输入位置。
    uint32_t nextDraftLimit{}; ///< 本代本次交付后可验证的候选上限。跨卡汇总取最小值，零表示尚未就绪。
    std::optional<size_t> expertOwner{}; ///< 协调进程按 EP 初始化、计算或归还的实际连接记录本代归属卡，不写入线协议。
    std::vector<KVPoolReport> rankKVPools{}; ///< 仅加载时有效。单卡帧只有本卡，协调器按卡号汇总。旧帧为空。

    bool missingState{}; ///< 仅拒绝行可置位，表示本代独占历史缺失，保留原占用直至收尾，禁止再提交该代。

    /**
     * 核实验证结果、生成数量和实际保留的主模型前缀相符。停止词由持有请求参数的控制器另行检查。
     * @param cmd 下发的原始验证范围。
     * @param peer 非根卡回执只携带数量，不传递输出 ID。
     * @return 普通行不含验证结果或验证行的长度、词表与占用均合法时为真。
     */
    bool ValidVerification(const ExecutorCommand &cmd, bool peer = false) const {
        if (missingState) return false;
        if (nextDraftLimit && (cmd.op != ExecutorOp::ExecuteBatch || !cmd.step || cmd.release ||
                               failedSample || !rejectedInput.empty())) return false;
        if (!cmd.draftCount) return !verified;
        if (!verified || cmd.op != ExecutorOp::ExecuteBatch || cmd.phase != Phase::Decode || cmd.release ||
            !cmd.start || cmd.step < 2 || cmd.trace || uint64_t(cmd.draftCount) + 1 != cmd.count ||
            uint64_t(cmd.start) + cmd.count > kMaxProcessPositions || computed <= cmd.start || computed > cmd.start + cmd.count ||
            failedSample || !rejectedInput.empty() || !logits.empty() || !vocab ||
            usage.pages != (computed + 127) / 128 || usage.slots != 1)
            return false;
        const uint32_t outputs = computed - cmd.start;
        if (verified->accepted > cmd.draftCount || verified->accepted > outputs ||
            verified->accepted < outputs - 1) return false;
        if (peer) return !token && verified->prefix.empty();
        return token < vocab && verified->prefix.size() == outputs - 1 &&
               std::all_of(verified->prefix.begin(), verified->prefix.end(), [&](auto id) { return id < vocab; });
    }

    /**
     * 核实普通批次采样失败后仅剩前向占用。不得附带可交付结果、缓存共享或加载状态。
     * @param cmd 本项实际执行的计划，故障位置由整批调用者另行核对。
     * @param ranks 当前证据覆盖的参与卡数量，本卡编码前为一。
     * @return 仅在该代已完成本次输入、资源仍由原请求持有时返回真。
     */
    bool ValidFailedSample(const ExecutorCommand &cmd, size_t ranks) const {
        return !nextDraftLimit && !verified && !cmd.draftCount && failedSample && cmd.op == ExecutorOp::ExecuteBatch && !cmd.release && !cmd.trace &&
               cmd.count && uint64_t(cmd.start) + cmd.count == computed && computed <= kMaxProcessPositions &&
               vocab && vocab <= 250000 && usage.slots == 1 && usage.pages == (computed + 127) / 128 &&
               HasUsageFrom(ranks) && !token && logits.empty() && rejectedInput.empty() && !missingState &&
               !sharedPages && sharedWith.empty() && !readyPages && !safePages && rankReadyPages.empty() &&
               rankSafePages.empty() && weights.empty() && !memory && !kvPages && rankKVPages.empty() && rankKVPools.empty() &&
               !prefill && enabled.empty() && rankFeatures.empty();
    }

    /** 本卡的两项容量有序，缺少总量仅用于兼容旧回执。 */
    bool ValidPageRoom() const {
        return (!readyPages || *readyPages <= INT32_MAX / 128) &&
               (!safePages || (readyPages && *readyPages <= *safePages && *safePages <= INT32_MAX / 128));
    }

    /**
     * 核对单项拒绝是否只描述未执行的 Prefill 或普通 Decode 与原有占用。旧页数由收发双方各自核对。
     * @param cmd 本卡已解码或协调器已提交的对应计划。
     * @return 真表示可以作为单卡普通批次的一项拒绝证据，不代表资源已归还。
     */
    bool ValidInputRejection(const ExecutorCommand &cmd) const {
        const bool decode = cmd.phase == Phase::Decode && cmd.start && cmd.step >= 2 && cmd.count == 1;
        if (missingState && (!cmd.start || usage.pages != (uint64_t(cmd.start) + 127) / 128)) return false;
        return !nextDraftLimit && !verified && !cmd.draftCount && cmd.op == ExecutorOp::ExecuteBatch && !cmd.release &&
               (cmd.phase == Phase::Prefill || decode) && !cmd.trace && cmd.count &&
               uint64_t(cmd.start) + cmd.count <= kMaxProcessPositions && computed == cmd.start && vocab && vocab <= 250000 &&
               !token && logits.empty() && usage.slots == 1 && usage.pages <= ContextPages(kMaxProcessPositions) && !declinedPrefix && !sharedPages &&
               sharedWith.empty() && rankUsage.empty() && rankReadyPages.empty() &&
               rankSafePages.empty() && ValidPageRoom() && weights.empty() && !memory && !kvPages &&
               rankKVPages.empty() && rankKVPools.empty() && !prefill && enabled.empty() && rankFeatures.empty() &&
               !failedSample && !rejectedInput.empty() && rejectedInput.size() <= 4096 && rejectedInput.find('\0') == std::string::npos;
    }

    /**
     * 核实普通 TP 执行或控制操作的逐卡资源证据，不适用于加载和按需查询。
     * @param ranks 参与本次操作的 Worker 数，单卡直接检查原有本卡结果。
     * @return 各卡逻辑页、槽位与汇总一致，且完全释放时各卡均无工作区占用。
     */
    bool HasUsageFrom(size_t ranks) const {
        if (declinedPrefix) return false;
        if (ranks == 1) return rankUsage.empty();
        if (!ranks || rankUsage.size() != ranks || rankUsage.front().bytes != usage.bytes) return false;
        for (const auto &local : rankUsage) {
            if (local.pages != usage.pages || local.slots != usage.slots || (!usage.slots && local.bytes))
                return false;
        }
        return true;
    }
};

/**
 * 通信线程已核实所有卡的整批采样失败，仅对原始独立批次生效。
 * 用独立异常让直接调用者无法把空 Token 字段解释为有效 ID 零。收到后须逐项正常归还。
 */
struct BatchSamplingFailure final : std::runtime_error {
    std::vector<ExecutorReply> rows; ///< 按提交顺序持有前向实际占用，不含可继续使用的采样结果。

    explicit BatchSamplingFailure(std::vector<ExecutorReply> evidence)
        : std::runtime_error("nonfinite logits in generation batch"), rows(std::move(evidence)) {}
};

/**
 * 通信线程交给调度器的一次多卡重新准入及首批计算的结果。两帧分别校验，不改变线上消息布局。
 * 初始化（含必要的缩短重试）及独立批次均已确认才发布，失败时由进程组隔离，禁止重放可能已经计算的行。
 */
struct RestoreBatchReply {
    ExecutorReply initialization;       ///< 恢复请求的新代次、位置和资源核对结果，不能替代其他请求的回执。
    std::vector<ExecutorReply> batch;    ///< 原计划顺序下的计算结果。仅从零重算时允许包含新代次的首块。
    bool retried{}; ///< 仅协调进程内部使用。为真时最终恢复在独立批次之后，可能引用该批新发布的前缀。
};
}

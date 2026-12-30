#pragma once

#include "distributed/kv_page_demand.h"
#include "distributed/context_limit.h"
#include "distributed/prefill_limits.h"
#include "distributed/weight_loading.h"

#include <array>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

namespace weaveinfer::distributed {

using RequestId = std::array<uint8_t, 16>;

/** 进度日志与收尾故障使用同一内部 UUID 表示，避免额外分配。 */
inline std::array<char, 33> RequestIdText(const RequestId &uuid) {
    constexpr char hex[] = "0123456789abcdef";
    std::array<char, 33> id{};
    for (size_t i = 0; i < uuid.size(); ++i) {
        id[2 * i] = hex[uuid[i] >> 4];
        id[2 * i + 1] = hex[uuid[i] & 15];
    }
    return id;
}

/**
 * 将进程服务分配的标识还原为协议中的 16 字节，不允许客户端字符串或空值代替。
 * @param input 32 位小写十六进制 UUID v4，不含连字符。
 * @return 校验后的请求标识，格式和版本不符时抛出参数错误。
 */
inline RequestId ParseRequestUuid(std::string_view input) {
    RequestId id{};
    if (input.size() != 32) throw std::invalid_argument("invalid UUID length");
    auto digit = [](char c) {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return 10 + c - 'a';
        throw std::invalid_argument("invalid UUID digit");
    };
    for (size_t i = 0; i < id.size(); ++i) id[i] = uint8_t(16 * digit(input[i*2]) + digit(input[i*2+1]));
    if ((id[6] >> 4) != 4 || (id[8] >> 6) != 2) throw std::invalid_argument("expected UUID v4");
    return id;
}

/** 协调器分配的请求身份。抢占重入保留 UUID，重新分配资源时递增代次。 */
struct RequestKey {
    RequestId uuid{};       ///< 进程后端内部 UUID，与客户端标识和批内行号无关。
    uint64_t generation{};  ///< 本次资源分配代次，零无效。

    /** 比较完整身份，禁止迟到指令命中新分配。 */
    bool operator==(const RequestKey &other) const {
        return uuid == other.uuid && generation == other.generation;
    }
};

/**
 * 判断重新分配后是否只剩最后一次已接受的输出需要作为解码输入。
 * @param key 保留原 UUID 的新代次。首次准入即使仅剩一个输入也走 Prefill。
 * @param accepted 已交付的输出数，不含待采样位置。
 * @param history 原始提示词与已接受输出拼接后的长度。
 * @param restored 初始化时实际恢复的连续位置数，不能传入后来分块重算的进度。
 * @return 已恢复前次前向的全部状态且有真实输出可用时返回 true。
 */
inline bool CanResumeDecode(const RequestKey &key, uint64_t accepted, size_t history, uint32_t restored) {
    return key.generation > 1 && accepted && accepted < history && restored && uint64_t(restored) + 1 == history;
}

/** 生命周期模块选定的结束原因，进入收尾后保持不变。 */
enum class FinishReason : uint32_t { NONE, EOS, STOP, LENGTH, CANCELLED, TIMEOUT, ERROR };
/** 仅对实际提交的计算项指定阶段。 */
enum class Phase : uint32_t { Prefill, Decode };
/** 错误最小影响范围，执行器无法隔离时扩大到整卡或通信组。 */
enum class ErrorScope { Operation, Request, Batch, Worker, Group };
/** 执行器本地错误分类，不依赖错误消息文本。 */
enum class ExecutorCode {
    INVALID_ARGUMENT, UNSUPPORTED, MODEL_NOT_REGISTERED, LOAD_FAILED, NOT_READY,
    REQUEST_EXISTS, REQUEST_NOT_FOUND, GENERATION_MISMATCH, BUSY, RESOURCE_EXHAUSTED,
    RESTORE_FAILED, INVALID_STATE, COMPUTE_FAILED, COLLECTIVE_FAILED, RELEASE_FAILED,
    RESOURCE_UNKNOWN, INTERNAL_ERROR,
    WARMUP_CAPACITY, ///< 预热已经同步，显存读数可信但装不下当前组合。仅用于加载期间的资源核算。
    SLOT_CAPACITY,   ///< 权重、基础页池与单槽可用，额外状态槽或合并采样行无法同时驻留。
    CONTEXT_CAPACITY, ///< 单请求完整历史超出本卡预算。仅自动上下文允许缩短后重新加载。
};

/**
 * 初始化时核对已占用上下文的身份。只读判断，不覆盖活动记录或改变代次。
 * @param active 已持有目标上下文的请求。
 * @param asked 原始初始化指令的请求键。
 * @return 同一分配返回重复初始化，同一 UUID 的其他代次返回代次不符，其他请求占用返回忙。
 */
inline ExecutorCode BeginConflict(const RequestKey &active, const RequestKey &asked) {
    if (active.uuid != asked.uuid) return ExecutorCode::BUSY;
    return active == asked ? ExecutorCode::REQUEST_EXISTS : ExecutorCode::GENERATION_MISMATCH;
}

/** 各池独立统计，容量和占用均以本卡为单位。 */
struct ResourceUsage {
    uint64_t pages{};  ///< 本卡 KV 逻辑页数，不按层重复计数。
    uint64_t slots{};  ///< 卷积历史和递归状态共同占用的请求槽位数。
    uint64_t bytes{};  ///< 单独管理的工作区字节数。
};
using ResourceLimits = ResourceUsage;

/** 操作失败时向 Worker 提供已确认的上下文和诊断信息。 */
struct ExecutorError {
    ExecutorCode code;                       ///< 框架按错误码决定处置。
    ErrorScope scope;                        ///< 最小隔离范围。
    std::string message;                     ///< 诊断信息，不参与控制流。
    std::optional<RequestKey> key{};          ///< 请求相关时指定原代次。
    std::optional<int> nativeCode{};          ///< 设备或通信错误码。
    std::optional<ResourceUsage> usage{};     ///< 已确认的占用，缺失不表示零。
    bool inputRejected{};                     ///< 仅请求级预检置位。INVALID_ARGUMENT 为输入错误，INVALID_STATE 为独占历史缺失，均未提交且持有量不变。
};
/** 无额外负载的成功结果。 */
struct Done {};
template<class T> using Result = std::variant<T, ExecutorError>;

/** 单消费者完成句柄。Worker 事件循环持有，确认设备访问结束或隔离后才能撤销跟踪。 */
template<class T> class Completion {
public:
    using Poll = std::function<std::optional<Result<T>>()>;
    /** 用立即完成的结果构造句柄，结果只能取走一次。 */
    explicit Completion(Result<T> value) : poll([v = std::move(value)]() mutable {
        return std::optional<Result<T>>(std::move(v));
    }) {}
    /** 接收非阻塞检查函数，该函数负责持有设备事件和所需资源。 */
    explicit Completion(Poll pending) : poll(std::move(pending)) {
        if (!poll) throw std::invalid_argument("missing completion probe");
    }
    Completion(const Completion &) = delete;
    Completion &operator=(const Completion &) = delete;
    Completion(Completion &&other) noexcept : poll(std::exchange(other.poll, Poll{})) {}
    /** 返回已完成的结果。未完成时返回空，重复消费属于调用错误。 */
    std::optional<Result<T>> TryTake() {
        if (!poll) throw std::logic_error("completion already consumed");
        auto value = poll();
        if (value) poll = {};
        return value;
    }
private:
    Poll poll;  ///< 仅 Worker 事件循环调用，消费后立即释放捕获的引用。
};

/** 由当前 Worker 指定本卡在组内的角色。 */
struct ParallelConfig {
    int device{};       ///< 进程可见设备号。
    uint32_t rank{};    ///< 通信组内编号。
    uint32_t world{1};  ///< 参与该模型副本的 Rank 数。
};

/** 执行器在单卡预热结束后同步提交的显存观测和布局，不跨进程保存。显存量均以字节计。 */
struct WarmupMemory {
    uint64_t samples{};     ///< 本次预热的设备采样次数，至少包含开始、实际前向和结束。
    uint64_t total{};       ///< 同一绑定设备在采样期间报告的总显存。
    uint64_t minFree{};     ///< 采样点中最小的设备空闲量，可能受同卡其他进程影响。
    uint64_t weights{};     ///< 本次常驻权重，已对共享地址去重。
    uint64_t kv{};          ///< 预热时的基础 KV 池容量，不含后续扩容。
    uint64_t activeState{}; ///< 预热前向已经覆盖的活动请求状态。
    uint64_t states{};      ///< 计划中的全部状态容量，含活动请求和额外槽位。
    uint64_t batchScratch{}; ///< 单请求预热没有覆盖的批次临时工作区上限，按字节额外预留。
    uint32_t vocab{};        ///< 本卡提交给公共采样器的有效词表列数，用于规划逐行复用的空间。
    uint64_t residentScratch{}; ///< 预热前已分配且保留到卸载的工作区字节，独立于待分配量和缓存池。
    uint32_t draftLimit{}; ///< 本执行器实际支持的每请求候选上限，用于公共采样器预留分布行。
};

/** 加载时固定的运行参数。 */
struct RuntimeOptions {
    std::string precision{"float16"};  ///< 权重与激活计算精度。
    uint32_t pageSize{128};            ///< 每个 KV 页的 Token 数。
    bool graph{};                      ///< 是否要求图回放。
    bool prefixCache{};                ///< 是否允许跨请求前缀复用。
    uint64_t modelStorageLimit{UINT64_MAX};   ///< Worker 按本卡启动预算给出的权重及必需缓存字节上限，独立检查器默认不限。
    /// 本地同步加载期间借用，参数为权重、未建状态池和已建 KV 的字节数。返回含已建部分的 KV 总预算。
    /// 不跨进程传递或由执行器保存。独立检查器未提供回调时只建最低保障页数。
    std::function<uint64_t(uint64_t, uint64_t, uint64_t)> kvBudget{};
    uint32_t prefillLimit{}; ///< 当前部署单请求的预热和运行块长上限，单位 Token。零使用执行器默认值。
    /// 仅在本地同步加载期间借用一次。先提交实测值，再询问 KV 预算，独立检查器可省略。
    std::function<void(const WarmupMemory &)> recordWarmup{};
    uint32_t snapshotTokens{}; ///< 前缀快照间隔，非零时必须对齐整页。零保留按页配置的首次快照规则。
    uint32_t snapshotPages{};  ///< 按页间隔，与 Token 方式互斥。均为零时使用模型默认间隔。
    /// 多卡启用前缀时由本地 Worker 提供。模型加载至卸载期间，仅在请求初始化时同步求交集。
    /// 入参是按页排列的主机 0/1 标记和组内固定长度。原地返回，通信失败抛出异常，不跨进程传递。
    std::function<void(uint8_t *, size_t)> intersectPrefixes{};
    bool graphPadding{true}; ///< 进程组是否允许预留图补齐资源。关闭后只捕获精确规格，不另占 KV 页。
    uint32_t mtp{}; ///< 本次加载要求的每请求候选上限。零关闭，非零须确认执行器支持，不代表实际验证数。
    /// 启用 MTP 时提供的默认贪心回调。随机请求逐批覆盖。借用设备端连续 FP32 分数和有效列数，同步返回全局候选 ID。
    /// 只在加载成功后的前向中使用，不跨进程传递，不写请求的真实结果槽，卸载时解除绑定。
    std::function<uint32_t(const float *, uint32_t)> selectDraft{};
    uint32_t contextLimit{kLegacyContext}; ///< 本次加载确认的单请求位置上限，所有参与卡相同。
    uint32_t cacheTokens{}; ///< 本卡 KV 池 Token 预算，零允许按预热余量扩容。
};
using FeatureSet = std::vector<std::string>;
/** 由 Worker 转交的本地加载计划。 */
struct LoadParams {
    std::string modelDir;       ///< 本机可读取的 HF 目录。
    std::string modelType;      ///< 注册键，稠密与 MoE 必须分开。
    ParallelConfig parallel;    ///< 当前设备和组信息。
    ResourceLimits limits;      ///< 本卡资源上限。
    RuntimeOptions options;     ///< 模型实例的固定选项。
    FeatureSet required;        ///< 缺失时拒绝加载的能力。
};
/** 执行器按本卡实际布局上报一种可写状态的需求，供本次加载计算容量，不持有设备内存。 */
struct StatePoolDemand {
    uint64_t perSlot{};    ///< 单请求在本卡全部相关层的常驻字节。无此类状态时为零。
    uint64_t temporary{};  ///< 整个候选批次验证与回滚的额外峰值字节，已经按执行方式汇总。
    uint64_t snapshots{};  ///< 跨请求快照的独立字节预算，仅启用前缀复用时保留。
};

/** 模型加载后向协调器报告的实际布局。 */
struct ModelInfo {
    std::string modelType;   ///< 已绑定的执行器类型。
    std::string layerPlanId; ///< 按层号排列的层计划标识。
    uint32_t vocabSize{};    ///< 全局有效词表长度。
    uint32_t vocabBegin{};   ///< 本分片词表起始位置。
    uint32_t vocabCount{};   ///< 有效列数，不计填充。
    ResourceLimits capacity; ///< 可供本实例使用的额度。
    FeatureSet enabled;      ///< 当前实际启用的能力。
    std::vector<ShardSlice> weights; ///< 加载成功后按目标顺序记录已写入的源区间，仅随加载应答上报。
    uint64_t weightBytes{}; ///< 供本卡启动核算的目标权重字节数。零表示执行器未上报，不随源区间传输。
    StatePoolDemand convolution{}; ///< 本卡卷积历史需求，仅供 Worker 核算，不随加载回执传输。
    StatePoolDemand recurrent{};   ///< 本卡递归状态需求，不可用卷积池余量抵扣。
    PrefillLimits prefill{}; ///< 本次加载的文本分块限制，Worker 随资源上限一起回报。
    uint64_t residentScratch{}; ///< 加载完成时本卡已落实的常驻工作区总字节，含预热前部分，仅供本地预算核对。
    KVPoolReport kvPools{}; ///< 本卡实际全注意力层的 K/V 上限，按逻辑层号排列。空表示仅提供兼容上限。
    uint32_t prefixPositions{}; ///< 多卡前缀位置求交的固定标记数，零表示无需协商。仅在本卡加载时交给 Worker。
};
using TokenBufferRef = std::shared_ptr<const std::vector<uint32_t>>;
using ContextRef = uint64_t;
/** 本卡池内的资源引用，不能跨模型实例解释。 */
struct ResourceRef {
    std::string pool; ///< 所属资源池。
    uint64_t id{};    ///< 分配记录编号，不是地址。
};
/** 申请恢复的上限及其缓存引用。 */
struct RestorePlan {
    uint32_t tokens{};                ///< 期望恢复的完整前缀长度。
    std::vector<ResourceRef> sources;  ///< 关联页和混合快照。
    uint32_t pageBudget{UINT32_MAX};  ///< 允许从零引用转入使用的页数。活动共享页不消耗该额度。
};
/** 初始化时移交输入的只读引用，不触发前向。 */
struct BeginParams {
    RequestKey key;                    ///< 本次分配身份。
    TokenBufferRef input;              ///< 保留至最后一次计算使用完毕。重算时按顺序拼接原提示词和已接受的输出。
    uint32_t positionBegin{};          ///< 绝对位置起点。
    uint32_t capacityTokens{};         ///< 请求逻辑位置上限。
    std::optional<RestorePlan> restore; ///< 未指定时从头计算。
    std::function<bool()> cancelled{}; ///< 仅在本次同步回载中检查取消，不得保存或跨进程传递。
    uint64_t accepted{};               ///< 输入末尾已确认的输出数。重算时据此续接采样步号，不计作已恢复的缓存。
    uint32_t retryPrefix{}; ///< 非零时仅撤销本代尚未使用的该长度快照，沿用原输入与采样进度。单位 Token。
};
/** 本卡恢复结果。确认失效的占位上下文只能重新协商或收尾。 */
struct BeginInfo {
    RequestKey key;             ///< 原初始化身份。
    ContextRef context{};       ///< 执行器内的非零上下文编号。
    uint32_t restoredTokens{};  ///< 真实恢复位置，未命中为零。
    ResourceUsage usage;        ///< 初始占用。
    bool cancelled{};           ///< 回载已一致取消，仍须按该键收尾，禁止继续前向。
    std::string contextPool{};  ///< 本卡上下文所属池。与 context 共同标识本次独占使用权，不跨进程传输。
    uint32_t sharedPages{};    ///< 已由其他活动请求持有的物理页数，每页只计一次。
    RequestKey sharedWith{};   ///< 本卡与该活动代次共用前 sharedPages 个完整页。没有重叠时为空，不传物理页号。
    uint32_t declinedPrefix{}; ///< 非零表示选中后失效或分配不足已回滚，未持页、无有效进度，等待协调器撤销本次恢复。
    std::optional<uint32_t> readyPages{}; ///< 核实前缀恢复后本卡直接可分配的页数，已包含本次回载的物理影响。
    std::optional<uint32_t> safePages{};  ///< 同一时点各池可直接分配与安全回收的总量下限，已含空闲页。
};
/** 有序批次中的一个连续计算区间。 */
struct BatchItem {
    RequestKey key;                      ///< 请求和分配代次。
    ContextRef context{};                ///< 本模型实例内的请求上下文。
    Phase phase{};                       ///< Prefill 或 Decode。
    uint32_t offset{};                    ///< 批内起点。
    uint32_t count{};                     ///< 本次实际计算的 Token 数。
    uint32_t start{};                     ///< 请求内起点。
    std::optional<uint64_t> sampleStep;   ///< 从 1 起的生成步。预测时对应首个待验证输出，普通批次仅末位置采样。
    std::vector<ResourceRef> pageMap{};   ///< 本卡外部页映射，内部管理时为空。
    const float *decodeToken{};           ///< 可选本卡只读 FP32[1] 整数 ID。Worker 保留至前向完成，不跨进程传递。
    std::optional<uint32_t> decodeId{};   ///< 本卡槽内的已接受 ID，来自上次采样或重入历史。前向仍读设备槽。
    uint32_t draftCount{}; ///< 本卡须生成并验证的候选数。正数时 offset 和 count 按主模型验证位置计，仅首个位置来自结果槽。
    bool prepareDraft{}; ///< Worker 在有停止条件的代次中允许维护预测历史，包含尚无采样的 Prefill 段。
    /// 仅本轮随机预测使用。按候选次序借用本卡 FP32 词表分片，返回组内一致的 ID，不跨进程传递。
    std::function<uint32_t(const float *, uint32_t)> sampleDraft{};

    /**
     * 在本卡提交前检查 Prefill 分块和采样位置，避免无效行写入缓存或占用分数行。
     * 调用方先核对请求、代次、起点、阶段和已有采样步序号，另行决定是否可以独立拒绝。
     * @param length 本代输入总长度，包含重新准入时需要重算的历史 Token。
     * @param limit 该执行器的单块 Token 上限。额外的对齐约束由执行器检查。
     * @return 合法时为空指针，失败时返回生命周期覆盖整个进程的诊断字面量。
     */
    const char *PrefillInputError(uint64_t length, uint32_t limit) const {
        const uint64_t end = uint64_t(start) + count;
        if (!count || count > limit || end > length) return "invalid prefill input range";
        if (sampleStep.has_value() != (end == length)) return "invalid prefill sampling boundary";
        return nullptr;
    }
};
/** 只在 Worker 内传递的设备内存及其等待依赖。 */
struct DeviceBuffer {
    std::shared_ptr<const void> data; ///< 持有底层存储，直到所有消费者完成。
    uint64_t bytes{};                 ///< 有效字节长度。
    std::function<void()> wait;       ///< 读取前建立依赖，已就绪时可省略。
};
/** 正式抢占时的已确认边界。重算途中已接受的输出可能多于本代已处理的输入。 */
struct ReleasePoint {
    uint32_t computed{}; ///< 当前代已确认的连续输入长度，不计下一步待送入的 Token。
    uint64_t accepted{}; ///< 请求所有代次累计接受的采样步数，重算历史不递增。

    /** 同一代的重复回收只接受相同的进度。 */
    bool operator==(const ReleasePoint &other) const {
        return computed == other.computed && accepted == other.accepted;
    }
};
/** 调度器已保留历史后，Worker 仅归还指定的一次分配，不结束逻辑请求。 */
struct AllocationRelease {
    RequestKey key;     ///< 本次抢占涉及的 UUID 和分配代次。
    ReleasePoint point; ///< 执行器释放前必须核对的进度副本。
};
/** 有序执行计划。显式设备输入为空时由执行器从本卡请求记录组装。 */
struct BatchInput {
    std::vector<BatchItem> items; ///< 覆盖批内所有输入位置。
    TokenBufferRef localTokens{}; ///< 本卡上一步采样 ID，按批内 Decode 项顺序紧凑排列，Prefill 不占位。
    DeviceBuffer tokens{};        ///< 可选 uint32[T]。
    DeviceBuffer positions{};     ///< 对应的 uint32[T]。
    std::optional<uint32_t> uncachedPosition{}; ///< 仅无状态诊断填写 RoPE 起点，不得读写活动请求 KV。
    std::optional<AllocationRelease> release{}; ///< 独立的抢占释放计划，与计算项和输入缓冲互斥。
    bool allowInputRejection{};  ///< Worker 仅授权无提前续算的普通单卡多请求批次隔离输入预检错误。
    uint32_t graphRows{}; ///< 零为 Eager。普通图可补齐尾行，验证图须等于真实请求数且各项 count 相同。
    uint32_t expertRows{}; ///< EP 本轮每卡通信行数上限。空卡也使用相同正值，实际请求只取 items。非 EP 和回收均为零。
    bool deviceScoresOnly{}; ///< 兼容执行器将分数仅交给本卡公共 GPU 采样，诊断回读由采样端按需执行。
};
/** 将采样行映射到请求的某次生成。 */
struct SampleRow {
    RequestKey key;  ///< 原分配身份。
    uint64_t step;   ///< 从 1 开始的生成步。
};
/** 本卡 FP32 分数矩阵，按行存储，有效列从 0 开始。 */
struct LogitsView {
    DeviceBuffer buffer;         ///< 分数引用及设备依赖。
    uint32_t stride{};           ///< 一行物理跨度，以 float 计。
    uint32_t vocabBegin{};       ///< 全局起始 ID。
    uint32_t vocabCount{};       ///< 本地有效列数。
    std::vector<SampleRow> rows; ///< 逐行身份与生成步。
    std::vector<float> hostCopy{}; ///< 旧协议需要回传分数时保留已校验的同布局副本，设备采样路径留空。
};
/**
 * 模型执行器在验证前向结束时交给本卡 Worker 的临时状态。只在当前批次的完成阶段有效。
 * 预测历史和快照的实际布局由模型持有，异常时禁止再次使用该上下文。
 */
struct MtpVerification {
    std::vector<uint32_t> candidates; ///< 与验证输入顺序一致的 K 个候选 ID，不含上轮已交付的 X。
    /// 采样确认后调用一次。按请求内绝对长度提交所有缓存，返回实际保留的总占用，失败抛异常。
    std::function<ResourceUsage(uint32_t)> retain;
};

/** 仅在前向结束时报告的计算进度，采样进度另计。 */
struct ItemProgress {
    uint32_t start{};                  ///< 请求内起点。
    uint32_t count{};                  ///< 完成的位置数。
    ResourceUsage allocated;           ///< 新增资源。
    ResourceUsage released;            ///< 已归还资源。
    std::optional<uint32_t> logitsRow; ///< 本项首个采样行，验证批次连续占用 K+1 行。
    std::optional<MtpVerification> verification{}; ///< 仅本轮预测验证提供，普通行不得附带。
    uint32_t nextDraftLimit{}; ///< 本代本次确认后已对齐的预测资源上限。对所有可能保留位置均须成立，零表示不可预测。
};
/** 本卡实际完成的归还与解除引用。 */
struct ReleaseInfo {
    RequestKey key;                     ///< 已完成的代次。
    std::vector<ResourceRef> returned;   ///< 已归还的独占资源。
    std::vector<ResourceRef> detached;   ///< 已解除的共享引用。
    uint32_t sharedPages{};              ///< 本代解除后仍由其他活动请求引用的 KV 页数，不可计为新可用页。
    std::optional<uint32_t> readyPages{}; ///< 本次归还确认后本卡可直接领取的 KV 页数。历史回执不得刷新调度预算。
    std::optional<uint32_t> safePages{};  ///< 同一时点各池可直接分配与安全回收的总量下限，已含空闲页。

    /**
     * 按本实例内的资源池和分配编号核实单次回执。同一记录只能归还或解引用一次。
     * @return 没有使用权、缺少池名或任一记录重复时返回 false。编号由各池自行解释。
     */
    bool DistinctResources() const {
        if (returned.empty() && detached.empty()) return false;
        if (returned.size() == 1 && detached.empty()) return !returned.front().pool.empty();

        std::set<std::pair<std::string_view, uint64_t>> seen;
        for (const auto *list : {&returned, &detached})
            for (const auto &ref : *list)
                if (ref.pool.empty() || !seen.emplace(ref.pool, ref.id).second) return false;
        return true;
    }
};
/** 原任务顺序下的结果，允许独立报告单项故障。 */
struct BatchReport {
    std::vector<std::pair<RequestKey, Result<ItemProgress>>> items; ///< 逐项已确认进度。
    std::optional<ReleaseInfo> release{}; ///< 仅独立释放计划返回，成功后才可撤销本卡上下文引用。
    std::optional<uint32_t> readyPages{}; ///< 普通批次完成后的本卡直接可用页数。未上报与没有空闲页分开表示。
    std::optional<uint32_t> safePages{};  ///< 同一时点各池可直接分配与安全回收的总量下限，已含空闲页。
    /// 仅有页池统计且包含验证行时提供。所有请求提交有效前缀后重新读取本卡可用页和安全总量。
    std::function<std::pair<uint32_t, uint32_t>()> retainedRoom{};
};
/** 提交成功仍需跟踪设备完成结果。 */
struct BatchSubmission {
    std::optional<LogitsView> logits;   ///< 无采样任务时留空。
    Completion<BatchReport> completion; ///< 末次访问完成前保留。
};
/** 仅对已经进入收尾的请求调用。 */
struct EndParams {
    RequestKey key;       ///< 待释放分配。
    FinishReason reason;  ///< 已确定的结束原因。
};
/** 明确指定查询范围，避免正常执行隐式查询全组。 */
enum class QueryScope {
    Model,     ///< 模型实例的加载状态。
    Request,   ///< 本卡活动请求，可指定代次。
    Resources, ///< 本卡资源占用和可选的存储统计。
    Release    ///< 本次加载期间已核实的普通归还，UUID 与资源代次均必填。
};
/** 指定本卡只读查询目标。 */
struct StateQuery {
    QueryScope scope;                    ///< 查询对象。
    std::optional<RequestId> uuid{};      ///< 查活动请求或归还记录时必填。
    std::optional<uint64_t> generation{}; ///< 查归还时必须指定非零代次，禁止以新代确认旧代。
    bool cacheStorage{};                 ///< 仅查询本卡资源时按需统计缓存存储，不在前向过程中采集。
};
/** 当前执行器独立持有的设备存储字节数。池容量不随槽位借还变化，不包含公共管理器已登记的分配。 */
struct CacheStorage {
    uint64_t kvPool{};    ///< 所有本地物理 K/V 页池的底层容量，含池内空闲页。
    uint64_t convolution{}; ///< 当前持有的卷积历史存储。
    uint64_t recurrent{};   ///< 当前持有的递归矩阵存储。
};
/** 只读的已完成位置，禁止据此覆盖协调器状态。 */
struct RequestProgress {
    RequestKey key;     ///< 实际持有的分配。
    uint32_t tokens{};  ///< 已计算的 Token 数。
};
/** 查询返回的模型及其本卡占用。 */
struct StateSnapshot {
    bool loaded{};                           ///< 实例是否已就绪。
    std::optional<RequestProgress> request;   ///< 指定请求的进度。
    std::optional<ResourceUsage> usage;       ///< 所查询的占用。
    std::optional<CacheStorage> storage{};    ///< 仅显式查询时返回，未采集和零占用分别表示。
    std::optional<ReleaseInfo> released{};    ///< 仅核实指定普通归还时携带原回执副本，不表示当前页池余量。
};
/** 明确选择整库。 */
struct AllPrefixes {};
/** 仅清除本卡指定层的前缀索引，不能扩大为整库清理。 */
struct LayerPrefixes {
    uint32_t layer; ///< 从零开始的模型层号，超出实际层数必须报错。
};
/** 只对指定命名空间和前缀清理。 */
struct PrefixRange {
    std::string name;     ///< 前缀命名空间。
    TokenBufferRef input; ///< 目标 Token 前缀。
};
/** 关联的 KV 与模型快照同时失效。 */
enum class CacheKind { Prefix };
/** 显式清理范围，缺少选择时不允许扩大为全部。 */
struct ClearParams {
    CacheKind kind;                               ///< 要清理的缓存类型。
    std::variant<PrefixRange, AllPrefixes, LayerPrefixes> scope; ///< 默认空范围无效。
};
/** 本卡清理的实际结果。 */
struct ClearInfo {
    uint64_t invalidatedEntries{}; ///< 已失效条目。
    uint64_t reclaimedPages{};     ///< 已回收页。
    uint64_t protectedPages{};     ///< 尚被引用的页。
};

/** 每个 GPU Worker 独占一个模型执行器，管理本卡权重、上下文及前向计算。 */
class IModelExecutor {
public:
    virtual ~IModelExecutor() = default;
    virtual Result<ModelInfo> LoadModel(const LoadParams &params) = 0;
    virtual Completion<BeginInfo> BeginRequest(BeginParams params) = 0;
    virtual Result<BatchSubmission> ExecuteBatch(BatchInput input) = 0;
    virtual Completion<ReleaseInfo> EndRequest(EndParams params) = 0;
    virtual Result<StateSnapshot> QueryState(const StateQuery &query) const = 0;
    virtual Result<ClearInfo> ClearCache(const ClearParams &params) = 0;
    virtual Result<Done> UnloadModel() = 0;
};

/** Worker 启动时显式注册，构造器不加载权重。 */
class ExecutorRegistry {
public:
    using Factory = std::function<std::unique_ptr<IModelExecutor>()>;
    /** 拒绝重复或无效注册，保留原有工厂。 */
    void Register(std::string type, Factory create) {
        if (type.empty() || !create || !factories.emplace(std::move(type), std::move(create)).second)
            throw std::invalid_argument("invalid or duplicate executor registration");
    }
    /** 按精确类型选择，未注册时不尝试其他架构。 */
    Result<std::unique_ptr<IModelExecutor>> Create(const std::string &type) const {
        auto it = factories.find(type);
        if (it == factories.end())
            return ExecutorError{ExecutorCode::MODEL_NOT_REGISTERED, ErrorScope::Operation, type};
        auto instance = it->second();
        if (!instance)
            return ExecutorError{ExecutorCode::INTERNAL_ERROR, ErrorScope::Worker, "empty executor"};
        return Result<std::unique_ptr<IModelExecutor>>(std::move(instance));
    }
private:
    std::map<std::string, Factory> factories; ///< 注册结束后只读，每次加载创建新实例。
};

} // namespace weaveinfer::distributed

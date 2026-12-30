#include "continuation_trace.h"
#include "process_protocol.h"
#include "distributed/mtp.h"
#include "hicache.h"
#include "distributed/process_generation.h"
#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <limits>
#include <sys/random.h>

namespace weaveinfer::distributed {

/** 将收尾时锁定的原因转换为服务诊断值，禁止将未裁决的状态报告为已结束。 */
const char *ProcessGeneration::ReasonText(FinishReason reason) {
    switch (reason) {
        case FinishReason::EOS: return "eos";
        case FinishReason::STOP: return "stop";
        case FinishReason::LENGTH: return "length";
        case FinishReason::CANCELLED: return "cancelled";
        case FinishReason::TIMEOUT: return "timeout";
        case FinishReason::ERROR: return "error";
        case FinishReason::NONE: break;
    }
    throw std::logic_error("missing generation finish reason");
}

/** 当前进程启动时固定诊断开关，不在每轮调度中反复读取环境。 */
static bool TraceGenerationProgress() {
    static const bool enabled = [] {
        const auto *value = std::getenv("WEAVEINFER_GENERATION_PROGRESS_TRACE");
        return value && value[0] == '1' && !value[1];
    }();
    return enabled;
}

/**
 * 抢占后按实际恢复回执确认新代计算边界，保留已接受的输出历史。
 *
 * 与独立批次合并的初始化可能已经提交首块，因此只核对不可变的历史和尾段，
 * 不以计划计数代替已恢复位置。异常时不将新代分配交给下一轮。
 * @param item 仍由调度线程持有的原请求及已交付的结果。
 * @param begin 本代初始化指令，包含原输入及已确认输出。
 * @param restored 经各卡确认的共同恢复位置，单位 Token。
 */
void ProcessGeneration::ConfirmReentry(const Waiting &item, const ExecutorCommand &begin, uint32_t restored) const {
    const auto &request = item.request;
    const auto end = request.PrefillEnd();
    if (!(begin.key == request.Key()) || begin.step != request.Counts().generated ||
        begin.step != item.result.tokenIds.size() || begin.prompt.size() != end ||
        restored > end || end - restored < prefill.tailMinimum ||
        (begin.step && begin.prompt.back() != item.result.tokenIds.back()))
        throw std::runtime_error("invalid generation reentry boundary");

    if (!TraceGenerationProgress()) return;
    const auto id = RequestIdText(begin.key.uuid);
    std::fprintf(stderr, "WEAVEINFER_GENERATION_REENTRY %s %llu %u %llu %u %u %u %u\n",
                 id.data(), static_cast<unsigned long long>(begin.key.generation), end,
                 static_cast<unsigned long long>(begin.step), begin.restoreLimit, begin.restorePages,
                 restored, end - restored);
}

/**
 * 仅在显式诊断时记录协调器的三个计数边界，不增加 Worker 通信。
 * @param event 提交、汇总前向完成或有效采样事件。
 * @param request 当前请求，快照取自生命周期记录。
 * @param cmd 该事件所属的输入区间与采样步号。
 * @param token 仅采样事件记录输出 ID，其他事件为 -1。
 */
void ProcessGeneration::TraceCounts(const char *event, const RequestLifecycle &request, const ExecutorCommand &cmd,
                                    int64_t token) {
    if (!TraceGenerationProgress()) return;

    const auto &key = request.Key();
    const auto id = RequestIdText(key.uuid);
    const auto counts = request.Counts();
    std::fprintf(stderr, "WEAVEINFER_GENERATION_PROGRESS %s %llu %s %s %u %u %llu %u %u %llu %lld\n",
                 id.data(), static_cast<unsigned long long>(key.generation), event,
                 cmd.phase == Phase::Prefill ? "prefill" : "decode", cmd.start, cmd.count,
                 static_cast<unsigned long long>(token >= 0 ? counts.generated : cmd.step), counts.planned, counts.computed,
                 static_cast<unsigned long long>(counts.generated), static_cast<long long>(token));
}

namespace {
/** 还原可信入口生成的 UUID v4。独立命令行直接从系统随机源生成。 */
RequestId RequestUuid(const std::string &input) {
    RequestId id{};
    if (input.empty()) {
        size_t n = 0;
        while (n < id.size()) {
            auto got = getrandom(id.data() + n, id.size() - n, 0);
            if (got < 0 && errno == EINTR) continue;
            if (got <= 0) throw std::runtime_error("request UUID unavailable");
            n += size_t(got);
        }
        id[6] = (id[6] & 15) | 64;
        id[8] = (id[8] & 63) | 128;
        return id;
    }
    return ParseRequestUuid(input);
}

/** 公共二进制协议由 Worker 执行 GPU 采样，使用创建时的组规模核对每次回执。 */
GenerationBackend WorkerBackend(ProcessGroup &group) {
    GenerationBackend backend;
    backend.ranks = group.Workers().size();
    // 当前公共协议固定 128 个位置一页，加载时已逐层核对 K、V 页池的共同上限。
    backend.residentPageTokens = 128;
    if (group.ExpertParallel()) {
        // 请求状态只在本地 Attention 卡上占一份，模型加载及每轮专家通信仍覆盖全组。
        backend.expertWorld = backend.ranks;
        backend.ranks = 1;
        backend.submit = [&group](const ExecutorCommand &cmd, const GenerationInput &) {
            if (cmd.op == ExecutorOp::LoadModel || cmd.op == ExecutorOp::UnloadModel ||
                cmd.op == ExecutorOp::ClearCache)
                return group.ExecuteModel(cmd);
            if (cmd.op == ExecutorOp::ExecuteBatch && !cmd.release) {
                auto rows = group.ExecuteRoutedBatchAsync({cmd}).get();
                return std::move(rows.at(0));
            }
            return group.ExecuteExpertControlAsync(std::nullopt, cmd).get();
        };
        backend.batch = [&group](const auto &plans) {
            return group.ExecuteRoutedBatchAsync(plans).get();
        };
        backend.batchAsync = [&group](const auto &plans, auto receipt) {
            return group.ExecuteRoutedBatchAsync(plans, std::move(receipt));
        };
        backend.releaseAsync = [&group](const auto &cmd, auto receipt) {
            return group.ExecuteExpertControlAsync(std::nullopt, cmd, std::move(receipt));
        };
        backend.beginAsync = backend.releaseAsync;
    } else {
        backend.submit = [&group](const ExecutorCommand &cmd, const GenerationInput &) {
            return group.ExecuteModel(cmd);
        };
        backend.batch = [&group](const std::vector<ExecutorCommand> &plans) {
            return group.ExecuteModelBatch(plans);
        };
        backend.batchAsync = [&group](const auto &plans, auto receipt) {
            return group.ExecuteModelBatchAsync(plans, std::move(receipt));
        };
        backend.windowAsync = [&group](const auto &plans, auto window) {
            return group.ExecuteWindowAsync(plans, std::move(window));
        };
        backend.releaseAsync = [&group](const auto &cmd, auto receipt) {
            return group.ExecuteModelAsync(cmd, std::move(receipt));
        };
        backend.beginAsync = backend.releaseAsync;
        backend.releaseBatchAsync = [&group](const auto &end, const auto &plans, auto window) {
            return group.ExecuteReleaseBatchAsync(end, plans, std::move(window));
        };
        if (backend.ranks > 1) {
            backend.restoreBatchAsync = [&group](const auto &begin, const auto &plans, auto receipt) {
                return group.ExecuteRestoreBatchAsync(begin, plans, std::move(receipt));
            };
        }
    }
    backend.validate = [](const std::vector<uint32_t> &prompt, const GenerationOptions &options, uint32_t vocab) {
        if (!ValidSamplingParameters(options))
            throw std::invalid_argument("invalid GPU sampling parameters");
        if (prompt.empty() || prompt.size() > kMaxProcessPositions || !options.maxNewTokens ||
            prompt.size() + uint64_t(options.maxNewTokens) - 1 > kMaxProcessPositions)
            throw std::invalid_argument("invalid request length");
        auto outside = [vocab](uint32_t id) { return id >= vocab; };
        if (std::any_of(prompt.begin(), prompt.end(), outside) ||
            std::any_of(options.eosTokenIds.begin(), options.eosTokenIds.end(), outside) ||
            std::any_of(options.stopTokenIds.begin(), options.stopTokenIds.end(), outside))
            throw std::invalid_argument("token outside vocabulary");
    };
    return backend;
}
}

ProcessGeneration::ProcessGeneration(ProcessGroup &group, const std::string &directory,
                                     const std::string &type, uint32_t chunkSize, double utilization,
                                     ScheduleCandidate schedule, AdmissionPolicy policy, std::optional<PrefixOptions> cache,
                                     uint32_t mtp, uint32_t context, uint32_t cacheTokens)
    : ProcessGeneration(WorkerBackend(group), directory, type, chunkSize, utilization, schedule, policy, cache, mtp, context, cacheTokens) {}

ProcessGeneration::ProcessGeneration(GenerationBackend transport)
    : backend(std::move(transport)), chunkSize(kMaxProcessPositions), loaded(true) {
    if (!backend.ranks || !backend.submit || !backend.validate)
        throw std::invalid_argument("incomplete generation backend");
}

ProcessGeneration::ProcessGeneration(GenerationBackend transport, const std::string &directory,
                                     const std::string &type, uint32_t chunk, double utilization,
                                     ScheduleCandidate schedule, AdmissionPolicy policy, std::optional<PrefixOptions> cache,
                                     uint32_t mtp, uint32_t context, uint32_t cacheTokens)
    : ProcessGeneration(std::move(transport)) {
    if (!chunk) throw std::invalid_argument("prefill chunk size must be positive");
    if (!ValidGpuMemoryUtilization(utilization)) throw std::invalid_argument("invalid GPU memory utilization");
    if (!schedule.maxBatch || schedule.maxBatch > kMaxLocalRequests ||
        schedule.maxBatch > schedule.maxBatchedTokens ||
        (backend.windowAsync && (backend.fusedPrefill || backend.sample || !backend.batchAsync)) ||
        (schedule.maxBatch > 1 && (!backend.batch || backend.fusedPrefill || backend.sample)))
        throw std::invalid_argument("invalid generation batch capacity");
    if (cache && (backend.fusedPrefill || backend.residentPageTokens != 128 ||
                  !cache->Valid(backend.residentPageTokens)))
        throw std::invalid_argument("invalid generation prefix configuration");
    if (mtp && (!backend.batch || !backend.residentPageTokens || backend.fusedPrefill || backend.sample))
        throw std::invalid_argument("mtp requires the public GPU executor");
    prefix = cache;
    queue = AdmissionQueue(policy);
    budget = schedule;
    chunkSize = backend.batch ? std::min(chunk, budget.maxBatchedTokens) : chunk;
    ExecutorCommand load{ExecutorOp::LoadModel};
    load.requestSlots = budget.maxBatch;
    load.prefix = prefix;
    load.mtp = mtp;
    load.modelDir = directory;
    load.modelType = type;
    load.gpuMemoryUtilization = utilization;
    if (!context || context > kMaxProcessPositions || (cacheTokens && cacheTokens < context))
        throw std::invalid_argument("invalid process context or cache capacity");
    contextLimit = context;
    if (!backend.fusedPrefill) {
        load.contextLimit = contextLimit;
        load.cacheTokens = cacheTokens;
        load.prefillLimit = std::min(chunkSize, contextLimit);
    }
    // 加载本身失败时由进程组处理部分成功和未知结果，协调器不能对同一次加载重复发卸载。
    Run(load);

    try {
        features = std::move(confirmed.enabled);
        // 兼容组在整组加载确认后一次性确定采样位置，运行期间禁止按单卡或单步回退。
        if (backend.fusedPrefill && std::find(features.begin(), features.end(), "gpu_sampling") != features.end())
            backend.sample = nullptr;
        rankFeatures = std::move(confirmed.rankFeatures);
        if (mtp) mtpLimit = ReplicaMtpLimit(mtp, rankFeatures, backend.ranks);
        prefill = confirmed.prefill.value_or(PrefillLimits{});
        const auto required = prefill.StartupMinimum(prefix ? backend.residentPageTokens : 0);
        if (!backend.fusedPrefill && (required > load.prefillLimit ||
            required + budget.maxBatch - 1 > budget.maxBatchedTokens))
            throw PrefillBudgetError(required);

        if (backend.expertWorld) {
            const auto &pages = confirmed.rankKVPages;
            if (backend.expertWorld < 2 || backend.ranks != 1 || !backend.residentPageTokens ||
                pages.size() != backend.expertWorld || rankFeatures.size() != pages.size() || !confirmed.kvPages)
                throw std::runtime_error("incomplete expert capacity");
            if (prefix) expertPrefixes.resize(backend.expertWorld);
        }
        // EP 请求仅有一个归属上下文，但加载快照按物理参与卡保存，供选卡和后续单卡核算。
        if (backend.residentPageTokens && (confirmed.kvPages || Participants() > 1))
            pools = ResidentKVPools(Participants(), {confirmed.kvPages, backend.residentPageTokens},
                                    std::move(confirmed.rankKVPages), std::move(confirmed.rankKVPools));
        if (budget.maxBatch > 1 && ResidentLimit().pages && ResidentLimit().pages < budget.maxBatch)
            throw WarmupCapacityError("insufficient KV pages for all active slots", true);
        if ((mtp || budget.maxBatch > 1) && !ResidentLimit().pages)
            throw std::runtime_error("unconfirmed batch KV capacity");
    } catch (const std::exception &failure) {
        // 构造失败后调用方拿不到会话。只有整组卸载得到确认，才允许按原预算异常重试。
        try {
            Run({ExecutorOp::UnloadModel});
        } catch (const std::exception &cleanup) {
            throw std::runtime_error(std::string(failure.what()) + "; unload unconfirmed: " + cleanup.what());
        }
        throw;
    }
}

void ReleasePreemptedAllocation(ProcessGroup &group, RequestLifecycle &request) {
    const auto cmd = request.PlanPreemptRelease();
    const bool expert = group.ExpertParallel();
    if ((expert ? 1 : group.Workers().size()) != request.Participants())
        throw std::logic_error("preempted request group size mismatch");
    try {
        // 通信层已逐项核对释放标记、原代次、进度和零占用。没有应答时绝不恢复预算。
        const auto result = expert ? group.ExecuteExpertControlAsync(std::nullopt, cmd).get() : group.ExecuteModel(cmd);
        if (!result.HasUsageFrom(request.Participants())) throw std::runtime_error("incomplete release");
        request.GroupReleased(cmd.key);
    } catch (...) {
        request.GroupLost();
        throw;
    }
}

ExecutorCommand PlanGenerationBegin(const RequestLifecycle &request, const std::vector<uint32_t> &prompt,
                                    const std::vector<uint32_t> &accepted, uint32_t capacity,
                                    SamplingParameters sampling) {
    if (!request.CanInitialize()) throw std::logic_error("request is not awaiting a new allocation");
    if (!sampling.Valid()) throw std::invalid_argument("invalid request sampling parameters");
    const auto end = request.PrefillEnd();
    if (prompt.empty() || prompt.size() > end || accepted.size() != end - prompt.size() ||
        accepted.size() != request.Counts().generated || end > capacity)
        throw std::invalid_argument("inconsistent generation history");

    ExecutorCommand begin{ExecutorOp::BeginRequest, request.Key()};
    begin.sampling = sampling;
    begin.capacity = capacity;
    begin.step = accepted.size();
    begin.prompt.reserve(end);
    begin.prompt.insert(begin.prompt.end(), prompt.begin(), prompt.end());
    begin.prompt.insert(begin.prompt.end(), accepted.begin(), accepted.end());
    return begin;
}

/**
 * 由显式位置描述一次连续输入。正式计划与候选共用同一套分块、重算和采样步号规则。
 * @param request 只读取本代身份和历史边界，不推进进度。
 * @param start 第一个尚需计算的位置。
 * @param generated 该位置对应的已有输出数，试算时可包含本轮待确认的一步。
 * @param chunkSize 本次允许计算的最大位置数，调用方保证为正。
 * @param trace 是否需要完整采样分数，仅在最终选取时确定。
 * @return 一条尚未登记或提交的计算指令。
 */
static ExecutorCommand GenerationRange(const RequestLifecycle &request, uint32_t start, uint64_t generated,
                                       uint32_t chunkSize, bool trace) {
    if (start == std::numeric_limits<uint32_t>::max())
        throw std::overflow_error("generation position exhausted");

    const auto end = request.PrefillEnd();
    ExecutorCommand compute{ExecutorOp::ExecuteBatch, request.Key()};
    compute.start = start;
    const bool prefill = compute.start < end;
    compute.phase = prefill ? Phase::Prefill : Phase::Decode;
    compute.count = prefill ? std::min(chunkSize, end - compute.start) : 1;
    if (compute.start + compute.count >= end) {
        compute.step = generated + 1;
        compute.trace = trace;
    }
    return compute;
}

ExecutorCommand PlanGenerationStep(const RequestLifecycle &request, uint32_t chunkSize, bool trace) {
    if (!chunkSize || request.Status() != RequestLifecycle::State::Running || request.HasPendingStep())
        throw std::logic_error("no confirmed generation boundary");
    const auto counts = request.Counts();
    return GenerationRange(request, counts.computed, counts.generated, chunkSize, trace);
}

std::vector<uint64_t> ProcessGeneration::ContinuationOrder(bool projected) const {
    std::vector<uint64_t> order, prefills;
    order.reserve(running.size());
    for (const auto &entry : running) {
        const auto &request = entry.second.request;
        const auto progress = request.Counts();
        const auto start = projected ? progress.planned : progress.computed;
        (start < request.PrefillEnd() ? prefills : order).push_back(entry.first);
    }
    const auto pivot = std::upper_bound(prefills.begin(), prefills.end(), prefillCursor);
    order.insert(order.end(), pivot, prefills.end());
    order.insert(order.end(), prefills.begin(), pivot);
    return order;
}

uint32_t ProcessGeneration::ExpertChunk(uint32_t start, uint32_t end, uint32_t count) const {
    if (expertPrefixes.empty() || start >= end || !count) return count;
    const auto interval = prefix->Interval(backend.residentPageTokens);
    return uint32_t(hicache::ChunkLimit(int(start), int(std::min(end - start, count)), int(interval)));
}

void ProcessGeneration::PrepareNext(const GenerationEvents &events, const std::vector<ExecutorCommand> &current) {
    auto trial = NewBudget();
    for (const auto &entry : running) {
        const auto &item = entry.second;
        const auto &request = item.request;
        const auto start = request.Counts().planned;
        // 已知有成员将退出时，等实际归还后重新组批，不推测哪些页可以复用。
        if (request.Status() != RequestLifecycle::State::Running ||
            start >= item.prompt.size() + item.options.maxNewTokens - 1) return;
        trial.HoldPlanned(request.Counts().computed, start, item.expertOwner);
    }

    const ContinuationTrace timeline(current);
    nextRound.reserve(running.size());
    for (auto order : ContinuationOrder(true)) {
        auto &item = running.at(order);
        const auto &request = item.request;
        const auto progress = request.Counts();
        const auto start = progress.planned;
        // 本路径一次只有一个在途段。中间 Prefill 块不采样，未入选的请求沿用原输出数。
        const auto generated = progress.generated + (start > progress.computed && start >= request.PrefillEnd());
        const auto size = ExpertChunk(start, request.PrefillEnd(),
            trial.Continuation(start, request.PrefillEnd(), 0, item.expertOwner));
        ExecutorCommand cmd{ExecutorOp::ExecuteBatch, request.Key()};
        cmd.start = start;
        if (size) cmd = GenerationRange(request, start, generated, size, false);
        trial.Debit(start, cmd.count, uint32_t(item.prompt.size()) + item.options.maxNewTokens - 1,
                    false, request.PrefillEnd(), item.expertOwner);
        nextRound.push_back({order, generated, size, std::move(cmd)});
        if (size && events.measureContinuation) ++item.result.continuation.drafted;
        if (size && events.continuation) events.continuation(item.sequence, nextRound.back().cmd, false);
    }
}

bool ProcessGeneration::MatchesNext() const {
    if (nextRound.empty() || nextRound.size() != running.size()) return false;
    for (const auto &row : nextRound) {
        const auto found = running.find(row.order);
        if (found == running.end()) return false;
        const auto &request = found->second.request;
        const auto counts = request.Counts();
        if (request.Status() != RequestLifecycle::State::Running || request.HasPendingStep() ||
            !request.AllInUse() || !(request.Key() == row.cmd.key) ||
            counts.computed != row.cmd.start || counts.generated != row.generated) return false;
    }
    return true;
}

ExecutorCommand ProcessGeneration::Plan(const std::vector<uint32_t> &prompt, uint32_t capacity, bool trace) const {
    auto allowed = chunkSize;
    const auto start = last->Counts().computed;
    const auto end = last->PrefillEnd();
    if (readyPages || !expertPrefixes.empty()) {
        auto room = NewBudget();
        const auto owner = confirmed.expertOwner;
        room.Hold(start, owner);
        allowed = room.Continuation(start, end, 0, owner);
        if (!allowed && (safePages || owner))
            throw std::runtime_error("no safe KV growth at confirmed generation boundary");
    } else if (!backend.fusedPrefill && start < end) {
        allowed = prefill.Largest(start, end, chunkSize);
    }
    auto compute = PlanGenerationStep(*last, ExpertChunk(start, end, allowed), trace);
    if (backend.fusedPrefill && !compute.start) {
        compute.prompt = prompt;
        compute.capacity = capacity;
    }
    return compute;
}

/**
 * 判断已接受 Token 的结束原因。重叠配置沿用 EOS 优先规则，其他同时事件交给生命周期裁决。
 * @param options 本请求固定的两份停止列表。
 * @param token 本步已确认的全局词表 ID。
 * @return 命中的 EOS 或 STOP，均未命中时返回 NONE。
 */
FinishReason ProcessGeneration::TokenReason(const GenerationOptions &options, uint32_t token) {
    auto matches = [token](const auto &ids) { return std::find(ids.begin(), ids.end(), token) != ids.end(); };
    if (matches(options.eosTokenIds)) return FinishReason::EOS;
    return matches(options.stopTokenIds) ? FinishReason::STOP : FinishReason::NONE;
}

/**
 * 用已有续算保护字段一次传递设备端所需的全部停止 ID，不在每轮重复下发。
 * @param options 本次准入或抢占后重新准入的原始参数。
 * @return 按 ID 升序去重的并集。原始两份列表保留给协调器裁决结束原因。
 */
std::vector<uint32_t> ProcessGeneration::GuardTokens(const GenerationOptions &options) {
    // 直接提交的 EOS 也可能重复。短数字转成 uint32 后，未去重的数组可能超过初始化帧上限。
    auto ids = options.eosTokenIds;
    ids.insert(ids.end(), options.stopTokenIds.begin(), options.stopTokenIds.end());
    std::sort(ids.begin(), ids.end());
    ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
    return ids;
}

/**
 * 单请求和连续批处理共享的验证结果检查。拒绝越过停止词或长度边界的任何输出。
 * @param cmd 原始生成段，验证步号对应首个候选位置。
 * @param reply 合并后的参与卡回执，下一步额度按本代各卡最小值计算。
 * @param options 客户端本次生成的固定参数。
 */
void ProcessGeneration::CheckPrediction(const ExecutorCommand &cmd, const ExecutorReply &reply,
                                         const GenerationOptions &options) const {
    if (!reply.ValidVerification(cmd) || cmd.draftCount > mtpLimit || reply.nextDraftLimit > mtpLimit)
        throw std::runtime_error("invalid prediction capability or result");
    if (!reply.verified) return;
    auto stop = [&](uint32_t token) { return TokenReason(options, token) != FinishReason::NONE; };
    const auto &out = *reply.verified;
    if (cmd.step > options.maxNewTokens || cmd.draftCount > options.maxNewTokens - cmd.step ||
        std::any_of(out.prefix.begin(), out.prefix.end(), stop) ||
        (out.accepted > out.prefix.size() && !stop(reply.token)))
        throw std::runtime_error("invalid verified stop boundary");
}

bool ProcessGeneration::Run(const ExecutorCommand &cmd, const GenerationInput &input,
                            const GenerationOptions *options) {
    const bool batch = cmd.op == ExecutorOp::ExecuteBatch;
    const bool opening = batch && backend.fusedPrefill && !cmd.start;
    if (batch) {
        last->Submitted(cmd, opening);
        TraceCounts("submit", *last, cmd);
    }
    // 分离初始化与旧协议合并首批都可能建立上下文。只有返回明确应答才能解除待确认标记。
    if (cmd.op == ExecutorOp::BeginRequest || opening) {
        for (size_t rank = 0; rank < backend.ranks; ++rank) last->AllocationSubmitted(cmd.key, rank);
    }

    // 卸载和清缓存属于整个模型组。即使每个请求只绑定一张卡，也必须核对全部物理卡。
    const auto participants = cmd.op == ExecutorOp::UnloadModel || cmd.op == ExecutorOp::ClearCache ?
        Participants() : backend.ranks;
    uncertain = true;
    std::optional<ExecutorReply> reply;
    try {
        if (cmd.draftCount) {
            auto result = backend.batch({cmd});
            if (result.size() != 1) throw std::runtime_error("missing single verification result");
            reply = std::move(result.front());
        } else reply = backend.submit(cmd, input);
    } catch (const CacheClearRejected &error) {
        if (cmd.op == ExecutorOp::ClearCache && error.origin && error.origin->op == cmd.op &&
            error.confirmedRanks == participants)
            uncertain = false;
        throw;
    } catch (const ModelBusy &busy) {
        if (cmd.op == ExecutorOp::UnloadModel && busy.origin && busy.origin->op == cmd.op &&
            busy.confirmedRanks == participants)
            uncertain = false;
        throw;
    } catch (const BeginRejected &rejection) {
        if (cmd.op != ExecutorOp::BeginRequest || cmd.retryPrefix || !rejection.Confirmed(cmd.key, backend.ranks))
            throw;
        last->RejectAllocation(rejection);
        uncertain = false;
        throw;
    }
    if (!reply) {
        if (!batch || !backend.fusedPrefill || cmd.phase != Phase::Prefill)
            throw std::runtime_error("missing generation response");
        uncertain = false;
        return false;
    }

    const bool begin = cmd.op == ExecutorOp::BeginRequest;
    const bool end = cmd.op == ExecutorOp::EndRequest;
    if (backend.residentPageTokens && (participants > 1 || prefix) && cmd.op != ExecutorOp::LoadModel &&
        !reply->HasUsageFrom(participants))
        throw std::runtime_error("missing worker resource receipts");
    if (prefix && (batch || begin || end)) {
        // 同步入口只有一个活动请求。恢复的缓存页全部计入本请求，不能借用其他请求的共享额度。
        if (reply->sharedPages || !reply->sharedWith.empty())
            throw std::runtime_error("unexpected shared pages for single request");
        const ResidentKVLimit layout{0, backend.residentPageTokens};
        if (!end && (reply->usage.slots != 1 || reply->usage.pages != layout.Required(reply->computed)))
            throw std::runtime_error("invalid single request KV usage");
        if (begin && (reply->computed % layout.pageTokens || reply->usage.pages > cmd.restorePages))
            throw std::runtime_error("invalid single request prefix receipt");
        if (!expertPrefixes.empty() && !begin && reply->expertOwner != confirmed.expertOwner)
            throw std::runtime_error("invalid single expert prefix owner");
    }
    // 兼容协议只随计算结果返回词表。控制回执不得清除之前确认的词表大小。
    if (!reply->vocab && !batch) reply->vocab = confirmed.vocab;
    if (confirmed.vocab && confirmed.vocab != reply->vocab)
        throw std::runtime_error("changed worker vocabulary");
    if (batch) {
        if (!reply->vocab ||
            (cmd.step && !backend.sample && reply->token >= reply->vocab) ||
            ((cmd.trace || (cmd.step && backend.sample)) && reply->logits.size() != reply->vocab))
            throw std::runtime_error("invalid generation progress or result");
        if (options) CheckPrediction(cmd, *reply, *options);
        // 按本次实际提交的进度扣除占用。MTP 验证后未接受的位置不占页。
        ObserveReadyPages(*reply, reply->usage.pages);
        if (!last->ForwardCompleted(cmd, reply->computed))
            throw std::runtime_error("obsolete generation response");
        TraceCounts("forward", *last, cmd);
    } else if (begin) {
        if (backend.expertWorld && (!reply->expertOwner || *reply->expertOwner >= backend.expertWorld ||
                                    !cmd.expertEligible.at(*reply->expertOwner)))
            throw std::runtime_error("missing expert request owner");
        if (reply->declinedPrefix || reply->computed > cmd.restoreLimit ||
            reply->computed >= cmd.prompt.size() || cmd.prompt.size() - reply->computed < prefill.tailMinimum)
            throw std::runtime_error("invalid restored prefix");
        CheckSnapshotInterval(reply->computed);
        if (!expertPrefixes.empty() && cmd.restoreLimit &&
            (!reply->readyPages || reply->usage.pages > cmd.expertRestorePages.at(*reply->expertOwner)))
            throw std::runtime_error("invalid single expert prefix receipt");
        if (reply->readyPages || (safePages && reply->computed))
            ObserveReadyPages(*reply, reply->usage.pages);
        if (reply->computed) last->Restored(cmd.key, reply->computed);
    } else if (reply->computed || reply->usage.slots || reply->usage.pages || reply->usage.bytes) {
        throw std::runtime_error("unreleased generation resources");
    } else if (end) {
        ObserveReadyPages(*reply, 0);
    }

    confirmed = std::move(*reply);
    uncertain = false;
    return true;
}

/**
 * 只消费已确认的前缀恢复、整批或本代归还回执。逐卡核对上限，绝不以总和或根卡值替代共同余量。
 * @param reply 本次操作的最终回执。旧实现允许一直无扩展，启用后缺少任一卡的证据则拒绝续算。
 * @param occupied 当前边界已确认的占页下限。专家组含本卡其他请求，扣除重复引用。
 */
void ProcessGeneration::ObserveReadyPages(const ExecutorReply &reply, uint64_t occupied) {
    const auto &ranks = reply.rankReadyPages;
    const auto &totals = reply.rankSafePages;
    if (!expertPrefixes.empty()) {
        if (!reply.expertOwner || *reply.expertOwner >= expertPrefixes.size() ||
            !reply.ValidPageRoom() || !ranks.empty() || !totals.empty() ||
            !reply.readyPages || !reply.safePages || occupied > pools.Capacity(*reply.expertOwner) ||
            *reply.safePages > pools.Capacity(*reply.expertOwner) - occupied)
            throw std::runtime_error("invalid expert prefix page room");
        auto &local = expertPrefixes[*reply.expertOwner];
        local.ready = reply.readyPages;
        local.safe = reply.safePages;
        return;
    }
    if (!reply.ValidPageRoom() || (safePages && !reply.safePages) ||
        (reply.safePages ? totals.size() != ranks.size() : !totals.empty()))
        throw std::runtime_error("incomplete safe KV capacity");
    if (!reply.readyPages) {
        if (readyPages || !ranks.empty()) throw std::runtime_error("missing available KV pages");
        return;
    }
    if (!prefix || occupied > ResidentLimit().pages ||
        reply.safePages.value_or(*reply.readyPages) > ResidentLimit().pages - occupied ||
        (backend.ranks == 1 ? !ranks.empty() : ranks.size() != backend.ranks))
        throw std::runtime_error("invalid available KV pages");
    for (size_t rank = 0; rank < ranks.size(); ++rank) {
        const auto available = totals.empty() ? ranks[rank] : totals[rank];
        if (ranks[rank] > available || available > pools.Capacity(rank) - occupied)
            throw std::runtime_error("worker KV capacity exceeded");
    }
    if (!ranks.empty() && *std::min_element(ranks.begin(), ranks.end()) != *reply.readyPages)
        throw std::runtime_error("inconsistent available KV pages");
    if (!totals.empty() && *std::min_element(totals.begin(), totals.end()) != *reply.safePages)
        throw std::runtime_error("inconsistent safe KV capacity");
    readyPages = reply.readyPages;
    safePages = reply.safePages;
    rankSafePages = totals;
}

/**
 * 返回单张卡已确认的活动页数，不把其他卡的请求计入本地占用。
 * @param rank 进程组内的物理卡编号。
 * @return 归属不明或超出加载容量时拒绝发布负载。
 */
uint64_t ProcessGeneration::WorkerPages(size_t rank) const {
    if (!backend.expertWorld) return ActivePages();
    const auto total = pools.Capacity(rank);
    uint64_t used = 0;
    auto overlap = expertPrefixes.empty() ? uint64_t{0} : expertPrefixes.at(rank).shared;
    for (const auto &entry : running) {
        const auto &item = entry.second;
        if (!item.residentTokens) continue;
        if (!item.expertOwner || *item.expertOwner >= backend.expertWorld)
            throw std::logic_error("unassigned active expert request");
        if (*item.expertOwner != rank) continue;
        const auto skip = std::min<uint64_t>(overlap, item.residentTokens / ResidentLimit().pageTokens);
        overlap -= skip;
        const auto pages = ResidentLimit().Required(item.residentTokens) - skip;
        if (pages > total - used) throw std::logic_error("invalid expert KV usage");
        used += pages;
    }
    if (overlap) throw std::logic_error("unaccounted expert shared pages");
    return used;
}

/**
 * 从已核实的逐请求占页进度计算当前活动页数。每个请求独立向上取整，再去掉共享页的重复引用。
 * 已收到计算回执但尚未确认归还的页仍占用容量。可安全淘汰的未引用前缀不算活动页。
 * @return 各卡同布局单池的活动占用。缺少容量或计数不一致时拒绝发布负载。
 */
uint64_t ProcessGeneration::ActivePages() const {
    if (backend.expertWorld) throw std::logic_error("expert KV usage requires an owner");
    const auto limit = ResidentLimit();
    if (!limit.pages) throw std::logic_error("missing resident KV capacity");
    uint64_t logical = 0;
    for (const auto &entry : running) {
        const auto pages = limit.Required(entry.second.residentTokens);
        if (pages > limit.pages || pages > std::numeric_limits<uint64_t>::max() - logical)
            throw std::logic_error("invalid resident KV usage");
        logical += pages;
    }
    if (logical < sharedPages || logical - sharedPages > limit.pages)
        throw std::logic_error("inconsistent active KV usage");
    return logical - sharedPages;
}

void ProcessGeneration::Isolate(const RequestKey &key) {
    uncertain = true;
    for (size_t rank = 0; rank < backend.ranks; ++rank) last->Lost(key, rank);
}

std::optional<GenerationCleanupFailure> ProcessGeneration::CleanupFailure() const {
    if (!cleanupError) return std::nullopt;

    const auto &key = last->Key();
    GenerationCleanupFailure failure{RequestIdText(key.uuid).data(), key.generation, ReasonText(last->Reason()), {}};
    try {
        std::rethrow_exception(cleanupError);
    } catch (const std::exception &error) {
        failure.error = error.what();
    } catch (...) {
        failure.error = "unknown request cleanup failure";
    }
    return failure;
}

void ProcessGeneration::RequireIdle() const {
    if (uncertain || !running.empty() || sharedPages || !prefixRefs.Empty() ||
        std::any_of(expertPrefixes.begin(), expertPrefixes.end(),
                    [](const auto &local) { return local.shared || !local.refs.Empty(); }) ||
        last || delivery ||
        confirmed.computed || confirmed.usage.slots || confirmed.usage.pages || confirmed.usage.bytes)
        throw std::runtime_error("unconfirmed or active request resources");
}

void ProcessGeneration::Clear() {
    RequireIdle();
    if (!waiting.empty()) throw std::logic_error("pending generation before cache clear");
    if (!loaded) throw std::logic_error("no loaded model");
    if (backend.expertWorld && !prefix) throw std::logic_error("expert group prefix cache disabled");
    Run({ExecutorOp::ClearCache});
    for (auto &local : expertPrefixes) local = {};
    readyPages.reset();
    safePages.reset();
    rankSafePages.clear();
}

void ProcessGeneration::Unload() {
    RequireIdle();
    if (!waiting.empty()) throw std::logic_error("pending generation before model unload");
    if (!loaded) throw std::logic_error("no loaded model");
    Run({ExecutorOp::UnloadModel});
    loaded = false;
    features.clear();
    rankFeatures.clear();
    mtpLimit = 0;
    pools = {};
    expertPrefixes.clear();
    readyPages.reset();
    safePages.reset();
    rankSafePages.clear();
}

RequestLifecycle ProcessGeneration::Prepare(const std::vector<uint32_t> &prompt, const GenerationOptions &options,
                                            const std::string &uuid, bool enqueue) const {
    if (!loaded) throw std::logic_error("no loaded model");
    if (uncertain && !(receiving && enqueue)) throw std::logic_error("unconfirmed worker transaction");
    RequestLifecycle request(RequestUuid(uuid), backend.ranks, prompt.size());
    if (const auto limit = InputLimit(); limit.pages) {
        // 分层缓存只改变完整页来源。当前执行器仍要在一次 Prefill 结束时持有全部输入页。
        const auto required = limit.Required(prompt.size());
        const bool exceeded = !pools.FitsInput(prompt.size(), backend.expertWorld != 0);
        if (TraceGenerationProgress()) {
            const auto id = RequestIdText(request.Key().uuid);
            std::fprintf(stderr, "WEAVEINFER_KV_RESIDENCY %s %zu %u %u %llu %llu %d\n", id.data(), prompt.size(),
                         options.maxNewTokens, limit.pageTokens, static_cast<unsigned long long>(required),
                         static_cast<unsigned long long>(limit.pages), int(exceeded));
        }
        if (exceeded) {
            request.Finish(FinishReason::ERROR);
            if (request.Status() != RequestLifecycle::State::Finished)
                throw std::logic_error("rejected request owns resources");
            throw KVCapacityExceeded(static_cast<uint32_t>(prompt.size()), required, limit);
        }
    }

    // 上下文和生成长度是独立的执行能力约束，不影响输入本身的最低驻留量。
    if (!options.maxNewTokens)
        throw std::invalid_argument("invalid generation length: max_new_tokens must be positive");
    if (prompt.size() + uint64_t(options.maxNewTokens) - 1 > contextLimit)
        throw std::invalid_argument("invalid generation length: prompt + max_new_tokens - 1 exceeds context_limit=" + std::to_string(contextLimit));
    if (prompt.size() > protocol::kMaxInlinePromptTokens)
        throw std::invalid_argument("prompt exceeds process message capacity");
    backend.validate(prompt, options, confirmed.vocab);
    // 仅沿用主机采样的旧组免查设备随机采样能力。
    if (options.temperature > 0 && !(backend.fusedPrefill && backend.sample))
        SamplingCapability(features).Require(options.temperature);
    if (!backend.fusedPrefill && prompt.size() < prefill.tailMinimum)
        throw std::invalid_argument("prompt shorter than minimum Prefill tail");
    if (backend.fusedPrefill && prompt.size() > chunkSize)
        throw std::invalid_argument("fused Prefill requires the full prompt");

    request.Enqueue();
    return request;
}

uint64_t ProcessGeneration::Enqueue(uint32_t sequence, const std::string &uuid,
                                    std::vector<uint32_t> prompt, GenerationOptions options,
                                    RequestPriority priority, AdmissionTicket::Clock::time_point deadline) {
    if (delivery) throw std::logic_error("request delivery in progress or failed");
    if (!sequence || uuid.empty() || positions.count(sequence) ||
        std::any_of(running.begin(), running.end(), [sequence](const auto &e) { return e.second.sequence == sequence; }))
        throw std::invalid_argument("invalid generation submission");
    if (backend.fusedPrefill) throw std::logic_error("queued admission requires independent request creation");
    auto request = Prepare(prompt, options, uuid, true);
    if (lastOrder == std::numeric_limits<uint64_t>::max()) throw std::overflow_error("queue order exhausted");

    const auto order = lastOrder + 1;
    auto entry = waiting.emplace(order, Waiting{sequence, std::move(request), std::move(prompt),
                                                std::move(options), {std::move(priority), order}});
    entry.first->second.ticket.deadline = deadline;
    try {
        positions.emplace(sequence, order);
        queue.Insert(entry.first->second.ticket, AdmissionTicket::Clock::now());
    } catch (...) {
        positions.erase(sequence);
        waiting.erase(entry.first);
        throw;
    }
    lastOrder = order;
    // 只在正式插入成功后记录。故障复测须区分已发送、已入队和尚未提交首批计算。
    if (TraceGenerationProgress())
        std::fprintf(stderr, "WEAVEINFER_GENERATION_QUEUED %s %u %llu\n", uuid.c_str(), sequence,
                     static_cast<unsigned long long>(order));
    return order;
}

bool ProcessGeneration::CancelWaiting(uint32_t sequence, const GenerationEvents *events) {
    auto position = positions.find(sequence);
    if (position == positions.end()) return false;
    if (delivery) throw std::logic_error("request delivery in progress or failed");
    FinishWaiting(position->second, FinishReason::CANCELLED, events);
    return true;
}

/**
 * 在控制线程终止一项已归还或未分配资源的等待请求。
 * @param order 副本内首次入队序号。
 * @param reason 本次触发原因。到期时同时核对已到达的显式取消。
 * @param events 服务入口交付结果，直接调用且没有回调时由取消返回值通知调用方。
 */
void ProcessGeneration::FinishWaiting(uint64_t order, FinishReason reason, const GenerationEvents *events) {
    auto &item = waiting.at(order);
    auto &request = item.request;
    const bool cancelled = reason == FinishReason::TIMEOUT && events && events->cancelled &&
                           events->cancelled(item.sequence);
    request.FinishIfNeeded({reason, cancelled ? FinishReason::CANCELLED : FinishReason::NONE});
    const auto outcome = request.ReadOutcome();
    if (outcome.state != RequestLifecycle::State::Finished)
        throw std::logic_error("waiting request still owns resources");
    // 首次准入前没有设备分配。抢占重排仍须带回已交付的 Token 和原准入事实。
    item.result.admitted = item.admission != 0;
    if (outcome.reason == FinishReason::ERROR) {
        if (!item.result.kvRejection) throw std::logic_error("missing waiting rejection");
        item.error = item.result.kvRejection->what();
        if (item.result.admitted) item.result.rejectedGeneration = request.Key().generation;
    } else {
        item.error = outcome.reason == FinishReason::TIMEOUT ? "request deadline exceeded" : GenerationCancelled().what();
    }
    queue.Remove(item.ticket, AdmissionTicket::Clock::now());
    positions.erase(item.sequence);
    Deliver(waiting, order, events);
}

/**
 * 在最后一次资源确认后交付结果。回调仅借用记录，跨线程交接必须复制所需内容。
 * 通知抛错时本会话不可复用。保留未移交的对象供异常退出，禁止再次调度或归还。
 * @param source 等待或运行集合，位置和时限索引已移除。
 * @param order 首次入队序号。
 * @param events 接收终态的同步回调，仅显式取消允许省略。
 */
void ProcessGeneration::Deliver(Requests &source, uint64_t order, const GenerationEvents *events) {
    auto it = source.find(order);
    if (delivery || it == source.end())
        throw std::logic_error("premature or recursive request delivery");
    const auto outcome = it->second.request.ReadOutcome();
    if (outcome.state != RequestLifecycle::State::Finished || outcome.reason == FinishReason::NONE)
        throw std::logic_error("premature or recursive request delivery");
    delivery.emplace(source.extract(it));
    auto &item = delivery->mapped();
    item.result.finishReason = ReasonText(outcome.reason);
    if (events && events->measureContinuation)
        item.result.continuation.queuedNs = std::chrono::duration_cast<std::chrono::nanoseconds>(item.ticket.elapsed).count();
    if (events && events->done) events->done(item.sequence, item.result, item.error);
    delivery.reset();
}

GenerationResult ProcessGeneration::GenerateNext(uint32_t sequence, bool trace,
        const std::function<void(uint32_t, const std::vector<float>&)> &observer,
        const std::function<bool()> &cancelled, int cancelFd, const std::function<void()> &collect) {
    RequireIdle();
    if (!sequence || NextWaiting() != sequence) throw std::logic_error("unexpected generation head");
    if (waiting.at(queue.First()).ticket.deadline != AdmissionTicket::Clock::time_point::max())
        throw std::logic_error("request deadline requires round scheduling");
    positions.erase(sequence);
    auto head = waiting.extract(queue.First());
    queue.Remove(head.mapped().ticket, AdmissionTicket::Clock::now());
    auto &item = head.mapped();
    return Execute(std::move(item.request), item.prompt, item.options, trace, observer, cancelled, cancelFd, collect);
}

GenerationResult ProcessGeneration::Generate(const std::vector<uint32_t> &prompt, const GenerationOptions &options,
        const std::string &uuid, bool trace,
        const std::function<void(uint32_t, const std::vector<float>&)> &observer,
        const std::function<bool()> &cancelled, int cancelFd) {
    RequireIdle();
    if (!waiting.empty()) throw std::logic_error("cannot bypass waiting generation");
    return Execute(Prepare(prompt, options, uuid), prompt, options, trace, observer, cancelled, cancelFd, {});
}

GenerationResult ProcessGeneration::Execute(RequestLifecycle prepared, const std::vector<uint32_t> &prompt,
        const GenerationOptions &options, bool trace,
        const std::function<void(uint32_t, const std::vector<float>&)> &observer,
        const std::function<bool()> &cancelled, int cancelFd, const std::function<void()> &collect) {
    GenerationInput input;
    input.cancelFd = cancelFd;
    if (backend.fusedPrefill && !backend.sample) input.sampling = options.Sampling();
    if (cancelled) input.cancelled = std::cref(cancelled);
    std::optional<RequestSamplingStream> random;
    RepeatHistory history;
    if (backend.sample) random.emplace(options.seed);
    auto check = [&] { if (cancelled && cancelled()) throw GenerationCancelled(); };
    GenerationResult result;
    std::optional<size_t> owner;
    std::exception_ptr error;
    auto &request = last.emplace(std::move(prepared));
    const auto key = request.Key();
    auto allocate = [&] {
        for (size_t rank = 0; rank < backend.ranks; ++rank) request.Allocated(key, rank);
    };

    try {
        check();
        request.Admit();
        const auto capacity = uint32_t(prompt.size()) + options.maxNewTokens - 1;
        if (!backend.fusedPrefill) {
            auto begin = PlanGenerationBegin(request, prompt, result.tokenIds, capacity, options.Sampling());
            if (backend.expertWorld) {
                const auto room = NewBudget();
                begin.expertEligible = room.Eligible(room.Minimum(request.PrefillEnd()).pages,
                                                     ResidentLimit().Required(request.PrefillEnd()));
            }
            if (mtpLimit) begin.guard.emplace().eos = GuardTokens(options);
            if (prefix) {
                begin.restorePages = uint32_t((prompt.size() - prefill.tailMinimum) / backend.residentPageTokens);
                begin.restoreLimit = begin.restorePages * backend.residentPageTokens;
                if (!expertPrefixes.empty() && begin.restoreLimit) {
                    const auto need = ResidentLimit().Required(prefill.StartupMinimum(backend.residentPageTokens));
                    begin.expertRestorePages = NewBudget().RestoreLimits(need, begin.restorePages);
                }
                if (safePages && begin.restoreLimit) {
                    // 单活动请求没有可重叠的其他请求引用，先保护恢复后首个实际分块。
                    const auto need = ResidentLimit().Required(prefill.StartupMinimum(backend.residentPageTokens));
                    if (*safePages <= need) {
                        begin.restorePages = begin.restoreLimit = 0;
                    } else {
                        begin.restorePages = uint32_t(std::min<uint64_t>(begin.restorePages, *safePages - need));
                    }
                }
            }
            Run(begin);
            result.restoredTokens = confirmed.computed;
            allocate();
            if (backend.expertWorld) owner = confirmed.expertOwner;
        }

        // 普通 TP 的逻辑上限已在加载时取各卡交集。EP 只受本代归属卡限制。
        auto limit = ResidentLimit();
        if (owner) limit.pages = ResidentCapacity(*owner);
        while (request.Status() == RequestLifecycle::State::Running) {
            // 当前事务已确认。只允许控制线程在下一轮提交前修改等待队列。
            if (collect) collect();
            // 先核对完整输入或下一次实际追加的位置，再试算动态余量。兼容路径可能没有容量快照。
            const auto next = std::max<uint64_t>(request.PrefillEnd(), uint64_t(request.Counts().computed) + 1);
            if (limit.pages && limit.Required(next) > limit.pages)
                throw std::runtime_error("next generation step exceeds resident KV capacity");
            auto compute = Plan(prompt, capacity, trace);
            if (mtpLimit && compute.phase == Phase::Decode && !trace && confirmed.nextDraftLimit) {
                auto room = NewBudget();
                room.Hold(compute.start);
                room.Debit(compute.start, 1, capacity, false, request.PrefillEnd());
                compute.draftCount = room.ExtendDecode(compute.start, capacity,
                                                       std::min(mtpLimit, confirmed.nextDraftLimit));
                compute.count += compute.draftCount;
            }
            const bool opening = backend.fusedPrefill && !compute.start;
            // 合并启动帧只有一次通信。收到确认后才能认领各卡上下文，回载取消也必须收尾。
            if (opening) {
                const bool completed = Run(compute, input);
                allocate();
                if (!completed) throw GenerationCancelled();
                // 合并启动时首批才获知全局词表。参数错误仍须归还已分配的资源。
                for (auto eos : options.eosTokenIds) {
                    if (eos >= confirmed.vocab) throw std::runtime_error("EOS token outside vocabulary");
                }
                for (auto stop : options.stopTokenIds) {
                    if (stop >= confirmed.vocab) throw std::runtime_error("stop token outside vocabulary");
                }
            } else {
                check();
            }

            for (size_t rank = 0; rank < backend.ranks; ++rank) request.Execute(compute.key, rank, compute.phase);
            if (!opening) Run(compute, input, &options);
            check();
            if (!compute.step) continue;

            uint32_t finalToken = confirmed.token;
            if (backend.sample) {
                const double uniform = random->Draw(compute.step);
                finalToken = backend.sample(confirmed.logits, options, uniform, history);
                if (finalToken >= confirmed.vocab) throw std::runtime_error("sample outside vocabulary");
                if (options.Sampling().Penalizes()) history.Push(finalToken);
                input.previous = finalToken;
            }
            const auto lastIndex = confirmed.verified ? confirmed.verified->prefix.size() : 0;
            for (size_t j = 0; j <= lastIndex; ++j) {
                const auto token = j == lastIndex ? finalToken : confirmed.verified->prefix[j];
                if (!request.Sampled(key, compute.step + j)) throw std::logic_error("obsolete generation sample");
                TraceCounts("sample", request, compute, token);
                result.tokenIds.push_back(token);
                if (observer) observer(token, confirmed.logits);
                // 兼容会话在下一次 Decode 前检查取消，末次回调仍按原入口优先保留停止条件或长度终止。
                const bool cancel = !backend.fusedPrefill && !backend.sample && cancelled && cancelled();
                request.FinishIfNeeded({
                    request.Counts().generated == options.maxNewTokens ? FinishReason::LENGTH : FinishReason::NONE,
                    TokenReason(options, token),
                    cancel ? FinishReason::CANCELLED : FinishReason::NONE
                });
                const auto outcome = request.ReadOutcome();
                if (outcome.reason == FinishReason::CANCELLED) throw GenerationCancelled();
                if (outcome.state != RequestLifecycle::State::Running) break;
            }
        }
    } catch (const GenerationCancelled &) {
        if (uncertain) Isolate(key);
        else request.Finish(FinishReason::CANCELLED);
        error = std::current_exception();
    } catch (...) {
        if (uncertain) Isolate(key);
        else request.Finish(FinishReason::ERROR);
        error = std::current_exception();
    }

    // 组级收尾只有所有参与卡都确认才成功，失联或无效应答不能重发。
    const auto beforeRelease = request.ReadOutcome();
    if (beforeRelease.state == RequestLifecycle::State::Finishing && !uncertain) {
        ExecutorCommand end{ExecutorOp::EndRequest, key};
        end.reason = beforeRelease.reason;
        try {
            Run(end);
            for (size_t rank = 0; rank < backend.ranks; ++rank) {
                request.Quiescent(key, rank);
                request.Released(key, rank);
            }
        } catch (...) {
            cleanupError = std::current_exception();
            Isolate(key);
            if (!error) throw;
        }
    }
    // 同步接口以独立的结果值或原始异常交付，不保留已确认结束的请求正文。
    const auto afterRelease = request.ReadOutcome();
    if (!uncertain && afterRelease.state == RequestLifecycle::State::Finished) {
        if (!error) result.finishReason = ReasonText(afterRelease.reason);
        last.reset();
    }
    if (error) std::rethrow_exception(error);
    RequireIdle();
    return result;
}
}

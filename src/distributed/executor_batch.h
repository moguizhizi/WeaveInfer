#pragma once

#include "distributed/executor_command.h"
#include "distributed/kv_page_demand.h"
#include "distributed/process_sampling.h"
#include "distributed/vocabulary.h"
#include "executor_result.h"

#include <algorithm>
#include <array>
#include <functional>

namespace weaveinfer::distributed::sync_worker {

/**
 * 采样卡按请求代次持有的两条预测随机流。只在首次随机验证时建立。
 * 序号零留给真实输出，预测从副本预读，主序列按实际输出逐步推进。
 */
struct MtpStreams {
    RequestSamplingStream proposal;   ///< 步内序号 1，生成临时预测。未验证的后缀不改变下一轮起点。
    RequestSamplingStream acceptance; ///< 步内序号 2，接受抽样与候选、补采样相互独立。

    /**
     * 从本代已交付长度恢复，批次重排不会改变随机序列。
     * @param seed 请求的原始种子。
     * @param accepted 已提交的生成步数。
     */
    MtpStreams(uint32_t seed, uint32_t accepted)
        : proposal(seed, accepted, 1), acceptance(seed, accepted, 2) {}

    /**
     * 仅预读本轮候选。即使全部被拒绝，也不需要回滚请求的随机流。
     * @param first 第一个待验证的生成步，从 1 开始。
     * @param count 本轮实际候选数。
     * @return 按位置排序的候选随机数，起点不连续时抛出异常。
     */
    std::vector<double> Preview(uint64_t first, uint32_t count) const {
        auto copy = proposal;
        std::vector<double> values(count);
        for (uint32_t i = 0; i < count; ++i) values[i] = copy.Draw(first + i);
        return values;
    }

    /**
     * 每个实际生成步调用一次，普通 Decode 与额外行同样对齐。
     * @param step 当前生成步，从 1 开始。
     * @return 本步接受随机数，未验证候选时丢弃。步号不连续时抛出异常。
     */
    double Advance(uint64_t step) {
        proposal.Draw(step);
        return acceptance.Draw(step);
    }
};

/** 本卡按 UUID 持有的活动请求。仅 Worker 控制线程更新，原代次收尾后移除。 */
struct ActiveRequest {
    BeginInfo begin;                ///< 本次分配的身份、上下文和已确认占用，不随批次换序移动。
    uint32_t computed{};            ///< 已确认的连续输入长度，提交计算时不提前推进。
    std::optional<uint32_t> sample; ///< 本请求上一步采样 ID，零也是合法 ID，尚未采样时为空。
    uint64_t accepted{};           ///< 初始取已接受的历史输出数，采样成功后才更新，重算中间段不变。
    uint32_t resultSlot{UINT32_MAX}; ///< 本代独占的设备采样槽，归还确认后可复用。未绑定时禁止计算。
    std::optional<ContinuationGuard> guard{}; ///< 只在本代有效，清理请求时一同销毁。
    SamplingParameters sampling{}; ///< 本卡初始化时复制，随本代归还销毁，批次换序不改变参数归属。
    std::optional<RequestSamplingStream> random{}; ///< 仅本卡正温度采样时按原种子和已接受步数重建。仅接收时为空。
    bool outputInvalid{}; ///< 本代独占状态缺失或所在批次的采样失败。槽位仍独占，禁止续算和抢占重用，普通归还后移除。
    uint32_t nextDraftLimit{}; ///< 本卡上次确认的本代预测能力。缺失、未对齐或未启用时为零。
    uint32_t capacityTokens{}; ///< 初始化时确认的本代最大前向位置数。恢复前缀不重置，零表示缺少上限证据。
    RepeatHistory history{}; ///< 本代启用惩罚时独占，重入取已接受输出的末段，只在整批核对后追加。
    std::optional<uint32_t> restoredToken{}; ///< 完整恢复时借用的上一代末个已接受 ID，缩短前缀或完成首次前向后清除。

    std::optional<MtpStreams> mtpStreams{}; ///< 仅执行随机预测的采样卡持有，抢占后从已交付长度重建。
    std::vector<uint32_t> proposals{}; ///< 当前随机验证批次的全局候选 ID，与本槽的设备概率行逐一对应。

    /** 恢复输入只用于首次解码，不能当成本代新采样或阻止执行前重新协商。 */
    std::optional<uint32_t> DecodeInput() const { return sample ? sample : restoredToken; }
};
using ActiveRequests = std::map<RequestId, ActiveRequest>;

/**
 * 校验本卡已占用的设备采样槽，未参批请求也必须继续独占原位置。
 * @param active 当前模型实例中尚未确认归还的全部分配。
 * @param capacity 加载时按最大并发预留的槽数。
 * @return 首个空槽，满时返回 capacity。重复、越界或容量异常时拒绝整次操作。
 */
inline uint32_t FirstFreeSlot(const ActiveRequests &active, uint32_t capacity) {
    if (!capacity || capacity > kMaxLocalRequests) throw std::runtime_error("invalid sample capacity");
    std::array<bool, kMaxLocalRequests> used{};
    for (const auto &entry : active) {
        const auto slot = entry.second.resultSlot;
        if (slot >= capacity || used[slot]) throw std::runtime_error("invalid worker sample slot");
        used[slot] = true;
    }

    return uint32_t(std::find(used.begin(), used.begin() + capacity, false) - used.begin());
}

/**
 * 按原始申请核对完成结果，完整恢复证明到达后才发布新上下文或替换前缀重试记录。
 * @param active 本卡活动请求表，仅在核对完成时更新。
 * @param model 当前模型的词表与本卡容量。
 * @param cmd 提交时固定的请求标识、恢复预算与采样参数。
 * @param slot 初始化前选定的本卡采样槽号。
 * @param info 执行器完成后返回的实际占用及进度。
 * @param draw 仅本卡负责非贪心抽样时建立请求的随机流。
 * @param history 移交模型输入前从已接受输出恢复。前缀重试保留原来的历史。
 * @param replay 重新准入时交给执行器的只读输入，仅用于核实完整恢复后的首个解码位置。
 * @return 本卡完整回执。身份、活动记录或资源不一致时隔离。
 */
inline ExecutorReply FinishBegin(ActiveRequests &active, const ModelInfo &model, ExecutorCommand &cmd,
                                 uint32_t slot, BeginInfo info, bool draw, const RepeatHistory &history = RepeatHistory{},
                                 const TokenBufferRef &replay = TokenBufferRef{}) {
    ExecutorReply reply{model.vocabSize};
    if (!(info.key == cmd.key) || !info.context || info.contextPool.empty() ||
        info.restoredTokens > cmd.restoreLimit || info.restoredTokens % 128 ||
        info.usage.pages != info.restoredTokens / 128 || info.usage.slots != 1 || info.cancelled)
        throw ExecutorFailure({ExecutorCode::INVALID_STATE, ErrorScope::Worker,
                               "unexpected initialized context", cmd.key});
    // 原请求重新协商时可以更换自己的上下文，但不能借用同池其他活动请求的独占记录。
    for (const auto &item : active) {
        const auto &owner = item.second.begin;
        if (!(owner.key == cmd.key) && owner.context == info.context && owner.contextPool == info.contextPool)
            throw ExecutorFailure({ExecutorCode::RESOURCE_UNKNOWN, ErrorScope::Worker,
                                   "context already owned by another request", cmd.key});
    }
    if (info.sharedPages > info.usage.pages || info.usage.pages - info.sharedPages > cmd.restorePages)
        throw ExecutorFailure({ExecutorCode::RESOURCE_UNKNOWN, ErrorScope::Worker,
                               "unexpected prefix page usage", cmd.key});
    if (info.declinedPrefix && (info.declinedPrefix > cmd.restoreLimit ||
        info.declinedPrefix % 128 || info.restoredTokens || info.usage.bytes))
        throw ExecutorFailure({ExecutorCode::RESOURCE_UNKNOWN, ErrorScope::Worker,
                               "unconfirmed prefix rollback", cmd.key});
    if ((info.safePages && (!info.readyPages || *info.safePages < *info.readyPages)) ||
        (info.readyPages && (!cmd.CanReportRestoreRoom() || info.declinedPrefix ||
         uint64_t(info.safePages.value_or(*info.readyPages)) + info.usage.pages > model.capacity.pages)))
        throw ExecutorFailure({ExecutorCode::RESOURCE_UNKNOWN, ErrorScope::Worker,
                               "invalid post-restore KV capacity", cmd.key});
    reply.declinedPrefix = info.declinedPrefix;
    reply.readyPages = info.readyPages;
    reply.safePages = info.safePages;
    reply.computed = info.restoredTokens;
    reply.sharedPages = info.sharedPages;
    if (info.sharedPages) {
        const auto source = active.find(info.sharedWith.uuid);
        if (source == active.end() || source->first == cmd.key.uuid || !(source->second.begin.key == info.sharedWith) ||
            info.sharedPages > source->second.computed / 128)
            throw ExecutorFailure({ExecutorCode::INVALID_STATE, ErrorScope::Worker,
                                   "unknown shared prefix source", cmd.key});
        reply.sharedWith.push_back(info.sharedWith);
    } else if (!(info.sharedWith == RequestKey{})) {
        throw ExecutorFailure({ExecutorCode::INVALID_STATE, ErrorScope::Worker,
                               "unexpected shared prefix source", cmd.key});
    }
    reply.usage = info.usage;

    if (cmd.retryPrefix) {
        // 本次尚未进行任何前向，保留原槽位、停止条件、已接受步数和随机流。
        const auto current = active.find(cmd.key.uuid);
        if (current == active.end() || !(current->second.begin.key == cmd.key) ||
            current->second.resultSlot != slot || current->second.sample ||
            current->second.computed != current->second.begin.restoredTokens ||
            cmd.retryPrefix != (current->second.begin.declinedPrefix ? current->second.begin.declinedPrefix :
                                                                      current->second.begin.restoredTokens))
            throw ExecutorFailure({ExecutorCode::INVALID_STATE, ErrorScope::Worker,
                                   "stale prefix completion", cmd.key});
        current->second.begin = std::move(info);
        current->second.computed = reply.computed;
        current->second.restoredToken.reset();
        return reply;
    }
    ActiveRequest request{info, info.restoredTokens, std::nullopt, cmd.step, slot,
                                       std::move(cmd.guard), cmd.sampling};
    request.capacityTokens = cmd.capacity;
    if (cmd.step && info.restoredTokens) {
        if (!replay || cmd.step >= replay->size() || info.restoredTokens >= replay->size() ||
            replay->back() >= model.vocabSize)
            throw std::runtime_error("invalid restored generation history");
        if (CanResumeDecode(cmd.key, cmd.step, replay->size(), info.restoredTokens))
            request.restoredToken = replay->back();
    }
    if (cmd.sampling.Penalizes()) {
        if (history.count != std::min<uint64_t>(cmd.step, RepeatHistory::window))
            throw std::runtime_error("missing replay sampling history");
        request.history = history;
    }
    if (draw)
        request.random.emplace(cmd.sampling.seed, uint32_t(cmd.step));
    if (slot >= model.capacity.slots || slot != FirstFreeSlot(active, model.capacity.slots) ||
        !active.emplace(cmd.key.uuid, std::move(request)).second)
        throw ExecutorFailure({ExecutorCode::INVALID_STATE, ErrorScope::Worker,
                               "stale request completion", cmd.key});
    return reply;
}

/**
 * 对照本卡活动表核实执行器的按请求查询。只读借用两份记录，不更新进度或归还状态。
 * @param active Worker 在初始化、计算和归还回执后维护的本卡活动表。
 * @param key 原查询目标。零代次只按 UUID 定位当前分配。
 * @param result 执行器对同一目标返回的快照或错误。
 * @return 命中并一致时返回空，两份记录均确认未命中时返回操作级错误码。其余差异须隔离。
 */
inline std::optional<ExecutorCode> CheckRequestQuery(const ActiveRequests &active, const RequestKey &key,
                                                     const Result<StateSnapshot> &result) {
    if (key.uuid == RequestId{}) throw std::invalid_argument("missing query UUID");
    const auto found = active.find(key.uuid);
    if (found != active.end() && (found->second.begin.key.uuid != key.uuid ||
                                  !found->second.begin.key.generation || !found->second.begin.context))
        throw std::runtime_error("inconsistent request query index");
    const auto *error = std::get_if<ExecutorError>(&result);
    if (error && (error->scope != ErrorScope::Operation || error->nativeCode ||
                  (error->code != ExecutorCode::REQUEST_NOT_FOUND && error->code != ExecutorCode::GENERATION_MISMATCH)))
        Require(result); // 保留隔离原因及原始诊断，不能降级为一次查询未命中。

    if (found == active.end() || (key.generation && key.generation != found->second.begin.key.generation)) {
        const auto expected = found == active.end() ? ExecutorCode::REQUEST_NOT_FOUND :
                                                     ExecutorCode::GENERATION_MISMATCH;
        if (error && error->code == expected && (!error->key || *error->key == key) && !error->usage)
            return expected;
        throw std::runtime_error("inconsistent request query failure");
    }

    const auto &record = found->second;
    const auto *state = std::get_if<StateSnapshot>(&result);
    if (!state || !state->loaded || !state->request || !state->usage || state->storage ||
        !(state->request->key == record.begin.key) || state->request->tokens != record.computed ||
        state->usage->slots != 1 || state->usage->slots != record.begin.usage.slots ||
        state->usage->pages != record.begin.usage.pages || state->usage->bytes != record.begin.usage.bytes)
        throw std::runtime_error("inconsistent request query snapshot");
    return std::nullopt;
}

/**
 * 确认本次分配已归还后，撤销 Worker 对其上下文、采样结果和进度的引用。
 * @param active 本卡活动请求表。只有已收到完整归还凭证的当前代次可以移除。
 * @param expected 原指令的请求 UUID 和代次。
 * @param receipt 执行器核实后返回的本次归还或已保存的历史成功记录。
 * @return 首次移除返回 true。已移除或已换代的重复确认返回 false。回执冲突时保留原表并抛异常。
 */
inline bool ConfirmRelease(ActiveRequests &active, const RequestKey &expected, const ReleaseInfo &receipt) {
    if (!(receipt.key == expected) || !expected.generation || expected.uuid == RequestId{} ||
        receipt.returned.empty())
        throw std::runtime_error("invalid release receipt");
    const auto found = active.find(expected.uuid);
    if (found == active.end()) return false;

    const auto &begin = found->second.begin;
    if (begin.key.generation > expected.generation) return false;
    if (!ContextReturned(begin, receipt)) throw std::runtime_error("release context mismatch");
    if (receipt.sharedPages > begin.usage.pages) throw std::runtime_error("excess shared pages on release");

    // 其他池允许复用数字编号，但扩展回执不能归还或解除其他请求仍在使用的独占上下文。
    for (const auto &item : active) {
        if (item.first == expected.uuid) continue;
        const auto &owner = item.second.begin;
        for (const auto *list : {&receipt.returned, &receipt.detached})
            for (const auto &ref : *list)
                if (ref.id == owner.context && ref.pool == owner.contextPool)
                    throw std::runtime_error("release references another active context");
    }
    active.erase(found);
    return true;
}

/**
 * Worker 控制线程独占的一次普通归还。只有完成句柄交付有效回执后才能核销活动表，
 * 进行中时仍保留原上下文和采样槽。句柄借用的模型实例必须晚于本对象销毁。
 */
class ReleaseWatch {
    ExecutorCommand command;            ///< 原始归还操作、请求 UUID 和代次，保留至最终回执编码。
    Completion<ReleaseInfo> operation;  ///< 执行器只调用一次，后续仅非阻塞检查同一句柄。

public:
    ReleaseWatch(ExecutorCommand original, Completion<ReleaseInfo> pending)
        : command(std::move(original)), operation(std::move(pending)) {
        if (command.op != ExecutorOp::EndRequest) throw std::logic_error("expected normal release");
    }

    /** 借用原始命令生成最终应答，不允许补发改写请求身份或原因。 */
    const ExecutorCommand &Command() const { return command; }

    /** 禁止在归还期间复用该请求的行或开始新代次。 */
    bool Owns(const RequestKey &request) const { return command.key.uuid == request.uuid; }

    /**
     * 核对实际归还的使用权，重复确认不再次报告共享页变化。
     * @param active 本卡活动记录，完成前绝不撤销。
     * @param vocab 已加载模型的完整词表大小。
     * @return 尚未完成时为空。回执冲突或执行器失败时抛异常并保留活动记录。
     */
    std::optional<ExecutorReply> Poll(ActiveRequests &active, uint32_t vocab) {
        auto result = operation.TryTake();
        if (!result) return std::nullopt;
        auto receipt = Require(std::move(*result));
        ExecutorReply reply{vocab};
        if (ConfirmRelease(active, command.key, receipt)) {
            reply.sharedPages = receipt.sharedPages;
            reply.readyPages = receipt.readyPages;
            reply.safePages = receipt.safePages;
        }
        return reply;
    }
};

/**
 * 提交一次抢占释放，独立于普通回收。原代的槽位须保留到完成回执通过校验。
 * @param active 当前 Worker 的活动表，旧代请求由执行器核对历史回执。
 * @param executor 当前模型的本卡实例。
 * @param release 只携带原代次、计算和采样边界。
 * @return 执行器接受的提交。提交前拒绝通过公共错误反馈。
 */
inline BatchSubmission SubmitPreempted(const ActiveRequests &active, IModelExecutor &executor,
                                        const AllocationRelease &release) {
    const auto found = active.find(release.key.uuid);
    if (found != active.end()) {
        const auto &req = found->second;
        if ((req.begin.key == release.key && req.outputInvalid) ||
            req.begin.key.generation < release.key.generation ||
            (req.begin.key == release.key &&
             (req.computed != release.point.computed || req.accepted != release.point.accepted)))
            throw std::runtime_error("unexpected preemption boundary");
    }

    BatchInput input;
    input.release = release;
    return Require(executor.ExecuteBatch(std::move(input)));
}

/**
 * 抢占释放完成时按原指令核对设备回执。仅首次核销可报告共享页和最新可用容量。
 * @param active 本卡原始活动记录，校验失败时保留。
 * @param key 提交时的请求与资源代次。
 * @param report 仅允许包含释放结果。
 * @param logits 释放操作不得混入采样行。
 * @param reply 由 Worker 编码回传的本卡占用变化。
 */
inline void FinishPreempted(ActiveRequests &active, const RequestKey &key, const BatchReport &report,
                            const std::optional<LogitsView> &logits, ExecutorReply &reply) {
    if (logits || !report.items.empty() || !report.release || report.readyPages || report.safePages)
        throw std::runtime_error("missing or mixed preemption receipt");
    if (ConfirmRelease(active, key, *report.release)) {
        reply.sharedPages = report.release->sharedPages;
        reply.readyPages = report.release->readyPages;
        reply.safePages = report.release->safePages;
    }
}

/**
 * 单个 Worker 在批次提交到完成期间保留的采样槽映射。只记录本地地址和真实行的槽号，
 * 不持有设备内存，不写入控制消息，也不把采样目标交给模型执行器。
 */
struct SampleBindings {
    const float *base{}; ///< 借用加载期 FP32 结果区的首地址，前向和采样结束前必须保持有效。
    uint32_t capacity{}; ///< 结果槽个数，不含 MTP 尾部的临时位置。
    size_t count{}; ///< 实际提交行数，不含补齐和撤销位置。无本地请求的 EP 卡为零。
    std::array<uint32_t, kMaxLocalRequests> slots{}; ///< 按提交行顺序保留的独占目标，只读前 count 项。

    /**
     * 在任何一次采样或随机流推进前核对整批，含尚未读取旧 Token 的首轮采样和未调度的占用。
     * @param input 随完成句柄保留的本轮原始映射，按压缩后的真实行排列。
     * @param active 本卡当前请求表，归还后旧代次不能重新绑定。
     * @param results 此时的 FP32 采样区，只比较地址，不从设备回读。
     * @param available 当前加载的请求槽数。映射失配时中止整批，不写入其他请求。
     */
    void Check(const BatchInput &input, const ActiveRequests &active, const float *results, uint64_t available) const {
        if (!base || results != base || available != capacity || count != input.items.size() || count > capacity)
            throw std::runtime_error("changed worker sample storage");
        FirstFreeSlot(active, capacity);
        for (size_t i = 0; i < count; ++i) {
            const auto &item = input.items[i];
            const auto found = active.find(item.key.uuid);
            if (found == active.end() || !(found->second.begin.key == item.key) ||
                found->second.begin.context != item.context || found->second.outputInvalid ||
                found->second.resultSlot != slots[i])
                throw std::runtime_error("changed worker sample binding");

            if (item.phase == Phase::Decode) {
                if (item.decodeToken != base + slots[i] || !item.decodeId || item.decodeId != found->second.DecodeInput())
                    throw std::runtime_error("changed worker decode source");
            } else if (item.decodeToken || item.decodeId) {
                throw std::runtime_error("unexpected prefill sample source");
            }
        }
    }
};

/**
 * 按本轮指令生成独立的批次映射，不借用活动表中的地址。
 * @param plans 已由协议排除重复 UUID 并校验范围的有序计划。
 * @param active 控制线程当前持有的请求与本卡上下文。
 * @param results 本卡加载期分配的 FP32[capacity]。本轮前向完成前不写入新结果。
 * @param capacity 本卡采样槽总数。
 * @param mtpLimit 本次加载允许的候选上限。普通解码和可撤销提前提交传零。
 * @param bindings 整批预检通过后保存目标槽。仅预检提前计划时允许省略，异常时不覆盖调用方快照。
 * @return 保留到完成时的提交快照。仅 Decode 项引用本代上一步已确认的设备采样结果。
 */
inline BatchInput PrepareBatch(const std::vector<ExecutorCommand> &plans, const ActiveRequests &active,
                               const float *results, uint32_t capacity, uint32_t mtpLimit = 0,
                               SampleBindings *bindings = nullptr) {
    if (!results) throw std::runtime_error("missing worker sample storage");
    FirstFreeSlot(active, capacity);
    if (plans.size() > capacity) throw std::runtime_error("batch exceeds worker sample capacity");
    SampleBindings next{results, capacity, plans.size()};

    BatchInput batch;
    batch.items.reserve(plans.size());
    uint32_t offset = 0;
    for (const auto &cmd : plans) {
        const auto found = active.find(cmd.key.uuid);
        if (cmd.release)
            throw ExecutorFailure({ExecutorCode::INVALID_ARGUMENT, ErrorScope::Request, "release in compute batch", cmd.key});
        if (found == active.end())
            throw ExecutorFailure({ExecutorCode::REQUEST_NOT_FOUND, ErrorScope::Request, "unknown worker request", cmd.key});
        const auto &req = found->second;
        if (!(req.begin.key == cmd.key))
            throw ExecutorFailure({ExecutorCode::GENERATION_MISMATCH, ErrorScope::Request,
                                   "stale worker generation", cmd.key});
        if (req.outputInvalid || !req.begin.context || req.begin.declinedPrefix || cmd.start != req.computed)
            throw ExecutorFailure({ExecutorCode::INVALID_STATE, ErrorScope::Request,
                                   "invalid worker execution key or position", cmd.key});

        BatchItem item{cmd.key, req.begin.context, cmd.phase, offset, cmd.count, cmd.start, std::nullopt};
        item.prepareDraft = mtpLimit && req.guard.has_value();
        if (cmd.step) {
            if (cmd.step - 1 != req.accepted)
                throw ExecutorFailure({ExecutorCode::INVALID_STATE, ErrorScope::Request, "unexpected worker sample step", cmd.key});
            item.sampleStep = cmd.step;
        }
        if (cmd.draftCount) {
            if (cmd.draftCount > mtpLimit || cmd.draftCount > req.nextDraftLimit || cmd.phase != Phase::Decode || cmd.trace || !req.guard ||
                !cmd.start || uint64_t(cmd.start) + cmd.count > kMaxProcessPositions)
                throw ExecutorFailure({ExecutorCode::UNSUPPORTED, ErrorScope::Request, "unsupported worker mtp plan", cmd.key});
            item.draftCount = cmd.draftCount;
        }
        if (req.restoredToken && (cmd.phase != Phase::Decode || cmd.draftCount))
            throw ExecutorFailure({ExecutorCode::INVALID_STATE, ErrorScope::Request, "expected ordinary decode after full restoration", cmd.key});
        if (cmd.phase == Phase::Decode) {
            if (!req.DecodeInput() || !req.accepted || !cmd.step || uint64_t(cmd.draftCount) + 1 != cmd.count)
                throw ExecutorFailure({ExecutorCode::INVALID_STATE, ErrorScope::Request, "missing per-request decode token", cmd.key});
            item.decodeToken = results + req.resultSlot;
            item.decodeId = req.DecodeInput();
        }
        if (bindings) next.slots[batch.items.size()] = req.resultSlot;
        batch.items.push_back(std::move(item));
        offset += cmd.count;
    }
    // 仅整批身份、依赖和代次都通过校验后发布，拒绝尾行时保留调用方原有快照。
    if (bindings) *bindings = next;
    return batch;
}

/**
 * 本代依赖已由 PrepareBatch 确认。到期或前一采样命中停止条件时，只移除该请求。
 * @param plans 已检查身份、位置和采样来源的本卡计划。
 * @param active 本卡活动表。中间 Prefill 不从结果槽推断停止条件。
 * @param nowNs 同主机单调时钟纳秒数。
 * @return 执行前须跳过的原始行号掩码，不作为资源归还确认。
 */
inline uint32_t StoppedRows(const std::vector<ExecutorCommand> &plans, const ActiveRequests &active, uint64_t nowNs) {
    if (plans.empty() || plans.size() > kMaxLocalRequests) throw std::runtime_error("invalid continuation size");
    uint32_t skipped = 0;
    for (size_t i = 0; i < plans.size(); ++i) {
        const auto &cmd = plans[i];
        const auto &req = active.at(cmd.key.uuid);
        if (!req.guard || cmd.trace) throw std::runtime_error("unguarded continuation");
        const auto &guard = *req.guard;
        if ((guard.deadlineNs && guard.deadlineNs <= nowNs) ||
            (cmd.phase == Phase::Decode && req.DecodeInput() &&
             std::find(guard.eos.begin(), guard.eos.end(), *req.DecodeInput()) != guard.eos.end()))
            skipped |= 1u << i;
    }
    return skipped;
}

/**
 * 在多卡提前续算前核对执行行。取消和到期在各卡的观察时刻可能不同，必须先取有效行交集。
 * @param count 各卡收到的原始行数，掩码中的低位对应较早的行。
 * @param skipped 本卡确定失效的行，包含前一采样的停止条件，任何卡都不能恢复这些行。
 * @param intersect 对连续的 uint8 标记原位取全组最小值，所有卡均须参与，包括本卡全跳过的情况。
 * @return 各卡统一跳过的位置。非法标记或本卡失效行被恢复时抛异常，禁止继续前向。
 */
template<class Intersect>
uint32_t AgreeContinuation(size_t count, uint32_t skipped, Intersect intersect) {
    if (!count || count > kMaxLocalRequests || (skipped >> count))
        throw std::runtime_error("invalid local continuation mask");

    std::array<uint8_t, kMaxLocalRequests> allowed{};
    for (size_t i = 0; i < count; ++i) allowed[i] = (skipped & (1u << i)) ? 0 : 1;
    intersect(allowed.data(), count);

    for (size_t i = 0; i < count; ++i) {
        if (allowed[i] > 1 || (allowed[i] && (skipped & (1u << i))))
            throw std::runtime_error("invalid collective continuation mask");
        if (!allowed[i]) skipped |= 1u << i;
    }
    return skipped;
}

/**
 * 逐行提交验证结果。贪心直接匹配。随机拒绝时残差在候选处为零，补采样必然与候选不同。
 * @param verification 当前模型本卡持有的候选和提交回调。候选须已在参与卡间保持一致。
 * @param eos 该代请求的停止词，命中后不再改写设备结果槽。
 * @param first 本请求在主模型分数矩阵中的首行。
 * @param sample 按绝对行号执行已有的本卡采样及必要广播。
 * @param reply 暂存输出及保留位置。实际资源确认后才可交付。
 */
template<class Draw>
void AcceptVerifiedPrefix(const MtpVerification &verification, const std::vector<uint32_t> &eos, size_t first,
                          Draw sample, ExecutorReply &reply) {
    const auto &drafts = verification.candidates;
    auto &output = reply.verified.emplace();
    output.prefix.reserve(drafts.size());
    for (size_t j = 0; j <= drafts.size(); ++j) {
        const uint32_t token = sample(first + j);
        if (token >= reply.vocab) throw std::runtime_error("invalid verified token");
        const bool match = j < drafts.size() && drafts[j] == token;
        if (match) ++output.accepted;
        if (!match || std::find(eos.begin(), eos.end(), token) != eos.end()) {
            reply.token = token;
            reply.computed -= uint32_t(drafts.size() - j);
            return;
        }
        output.prefix.push_back(token);
    }
}

/**
 * 按提交时的映射核对整批进度、页增量与采样行，所有采样成功后再统一更新 Worker 的活动表。
 * 对已同步且可隔离的非有限分数仅保留实际占用，全批禁止重试。设备状态和已消耗的随机数
 * 不在此回滚，其他异常沿用 Worker 隔离流程。
 * @param active 仅当前控制线程可修改的记录，回填前重新按原身份和起点定位。
 * @param submitted 保留的本轮批次快照，批内位置不得用于查找下一轮的请求。
 * @param report 按提交顺序返回的完成记录，整批消费一次。
 * @param logits 仅需采样的项占行，FP32 矩阵按物理跨度存放，有效列从本卡分片起点开始。
 * @param vocab 本卡应返回的词表范围。回复和采样 ID 使用全局词表。
 * @param sample 接收批内序号、紧凑采样行号和暂存应答，返回实际采样 ID。
 * @param isolateSampling 仅独立多请求批次可在设备已同步且无共享缓存时报告非有限分数。
 * @param confirm 通信组本卡状态检查。前向完成后、最后一行采样完成后分别执行，单卡可省略。
 *                抛出异常即停止交付，禁止更新活动表或按可隔离故障回执。
 * @param mtpLimit 已协商的本卡候选上限，禁止没有已对齐输入的请求声明下一步可预测。
 * @return 按原计划排列的应答。已隔离的采样故障只登记实际前向占用，不提交任何输出。
 */
template<class Sample>
std::vector<ExecutorReply> FinishBatch(ActiveRequests &active, const BatchInput &submitted, BatchReport report,
                                       const std::optional<LogitsView> &logits,
                                       const VocabularyShard &vocab, Sample sample, bool isolateSampling = false,
                                       const std::function<void()> &confirm = nullptr, uint32_t mtpLimit = 0) {
    const auto &items = submitted.items;
    // 先核对所有故障及原占用，再允许任何一行读取分数或推进随机流。
    size_t rows = 0;
    if (report.items.size() != items.size()) throw std::runtime_error("unexpected completed batch");
    for (size_t i = 0; i < items.size(); ++i) {
        const auto &item = items[i];
        if (const auto *error = std::get_if<ExecutorError>(&report.items[i].second)) {
            if (!submitted.allowInputRejection || submitted.graphRows || submitted.expertRows ||
                items.size() < 2 || !error->inputRejected ||
                (item.phase != Phase::Prefill && item.phase != Phase::Decode) ||
                (error->code != ExecutorCode::INVALID_ARGUMENT && error->code != ExecutorCode::INVALID_STATE) ||
                error->scope != ErrorScope::Request || !error->key || !(*error->key == item.key) ||
                !(report.items[i].first == item.key) || error->nativeCode || !error->usage ||
                error->message.empty() || error->message.size() > 4096 || error->message.find('\0') != std::string::npos)
                throw ExecutorFailure(*error);
        } else if (item.sampleStep) {
            if (item.draftCount && (item.phase != Phase::Decode || !item.start ||
                uint64_t(item.draftCount) + 1 != item.count || uint64_t(item.start) + item.count > kMaxProcessPositions))
                throw std::runtime_error("invalid verification range");
            rows += 1 + item.draftCount;
        } else if (item.draftCount) throw std::runtime_error("missing verification step");
    }
    if (!vocab.Valid() || submitted.release || report.release || items.empty() || items.size() > kMaxLocalRequests ||
        bool(logits) != bool(rows))
        throw std::runtime_error("unexpected completed batch");
    if (logits && (logits->rows.size() != rows || logits->vocabBegin != vocab.begin ||
                   logits->vocabCount != vocab.count || logits->stride < vocab.count || !logits->buffer.data ||
                   logits->buffer.bytes < uint64_t(rows) * logits->stride * sizeof(float)))
        throw std::runtime_error("invalid batch logits");

    const auto resolve = [&](const BatchItem &item) {
        const auto found = active.find(item.key.uuid);
        if (found == active.end() || !(found->second.begin.key == item.key) ||
            found->second.begin.context != item.context || found->second.computed != item.start ||
            (item.sampleStep && (!*item.sampleStep || *item.sampleStep - 1 != found->second.accepted)))
            throw std::runtime_error("stale worker batch result");
        return &found->second;
    };
    const ResidentKVLimit layout{0, 128};
    std::vector<ExecutorReply> replies(items.size());
    size_t row = 0;
    for (size_t i = 0; i < items.size(); ++i) {
        const auto &item = items[i];
        const auto &req = *resolve(item);
        if (const auto *error = std::get_if<ExecutorError>(&report.items[i].second)) {
            // 独占状态丢失须有上一步进度和原持有量，不能混同普通 Decode 容量耗尽。
            // 核验在等待分数和推进任何一行随机流之前完成，不能用执行器的错误文本替代证据。
            const bool missing = error->code == ExecutorCode::INVALID_STATE;
            if (missing && (!item.start || !item.count || item.draftCount || item.prepareDraft ||
                            uint64_t(item.start) + item.count > req.capacityTokens ||
                            req.begin.usage.pages != layout.Required(item.start)))
                throw std::runtime_error("unconfirmed missing request state");
            if (item.phase == Phase::Decode &&
                (!item.start || item.start >= kMaxProcessPositions || (!missing && item.start != req.capacityTokens) ||
                 item.count != 1 || item.draftCount || item.prepareDraft || !item.sampleStep || *item.sampleStep < 2 ||
                 !req.DecodeInput() || item.decodeId != req.DecodeInput() ||
                 !item.decodeToken || req.begin.usage.pages != layout.Required(item.start)))
                throw std::runtime_error("unconfirmed decode capacity rejection");
            const auto &usage = req.begin.usage;
            if (usage.slots != 1 || error->usage->pages != usage.pages || error->usage->slots != usage.slots ||
                error->usage->bytes != usage.bytes)
                throw std::runtime_error("changed allocation on rejected input");
            replies[i].missingState = missing;
            replies[i].rejectedInput = error->message;
            replies[i].computed = item.start;
            replies[i].vocab = vocab.total;
            continue;
        }
        const auto &progress = std::get<ItemProgress>(report.items[i].second);
        if (!(report.items[i].first == item.key) || progress.count != item.count || progress.start != item.start ||
            progress.logitsRow.has_value() != item.sampleStep.has_value())
            throw std::runtime_error("unexpected executor progress");
        // 普通追加和候选验证只能新增 KV 页。先核对整批，避免末行异常时前面的请求已消耗随机数。
        const auto &held = req.begin.usage;
        if (held.slots != 1 || !layout.Matches(item.start, held.pages, req.begin.sharedPages) ||
            progress.allocated.pages != layout.Additional(item.start, item.count) ||
            progress.allocated.slots || progress.allocated.bytes || progress.released.pages ||
            progress.released.slots || progress.released.bytes)
            throw std::runtime_error(item.draftCount ? "invalid verification allocation" : "invalid batch KV allocation");
        if (progress.nextDraftLimit && (!item.sampleStep || !req.guard ||
                                        progress.nextDraftLimit > mtpLimit))
            throw std::runtime_error("invalid next mtp limit");
        replies[i].nextDraftLimit = progress.nextDraftLimit;
        if (bool(progress.verification) != bool(item.draftCount))
            throw std::runtime_error("missing or unexpected verification");
        if (progress.verification) {
            const auto &verified = *progress.verification;
            if (!req.guard || !verified.retain ||
                (req.sampling.temperature > 0 && req.proposals != verified.candidates) ||
                verified.candidates.size() != item.draftCount ||
                std::any_of(verified.candidates.begin(), verified.candidates.end(),
                            [&](auto id) { return id >= vocab.total; }))
                throw std::runtime_error("invalid verification candidates");
            isolateSampling = false;
        }
        if (item.sampleStep) {
            if (*progress.logitsRow != row) throw std::runtime_error("sample row mismatch");
            for (uint32_t n = 0; n <= item.draftCount; ++n, ++row) {
                if (!(logits->rows[row].key == item.key) || logits->rows[row].step != *item.sampleStep + n)
                    throw std::runtime_error("sample row mismatch");
            }
        }
        replies[i].computed = item.start + item.count;
        replies[i].usage.pages = progress.allocated.pages;
        replies[i].vocab = vocab.total;
    }

    if (logits && logits->buffer.wait) logits->buffer.wait();
    if (confirm) confirm();
    uint32_t failed = 0;
    row = 0;
    for (size_t i = 0; i < items.size(); ++i) {
        if (!items[i].sampleStep || !replies[i].rejectedInput.empty()) continue;
        try {
            if (items[i].draftCount) {
                const auto &verified = *std::get<ItemProgress>(report.items[i].second).verification;
                const auto &guard = resolve(items[i])->guard;
                if (!guard) throw std::runtime_error("lost verification stop conditions");
                const auto eos = guard->eos;
                AcceptVerifiedPrefix(verified, eos, row, [&](size_t source) { return sample(i, source, replies[i]); }, replies[i]);
                row += items[i].count;
            } else {
                replies[i].token = sample(i, row++, replies[i]);
            }
        } catch (const NonfiniteLogits &) {
            // 当前行保留值已随原广播抵达所有卡。不能再读取同批其他分数或交付已暂存的结果。
            if (!isolateSampling || items.size() < 2 || report.readyPages || report.safePages ||
                std::any_of(replies.begin(), replies.end(), [](const auto &r) { return !r.rejectedInput.empty(); }))
                throw;
            failed = uint32_t(i + 1);
            break;
        }
        if (replies[i].token >= vocab.total) throw std::runtime_error("invalid sampled token");
    }

    // 非有限分数标记也依赖广播。通信失败时不得把整组故障降为可隔离的采样失败。
    if (row && confirm) confirm();

    // 共享页和回载会影响可用量。只有验证行全部完成回退后，才能取得整批的实际页数。
    const bool verifying = std::any_of(items.begin(), items.end(), [](const auto &item) { return item.draftCount; });
    if ((verifying && (report.readyPages || report.safePages)) != bool(report.retainedRoom))
        throw std::runtime_error("missing or unexpected verification page accounting");

    // 整批采样成功才允许模型提交缓存。任何回退失败均令本批失效，不发布部分进度。
    for (size_t i = 0; i < items.size(); ++i) {
        if (!replies[i].verified) continue;
        auto &reply = replies[i];
        const auto &req = *resolve(items[i]);
        const auto previous = req.begin.usage;
        auto &verification = *std::get<ItemProgress>(report.items[i].second).verification;
        const auto final = verification.retain(reply.computed);
        if (final.slots != 1 || final.bytes != previous.bytes || final.pages != layout.Required(reply.computed) ||
            final.pages < previous.pages || final.pages - previous.pages > reply.usage.pages)
            throw std::runtime_error("unconfirmed retained verification prefix");
        reply.usage.pages = final.pages - previous.pages;
    }

    if (report.retainedRoom) {
        const auto [ready, safe] = report.retainedRoom();
        if (ready > safe) throw std::runtime_error("invalid retained page accounting");
        report.readyPages = ready;
        report.safePages = safe;
    }

    // 等待和采样都已结束。此处到回填之间不调用外部代码，也不保留跨轮指针。
    std::array<ActiveRequest *, kMaxLocalRequests> targets{};
    for (size_t i = 0; i < items.size(); ++i) {
        const auto &item = items[i];
        targets[i] = resolve(item);
        const auto pages = replies[i].usage.pages;
        replies[i].usage = targets[i]->begin.usage;
        if (pages > UINT64_MAX - replies[i].usage.pages) throw std::runtime_error("invalid page increment");
        replies[i].usage.pages += pages;
        if (failed) {
            if (targets[i]->guard || targets[i]->begin.sharedPages || !replies[i].logits.empty() ||
                replies[i].usage.pages != layout.Required(replies[i].computed) || replies[i].usage.slots != 1)
                throw std::runtime_error("unsafe batch sampling failure");
            replies[i].token = 0;
            replies[i].failedSample = failed;
            replies[i].nextDraftLimit = 0;
        }
    }
    for (size_t i = 0; i < items.size(); ++i) {
        auto &req = *targets[i];
        if (!replies[i].rejectedInput.empty()) {
            if (replies[i].missingState) req.outputInvalid = true;
            continue;
        }
        req.restoredToken.reset();
        req.proposals.clear();
        req.nextDraftLimit = replies[i].nextDraftLimit;
        req.computed = replies[i].computed;
        req.begin.usage = replies[i].usage;
        if (failed) {
            req.outputInvalid = true;
            req.sample.reset();
            continue;
        }
        if (items[i].sampleStep) {
            if (req.sampling.Penalizes()) {
                if (replies[i].verified)
                    for (auto token : replies[i].verified->prefix) req.history.Push(token);
                req.history.Push(replies[i].token);
            }
            req.sample = replies[i].token;
            req.accepted = *items[i].sampleStep;
            if (replies[i].verified) req.accepted += replies[i].verified->prefix.size();
        }
    }
    replies.back().readyPages = report.readyPages;
    replies.back().safePages = report.safePages;
    return replies;
}

} // namespace weaveinfer::distributed::sync_worker

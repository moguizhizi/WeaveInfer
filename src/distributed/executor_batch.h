#pragma once

#include "distributed/executor_command.h"
#include "distributed/process_sampling.h"
#include "distributed/vocabulary.h"
#include "executor_result.h"

#include <algorithm>
#include <array>

namespace weaveinfer::distributed::sync_worker {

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
        }
        return reply;
    }
};

/**
 * 独立提交一次抢占释放。旧代或已移除的请求只能由执行器的历史回执证明已释放。
 * @param active 本卡活动上下文，核对成功前不撤销本代引用。
 * @param executor 当前 Worker 绑定的执行器，负责确认最后访问并归还本代分配。
 * @param release 已经解码的请求身份及暂停进度，不能夹带前向或采样。
 * @param reply 仅首次完成归还时转交共享引用数和空闲页数。重复收尾不得发布旧容量。
 */
inline void ReleasePreempted(ActiveRequests &active, IModelExecutor &executor, const AllocationRelease &release,
                             ExecutorReply &reply) {
    const auto found = active.find(release.key.uuid);
    if (found != active.end()) {
        const auto &req = found->second;
        if (req.begin.key.generation < release.key.generation ||
            (req.begin.key == release.key &&
             (req.computed != release.point.computed || req.accepted != release.point.accepted)))
            throw std::runtime_error("unexpected preemption boundary");
    }

    BatchInput input;
    input.release = release;
    auto submission = Require(executor.ExecuteBatch(std::move(input)));
    auto report = Completed(submission.completion);
    if (submission.logits || !report.items.empty() || !report.release || report.readyPages)
        throw std::runtime_error("missing or mixed preemption receipt");
    if (ConfirmRelease(active, release.key, *report.release)) {
        reply.sharedPages = report.release->sharedPages;
        reply.readyPages = report.release->readyPages;
    }
}

/**
 * 按本轮指令生成独立的批次映射，不借用活动表中的地址。
 * @param plans 已由协议排除重复 UUID 并校验范围的有序计划。
 * @param active 控制线程当前持有的请求与本卡上下文。
 * @param results 本卡加载期分配的 FP32[capacity]。本轮前向完成前不写入新结果。
 * @param capacity 本卡采样槽总数。
 * @return 保留到完成时的提交快照。仅 Decode 项引用本代上一步已确认的设备采样结果。
 */
inline BatchInput PrepareBatch(const std::vector<ExecutorCommand> &plans, const ActiveRequests &active,
                               const float *results, uint32_t capacity) {
    if (!results) throw std::runtime_error("missing worker sample storage");
    FirstFreeSlot(active, capacity);

    BatchInput batch;
    batch.items.reserve(plans.size());
    uint32_t offset = 0;
    for (const auto &cmd : plans) {
        const auto found = active.find(cmd.key.uuid);
        if (cmd.release || found == active.end() || !(found->second.begin.key == cmd.key) ||
            !found->second.begin.context || found->second.begin.declinedPrefix || cmd.start != found->second.computed)
            throw std::runtime_error("invalid worker execution key or position");

        const auto &req = found->second;
        BatchItem item{cmd.key, req.begin.context, cmd.phase, offset, cmd.count, cmd.start, std::nullopt};
        if (cmd.step) {
            if (cmd.step - 1 != req.accepted) throw std::runtime_error("unexpected worker sample step");
            item.sampleStep = cmd.step;
        }
        if (cmd.phase == Phase::Decode) {
            if (!req.sample || !req.accepted || !cmd.step || cmd.count != 1)
                throw std::runtime_error("missing per-request decode token");
            item.decodeToken = results + req.resultSlot;
            item.decodeId = req.sample;
        }
        batch.items.push_back(std::move(item));
        offset += cmd.count;
    }
    return batch;
}

/**
 * 本代依赖已由 PrepareBatch 确认。到期或前一采样命中停止条件时，只移除该请求。
 * @param plans 已检查身份、位置和采样来源的单卡计划。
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
            (cmd.phase == Phase::Decode && req.sample &&
             std::find(guard.eos.begin(), guard.eos.end(), *req.sample) != guard.eos.end()))
            skipped |= 1u << i;
    }
    return skipped;
}

/**
 * 按提交时的映射核对整批进度与采样行，所有采样成功后再统一更新 Worker 的活动表。
 * 只在整批成功时提交主机进度。前向已写入的设备状态和已消耗的随机数不在此回滚，
 * 异常沿用 Worker 隔离流程，禁止在同一随机流上重试失败步。
 * @param active 仅当前控制线程可修改的记录，回填前重新按原身份和起点定位。
 * @param submitted 保留的本轮批次快照，批内位置不得用于查找下一轮的请求。
 * @param report 按提交顺序返回的完成记录，整批消费一次。
 * @param logits 仅需采样的项占行，FP32 矩阵按物理跨度存放，有效列从本卡分片起点开始。
 * @param vocab 本卡应返回的词表范围。回复和采样 ID 使用全局词表。
 * @param sample 接收批内序号、紧凑采样行号和暂存应答，返回实际采样 ID。
 * @return 按原计划排列的应答。异常时本次调用不提交任何主机进度。
 */
template<class Sample>
std::vector<ExecutorReply> FinishBatch(ActiveRequests &active, const BatchInput &submitted, BatchReport report,
                                       const std::optional<LogitsView> &logits,
                                       const VocabularyShard &vocab, Sample sample) {
    const auto &items = submitted.items;
    const auto rows = size_t(std::count_if(items.begin(), items.end(), [](const auto &item) {
        return item.sampleStep.has_value();
    }));
    if (!vocab.Valid() || submitted.release || report.release || items.empty() || items.size() > kMaxLocalRequests ||
        report.items.size() != items.size() ||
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
    std::vector<ExecutorReply> replies(items.size());
    size_t row = 0;
    for (size_t i = 0; i < items.size(); ++i) {
        const auto &item = items[i];
        resolve(item);
        const auto progress = Require(std::move(report.items[i].second));
        if (!(report.items[i].first == item.key) || progress.count != item.count || progress.start != item.start ||
            progress.logitsRow.has_value() != item.sampleStep.has_value())
            throw std::runtime_error("unexpected executor progress");
        if (item.sampleStep) {
            if (*progress.logitsRow != row || !(logits->rows[row].key == item.key) ||
                logits->rows[row].step != *item.sampleStep)
                throw std::runtime_error("sample row mismatch");
            ++row;
        }
        replies[i].computed = item.start + item.count;
        replies[i].usage.pages = progress.allocated.pages;
        replies[i].vocab = vocab.total;
    }

    if (logits && logits->buffer.wait) logits->buffer.wait();
    row = 0;
    for (size_t i = 0; i < items.size(); ++i) {
        if (!items[i].sampleStep) continue;
        replies[i].token = sample(i, row++, replies[i]);
        if (replies[i].token >= vocab.total) throw std::runtime_error("invalid sampled token");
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
    }
    for (size_t i = 0; i < items.size(); ++i) {
        auto &req = *targets[i];
        req.computed = replies[i].computed;
        req.begin.usage = replies[i].usage;
        if (items[i].sampleStep) {
            req.sample = replies[i].token;
            req.accepted = *items[i].sampleStep;
        }
    }
    replies.back().readyPages = report.readyPages;
    return replies;
}

} // namespace weaveinfer::distributed::sync_worker

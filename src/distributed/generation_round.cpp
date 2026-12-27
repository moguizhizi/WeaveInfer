#include "distributed/process_generation.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <utility>

namespace weaveinfer::distributed {

namespace {
/** 本轮共享预算，仅用于无共享前缀、同页长的 TP1 路径。每个池的上限和请求位置均已逐项核对。 */
struct RoundBudget {
    ResidentKVLimit pool; ///< 单个必需页池的实际容量，同规格的 K、V 和各层不能叠加。
    uint64_t free;         ///< 已扣除活动请求占用和本轮新增量的页数，未包含任何待回收页。
    uint32_t tokens;       ///< 本轮剩余计算位置，轮末作废。
    uint32_t chunk;        ///< 单请求预热通过的最大块长，末块可更短。
    uint64_t reserved{};   ///< 只限制新准入，下一轮从已确认进度重新计算。

    /** 返回能容纳的连续位置数。尾页为本请求独占，满页后才需要新的物理页。 */
    uint32_t Allowance(uint32_t start, bool newcomer) const {
        const auto pages = newcomer && reserved >= free ? 0 : free - (newcomer ? reserved : 0);
        const auto tail = (pool.pageTokens - start % pool.pageTokens) % pool.pageTokens;
        const auto maximum = std::min(chunk, tokens);
        if (pages >= pool.Required(maximum)) return maximum;
        return uint32_t(std::min<uint64_t>(maximum, tail + pages * pool.pageTokens));
    }

    /** 以本轮实际安排的范围扣账。未安排的请求仍参与下一步增长预留。 */
    void Debit(uint32_t start, uint32_t count, uint32_t capacity) {
        if (start > capacity || count > capacity - start || count > tokens)
            throw std::logic_error("invalid scheduled generation range");
        const auto end = start + count;
        const auto pages = pool.Required(end) - pool.Required(start);
        if (pages > free) throw std::logic_error("generation page budget exceeded");
        free -= pages;
        tokens -= count;
        if (end < capacity && end % pool.pageTokens == 0) ++reserved;
    }
};

/** 严格核实单卡初始化或归还的资源证据。提交失败或回执不完整时隔离会话。 */
void Control(GenerationBackend &backend, const ExecutorCommand &cmd, uint32_t vocab) {
    const auto reply = backend.submit(cmd, GenerationInput{});
    const bool begin = cmd.op == ExecutorOp::BeginRequest;
    if (!reply || (reply->vocab && reply->vocab != vocab) || reply->computed || reply->usage.pages ||
        reply->usage.slots != (begin ? 1u : 0u) || (!begin && reply->usage.bytes))
        throw std::runtime_error("unconfirmed request resource change");
}
} // namespace

/**
 * 仅在本轮没有任何可计算位置时按优先级和实际准入顺序选择释放对象。这里没有共享页和待清理分配，
 * 所有请求的最小下一步都是一个位置。非空满页归还后，至少一个同伴可继续计算。
 */
void ProcessGeneration::PreemptLatest() {
    if (running.size() < 2) throw std::runtime_error("no viable generation under confirmed KV capacity");
    const auto victim = std::max_element(running.begin(), running.end(), [](const auto &a, const auto &b) {
        const auto &left = a.second.ticket.priority;
        const auto &right = b.second.ticket.priority;
        if (left < right) return true;
        if (right < left) return false;
        return a.second.admission < b.second.admission;
    });
    auto &item = victim->second;
    auto &request = item.request;
    const auto key = request.Key();
    if (!request.Counts().computed || request.Counts().generated != item.result.tokenIds.size())
        throw std::logic_error("unrecoverable preemption history");

    request.Preempt(key);
    Control(backend, request.PlanPreemptRelease(), confirmed.vocab);
    request.Quiescent(key, 0);
    request.Released(key, 0);
    queue.Insert(item.ticket, AdmissionTicket::Clock::now());
    positions.emplace(item.sequence, victim->first);
    waiting.insert(running.extract(victim));
}

/**
 * 按续算、预留、准入的顺序组织一个副本的实际计算批次。
 * @param events 只在控制线程查询请求的取消及诊断要求。
 * @param commands 追加按执行顺序排列的指令，与返回的请求序号一一对应。
 * @return 本轮入选的原入队序号，跨轮不使用可变化的批内下标定位。
 */
std::vector<uint64_t> ProcessGeneration::SelectRound(const GenerationEvents &events,
                                                      std::vector<ExecutorCommand> &commands) {
    std::vector<uint64_t> selected;
    auto plan = [&](RoundBudget &room, uint64_t order, bool newcomer, uint32_t maximum = UINT32_MAX) {
        auto &item = running.at(order);
        const auto start = item.request.Counts().computed;
        const auto capacity = uint32_t(item.prompt.size()) + item.options.maxNewTokens - 1;
        const auto size = std::min(maximum, room.Allowance(start, newcomer));
        if (!size) {
            room.Debit(start, 0, capacity);
            return;
        }
        auto cmd = PlanGenerationStep(item.request, size, events.trace && events.trace(item.sequence));
        room.Debit(start, cmd.count, capacity);
        selected.push_back(order);
        commands.push_back(std::move(cmd));
    };

    for (unsigned attempt = 0; attempt < 2; ++attempt) {
        RoundBudget room{limit, limit.pages, budget.maxBatchedTokens, chunkSize};
        std::vector<uint64_t> prefills;
        for (const auto &entry : running) {
            const auto &request = entry.second.request;
            const auto used = limit.Required(request.Counts().computed);
            if (used > room.free) throw std::runtime_error("inconsistent active KV usage");
            room.free -= used;
            if (request.Counts().computed < request.PrefillEnd()) prefills.push_back(entry.first);
        }

        for (const auto &entry : running) {
            const auto &request = entry.second.request;
            if (request.Counts().computed >= request.PrefillEnd()) plan(room, entry.first, false);
        }
        std::rotate(prefills.begin(), std::upper_bound(prefills.begin(), prefills.end(), prefillCursor), prefills.end());
        const auto decodes = selected.size();
        for (auto order : prefills) plan(room, order, false);
        if (selected.size() > decodes) prefillCursor = selected[decodes];

        if (!running.empty() && selected.empty()) {
            if (attempt) throw std::runtime_error("no progress after KV reclamation");
            PreemptLatest();
            continue;
        }

        // 抢占确认后的这一轮先让保留请求取得进展，避免立即把刚释放的页还给被抢占者。
        if (attempt || waiting.empty() || running.size() == budget.maxBatch) return selected;
        const auto now = AdmissionTicket::Clock::now();
        auto remaining = [&] {
            return AdmissionRoom{budget.maxBatch - uint32_t(running.size()), room.tokens,
                                 room.free - std::min(room.free, room.reserved)};
        };
        // 本路径普通文本首块至少一个位置。新分配和整代重算都需要一个独占首段页。
        auto minimum = [](uint64_t) { return AdmissionRoom{1, 1, 1}; };
        queue.Scan(now, remaining, minimum, [&](uint64_t order, AdmissionRoom available) {
            if (lastAdmission == UINT64_MAX) throw std::overflow_error("admission order exhausted");
            auto it = waiting.find(order);
            if (events.cancelled && events.cancelled(it->second.sequence)) return false;
            queue.Remove(it->second.ticket, now);
            auto &item = running.insert(waiting.extract(it)).position->second;
            positions.erase(item.sequence);
            item.admission = ++lastAdmission;
            auto &request = item.request;
            request.Admit();
            const auto capacity = uint32_t(item.prompt.size()) + item.options.maxNewTokens - 1;
            const auto begin = PlanGenerationBegin(request, item.prompt, item.result.tokenIds, capacity);
            request.AllocationSubmitted(begin.key, 0);
            Control(backend, begin, confirmed.vocab);
            request.Allocated(begin.key, 0);
            const auto count = std::min(available.tokens, chunkSize);
            const auto maximum = available.pages >= limit.Required(count) ? count : uint32_t(available.pages * limit.pageTokens);
            plan(room, order, true, maximum);
            return true;
        });
        return selected;
    }
    throw std::logic_error("unreachable generation retry");
}

/** 只有本请求的资源收尾成功后才向调用方交付结果，不查询其他请求的空闲状态。 */
void ProcessGeneration::FinishRound(const GenerationEvents &events) {
    for (auto it = running.begin(); it != running.end();) {
        auto &item = it->second;
        auto &request = item.request;
        if (request.Status() == RequestLifecycle::State::Running && events.cancelled && events.cancelled(item.sequence))
            request.Finish(FinishReason::CANCELLED);
        if (request.Status() == RequestLifecycle::State::Running) {
            ++it;
            continue;
        }
        ExecutorCommand end{ExecutorOp::EndRequest, request.Key()};
        end.reason = request.Reason();
        try {
            Control(backend, end, confirmed.vocab);
            request.Quiescent(end.key, 0);
            request.Released(end.key, 0);
        } catch (...) {
            cleanupError = std::current_exception();
            request.Lost(end.key, 0);
            last.emplace(request);
            if (events.cleanupFailed) events.cleanupFailed(item.sequence, item.error);
            throw;
        }
        if (request.Status() != RequestLifecycle::State::Finished)
            throw std::logic_error("unconfirmed request cleanup");
        item.result.finishReason = ReasonText(end.reason);
        if (end.reason == FinishReason::CANCELLED) item.error = GenerationCancelled().what();
        auto completed = running.extract(it++);
        const auto &result = completed.mapped();
        events.done(result.sequence, result.result, result.error);
    }
}

/**
 * 执行一轮连续批处理。按已确认的进度建立计划，整批核验后再逐请求交付。
 * @param events 回调仅借用到本次调用结束。执行或归还结果不明时停止调度，由外层隔离进程组。
 */
void ProcessGeneration::Advance(const GenerationEvents &events) {
    if (!loaded || uncertain || !backend.batch || backend.ranks != 1 || backend.fusedPrefill || backend.sample ||
        !limit.pages || !confirmed.vocab || !events.done)
        throw std::logic_error("continuous generation unavailable");

    uncertain = true;
    try {
        FinishRound(events);
        std::vector<ExecutorCommand> commands;
        const auto selected = SelectRound(events, commands);
        std::vector<ExecutorCommand> plans;
        std::vector<uint64_t> orders;
        for (size_t i = 0; i < selected.size(); ++i) {
            auto &item = running.at(selected[i]);
            if (events.cancelled && events.cancelled(item.sequence)) {
                item.request.Finish(FinishReason::CANCELLED);
                continue;
            }
            const auto &cmd = commands[i];
            item.request.Execute(cmd.key, 0, cmd.phase);
            item.request.Submitted(cmd);
            TraceCounts("submit", item.request, cmd);
            plans.push_back(cmd);
            orders.push_back(selected[i]);
        }

        std::vector<ExecutorReply> replies;
        if (!plans.empty()) {
            // 普通批次只提交一次。诊断词表帧有独立大小限制，含诊断行时按原顺序使用单项帧。
            if (plans.size() > 1 && std::any_of(plans.begin(), plans.end(), [](const auto &p) { return p.trace; })) {
                for (const auto &cmd : plans) {
                    auto part = backend.batch({cmd});
                    if (part.size() != 1) throw std::runtime_error("invalid trace response count");
                    replies.push_back(std::move(part.front()));
                }
            } else {
                replies = backend.batch(plans);
            }
        }
        if (replies.size() != plans.size()) throw std::runtime_error("invalid generation batch size");
        for (size_t i = 0; i < plans.size(); ++i) {
            const auto &cmd = plans[i];
            const auto &reply = replies[i];
            if (reply.vocab != confirmed.vocab || reply.computed != cmd.start + cmd.count ||
                reply.usage.slots != 1 || reply.usage.pages != limit.Required(reply.computed) ||
                (cmd.step ? reply.token >= reply.vocab : reply.token != 0) ||
                reply.logits.size() != (cmd.trace ? reply.vocab : 0u))
                throw std::runtime_error("invalid generation batch progress");
        }
        // 只记录已得到整批确认的多请求帧。诊断拆帧和单独生成不算作混排证据。
        static const bool traceBatches = [] {
            const auto value = std::getenv("WEAVEINFER_GENERATION_PROGRESS_TRACE");
            return value && value[0] == '1' && !value[1];
        }();
        if (traceBatches && plans.size() > 1 &&
            std::none_of(plans.begin(), plans.end(), [](const auto &p) { return p.trace; })) {
            uint32_t prefills = 0, tokens = 0;
            for (const auto &plan : plans) {
                prefills += plan.phase == Phase::Prefill;
                tokens += plan.count;
            }
            std::fprintf(stderr, "WEAVEINFER_GENERATION_BATCH %zu %u %u\n", plans.size(), prefills, tokens);
        }
        for (size_t i = 0; i < plans.size(); ++i) {
            auto &item = running.at(orders[i]);
            auto &request = item.request;
            const auto &cmd = plans[i];
            const auto &reply = replies[i];
            if (!request.ForwardCompleted(cmd, reply.computed))
                throw std::runtime_error("obsolete generation batch response");
            TraceCounts("forward", request, cmd);
            if (events.cancelled && events.cancelled(item.sequence)) {
                request.Finish(FinishReason::CANCELLED);
                continue;
            }
            if (!cmd.step) continue;
            if (!request.Sampled(cmd.key, cmd.step)) throw std::logic_error("obsolete generation sample");
            TraceCounts("sample", request, cmd, reply.token);
            item.result.tokenIds.push_back(reply.token);
            try {
                if (events.token) events.token(item.sequence, reply.token, reply.logits);
            } catch (const std::exception &error) {
                item.error = error.what();
                request.Finish(FinishReason::ERROR);
                continue;
            }
            const auto &eos = item.options.eosTokenIds;
            request.FinishIfNeeded({
                cmd.step == item.options.maxNewTokens ? FinishReason::LENGTH : FinishReason::NONE,
                std::find(eos.begin(), eos.end(), reply.token) != eos.end() ? FinishReason::EOS : FinishReason::NONE,
                events.cancelled && events.cancelled(item.sequence) ? FinishReason::CANCELLED : FinishReason::NONE
            });
        }
        FinishRound(events);
        uncertain = false;
    } catch (...) {
        for (auto &entry : running) entry.second.request.Lost(entry.second.request.Key(), 0);
        throw;
    }
}

} // namespace weaveinfer::distributed

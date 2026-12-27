#include "distributed/process_generation.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <utility>

namespace weaveinfer::distributed {

/**
 * 在控制线程等待已提交的事务。只接收排队与取消消息，禁止重入本轮选择或复用在途资源。
 * @param events 持有本副本的交接区和服务事件处理入口。
 * @param receipt 只对应本次事务。唤醒后仍由调用方取得原 future 的应答或异常。
 */
void ProcessGeneration::Await(const GenerationEvents &events, const WorkerReceipt &receipt) {
    using Clock = AdmissionTicket::Clock;
    for (;;) {
        queue.RefreshProtection(Clock::now());
        bool ready;
        receiving = true;
        try {
            ready = events.wait(receipt, queue.ProtectionDeadline());
        } catch (...) {
            receiving = false;
            throw;
        }
        receiving = false;
        if (ready) {
            queue.RefreshProtection(Clock::now());
            return;
        }
    }
}

/**
 * 严格核实单卡初始化或归还的资源证据。提交失败或回执不完整时隔离会话。
 * @param cmd 首块准入或已结束代次的归还命令。准入时仍在遍历等待队列，不能重入交接。
 * @param events 归还期间接收本副本的新事件，不重新组批。
 */
void ProcessGeneration::Control(const ExecutorCommand &cmd, const GenerationEvents &events) {
    const bool begin = cmd.op == ExecutorOp::BeginRequest;
    std::optional<ExecutorReply> reply;
    if (!begin && events.wait && backend.releaseAsync) {
        auto receipt = std::make_shared<WorkerReceipt>(events.wake);
        auto pending = backend.releaseAsync(cmd, receipt);
        Await(events, *receipt);
        reply = pending.get();
    } else {
        reply = backend.submit(cmd, GenerationInput{});
    }

    if (!reply || (reply->vocab && reply->vocab != confirmed.vocab) || reply->computed || reply->usage.pages ||
        reply->usage.slots != (begin ? 1u : 0u) || (!begin && reply->usage.bytes))
        throw std::runtime_error("unconfirmed request resource change");
}

/**
 * 仅在本轮没有任何可计算位置时按优先级和实际准入顺序选择释放对象。这里没有共享页和待清理分配，
 * 所有请求的最小下一步都是一个位置。非空满页归还后，至少一个同伴可继续计算。
 */
void ProcessGeneration::PreemptLatest(const GenerationEvents &events) {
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
    Control(request.PlanPreemptRelease(), events);
    request.Quiescent(key, 0);
    request.Released(key, 0);
    queue.Insert(item.ticket, AdmissionTicket::Clock::now());
    positions.emplace(item.sequence, victim->first);
    const auto sequence = item.sequence;
    waiting.insert(running.extract(victim));
    // 归还期间取消通知可能已经交接，此时才有可移除的等待记录。
    if (events.cancelled && events.cancelled(sequence)) CancelWaiting(sequence, &events);
}

/**
 * 按续算、预留、准入的顺序组织一个副本的实际计算批次。
 * @param events 只在控制线程查询请求的取消及诊断要求。
 * @param commands 追加按执行顺序排列的指令，与返回的请求序号一一对应。
 * @param room 本轮唯一预算。只在完成抢占归还后重建，选完继续用于提交前复核。
 * @return 本轮入选的原入队序号，跨轮不使用可变化的批内下标定位。
 */
std::vector<uint64_t> ProcessGeneration::SelectRound(const GenerationEvents &events,
                                                      std::vector<ExecutorCommand> &commands,
                                                      GenerationBudget &room) {
    std::vector<uint64_t> selected;
    auto plan = [&](uint64_t order, const AdmissionRoom *available) {
        auto &item = running.at(order);
        const auto start = item.request.Counts().computed;
        const auto capacity = uint32_t(item.prompt.size()) + item.options.maxNewTokens - 1;
        const auto size = available ? room.Allowance(start, *available) : room.Continuation(start);
        if (!size) {
            room.Debit(start, 0, capacity, available != nullptr);
            return;
        }
        auto cmd = PlanGenerationStep(item.request, size, events.trace && events.trace(item.sequence));
        room.Debit(start, cmd.count, capacity, available != nullptr);
        if (available && events.budget) events.budget(BudgetPoint::Admitted, item.sequence, room.Available());
        selected.push_back(order);
        commands.push_back(std::move(cmd));
        if (events.budget) events.budget(BudgetPoint::Planned, item.sequence, room.Available());
    };

    for (unsigned attempt = 0; attempt < 2; ++attempt) {
        std::vector<uint64_t> prefills;
        for (const auto &entry : running) {
            const auto &request = entry.second.request;
            room.Hold(request.Counts().computed);
            if (request.Counts().computed < request.PrefillEnd()) prefills.push_back(entry.first);
        }

        for (const auto &entry : running) {
            const auto &request = entry.second.request;
            if (request.Counts().computed >= request.PrefillEnd()) plan(entry.first, nullptr);
        }
        std::rotate(prefills.begin(), std::upper_bound(prefills.begin(), prefills.end(), prefillCursor), prefills.end());
        const auto decodes = selected.size();
        for (auto order : prefills) plan(order, nullptr);
        if (selected.size() > decodes) prefillCursor = selected[decodes];

        if (!running.empty() && selected.empty()) {
            if (attempt) throw std::runtime_error("no progress after KV reclamation");
            PreemptLatest(events);
            room = NewBudget();
            continue;
        }

        // 抢占确认后的这一轮先让保留请求取得进展，避免立即把刚释放的页还给被抢占者。
        if (attempt || waiting.empty() || running.size() == budget.maxBatch) return selected;
        const auto now = AdmissionTicket::Clock::now();
        auto remaining = [&] { return room.Available(); };
        auto minimum = [&](uint64_t order) {
            if (events.budget) events.budget(BudgetPoint::Candidate, waiting.at(order).sequence, room.Available());
            return room.Minimum();
        };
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
            Control(begin, events);
            request.Allocated(begin.key, 0);
            plan(order, &available);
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
            Control(end, events);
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
        auto room = NewBudget();
        const auto selected = SelectRound(events, commands, room);
        std::vector<ExecutorCommand> plans;
        std::vector<uint64_t> orders;
        for (size_t i = 0; i < selected.size(); ++i) {
            auto &item = running.at(selected[i]);
            const auto &cmd = commands[i];
            if (events.cancelled && events.cancelled(item.sequence)) {
                item.request.Finish(FinishReason::CANCELLED);
                room.Withdraw(cmd.start, cmd.count, uint32_t(item.prompt.size()) + item.options.maxNewTokens - 1);
                if (events.budget) events.budget(BudgetPoint::Withdrawn, item.sequence, room.Available());
                continue;
            }
            item.request.Execute(cmd.key, 0, cmd.phase);
            item.request.Submitted(cmd);
            TraceCounts("submit", item.request, cmd);
            plans.push_back(cmd);
            orders.push_back(selected[i]);
        }

        if (events.budget) events.budget(BudgetPoint::Submit, 0, room.Available());
        std::vector<ExecutorReply> replies;
        if (!plans.empty()) {
            auto execute = [&](const std::vector<ExecutorCommand> &batch) {
                if (!events.wait || !backend.batchAsync) return backend.batch(batch);
                auto receipt = std::make_shared<WorkerReceipt>(events.wake);
                auto pending = backend.batchAsync(batch, receipt);
                Await(events, *receipt);
                return pending.get();
            };

            // 普通批次只提交一次。诊断词表帧有独立大小限制，含诊断行时按原顺序使用单项帧。
            if (plans.size() > 1 && std::any_of(plans.begin(), plans.end(), [](const auto &p) { return p.trace; })) {
                for (const auto &cmd : plans) {
                    auto part = execute({cmd});
                    if (part.size() != 1) throw std::runtime_error("invalid trace response count");
                    replies.push_back(std::move(part.front()));
                }
            } else {
                replies = execute(plans);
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

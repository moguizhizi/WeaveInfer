#include "distributed/process_generation.h"
#include "distributed/kv_preemption.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <utility>

namespace weaveinfer::distributed {

/**
 * 在每个安全边界只裁决本次已知的事件，已确定的原因保持不变。
 * @param item 对应原始请求，抢占后的代次共用同一截止时间。
 * @param events 从本次会话读取消标志，不修改 Worker 状态。
 * @param reason 当前已接受的 Token 命中的 EOS 或 STOP，无命中时为 NONE。
 * @param length 已达到允许生成的长度。与其他事件一起由请求生命周期裁决。
 * @return 已进入收尾或已完成时为真。调用者须单独确认在途访问和资源归还。
 */
bool ProcessGeneration::Stopped(Waiting &item, const GenerationEvents &events, FinishReason reason, bool length) {
    auto &request = item.request;
    if (request.Reason() != FinishReason::NONE) return true;
    const bool cancel = events.cancelled && events.cancelled(item.sequence);
    const bool expired = item.ticket.deadline <= AdmissionTicket::Clock::now();
    return request.FinishIfNeeded({cancel ? FinishReason::CANCELLED : FinishReason::NONE,
                                   expired ? FinishReason::TIMEOUT : FinishReason::NONE,
                                   reason,
                                   length ? FinishReason::LENGTH : FinishReason::NONE});
}

/**
 * 直接按时限索引处理等待项，只遍历有实际槽位的少量活动项。到期后不再用该时刻唤醒。
 * @param events 排队请求可立即交付，活动请求及归还中的抢占请求仍须等原回执。
 * @param checkActive 交接服务事件后同时处理取消，避免等待已取消请求的截止时刻。
 * @param awaiting 正在等待原事务时，组故障和取消或超时同时可见须保留故障的优先级。
 * @return 未结束的最近请求时限。组隔离后只跟踪等待队列，避免到期的活动项连续唤醒。
 */
AdmissionTicket::Clock::time_point ProcessGeneration::RefreshDeadlines(const GenerationEvents &events,
                                                                       bool checkActive, bool awaiting) {
    const auto now = AdmissionTicket::Clock::now();
    auto next = queue.Earliest();
    while (next.second && next.first <= now) {
        FinishWaiting(next.second, FinishReason::TIMEOUT, &events);
        next = queue.Earliest();
    }
    auto deadline = next.first;
    for (auto &entry : running) {
        auto &item = entry.second;
        if (item.request.Reason() != FinishReason::NONE) continue;
        if (checkActive || item.ticket.deadline <= now) {
            // 通信线程先封闭故障组，稍后才交付原事务。隔离期间仍让独立等待项按时结束。
            if (awaiting && events.groupFailed && events.groupFailed()) return next.first;
            awaiting = false;
            if (Stopped(item, events)) continue;
        }
        deadline = std::min(deadline, item.ticket.deadline);
    }
    return deadline;
}

/**
 * 逐卡核实归还进度，只消费本次凭据已收到的事件。
 * @param events 由控制线程执行的资源通知。
 * @param receipt 归还事务的首项或收尾凭据。
 * @param item 尚未交付的原请求及本代归属。EP 的生命周期只跟踪持有本请求的那张卡。
 */
void ProcessGeneration::CollectReleases(const GenerationEvents &events, const WorkerReceipt &receipt,
                                         Waiting &item) {
    auto &request = item.request;

    // 事务完成和单卡进度可能同时到达。先取走进度，即使末卡失败也要保留其他卡的归还事实。
    for (const auto &ack : receipt.TakeReleases()) {
        if (ack.rank >= Participants()) throw std::runtime_error("invalid release rank");
        if (backend.expertWorld && item.expertOwner != ack.rank)
            throw std::runtime_error("incorrect expert release owner");

        // 仅生命周期按本请求的参与槽索引。对外进度始终报告实际收到回执的物理 Rank。
        const size_t participant = backend.expertWorld ? 0 : ack.rank;
        if (ack.stage == RankRelease::Stage::Rechecking) {
            if (ack.vocab) throw std::runtime_error("invalid release recheck");
            request.RecheckRelease(ack.key, participant);
            continue;
        }
        if (ack.stage == RankRelease::Stage::Draining) {
            if (ack.vocab) throw std::runtime_error("invalid independent release progress");
            request.ReleaseInProgress(ack.key, participant);
            if (events.rankDraining) events.rankDraining(ack.key, ack.rank);
            continue;
        }
        if (ack.stage != RankRelease::Stage::Released || ack.vocab != confirmed.vocab || backend.ranks == 1)
            throw std::runtime_error("invalid independent release receipt");
        request.PartialRelease(ack.key, participant);
        if (events.rankReleased) events.rankReleased(ack.key, ack.rank);
    }
}

/**
 * 在控制线程等待已提交的事务。交接排队、取消和到期事件，禁止重入本轮选择或复用在途资源。
 * @param events 持有本副本的交接区和服务事件处理入口。
 * @param window 已提交续算时，按预排位置异步转发控制线程确认的撤销。
 * @param receipt 只对应本次事务。唤醒后仍由调用方取得原 future 的应答或异常。
 * @param reclaiming 当前等待归还的请求，控制线程在等待期间独占。整组确认前不解除副本占用。
 */
void ProcessGeneration::Await(const GenerationEvents &events, const WorkerReceipt &receipt, BatchWindow *window,
                              Waiting *reclaiming) {
    using Clock = AdmissionTicket::Clock;
    bool checkActive = window != nullptr;
    for (;;) {
        const auto deadline = RefreshDeadlines(events, checkActive, true);
        if (window) {
            uint32_t mask = 0;
            for (size_t i = 0; i < nextRound.size(); ++i)
                if (running.at(nextRound[i].order).request.Reason() != FinishReason::NONE) mask |= 1u << i;
            window->Revoke(mask);
        }
        queue.RefreshProtection(Clock::now());
        bool ready;
        receiving = true;
        try {
            ready = events.wait(receipt, std::min(deadline, queue.ProtectionDeadline()));
        } catch (...) {
            receiving = false;
            throw;
        }
        receiving = false;
        if (reclaiming) CollectReleases(events, receipt, *reclaiming);
        if (backend.ranks > 1) {
            // 先到的卡只报告本卡事实。取消、续算撤销及全组失败都不能把它转为公共计算结果。
            for (const auto &progress : receipt.TakeBatches()) {
                if (progress.rank >= backend.ranks || progress.rows.empty() ||
                    (progress.vocab && progress.vocab != confirmed.vocab))
                    throw std::runtime_error("invalid worker progress");
                for (const auto &row : progress.rows) {
                    if (!row.skipped && (!progress.vocab || row.computed <= row.start || row.usage.slots != 1 ||
                                         row.usage.pages != ResidentLimit().Required(row.computed)))
                        throw std::runtime_error("invalid worker resource progress");
                }
                if (events.rankProgress) events.rankProgress(progress);
            }
        }
        if (ready) {
            queue.RefreshProtection(Clock::now());
            return;
        }
        // 交接层已取走本次取消通知。先裁决活动请求，再继续等原事务，不能把取消当作归还。
        checkActive = true;
    }
}

/**
 * 严格核实本副本所有参与卡的初始化或归还证据。提交失败或回执不完整时隔离会话。
 * @param cmd 首块准入或已结束代次的归还命令。初始化前已将该请求移出等待队列。
 * @param events 等待期间接收本副本的新事件，不重入组批或提前发布已恢复前缀。
 * @param reclaiming 普通归还或抢占释放的所属请求，初始化时为空。
 */
ExecutorReply ProcessGeneration::Control(const ExecutorCommand &cmd, const GenerationEvents &events,
                                         Waiting *reclaiming) {
    const bool begin = cmd.op == ExecutorOp::BeginRequest;
    std::optional<ExecutorReply> reply;
    const auto &submitAsync = begin ? backend.beginAsync : backend.releaseAsync;
    if (events.wait && submitAsync) {
        auto receipt = std::make_shared<WorkerReceipt>(events.wake);
        auto pending = submitAsync(cmd, receipt);
        Await(events, *receipt, nullptr, reclaiming);
        reply = pending.get();
    } else {
        reply = backend.submit(cmd, GenerationInput{});
    }

    if (!reply) throw std::runtime_error("unconfirmed request resource change");
    ConfirmControl(cmd, *reply, reclaiming);
    return std::move(*reply);
}

/**
 * 核对资源变更及页池余量，通过后才登记或解除共享引用。
 * @param cmd 已提交的初始化或归还指令。
 * @param reply 本代控制回执。
 * @param reclaiming 归还前仍在运行集合的请求，初始化时为空。
 * @param priorPages 交错期间控制指令执行前可确认的活动页下限。独立控制帧按当前占用计算。
 */
void ProcessGeneration::ConfirmControl(const ExecutorCommand &cmd, const ExecutorReply &reply,
                                        const Waiting *reclaiming, std::optional<uint64_t> priorPages) {
    const bool begin = cmd.op == ExecutorOp::BeginRequest;
    if (reply.declinedPrefix || !reply.HasUsageFrom(backend.ranks) ||
        ((backend.ranks > 1 || reply.vocab) && reply.vocab != confirmed.vocab) ||
        reply.computed > cmd.restoreLimit || reply.computed % ResidentLimit().pageTokens ||
        reply.usage.pages != ResidentLimit().Required(reply.computed) ||
        reply.usage.slots != (begin ? 1u : 0u) || (!begin && reply.usage.bytes))
        throw std::runtime_error("unconfirmed request resource change");
    ExpertPrefix *local = nullptr;
    if (!expertPrefixes.empty()) {
        if (!reply.expertOwner || *reply.expertOwner >= expertPrefixes.size() ||
            (begin && (!cmd.expertEligible.at(*reply.expertOwner) ||
                (cmd.restoreLimit && (!reply.readyPages ||
                 reply.usage.pages > uint64_t(reply.sharedPages) + cmd.expertRestorePages.at(*reply.expertOwner))))))
            throw std::runtime_error("unconfirmed expert prefix assignment");
        if (!begin && (!reclaiming || !(reclaiming->request.Key() == cmd.key) ||
                       reclaiming->expertOwner != reply.expertOwner))
            throw std::runtime_error("incorrect expert release owner");
        local = &expertPrefixes[*reply.expertOwner];
    }
    auto &refs = local ? local->refs : prefixRefs;
    auto &duplicates = local ? local->shared : sharedPages;
    auto beforeChange = [&] {
        if (local) return WorkerPages(*reply.expertOwner);
        return priorPages ? *priorPages : ActivePages();
    };
    if (begin) {
        CheckSnapshotInterval(reply.computed);
        if (reply.sharedPages > reply.usage.pages || reply.usage.pages - reply.sharedPages > cmd.restorePages ||
            (!prefix && (reply.sharedPages || !reply.sharedWith.empty())))
            throw std::runtime_error("invalid restored page accounting");
        if (reply.readyPages || (safePages && reply.computed)) {
            // 新请求尚未登记驻留进度。其共享前缀已计入同卡原有占用，只需加上本次独占的页。
            ObserveReadyPages(reply, beforeChange() + reply.usage.pages - reply.sharedPages);
        }
        if (prefix) refs.Attach(cmd.key, backend.ranks, reply.computed / ResidentLimit().pageTokens,
                                reply.sharedPages, reply.sharedWith);
        duplicates += reply.sharedPages;
    } else {
        if (!reply.sharedWith.empty() || reply.sharedPages > duplicates ||
            (running.size() == 1 && reply.sharedPages != duplicates))
            throw std::runtime_error("invalid detached page accounting");
        uint64_t occupied = 0;
        if (local || reply.readyPages) {
            // 本代尚未从运行集合移除。解除共享只减少引用，仍被同卡其他请求持有的页不能计入余量。
            if (!reclaiming || !(reclaiming->request.Key() == cmd.key))
                throw std::runtime_error("missing retiring KV owner");
            const auto held = ResidentLimit().Required(reclaiming->residentTokens);
            const auto before = beforeChange();
            if (reply.sharedPages > held || held > before)
                throw std::runtime_error("invalid detached KV pages");
            occupied = before - held + reply.sharedPages;
        }
        ObserveReadyPages(reply, occupied);
        if (prefix) refs.Detach(cmd.key, reply.sharedPages);
        duplicates -= reply.sharedPages;
        slotsBlocked = false;
    }
}

/**
 * 为已扣账的运行请求追加预测验证位置。先做完基本解码和预填充分配，再按计划顺序使用余量。
 * @param plans 本次尚未提交的计划，每个请求只含一个输入段。
 * @param orders 与计划逐项对应的请求序号。
 * @param room 本轮唯一账本，提交前撤回时按扩展后的完整长度退账。
 * @param events 仅在启用预算诊断时保留快照。
 * @return 按计划顺序保留的请求序号和追加后的余额。由调用方在基本任务确认记账后发布。
 */
ProcessGeneration::PredictionCharges ProcessGeneration::ExpandPredictions(
        std::vector<ExecutorCommand> &plans, const std::vector<uint64_t> &orders,
        GenerationBudget &room, const GenerationEvents &events) const {
    PredictionCharges charges;
    if (!mtpLimit) return charges;
    for (size_t i = 0; i < plans.size(); ++i) {
        auto &cmd = plans[i];
        const auto &item = running.at(orders.at(i));
        if (cmd.phase != Phase::Decode || cmd.trace || !item.nextDraftLimit)
            continue;
        if (!cmd.step || cmd.count != 1 || cmd.draftCount)
            throw std::logic_error("invalid basic decode for mtp");
        const auto capacity = uint32_t(item.prompt.size()) + item.options.maxNewTokens - 1;
        cmd.draftCount = room.ExtendDecode(cmd.start, capacity, std::min(item.nextDraftLimit, mtpLimit));
        cmd.count += cmd.draftCount;
        if (cmd.draftCount && events.budget)
            charges.emplace_back(item.sequence, room.Available());
    }
    return charges;
}

/** 只有正式提交时才推进执行阶段。提前组装的候选不改变本请求的在途范围。 */
void ProcessGeneration::SubmitRow(Waiting &item, const ExecutorCommand &cmd) {
    for (size_t rank = 0; rank < backend.ranks; ++rank) item.request.Execute(cmd.key, rank, cmd.phase);
    item.request.Submitted(cmd);
    TraceCounts("submit", item.request, cmd);
}

/**
 * 本卡确认重新分配后即可接收本地任务。依赖共同前缀的请求仍须等待全组恢复确认。
 * @param order 本次申请资源的请求在运行集合中的键。
 * @param begin 初始化指令，重算时仍沿用原 UUID 和原采样步。
 * @param events 控制线程借用的服务事件回调。
 * @param commands 已核算的独立计划。随初始化下发的行只扣账和提交一次。
 * @param orders 按提交顺序关联运行集合，与计划一同消费。
 * @param room 本轮共享预算，只有确定从零重算才在此扣除首块。
 * @param available 当前请求能用的首块预算，已尊重其他请求的等待保护。
 * @return 待安排首块的初始化应答。空值表示已经提交重算首块，失败则隔离整组。
 */
std::optional<ExecutorReply> ProcessGeneration::BeginRound(
        uint64_t order, const ExecutorCommand &begin, const GenerationEvents &events,
        std::vector<ExecutorCommand> &commands, std::vector<uint64_t> &orders,
        GenerationBudget &room, const AdmissionRoom &available) {
    auto &item = running.at(order);
    auto &request = item.request;
    auto allocated = [&](uint32_t restored) {
        if (begin.key.generation > 1) ConfirmReentry(item, begin, restored);
        item.residentTokens = restored;
        for (size_t rank = 0; rank < backend.ranks; ++rank) request.Allocated(begin.key, rank);
    };
    auto initialize = [&] {
        auto init = Control(begin, events);
        if (backend.expertWorld && (!init.expertOwner || *init.expertOwner >= backend.expertWorld ||
                                    !begin.expertEligible.at(*init.expertOwner)))
            throw std::runtime_error("missing expert request owner");
        item.expertOwner = init.expertOwner;
        allocated(init.computed);
        return init;
    };
    const bool recompute = !begin.restoreLimit;
    if (!backend.restoreBatchAsync || !events.wait || backend.ranks < 2 || begin.key.generation < 2 ||
        (!recompute && commands.empty())) return initialize();

    // 诊断拆帧或已有撤销时，保留原来逐行复核和退回未提交预算的路径。
    for (size_t i = 0; i < commands.size(); ++i) {
        if (commands[i].trace || Stopped(running.at(orders.at(i)), events)) return initialize();
    }
    AdmissionRoom firstCharge{};
    PredictionCharges charges;
    if (recompute) {
        if (Stopped(item, events)) return initialize();
        auto first = PlanGenerationStep(request, room.Allowance(0, available, request.PrefillEnd()),
                                        events.trace && events.trace(item.sequence));
        if (first.trace) return initialize();
        room.Debit(0, first.count, begin.capacity, true, request.PrefillEnd());
        commands.push_back(std::move(first));
        orders.push_back(order);
        // 只有重算首块已扣账才能使用余量。恢复前缀时保留它尚未确认的页数与首块额度。
        if (events.budget) firstCharge = room.Available();
        charges = ExpandPredictions(commands, orders, room, events);
    }
    for (size_t i = 0; i < commands.size(); ++i) {
        if (orders[i] == order) {
            request.SubmittedRecompute(begin, commands[i]);
            TraceCounts("submit", request, commands[i]);
        } else SubmitRow(running.at(orders[i]), commands[i]);
    }

    auto receipt = std::make_shared<WorkerReceipt>(events.wake);
    auto result = [&] {
        try {
            auto pending = backend.restoreBatchAsync(begin, commands, receipt);
            Await(events, *receipt);
            return pending.get();
        } catch (const BeginRejected &) {
            // 个别卡可能已收到下一条计算指令，仅有初始化拒绝不能确认整批未执行。
            throw std::runtime_error("cannot isolate rejection after paired batch submission");
        }
    }();
    std::optional<uint64_t> beforeRetry;
    if (result.retried) {
        // 独立批次先于恢复重试完成，新发布的整页可能成为恢复来源。先复核物理增长，
        // 不推进请求进度，也不提前交付该批次的输出。
        if (recompute || !prefix || result.initialization.computed >= begin.restoreLimit)
            throw std::runtime_error("invalid restore retry");
        CheckRoundProgress(commands, orders, result.batch);
        // 独立批次上报时仍可能持有上一候选的引用。缩至零页也不能复用撤销前的余量。
        if (!result.batch.empty() &&
            ((result.batch.back().readyPages && !result.initialization.readyPages) ||
             (result.batch.back().safePages && !result.initialization.safePages)))
            throw std::runtime_error("missing post-retry KV capacity");
        beforeRetry = ActivePages();
        for (size_t i = 0; i < commands.size(); ++i) {
            const auto &reply = result.batch[i];
            if (reply.computed < commands[i].start) throw std::runtime_error("invalid pre-retry progress");
            *beforeRetry += ResidentLimit().Additional(commands[i].start, reply.computed - commands[i].start);
            prefixRefs.Advance(commands[i].key, reply.computed / ResidentLimit().pageTokens);
        }
    }
    ConfirmControl(begin, result.initialization, nullptr, beforeRetry);
    allocated(result.initialization.computed);
    if (recompute) {
        // 即使期间已取消，首块也已发出。保留本轮开销，丢弃迟到结果并按本代正常归还。
        if (events.budget) {
            events.budget(BudgetPoint::Admitted, item.sequence, firstCharge);
            events.budget(BudgetPoint::Planned, item.sequence, firstCharge);
            for (const auto &[id, free] : charges) events.budget(BudgetPoint::Prediction, id, free);
        }
        if (!Stopped(item, events)) {
            for (size_t rank = 0; rank < backend.ranks; ++rank) request.Execute(begin.key, rank, Phase::Prefill);
        }
    }
    // 恢复重试晚于独立批次，该批次的旧快照不含本次新增的独占页。
    const auto restored = result.initialization.usage.pages - result.initialization.sharedPages;
    AcceptRound(events, commands, orders, result.batch, false, false, false, result.retried ? restored : 0);
    // 常规顺序为初始化后计算，撤销重试则最后完成初始化。采用实际最后完成的页池证据。
    if (result.retried && result.initialization.readyPages)
        ObserveReadyPages(result.initialization, ActivePages());
    room.RefreshReady(readyPages, true, safePages);
    commands.clear();
    orders.clear();
    if (recompute) return std::nullopt;
    return std::move(result.initialization);
}

/**
 * 试算和真正抢占前共用同一份准入条件。只计算已接受的历史，不提前计入剩余生成上限。
 * @param item 当前运行项，结果历史由本控制线程持有。
 * @return 旧代能够安全暂停且新代能从头重算时为真。
 */
bool ProcessGeneration::CanRebuildHistory(const Waiting &item) const {
    const auto counts = item.request.Counts();
    const auto limit = InputLimit();
    return item.request.CanRecompute() && counts.computed && counts.generated == item.result.tokenIds.size() &&
           limit.Required(item.prompt.size() + counts.generated) <= limit.pages;
}

/**
 * 在最小 Prefill 分块或一步 Decode 都无法安排时，逐卡复核实际占用和增量。
 * 当前常驻路径中同卡各层的 K、V 池使用同一份逻辑页表和容量，每池分别需要相同
 * 数量的页，因此每卡只保存一个等价约束。不能把各池容量相加或跨卡抵扣。
 * @return 能让至少一个保留请求前进的有序名单。试算不改变任何分配和队列。
 */
std::vector<uint64_t> ProcessGeneration::PreemptionPlan() const {
    if (running.size() < 2) return {};
    const auto limit = ResidentLimit();
    std::vector<KVPreemptionRow> rows;
    rows.reserve(running.size());
    uint64_t logical = 0;
    for (const auto &entry : running) {
        const auto &item = entry.second;
        const auto &request = item.request;
        const auto counts = request.Counts();
        const auto step = PlanGenerationStep(request, prefill.Next(counts.computed, request.PrefillEnd()), false);
        const auto held = limit.Required(counts.computed);
        logical += held;
        const auto extra = limit.Required(uint64_t(step.start) + step.count) - held;
        std::vector<uint64_t> need(Participants(), backend.expertWorld ? 0 : extra);
        if (backend.expertWorld) need.at(item.expertOwner.value()) = extra;
        rows.push_back({entry.first, request.Key(), item.admission, item.ticket.priority, CanRebuildHistory(item),
                        std::move(need)});
    }

    if (logical < sharedPages || (!backend.expertWorld && logical - sharedPages > limit.pages))
        throw std::logic_error("inconsistent KV occupancy");
    std::vector<uint64_t> available;
    for (size_t rank = 0; rank < Participants(); ++rank) {
        const auto occupied = backend.expertWorld ? WorkerPages(rank) : logical - sharedPages;
        auto pages = ResidentCapacity(rank) - occupied;
        if (!expertPrefixes.empty() && expertPrefixes[rank].safe)
            pages = std::min<uint64_t>(pages, *expertPrefixes[rank].safe);
        if (safePages)
            pages = std::min<uint64_t>(pages, backend.ranks == 1 ? *safePages : rankSafePages.at(rank));
        available.push_back(pages);
    }

    return PlanKVPreemption(rows, std::move(available), [&](const KVPreemptionRow &row, size_t rank,
                                                           const std::set<RequestId> &excluded) {
        const auto &item = running.at(row.order);
        if (backend.expertWorld && item.expertOwner != rank) return uint64_t{0};
        const auto held = limit.Required(item.request.Counts().computed);
        const auto remaining = !expertPrefixes.empty() ? expertPrefixes[rank].refs.Shared(row.key, 0, excluded) :
                               prefix ? prefixRefs.Shared(row.key, rank, excluded) : 0;
        if (remaining > held) throw std::logic_error("invalid KV reference range");
        return held - remaining;
    });
}

/**
 * 在提交本轮计算前，复查各卡共同确认的进度并隔离已无法增长的请求。
 *
 * 先核对全体账目，再单独裁决已经产生输出且连下一位置也无法常驻的请求。
 * 输入能生成首个 Token 就不走入队前拒绝路径。仍只是暂时不足时保留现场供诊断，
 * 当前同步轮次没有其他在途归还可等待，禁止空转。未确认的回执直接走事务故障处理。
 * @param peersSelected 有可执行请求时不触发抢占，也不把仅当前归属卡超限的请求提前结束。
 */
void ProcessGeneration::DiagnoseKVBlockage(bool peersSelected) {
    uint64_t logical = 0;
    for (const auto &entry : running) {
        const auto &item = entry.second;
        const auto &request = item.request;
        const auto counts = request.Counts();
        if (!request.AllInUse() || request.HasPendingStep() || counts.planned != counts.computed ||
            counts.generated != item.result.tokenIds.size())
            throw std::runtime_error("unconfirmed generation progress during KV diagnosis");
        logical += ResidentLimit().Required(counts.computed);
    }
    if (logical < sharedPages) throw std::logic_error("inconsistent KV occupancy");

    const auto upper = InputLimit();
    std::vector<Waiting *> exceeded;
    for (auto &entry : running) {
        auto &item = entry.second;
        const auto counts = item.request.Counts();
        const auto count = prefill.Next(counts.computed, item.request.PrefillEnd());
        // 同批仍能推进时，仅无法在任何合法归属上重算的增长可以立即确定失败。
        if (peersSelected && upper.Required(uint64_t(counts.computed) + count) <= upper.pages) continue;
        // EP 的下一位置只受本卡状态池约束，其他卡无须为这个请求分配页。
        auto check = [&] {
            if (!backend.expertWorld) return pools.CheckNext(counts.computed, logical - sharedPages, count);
            const auto owner = item.expertOwner.value();
            return pools.CheckNext(counts.computed, WorkerPages(owner), count, owner);
        };
        const auto status = check();
        if (status == KVStepAvailability::Busy) continue;
        const auto extra = ResidentLimit().Required(uint64_t(counts.computed) + count) -
                           ResidentLimit().Required(counts.computed);
        const auto safe = expertPrefixes.empty() ? safePages : expertPrefixes.at(item.expertOwner.value()).safe;
        if (status == KVStepAvailability::Writable && safe && extra > *safe) continue;
        if (status == KVStepAvailability::Writable)
            throw std::logic_error("writable request omitted from generation batch");
        if (!counts.generated || uint64_t(counts.computed) + 1 != item.prompt.size() + counts.generated)
            throw std::runtime_error("admitted input exceeds confirmed KV capacity");
        exceeded.push_back(&item);
    }
    if (exceeded.empty()) {
        if (peersSelected) return;
        uncertain = false;
        throw std::runtime_error("no viable generation under confirmed KV capacity");
    }
    for (auto *item : exceeded) {
        item->result.growthOwner = item->expertOwner;
        item->error = "next generation step exceeds resident KV capacity";
        item->request.Finish(FinishReason::ERROR);
    }
}

/**
 * 只执行本次试算的首项，确认归还前不计入可分配容量。执行期间仍处理取消和到期。
 * @param order 已核对过的本副本入队序号。
 * @param events 本次控制线程处理的请求事件。
 */
void ProcessGeneration::PreemptOne(uint64_t order, const GenerationEvents &events) {
    const auto victim = running.find(order);
    if (victim == running.end()) throw std::logic_error("stale KV preemption plan");
    auto &item = victim->second;
    auto &request = item.request;
    const auto key = request.Key();
    if (!CanRebuildHistory(item))
        throw std::logic_error("unrecoverable preemption history");

    request.Preempt(key);
    Control(request.PlanPreemptRelease(), events, &item);
    request.GroupReleased(key);
    item.residentTokens = 0;
    item.expertOwner.reset();
    item.nextDraftLimit = 0;
    if (Stopped(item, events)) {
        // 归还期间被取消或到期，已确认本代无占用，既不重排也不重复发 EndRequest。
        const auto outcome = request.ReadOutcome();
        if (outcome.state != RequestLifecycle::State::Finished)
            throw std::logic_error("preempted request still owns resources");
        item.error = outcome.reason == FinishReason::TIMEOUT ? "request deadline exceeded" : GenerationCancelled().what();
        Deliver(running, order, &events);
        return;
    }
    queue.Insert(item.ticket, AdmissionTicket::Clock::now());
    positions.emplace(item.sequence, victim->first);
    waiting.insert(running.extract(victim));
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
    bool checkGrowth = false;
    auto plan = [&](uint64_t order, const AdmissionRoom *available, Continuation *candidate) {
        auto &item = running.at(order);
        const auto start = item.request.Counts().computed;
        const auto capacity = uint32_t(item.prompt.size()) + item.options.maxNewTokens - 1;
        const auto end = item.request.PrefillEnd();
        const auto size = ExpertChunk(start, end, available ?
            room.Allowance(start, *available, end, item.expertOwner, true) :
            room.Continuation(start, end, 0, item.expertOwner));
        if (!size) {
            // 只有已确认进入 Decode 且连单独执行也放不下下一位置时，才需要额外复核。
            if (!available && start >= end && ResidentLimit().Required(uint64_t(start) + 1) >
                (item.expertOwner ? pools.Capacity(*item.expertOwner) : ResidentLimit().pages))
                checkGrowth = true;
            room.Debit(start, 0, capacity, available != nullptr, end, item.expertOwner);
            return;
        }
        const bool trace = events.trace && events.trace(item.sequence);
        const bool reuse = candidate && candidate->allowance == size;
        auto cmd = reuse ? std::move(candidate->cmd) : PlanGenerationStep(item.request, size, trace);
        if (reuse) cmd.trace = cmd.step && trace;
        room.Debit(start, cmd.count, capacity, available != nullptr, end, item.expertOwner);
        if (reuse && events.measureContinuation) ++item.result.continuation.adopted;
        if (reuse && events.continuation) events.continuation(item.sequence, cmd, true);
        if (available && events.budget) events.budget(BudgetPoint::Admitted, item.sequence, room.Available());
        selected.push_back(order);
        commands.push_back(std::move(cmd));
        if (events.budget) events.budget(BudgetPoint::Planned, item.sequence, room.Available());
    };

    // 每次重试前至少有一项已确认归还。禁止预支计划中的页或抢占最后一个请求。
    const size_t attempts = std::max<size_t>(1, running.size());
    for (size_t attempt = 0; attempt < attempts; ++attempt) {
        checkGrowth = false;
        for (const auto &entry : running)
            room.Hold(entry.second.request.Counts().computed, entry.second.expertOwner);

        // 候选只替代续算顺序和指令构造。重新核算本轮预算，准入始终扫描当前等待队列。
        if (events.continuationMode != ContinuationMode::Serial && MatchesNext()) {
            for (auto &row : nextRound) plan(row.order, nullptr, &row);
        } else {
            for (auto order : ContinuationOrder(false)) plan(order, nullptr, nullptr);
        }
        nextRound.clear();
        for (size_t i = 0; i < commands.size(); ++i) {
            if (commands[i].phase != Phase::Prefill) continue;
            prefillCursor = selected[i];
            break;
        }

        if (!running.empty() && selected.empty()) {
            const auto proposal = PreemptionPlan();
            const auto before = running.size();
            FinishRound(events);
            if (running.size() == before) {
                if (proposal.empty()) DiagnoseKVBlockage(false);
                else PreemptOne(proposal.front(), events);
                FinishRound(events);
            }
            if (running.empty()) return selected;
            room = NewBudget();
            continue;
        }

        // 只标记错误，槽位与 KV 仍由原请求持有。本轮其他行照常下发，按归还回执交付。
        if (checkGrowth) DiagnoseKVBlockage(true);

        // 抢占确认后的这一轮先让保留请求取得进展，避免立即把刚释放的页还给被抢占者。
        if (attempt || slotsBlocked || waiting.empty() || running.size() == budget.maxBatch) return selected;
        bool attempted = false;
        auto history = [&](uint64_t order) {
            // 抢占后的输入边界在 Admit 时才更新，此时按已接受的历史试算。
            const auto &item = waiting.at(order);
            return uint32_t(item.prompt.size() + item.result.tokenIds.size());
        };
        auto remaining = [&](uint64_t order) {
            // 不能用一张卡的静态上限和另一张卡的空闲页拼出一个可执行的首块。
            return room.Available(backend.expertWorld ? ResidentLimit().Required(history(order)) : 0);
        };
        auto minimum = [&](uint64_t order) {
            if (events.budget) events.budget(BudgetPoint::Candidate, waiting.at(order).sequence, remaining(order));
            return room.Minimum(history(order));
        };
        queue.Scan(AdmissionTicket::Clock::now(), remaining, minimum, [&](uint64_t order, AdmissionRoom available) {
            attempted = true;
            if (lastAdmission == UINT64_MAX) throw std::overflow_error("admission order exhausted");
            auto it = waiting.find(order);
            // 前一项初始化可能等待多个 Worker。后继项在此期间仍在排队，抢占后也须累计这段等待。
            const auto removedAt = AdmissionTicket::Clock::now();
            if (it->second.ticket.deadline <= removedAt ||
                (events.cancelled && events.cancelled(it->second.sequence))) return false;
            const bool protectedBefore = queue.Remove(it->second.ticket, removedAt);
            auto &item = running.insert(waiting.extract(it)).position->second;
            positions.erase(item.sequence);
            auto &request = item.request;
            const bool initial = !item.admission && request.Key().generation == 1;
            if (initial) request.PrepareInitialAdmission();
            else request.Admit();
            // 仍有可能在途时保留原申请记录，故障恢复不能把已提交的请求当作从未发送。
            item.admission = ++lastAdmission;
            item.nextDraftLimit = 0;
            item.result.restoredTokens = 0; // 只记录本代已确认的恢复位置。
            const auto capacity = uint32_t(item.prompt.size()) + item.options.maxNewTokens - 1;
            auto begin = PlanGenerationBegin(request, item.prompt, item.result.tokenIds, capacity,
                                             item.options.Sampling());
            if (backend.expertWorld)
                begin.expertEligible = room.Eligible(room.Minimum(request.PrefillEnd()).pages,
                                                     ResidentLimit().Required(request.PrefillEnd()));
            if (mtpLimit || (events.wait && backend.windowAsync)) {
                auto &guard = begin.guard.emplace();
                guard.eos = GuardTokens(item.options);
                if (item.ticket.deadline != AdmissionTicket::Clock::time_point::max())
                    guard.deadlineNs = std::chrono::duration_cast<std::chrono::nanoseconds>(
                        item.ticket.deadline.time_since_epoch()).count();
            }
            if (prefix) {
                if (!available.pages) throw std::logic_error("missing room for first prefix input");
                const auto page = ResidentLimit().pageTokens;
                // 缓存可能返回任意更短的整页前缀。为首块留下足够额度，未命中时按零起点试算。
                const auto pages = uint32_t((begin.prompt.size() - prefill.tailMinimum) / page);
                const auto first = prefill.StartupMinimum(page);
                const auto need = ResidentLimit().Required(first);
                if (available.tokens >= first && available.pages >= need) {
                    begin.restoreLimit = pages * page;
                    begin.restorePages = uint32_t(std::min<uint64_t>(pages, available.pages - need));
                    if (!expertPrefixes.empty() && begin.restoreLimit)
                        begin.expertRestorePages = room.RestoreLimits(need, begin.restorePages);
                }
            }
            for (size_t rank = 0; rank < backend.ranks; ++rank) request.AllocationSubmitted(begin.key, rank);
            std::optional<ExecutorReply> init;
            try {
                init = BeginRound(order, begin, events, commands, selected, room, available);
            } catch (const BeginRejected &rejection) {
                if (!rejection.Confirmed(begin.key, backend.ranks)) throw;
                // 新代首块尚未扣账。仅本代实际分配的卡登记归还，已接受的旧代输出保持不变。
                request.RejectAllocation(rejection);
                if (initial) request.ResolveInitialAdmission(false);
                if (rejection.SlotsBusy()) {
                    // 所有卡都没有空槽，本轮不再探测后继请求。只等待已知占用的真实归还。
                    if (running.size() == 1)
                        throw ExecutorFailure({ExecutorCode::RESOURCE_UNKNOWN, ErrorScope::Group,
                                               "no tracked owner for busy worker slots", begin.key});
                    slotsBlocked = true;
                    item.admission = 0;
                    if (Stopped(item, events)) {
                        item.result.admitted = false;
                        item.error = request.Reason() == FinishReason::CANCELLED ? GenerationCancelled().what() :
                                                                                 "request deadline exceeded";
                        Deliver(running, order, &events);
                        return false;
                    }

                    queue.Restore(item.ticket, removedAt, protectedBefore);
                    if (!positions.emplace(item.sequence, order).second ||
                        !waiting.insert(running.extract(order)).inserted)
                        throw std::logic_error("duplicate deferred admission");
                    return false;
                }
                // 申请序号只证明已下发。首次申请被拒绝时从未准入，重入失败仍保留此前的准入事实。
                item.result.admitted = !initial;
                // 已在等待期间裁定的取消或超时不可改写。同一轮首次发现错误时按最高优先级收尾。
                request.Finish(FinishReason::ERROR);
                item.error = request.Reason() == FinishReason::CANCELLED ? GenerationCancelled().what() :
                             request.Reason() == FinishReason::TIMEOUT ? "request deadline exceeded" : rejection.what();
                Deliver(running, order, &events);
                return true;
            }
            if (initial) request.ResolveInitialAdmission(true);
            if (!init) return true;
            if (!expertPrefixes.empty()) {
                const auto rank = item.expertOwner.value();
                const auto &local = expertPrefixes.at(rank);
                room.ExpertRoom(rank, local.ready, local.safe);
            } else {
                room.RefreshReady(readyPages, false, safePages);
            }
            if (init->computed) room.Restore(init->computed, init->sharedPages, available, item.expertOwner);
            // 成功回执可能晚于取消或超时。只登记待归还的占用，不能重新启用前缀或派发首块。
            if (Stopped(item, events)) {
                room.HoldCancelledAdmission();
                return true;
            }
            item.result.restoredTokens = init->computed;
            if (init->computed) request.Restored(begin.key, init->computed);
            plan(order, &available, nullptr);
            return true;
        }, lastOrder, [&](uint64_t order, uint64_t pages) {
            return room.ProtectPages(ResidentLimit().Required(history(order)), pages);
        });
        // 此路径没有独立在途传输或归还。空副本仍不能容纳任何候选的最小一步时，
        // 保留等待项并报告动态资源异常，不空转，也不当成输入超出静态上限。
        if (!attempted && running.empty() && !waiting.empty() &&
            ((safePages && *safePages < ResidentLimit().pages) ||
             std::any_of(expertPrefixes.begin(), expertPrefixes.end(),
                         [](const auto &local) { return local.safe.has_value(); }))) {
            uncertain = false;
            throw std::runtime_error("no safe KV admission on idle replica");
        }
        return selected;
    }
    throw std::logic_error("unreachable generation retry");
}

/**
 * 在一个归还事务内按已核实的进度和实际占用组织一批独立计算。
 * @param order 始终排除的归还请求原序号。
 * @param events 控制线程的取消、时限及预算回调。
 * @param slot 追加时须由通信线程开放，首批为空。
 * @param orders 成功时返回本批实际提交的运行项。
 * @param plans 成功时返回与实际发送一致的计划。
 * @return 无合法计划或通信线程已封口时返回假，临时预算不生效。
 */
bool ProcessGeneration::PlanDuringRelease(uint64_t order, const GenerationEvents &events,
                                           BatchWindow *slot, std::vector<uint64_t> &orders,
                                           std::vector<ExecutorCommand> &plans) {
    if (running.size() < 2) return false;
    auto room = NewBudget();
    for (auto &entry : running) {
        auto &item = entry.second;
        const auto counts = item.request.Counts();
        // 归还方可能已经有部分卡完成，仍按原进度占用整组预算，不能借用其额度。
        if ((entry.first != order || !slot) && !item.request.AllInUse()) return false;
        if (item.request.HasPendingStep()) return false;
        if (!Stopped(item, events) &&
            (counts.computed != counts.planned || item.residentTokens != counts.computed)) return false;
        // 取消、超时或交付失败时，已执行但被丢弃的输入仍然占页。未执行的撤销行不占新页。
        room.Hold(item.residentTokens);
    }

    orders.clear();
    plans.clear();
    std::vector<AdmissionRoom> snapshots;
    // 独立续算可以和本次归还交错；需要尾页的行留到确认后，其他候选仍可入选。
    const auto retiring = running.at(order).residentTokens;
    for (auto candidate : ContinuationOrder(false)) {
        if (candidate == order) continue;
        auto &item = running.at(candidate);
        if (Stopped(item, events)) continue;
        if (events.trace && events.trace(item.sequence)) return false;
        const auto start = item.request.Counts().computed;
        const auto until = item.request.PrefillEnd();
        const auto capacity = uint32_t(item.prompt.size()) + item.options.maxNewTokens - 1;
        const auto size = room.Continuation(start, until, retiring);
        if (!size) {
            room.Debit(start, 0, capacity, false, until);
            continue;
        }
        auto plan = PlanGenerationStep(item.request, size, false);
        room.Debit(start, plan.count, capacity, false, until);
        orders.push_back(candidate);
        plans.push_back(std::move(plan));
        snapshots.push_back(room.Available());
    }
    if (plans.empty()) return false;

    // 和普通组批使用相同顺序，先保障运行项的本轮计算及下一步增长，再判断能否准入。
    // 归还中的额度仍不可用。只试算第一个可选请求，不移出队列、不触发初始化或扣账。
    if (!waiting.empty() && !slotsBlocked) {
        const auto available = room.Available();
        if (available.Fits({1, 1, 1, 1})) {
            bool eligible = false;
            queue.Scan(AdmissionTicket::Clock::now(), [&](uint64_t) { return available; },
                [&](uint64_t id) {
                    const auto &item = waiting.at(id);
                    return room.Minimum(uint32_t(item.prompt.size() + item.result.tokenIds.size()));
                },
                [&](uint64_t, AdmissionRoom) {
                    eligible = true;
                    return false;
                });
            if (eligible) return false;
        }
    }
    for (auto candidate : orders)
        if (Stopped(running.at(candidate), events)) return false;

    const auto charges = ExpandPredictions(plans, orders, room, events);
    // 封口和交接用同一把锁裁决，未受理时不得推进生命周期、游标或发布扣账事件。
    if (slot && !slot->Offer(plans)) return false;
    nextRound.clear();
    bool rotated = false;
    for (size_t i = 0; i < orders.size(); ++i) {
        auto &item = running.at(orders[i]);
        SubmitRow(item, plans[i]);
        if (!rotated && plans[i].phase == Phase::Prefill) {
            prefillCursor = orders[i];
            rotated = true;
        }
        if (events.budget) events.budget(BudgetPoint::Planned, item.sequence, snapshots[i]);
    }
    for (const auto &[id, free] : charges) events.budget(BudgetPoint::Prediction, id, free);
    if (events.budget) events.budget(BudgetPoint::Submit, 0, room.Available());

    return true;
}

/**
 * 归还一项已结束的分配，允许其他活动请求在上一批核实后继续独立执行。
 * 不依赖待归还资源，不接纳新项，不在该批次上叠加提前续算。只有实际下发才消耗本轮预算。
 * @param order 即将归还的原始入队号。
 * @param end 本代最终归还指令。
 * @param events 控制线程的交接和输出回调。
 * @param released 完整确认后、交付原请求前置真，后续的计算故障不得再上报为该请求回收失败。
 * @return 已交给双帧事务时返回真。条件不足时保留普通归还路径，提交后任何错误均不得重发。
 */
bool ProcessGeneration::ReleaseAndAdvance(uint64_t order, const ExecutorCommand &end,
                                          const GenerationEvents &events, bool &released) {
    if (!backend.releaseBatchAsync || !events.wait) return false;
    std::vector<uint64_t> orders;
    std::vector<ExecutorCommand> plans;
    if (!PlanDuringRelease(order, events, nullptr, orders, plans)) return false;
    auto window = std::make_shared<ReleaseBatchWindow>(events.wake, true);
    // 各卡的归还可能早于部分续算。保留窗口开启时的占用，不能用未来的增长否决旧回执。
    const auto original = prefix ? ActivePages() : 0;
    const auto held = ResidentLimit().Required(running.at(order).residentTokens);
    auto pending = backend.releaseBatchAsync(end, plans, window);
    auto deliver = [&](const ExecutorReply *latest = nullptr) {
        // 先记录解除共享前的占用。最终归还晚到时，核对窗口末帧后再交付请求。
        const auto active = latest && latest->readyPages ? ActivePages() : 0;
        ConfirmControl(end, window->released, &running.at(order), original);
        if (latest && latest->readyPages) {
            if (held > active) throw std::runtime_error("invalid overlapping release pages");
            ObserveReadyPages(*latest, active - held + window->released.sharedPages);
        }
        running.at(order).request.GroupReleased(end.key);
        released = true;
        Deliver(running, order, &events);
    };
    auto advance = [&](const std::vector<ExecutorReply> &rows) {
        // 先收到计算时只能扣除可能已经归还的页。共享部分在最终合并时按真实引用核对。
        AcceptRound(events, plans, orders, rows, false, false, false, released ? 0 : held);
    };
    Await(events, *window->first, nullptr, &running.at(order));
    const auto first = window->published;
    if (first == ReleaseBatchWindow::First::Release) deliver();
    else if (first == ReleaseBatchWindow::First::Batch) {
        advance(window->batch);
        std::shared_ptr<ReleaseBatchWindow::Step> previous;
        while (auto slot = window->Next()) {
            if (slot == previous) break;
            if (!PlanDuringRelease(order, events, slot.get(), orders, plans)) {
                slot->Decline();
                break;
            }
            Await(events, *slot->first);
            CollectReleases(events, *window->done, running.at(order));
            if (slot->releaseFirst) deliver();
            Await(events, *slot->done);
            if (slot->replies.empty()) break; // 故障唤醒，原事务会交付具体原因。
            advance(slot->replies);
            if (released) break;
            previous = std::move(slot);
        }
    }
    Await(events, *window->done, nullptr, released ? nullptr : &running.at(order));
    pending.get();
    if (first == ReleaseBatchWindow::First::None || window->batchLast.size() != backend.ranks)
        throw std::runtime_error("incomplete release batch");
    if (first == ReleaseBatchWindow::First::Release) advance(window->batch);

    // 窗口封口后，每卡的最后一帧都应覆盖所有续算及本次归还。先逐卡检查，再发布共同余量。
    ExecutorReply latest{};
    latest.readyPages = window->LatestReadyPages(backend.ranks, &latest.rankReadyPages);
    latest.safePages = window->LatestSafePages(backend.ranks, latest.rankSafePages);
    if (!released) deliver(&latest);
    else ObserveReadyPages(latest, latest.readyPages ? ActivePages() : 0);
    return true;
}

/** 只有本请求的资源收尾成功后才向调用方交付结果，不查询其他请求的空闲状态。 */
bool ProcessGeneration::FinishRound(const GenerationEvents &events, bool allowBatch) {
    bool advanced = false;
    for (;;) {
        // 等待一次归还时更早遍历过的请求也可能过期，从头复查并逐个确认，避免遗留收尾项。
        RefreshDeadlines(events);
        auto it = std::find_if(running.begin(), running.end(), [&](auto &entry) {
            return Stopped(entry.second, events);
        });
        if (it == running.end()) return advanced;
        auto &item = it->second;
        auto &request = item.request;
        const auto outcome = request.ReadOutcome();
        if (outcome.reason == FinishReason::CANCELLED) item.error = GenerationCancelled().what();
        if (outcome.reason == FinishReason::TIMEOUT) item.error = "request deadline exceeded";
        ExecutorCommand end{ExecutorOp::EndRequest, request.Key()};
        end.reason = outcome.reason;
        bool released = false;
        try {
            if (allowBatch && !advanced && ReleaseAndAdvance(it->first, end, events, released)) {
                advanced = true;
                continue;
            }
            Control(end, events, &item);
            request.GroupReleased(end.key);
        } catch (...) {
            if (released) throw;
            if (events.noOutput && events.groupFailed && events.groupFailed()) throw;
            cleanupError = std::current_exception();
            request.GroupLost();
            last.emplace(request);
            if (events.cleanupFailed) events.cleanupFailed(item.sequence, item.error);
            throw;
        }
        Deliver(running, it->first, &events);
    }
}

/**
 * 复核所有本轮在途请求，只有下一轮全体可进入单步 Decode 才提前提交。
 * @param events 交接最新取消、诊断和预算信息。
 * @param window 仅绑定本次首帧。封口时保留候选供正常调度复核。
 * @return 成功登记续算返回真，实际输入和输出进度仍分别等待 Worker 回执。
 */
bool ProcessGeneration::SubmitNext(const GenerationEvents &events, BatchWindow &window) {
    if (nextRound.empty() || nextRound.size() != running.size() ||
        (!waiting.empty() && running.size() < budget.maxBatch)) return false;

    auto room = NewBudget();
    for (const auto &row : nextRound) {
        auto &item = running.at(row.order);
        const auto &request = item.request;
        if (row.cmd.phase != Phase::Decode || row.cmd.count != 1 || !request.HasPendingStep() ||
            !request.AllInUse() || !(request.Key() == row.cmd.key) ||
            row.cmd.start != request.Counts().planned || row.cmd.step != row.generated + 1 ||
            row.cmd.step > item.options.maxNewTokens || (events.trace && events.trace(item.sequence)) ||
            Stopped(item, events)) return false;
        room.HoldPlanned(request.Counts().computed, row.cmd.start);
    }

    std::vector<ExecutorCommand> plans;
    std::vector<AdmissionRoom> snapshots;
    for (const auto &row : nextRound) {
        const auto &item = running.at(row.order);
        if (row.allowance != room.Continuation(row.cmd.start, item.request.PrefillEnd())) return false;
        room.Debit(row.cmd.start, row.cmd.count, uint32_t(item.prompt.size()) + item.options.maxNewTokens - 1,
                   false, item.request.PrefillEnd());
        plans.push_back(row.cmd);
        snapshots.push_back(room.Available());
    }
    if (!window.Offer(std::move(plans))) return false;

    for (size_t i = 0; i < nextRound.size(); ++i) {
        const auto &row = nextRound[i];
        auto &item = running.at(row.order);
        item.request.Submitted(row.cmd);
        TraceCounts("submit", item.request, row.cmd);
        if (events.measureContinuation) ++item.result.continuation.adopted;
        if (events.continuation) events.continuation(item.sequence, row.cmd, true);
        if (events.budget) events.budget(BudgetPoint::Planned, item.sequence, snapshots[i]);
    }
    if (events.budget) events.budget(BudgetPoint::Submit, 0, room.Available());
    return true;
}

/**
 * 核实每条实际提交记录的进度、占用与输出，任何一项不完整时拒绝整批。
 * @param plans 按提交顺序保存的执行行。
 * @param orders 原始入队序号，逐行核对运行集合中的 UUID 和资源代次。
 * @param replies 进程组已按行汇总的设备回执。
 * @param standalone 独立批次允许单卡输入拒绝或经全组核实的采样故障。
 */
void ProcessGeneration::CheckRoundProgress(const std::vector<ExecutorCommand> &plans,
                                            const std::vector<uint64_t> &orders,
                                            const std::vector<ExecutorReply> &replies,
                                            bool standalone) const {
    if (orders.size() != plans.size()) throw std::runtime_error("invalid generation order count");
    if (replies.size() != plans.size()) throw std::runtime_error("invalid generation batch size");
    const auto failed = replies.empty() ? 0u : replies.front().failedSample;
    if (failed && (!standalone || prefix || plans.size() < 2 || failed > plans.size() || !plans[failed - 1].step))
        throw std::runtime_error("unexpected batch sampling failure");
    for (size_t i = 0; i < plans.size(); ++i) {
        const auto &cmd = plans[i];
        const auto &reply = replies[i];
        // 通信层已核对回执和指令。取消行不再经过前向确认，在记账前仍须核实请求和资源代次。
        if (!(running.at(orders[i]).request.Key() == cmd.key))
            throw std::runtime_error("generation batch owner mismatch");
        if (reply.failedSample != failed || (failed && !reply.ValidFailedSample(cmd, backend.ranks)))
            throw std::runtime_error("unconfirmed sample failure");
        const bool rejected = !reply.rejectedInput.empty();
        if (reply.missingState && !rejected) throw std::runtime_error("missing request state without rejection");
        if (rejected && (!standalone || backend.ranks != 1 || plans.size() < 2 ||
                         !reply.ValidInputRejection(cmd) || (reply.readyPages && i + 1 != plans.size())))
            throw std::runtime_error("unexpected generation input rejection");
        if (reply.declinedPrefix || !reply.HasUsageFrom(backend.ranks) || reply.vocab != confirmed.vocab ||
            (!rejected && !cmd.draftCount && reply.computed != cmd.start + cmd.count) ||
            reply.usage.slots != 1 || reply.usage.pages != ResidentLimit().Required(reply.computed) ||
            (cmd.step ? reply.token >= reply.vocab : reply.token != 0) ||
            reply.logits.size() != (cmd.trace ? reply.vocab : 0u))
            throw std::runtime_error("invalid generation batch progress");
        // 被拒绝的行没有预测结果，已由 ValidInputRejection 排除候选、验证及下一步额度。
        if (!rejected) CheckPrediction(cmd, reply, running.at(orders[i]).options);
    }
}

/**
 * 先校验整批再交付单个请求。已失效的结果仍核实资源证据，不能推进进度。
 * @param events 本次调用的控制线程回调。
 * @param plans 实际执行的指令，已排除明确跳过的位置。
 * @param orders 原始入队序号，与指令顺序一致。
 * @param replies 已核对通信身份的逐项回执。
 * @param split 诊断拆帧不记录为混排。
 * @param ahead 续算阶段只能在上一轮真实结果通过后切换。
 * @param ordinary 独立下发，未与归还、恢复或提前续算共用窗口。
 * @param excludedPages 本批回执产生时可能不在卡上的页，仅用于归还交错或恢复重试。
 */
void ProcessGeneration::AcceptRound(const GenerationEvents &events, const std::vector<ExecutorCommand> &plans,
                                    const std::vector<uint64_t> &orders, const std::vector<ExecutorReply> &replies,
                                    bool split, bool ahead, bool ordinary, uint64_t excludedPages) {
    CheckRoundProgress(plans, orders, replies, ordinary && !split && !ahead);
    if (!expertPrefixes.empty()) {
        // 同卡未参批的请求仍占用物理页。用上轮已去重的占用加上各行实际增长，不能只看末行。
        std::vector<std::optional<uint64_t>> occupied(backend.expertWorld);
        std::vector<bool> reported(backend.expertWorld);
        for (size_t i = 0; i < replies.size(); ++i) {
            const auto &item = running.at(orders[i]);
            const auto owner = item.expertOwner.value();
            const auto &reply = replies[i];
            if (reply.expertOwner != owner || owner >= occupied.size())
                throw std::runtime_error("incorrect expert batch owner");
            if (!split && reported[owner]) throw std::runtime_error("early expert page room");
            if (!occupied[owner]) occupied[owner] = WorkerPages(owner);
            if (item.residentTokens != plans[i].start || reply.computed < plans[i].start)
                throw std::runtime_error("invalid expert resident progress");
            *occupied[owner] += ResidentLimit().Additional(plans[i].start, reply.computed - plans[i].start);

            // 拆帧时每条回执对应一个真实边界。普通组批只有本卡最后一行携带余量。
            if (split || reply.readyPages || reply.safePages || !reply.rankReadyPages.empty() ||
                !reply.rankSafePages.empty()) {
                ObserveReadyPages(reply, *occupied[owner]);
                reported[owner] = true;
            }
        }
        for (size_t rank = 0; rank < occupied.size(); ++rank)
            if (occupied[rank] && !reported[rank]) throw std::runtime_error("missing expert page room");
    } else if (prefix && !replies.empty()) {
        // 普通 TP 同一行占用相同。已驻留的共享前缀只计一次，每行仅累加实际保留的新增页。
        auto occupied = ActivePages();
        if (excludedPages > occupied) throw std::runtime_error("invalid overlapping KV occupancy");
        occupied -= excludedPages;
        for (size_t i = 0; i < replies.size(); ++i) {
            const auto &reply = replies[i];
            const auto start = running.at(orders[i]).residentTokens;
            if (start != plans[i].start || reply.computed < start)
                throw std::runtime_error("invalid resident KV progress");
            occupied += ResidentLimit().Additional(start, reply.computed - start);
            if (split || i + 1 == replies.size()) ObserveReadyPages(reply, occupied);
        }
    } else if (split) {
        for (const auto &reply : replies) ObserveReadyPages(reply);
    } else if (!replies.empty()) {
        ObserveReadyPages(replies.back());
    }

    // 一批的所有回执已经核对。先统一更新实际占页量，避免首行的负载回调漏掉同批后续行。
    for (size_t i = 0; i < orders.size(); ++i) running.at(orders[i]).residentTokens = replies.at(i).computed;
    if (events.resident) {
        // 预检拒绝行未执行。整批首块被拒绝时占用可为零，不能发送虚假的运行负载。
        for (size_t i = 0; i < orders.size(); ++i) {
            if (replies[i].rejectedInput.empty()) events.resident(running.at(orders[i]).sequence);
        }
    }

    if (!replies.empty() && replies.front().failedSample) {
        // 设备已写入的页仍由原请求持有，只有归还回执才能释放。已裁定的取消或超时不可改写。
        nextRound.clear();
        for (size_t i = 0; i < orders.size(); ++i) {
            auto &item = running.at(orders[i]);
            item.request.Finish(FinishReason::ERROR);
            if (item.request.Reason() == FinishReason::ERROR) item.error = "nonfinite logits in generation batch";
            TraceCounts("batch_error", item.request, plans[i]);
        }
        return;
    }

    // 只记录已得到整批确认的多请求帧。诊断拆帧和单独生成不算作混排证据。
    static const bool traceBatches = [] {
        const auto value = std::getenv("WEAVEINFER_GENERATION_PROGRESS_TRACE");
        return value && value[0] == '1' && !value[1];
    }();
    if (traceBatches && plans.size() > 1 && !split) {
        uint32_t prefills = 0, tokens = 0;
        size_t computed = 0;
        for (size_t i = 0; i < plans.size(); ++i) {
            if (!replies[i].rejectedInput.empty()) continue;
            ++computed;
            prefills += plans[i].phase == Phase::Prefill;
            tokens += plans[i].count;
        }
        if (computed > 1)
            std::fprintf(stderr, "WEAVEINFER_GENERATION_BATCH %zu %u %u\n", computed, prefills, tokens);
    }
    for (size_t i = 0; i < plans.size(); ++i) {
        auto &item = running.at(orders[i]);
        auto &request = item.request;
        const auto &cmd = plans[i];
        const auto &reply = replies[i];
        if (!reply.rejectedInput.empty()) {
            // 已裁定的取消和超时继续有效。保留原位置和引用，随后走正常归还确认。
            request.Finish(FinishReason::ERROR);
            if (request.Reason() == FinishReason::ERROR) item.error = reply.rejectedInput;
            TraceCounts("reject", request, cmd);
            continue;
        }
        if (events.measureContinuation) {
            if (ahead) ++item.result.continuation.ahead;
            if (!split && plans.size() > 1 && cmd.phase == Phase::Decode)
                ++item.result.continuation.sharedDecode;
        }
        if (prefix) {
            auto &refs = expertPrefixes.empty() ? prefixRefs : expertPrefixes.at(item.expertOwner.value()).refs;
            refs.Advance(cmd.key, reply.computed / ResidentLimit().pageTokens);
        }
        // 多卡共用的执行帧不能按请求撤销。保留各卡已执行区间和实际占页，丢弃这一行的输出。
        auto discard = [&] {
            TraceCounts("discard", request, cmd);
            if (!traceBatches || backend.ranks < 2) return;
            const auto id = RequestIdText(cmd.key.uuid);
            for (size_t rank = 0; rank < reply.rankUsage.size(); ++rank) {
                const auto &usage = reply.rankUsage[rank];
                std::fprintf(stderr, "WEAVEINFER_TP_DISCARD %s %llu %llu %zu %u %llu %u\n", id.data(),
                             static_cast<unsigned long long>(cmd.key.generation),
                             static_cast<unsigned long long>(cmd.step), rank, reply.computed,
                             static_cast<unsigned long long>(usage.pages), unsigned(usage.slots));
            }
        };
        if (Stopped(item, events)) {
            discard();
            continue;
        }
        item.nextDraftLimit = reply.nextDraftLimit;
        if (ahead) {
            for (size_t rank = 0; rank < backend.ranks; ++rank) request.Execute(cmd.key, rank, cmd.phase);
        }
        if (!request.ForwardCompleted(cmd, reply.computed))
            throw std::runtime_error("obsolete generation batch response");
        TraceCounts("forward", request, cmd);
        if (Stopped(item, events)) {
            discard();
            continue;
        }
        if (!cmd.step) continue;
        const size_t lastIndex = reply.verified ? reply.verified->prefix.size() : 0;
        for (size_t j = 0; j <= lastIndex; ++j) {
            const auto token = j == lastIndex ? reply.token : reply.verified->prefix[j];
            if (!request.Sampled(cmd.key, cmd.step + j)) throw std::logic_error("obsolete generation sample");
            TraceCounts("sample", request, cmd, token);
            item.result.tokenIds.push_back(token);
            try {
                if (events.token) events.token(item.sequence, token, reply.logits);
            } catch (const std::exception &error) {
                item.error = error.what();
                request.Finish(FinishReason::ERROR);
                break;
            }
            const auto reason = TokenReason(item.options, token);
            if (Stopped(item, events, reason, cmd.step + j == item.options.maxNewTokens)) break;
        }
    }
}

/**
 * 执行当前批次及可选的一轮提前续算。按已确认的进度建立计划，整批核验后再逐请求交付。
 * @param events 回调仅借用到本次调用结束。执行或归还结果不明时停止调度，由外层隔离进程组。
 */
void ProcessGeneration::Advance(const GenerationEvents &events) {
    if (!loaded || uncertain || delivery || !backend.batch || backend.fusedPrefill || backend.sample ||
        !ResidentLimit().pages || !confirmed.vocab || !events.done)
        throw std::logic_error("continuous generation unavailable");

    uncertain = true;
    try {
        // 轮间到达的取消和超时也可以与本轮独立计算并行。已经实际执行一批就交还控制权。
        if (FinishRound(events, true)) {
            uncertain = false;
            return;
        }
        std::vector<ExecutorCommand> commands;
        auto room = NewBudget();
        const auto selected = SelectRound(events, commands, room);
        for (const auto &[id, free] : ExpandPredictions(commands, selected, room, events))
            events.budget(BudgetPoint::Prediction, id, free);
        std::vector<ExecutorCommand> plans;
        std::vector<uint64_t> orders;
        std::vector<ExecutorReply> replies;
        const bool split = commands.size() > 1 &&
            std::any_of(commands.begin(), commands.end(), [](const auto &p) { return p.trace; });
        std::shared_ptr<BatchWindow> window;
        std::future<BatchWindow::Tail> completion;
        bool offered = false;
        auto execute = [&](const std::vector<ExecutorCommand> &batch) {
            if (!events.wait || !backend.batchAsync) return backend.batch(batch);
            // 首轮常规下发。只对全员在途、无诊断、可连续采样的批次开放一轮追加。
            // 可预测的解码还没有确认实际保留长度，不能提前固定下一个输入位置。
            const bool verifying = std::any_of(batch.begin(), batch.end(), [](const auto &cmd) {
                return cmd.draftCount != 0;
            });
            if (events.continuationMode == ContinuationMode::Submit && !mtpLimit && backend.windowAsync &&
                !split && batch.size() == running.size() &&
                std::all_of(batch.begin(), batch.end(), [](const auto &cmd) { return !cmd.trace && cmd.step; })) {
                window = std::make_shared<BatchWindow>(events.wake);
                completion = backend.windowAsync(batch, window);
                PrepareNext(events, batch);
                offered = SubmitNext(events, *window);
                Await(events, *window->first, offered ? window.get() : nullptr);
                if (window->replies.empty()) {
                    completion.get();
                    throw std::runtime_error("missing first batch response");
                }
                return std::move(window->replies);
            }
            auto receipt = std::make_shared<WorkerReceipt>(events.wake);
            auto pending = backend.batchAsync(batch, receipt);
            if (events.continuationMode != ContinuationMode::Serial && !verifying && !split &&
                pending.wait_for(std::chrono::seconds(0)) == std::future_status::timeout)
                PrepareNext(events, batch);
            Await(events, *receipt);
            return pending.get();
        };

        // 诊断词表逐帧提交。等待上一帧时后续请求可能到期，逐帧复查后再登记实际提交。
        for (size_t i = 0; i < selected.size(); ++i) {
            auto &item = running.at(selected[i]);
            const auto &cmd = commands[i];
            if (Stopped(item, events)) {
                room.Withdraw(cmd.start, cmd.count, uint32_t(item.prompt.size()) + item.options.maxNewTokens - 1,
                              item.request.PrefillEnd(), cmd.draftCount, item.expertOwner);
                if (events.budget) events.budget(BudgetPoint::Withdrawn, item.sequence, room.Available());
                continue;
            }
            SubmitRow(item, cmd);
            plans.push_back(cmd);
            orders.push_back(selected[i]);
            if (split) {
                auto part = execute({cmd});
                if (part.size() != 1) throw std::runtime_error("invalid trace response count");
                replies.push_back(std::move(part.front()));
            }
        }

        if (events.budget) events.budget(BudgetPoint::Submit, 0, room.Available());
        if (!split && !plans.empty()) {
            try {
                replies = execute(plans);
            } catch (const BatchSamplingFailure &failure) {
                if (window || failure.rows.empty() || !failure.rows.front().failedSample) throw;
                replies = failure.rows;
            }
        }
        AcceptRound(events, plans, orders, replies, split, false, !window);
        if (window) {
            Await(events, *window->done, offered ? window.get() : nullptr);
            auto tail = completion.get();
            if (tail.size() != (offered ? nextRound.size() : 0))
                throw std::runtime_error("unexpected continuation receipts");
            if (offered) {
                plans.clear();
                orders.clear();
                replies.clear();
                for (size_t i = 0; i < tail.size(); ++i) {
                    const auto &row = nextRound[i];
                    if (!tail[i]) {
                        auto &item = running.at(row.order);
                        if (!Stopped(item, events))
                            throw std::runtime_error("active continuation skipped");
                        // 与已执行但结果失效的 discard 分开记录，不为跳过的行推进计算或生成计数。
                        TraceCounts("skip", item.request, row.cmd);
                        continue;
                    }
                    plans.push_back(row.cmd);
                    orders.push_back(row.order);
                    replies.push_back(std::move(*tail[i]));
                }
                nextRound.clear();
                AcceptRound(events, plans, orders, replies, false, true);
            }
        }
        FinishRound(events, true);
        if (nextRound.size() != running.size()) nextRound.clear();
        uncertain = false;
    } catch (...) {
        nextRound.clear();
        if (uncertain && !delivery && !cleanupError && events.noOutput && events.groupFailed && events.groupFailed())
            InterruptRound(events);
        else if (uncertain)
            for (auto &entry : running) entry.second.request.GroupLost();
        throw;
    }
}

const char *GenerationEvents::PrefillRestartError(uint32_t sequence, const RequestLifecycle &request,
                                                  size_t inputTokens, const GenerationResult &result) const {
    const bool intact = request.Reason() == FinishReason::NONE && request.CurrentPhase() != Phase::Decode &&
                        request.Counts().generated == 0 && result.tokenIds.empty() &&
                        request.PrefillEnd() == inputTokens && inputTokens != 0 &&
                        request.Key().generation != std::numeric_limits<uint64_t>::max() &&
                        noOutput && noOutput(sequence);
    return intact ? nullptr : "generation interrupted by worker group failure";
}

/**
 * 故障边界只保留控制线程已核实的进度。输出记录或完整输入无法核实时不重算。
 * @param events 持有服务交付证据。旧组仍可能占有资源，不能在这里增加可用额度。
 */
void ProcessGeneration::InterruptRound(const GenerationEvents &events) {
    const auto restartError = [&](const Waiting &item) {
        return events.PrefillRestartError(item.sequence, item.request, item.prompt.size(), item.result);
    };
    const auto now = AdmissionTicket::Clock::now();
    // 抢占重排项不能按初次等待处理。已经有输出的历史不得经新组再次执行。
    for (auto it = waiting.begin(); it != waiting.end();) {
        auto current = it++;
        auto &item = current->second;
        if (!item.admission || !restartError(item)) continue;
        queue.Remove(item.ticket, now);
        positions.erase(item.sequence);
        running.insert(waiting.extract(current));
    }

    interruptedAt = now;
    for (auto &entry : running) {
        auto &item = entry.second;
        auto &request = item.request;
        const auto key = request.Key();
        if (request.Reason() != FinishReason::NONE) {
            item.result.cleanupGeneration = key.generation;
        } else if (const auto *error = restartError(item)) {
            item.result.interruptedGeneration = key.generation;
            item.error = error;
        }
        request.GroupLost();
        request.Finish(FinishReason::ERROR);
    }
    interrupted = true;
}

std::vector<RecoveryRequest> ProcessGeneration::RecoveryRequests() const {
    if (!interrupted) throw std::logic_error("no interrupted worker group");
    std::vector<RecoveryRequest> rows;
    rows.reserve(waiting.size() + running.size());
    const auto append = [&](const Waiting &item, const char *kind) {
        rows.push_back({item.sequence, item.request.Key().generation, item.admission != 0,
                        item.result.tokenIds.size(), kind,
                        item.result.cleanupGeneration ? ReasonText(item.request.Reason()) : "error"});
    };
    for (const auto &entry : waiting) append(entry.second, "waiting");
    for (const auto &entry : running) {
        const auto &item = entry.second;
        append(item, item.result.cleanupGeneration ? "cleanup" :
                     item.result.interruptedGeneration ? "interrupted" : "prefill");
    }
    return rows;
}

/** 仅在整组进程退出已经核实后，将未知的本代占用逐卡结清。 */
void ProcessGeneration::ConfirmRetired(RequestLifecycle &request) {
    for (size_t rank = 0; rank < request.Participants(); ++rank) {
        if (request.ResourceAt(rank) == RequestLifecycle::Resource::Unknown)
            request.VerifiedReleased(request.Key(), rank);
    }
    if (request.Status() != RequestLifecycle::State::Finished)
        throw std::logic_error("incomplete recovery cleanup");
}

/** 旧代已经收尾。按原始提交建立纯主机等待记录，不接触设备或旧执行进度。 */
void ProcessGeneration::RestartWaiting(uint64_t order, Waiting &item, AdmissionTicket::Clock::time_point since) {
    auto fresh = item.request.RestartPrompt(item.prompt.size());
    queue.Insert(item.ticket, since);
    if (!positions.emplace(item.sequence, order).second)
        throw std::logic_error("duplicate submission during recovery");
    if (!waiting.emplace(order, Waiting{item.sequence, std::move(fresh), std::move(item.prompt),
            std::move(item.options), std::move(item.ticket), {}, item.admission}).second)
        throw std::logic_error("duplicate prompt during recovery");
}

AdmissionTicket::Clock::time_point ProcessGeneration::PollRecovery(const GenerationEvents &events) {
    if (!interrupted || delivery || !events.done || !events.cancelled)
        throw std::logic_error("invalid recovery event handling");

    for (auto it = waiting.begin(); it != waiting.end();) {
        auto current = it++;
        if (events.cancelled(current->second.sequence))
            FinishWaiting(current->first, FinishReason::CANCELLED, &events);
    }
    auto deadline = RefreshDeadlines(events);
    for (auto it = running.begin(); it != running.end();) {
        auto current = it++;
        auto &item = current->second;
        if (item.result.interruptedGeneration || item.result.cleanupGeneration) continue;
        const bool cancelled = events.cancelled(item.sequence);
        if (!cancelled && item.ticket.deadline > AdmissionTicket::Clock::now()) {
            deadline = std::min(deadline, item.ticket.deadline);
            continue;
        }

        // 旧执行的错误原因已经锁定。为原提交另建无设备占用的等待记录，只在该记录上裁决取消和超时。
        const auto order = current->first;
        ConfirmRetired(item.request);
        RestartWaiting(order, item, interruptedAt);
        running.erase(current);
        FinishWaiting(order, cancelled ? FinishReason::CANCELLED : FinishReason::TIMEOUT, &events);
    }
    return deadline;
}

bool ProcessGeneration::MatchesExecution(const ProcessGeneration &old) const {
    return loaded && old.loaded && contextLimit == old.contextLimit && backend.ranks == old.backend.ranks &&
           backend.expertWorld == old.backend.expertWorld && confirmed.vocab == old.confirmed.vocab &&
           features == old.features && rankFeatures == old.rankFeatures && mtpLimit == old.mtpLimit &&
           prefill.minimum == old.prefill.minimum && prefill.alignment == old.prefill.alignment &&
           prefill.tailMinimum == old.prefill.tailMinimum &&
           ResidentLimit().pageTokens == old.ResidentLimit().pageTokens;
}

void ProcessGeneration::RecoverFrom(ProcessGeneration &old, const GenerationEvents &events) {
    RequireIdle();
    if (!old.interrupted || !events.done || lastOrder || !waiting.empty() ||
        old.delivery || !MatchesExecution(old) || !ResidentLimit().pages)
        throw std::logic_error("invalid generation handoff");
    // EP 重建可能只缩小最大卡的容量。按新组可容纳的完整输入复查，准入时重新筛选归属卡。
    const auto limit = InputLimit();
    const bool shrunk = limit.pages < old.InputLimit().pages;

    // 完整移动排队、年龄、时限和保护索引。没有队列重建、重新编号或延长期限。
    old.interrupted = false;
    queue = std::move(old.queue);
    positions = std::move(old.positions);
    waiting = std::move(old.waiting);
    lastOrder = old.lastOrder;
    lastAdmission = old.lastAdmission;
    for (auto it = old.running.begin(); it != old.running.end();) {
        auto current = it++;
        auto &item = current->second;
        auto &request = item.request;
        ConfirmRetired(request);
        if (!item.result.interruptedGeneration && !item.result.cleanupGeneration) {
            RestartWaiting(current->first, item, old.interruptedAt);
            old.running.erase(current);
            continue;
        }
        if (request.Reason() == FinishReason::CANCELLED) item.error = GenerationCancelled().what();
        if (request.Reason() == FinishReason::TIMEOUT) item.error = "request deadline exceeded";
        if (request.Reason() == FinishReason::ERROR && item.error.empty()) item.error = "generation failed";
        old.Deliver(old.running, current->first, &events);
    }
    // 只检查保留下来的完整输入。旧组已交付输出的请求不在这里重算或重新拒绝。
    for (auto it = waiting.begin(); it != waiting.end();) {
        auto current = it++;
        auto &item = current->second;
        // 最后一次恢复轮询与新组接手之间仍可到达取消或超时。先结清原等待，再对有效请求做准入复查。
        if (events.cancelled && events.cancelled(item.sequence)) {
            FinishWaiting(current->first, FinishReason::CANCELLED, &events);
            continue;
        }
        if (item.ticket.deadline <= AdmissionTicket::Clock::now()) {
            FinishWaiting(current->first, FinishReason::TIMEOUT, &events);
            continue;
        }

        if (shrunk && !pools.FitsInput(item.prompt.size(), backend.expertWorld != 0)) {
            item.result.kvRejection = std::make_shared<KVCapacityExceeded>(
                uint32_t(item.prompt.size()), limit.Required(item.prompt.size()), limit);
            FinishWaiting(current->first, FinishReason::ERROR, &events);
        }
    }
    RefreshDeadlines(events);
}

} // namespace weaveinfer::distributed

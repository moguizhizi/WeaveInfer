#pragma once

#include "distributed/executor_command.h"
#include <algorithm>
#include <atomic>
#include <initializer_list>
#include <limits>

namespace weaveinfer::distributed {

/** 协调进程的请求记录，由调度控制线程单独写入。阶段只在运行期间有值。 */
class RequestLifecycle {
public:
    /** 请求的调度归属。进入收尾即停止接受新批次。 */
    enum class State : uint32_t { Created, Waiting, Running, Finishing, Finished };

    /** 协调进程内一次读取的主状态和首次结束原因。快照按值交接，不引用请求或设备。 */
    struct Outcome {
        State state;          ///< 本次发布的调度状态，只有全部确认归还或无占用时才可为 Finished。
        FinishReason reason;  ///< 进入 Finishing 前恒为 NONE，之后沿用第一次裁决，包括清理失败时。
    };

    /** 单次分配在一个 Worker 上的状态，断连不能当作归还。 */
    enum class Resource { Unallocated, InUse, Draining, Quiescent, Released, Unknown };

    /** 普通自回归请求的进度快照。由协调线程更新，收尾后仍可核对末次有效位置。 */
    struct Progress {
        uint32_t planned{};   ///< 已提交连续区间的右端点，可能包含尚未完成或收尾时作废的计划。
        uint32_t computed{};  ///< 各参与卡共同确认的有效输入前缀长度，包含恢复的前缀。
        uint64_t generated{}; ///< 已接受的采样步数，包含停止 Token，不随前向或资源归还增加。
    };

    /**
     * 按原始输入长度建立普通自回归请求的进度边界，不持有 Token 数据。
     * @param id 请求的内部 UUID。
     * @param ranks 参与同一副本计算的 Worker 数。
     * @param inputTokens 原始提示词的 Token 数，必须能用协议位置字段表示。
     */
    RequestLifecycle(RequestId id, size_t ranks, size_t inputTokens)
        : promptLength(inputTokens), prefillEnd(inputTokens), key{id, 1}, resources(ranks) {
        if (!ranks || id == RequestId{}) throw std::invalid_argument("missing participant or UUID");
        if (!inputTokens || inputTokens > std::numeric_limits<uint32_t>::max())
            throw std::invalid_argument("invalid prompt length");
    }

    RequestKey Key() const { return key; }
    /**
     * 一次读出状态与结束原因。跨线程读取期间由持有方保证请求不被移走或销毁。
     * 读取不授予访问其他可变字段的权限。需要同时判断两个字段时须使用同一份快照。
     * @return 变更前或变更后的完整组合。
     */
    Outcome ReadOutcome() const noexcept { return outcome.value.load(std::memory_order_relaxed); }
    State Status() const noexcept { return ReadOutcome().state; }
    FinishReason Reason() const noexcept { return ReadOutcome().reason; }
    std::optional<Phase> CurrentPhase() const { return phase; }
    Resource ResourceAt(size_t rank) const { return resources.at(rank).status; }
    /** 请求在创建时绑定的参与卡数，抢占后重新分配也保持不变。 */
    size_t Participants() const { return resources.size(); }
    /** 复核已记录的本代占用，不发起查询，也不要求 Worker 额外同步。 */
    bool AllInUse() const {
        return std::all_of(resources.begin(), resources.end(), [](const WorkerResource &entry) {
            return !entry.pending && entry.status == Resource::InUse;
        });
    }
    /** 返回输入与输出进度副本。重新分配时输入进度从头恢复，输出步号保留。 */
    Progress Counts() const { return progress; }
    /** 本次 Prefill 的右端。完整恢复时，最后一个已接受输出单独作为 Decode 输入。 */
    uint32_t PrefillEnd() const { return static_cast<uint32_t>(prefillEnd); }
    /** 已提交范围尚未确认完毕时，即使前向已完成，也不能把等待采样当作安全暂停点。 */
    bool HasPendingStep() const { return current.has_value() || ahead.has_value(); }
    /** 仅全新分配可以提交整份输入。单卡分配已发出后不再允许重复构造组级初始化。 */
    bool CanInitialize() const {
        const auto state = Status();
        return (state == State::Running || (state == State::Waiting && admitting)) &&
               !progress.planned && !phase &&
               std::all_of(resources.begin(), resources.end(), [](const WorkerResource &entry) {
                   return entry.status == Resource::Unallocated && !entry.pending;
               });
    }

    /** 请求校验通过后登记排队。 */
    void Enqueue() {
        Require(State::Created);
        Publish(State::Waiting, FinishReason::NONE);
    }

    /**
     * 准入时只使用已收到的资源证据。整代归还后重建输入进度，保留原 UUID 和已接受输出数。
     * 各卡沿用同一请求键，部分归还不能把仍在使用的旧资源改标为新代次。
     */
    void Admit() {
        Require(State::Waiting);
        if (admitting) throw std::logic_error("initial admission in progress");
        bool retained = false;
        bool released = false;
        for (const auto &entry : resources) {
            if (entry.status == Resource::InUse && entry.resumeReady) retained = true;
            else if (entry.status == Resource::Released) released = true;
            else if (entry.status != Resource::Unallocated || entry.pending)
                throw std::logic_error("request resources not ready for admission");
        }

        if (released) {
            if (retained) throw std::logic_error("partial generation release");
            if (key.generation == std::numeric_limits<uint64_t>::max())
                throw std::overflow_error("request generation exhausted");

            ++key.generation;
            prefillEnd = promptLength + progress.generated;
            progress.planned = progress.computed = 0;
            std::fill(resources.begin(), resources.end(), WorkerResource{});
        }
        Publish(State::Running, FinishReason::NONE);
    }

    /** 只读核对本代暂停条件。重算要求仍能分配下一代，完整的 Token 历史由调度器另行核实。 */
    bool CanRecompute() const {
        const auto currentOutcome = ReadOutcome();
        return currentOutcome.state == State::Running && currentOutcome.reason == FinishReason::NONE && !HasPendingStep() &&
               progress.planned == progress.computed && key.generation < std::numeric_limits<uint64_t>::max() &&
               progress.generated <= std::numeric_limits<uint32_t>::max() - promptLength && AllInUse();
    }

    /**
     * 只在调度器已经保留请求历史、且当前计划和采样均已确认的安全边界执行正式抢占。
     * @param command 当前请求身份。仅跳过本轮时不调用，抢占本身不发出结束指令或归还资源。
     */
    void Preempt(const RequestKey &command) {
        Require(State::Running);
        CheckKey(command);
        if (HasPendingStep() || progress.planned != progress.computed ||
            promptLength + progress.generated > std::numeric_limits<uint32_t>::max())
            throw std::logic_error("request not at a recoverable boundary");
        if (!AllInUse()) throw std::logic_error("request allocation incomplete");

        for (auto &entry : resources) entry.resumeReady = false;
        phase.reset();
        Publish(State::Waiting, FinishReason::NONE);
    }

    /**
     * 为重算路径构造已正式抢占的本代释放指令。整组共用同一已确认进度。
     * @return 带已确认进度的独立计划。任一卡未分配、已确认保留或已归还时禁止整组释放。
     */
    ExecutorCommand PlanPreemptRelease() const {
        Require(State::Waiting);
        if (!AllInUse() || HasPendingStep() || progress.planned != progress.computed ||
            std::any_of(resources.begin(), resources.end(), [](const WorkerResource &entry) {
                return entry.resumeReady;
            }))
            throw std::logic_error("no complete preempted allocation to release");

        ExecutorCommand cmd{ExecutorOp::ExecuteBatch, key};
        cmd.release = ReleasePoint{progress.computed, progress.generated};
        return cmd;
    }

    /**
     * 登记本卡原资源可继续使用的确认，仅供保留本次分配时使用。
     * @param ack 已按指令序号关联的本次暂停确认，含请求 UUID 和资源代次。
     * @param rank 已核实缓存、下一步输入与位置均有效的 Worker。
     * @param computed 本卡可继续使用的输入前缀长度。
     * @param generated 本卡已接受的最后一个输出步号，未产生输出时为零。
     */
    void ConfirmRetained(const RequestKey &ack, size_t rank, uint32_t computed, uint64_t generated) {
        Require(State::Waiting);
        auto &entry = Match(ack, rank);
        if (entry.status != Resource::InUse || computed != progress.computed || generated != progress.generated)
            throw std::logic_error("retained request state mismatch");
        entry.resumeReady = true;
    }

    /**
     * 将一次可能分配资源的提交登记到本卡。收尾须等到确认结果，禁止把尚未应答当作未占用。
     * @param command 即将提交的初始化或合并首批指令所属请求身份。
     * @param rank 参与本次分配的 Worker 编号，不等待其他卡。
     */
    void AllocationSubmitted(const RequestKey &command, size_t rank) {
        Require(admitting ? State::Waiting : State::Running);
        auto &entry = Match(command, rank);
        if (entry.status != Resource::Unallocated || entry.pending)
            throw std::logic_error("duplicate allocation submission");
        entry.pending = true;
    }

    /** 已发出的分配在取消后才成功时，仍要登记占用并完成归还，不能恢复执行。 */
    void Allocated(const RequestKey &ack, size_t rank) {
        auto &entry = Pending(ack, rank);
        entry.pending = false;
        entry.status = Resource::InUse;
    }

    /** 只接受本卡明确未分配的应答。超时、断连及归还未确认时必须走隔离路径。 */
    void AllocationRejected(const RequestKey &ack, size_t rank) {
        Pending(ack, rank).pending = false;
        CompleteIfReleased();
    }

    /** 只有本卡资源和上一步输入已就绪，才能进入实际执行阶段。提前准备计划不调用本方法。 */
    void Execute(const RequestKey &command, size_t rank, Phase next) {
        Require(State::Running);
        CheckKey(command);
        const bool prefill = next == Phase::Prefill && (progress.computed < prefillEnd || !progress.generated);
        const bool decode = next == Phase::Decode && progress.generated && progress.computed >= prefillEnd &&
                            progress.computed == promptLength + progress.generated - 1;
        if (ResourceAt(rank) != Resource::InUse || (!prefill && !decode))
            throw std::logic_error("execution not ready");
        phase = next;
    }

    /**
     * 以初始化应答中已确认的公共前缀为起点，恢复不产生输出。
     * @param ack 初始化时的完整请求身份。
     * @param prefix 已恢复的输入位置数，只允许在首次提交前设置。
     */
    void Restored(const RequestKey &ack, uint32_t prefix) {
        Require(State::Running);
        CheckKey(ack);
        if (progress.planned || !prefix || prefix >= prefillEnd)
            throw std::logic_error("invalid initial prefix");
        // 只在首次恢复时缩短重算区间。分块重算到只剩一个位置仍要完成原 Prefill。
        if (CanResumeDecode(key, progress.generated, prefillEnd, prefix)) {
            if (phase || !AllInUse()) throw std::logic_error("unconfirmed decode restoration");
            prefillEnd = prefix;
        }
        progress.planned = progress.computed = prefix;
    }

    /**
     * 登记本次提交的输入范围，最多保存当前段和提前提交的一段。
     * 仅保留位置、阶段及采样步号，不持有指令或设备资源。合并启动帧允许先登记后确认分配。
     * @param cmd Prefill 分块、普通解码或包含候选的验证区间，必须紧接上次提交。
     * @param opening 仅兼容协议的首次整段 Prefill 同时建立上下文，此时还没有分配回执。
     */
    void Submitted(const ExecutorCommand &cmd, bool opening = false) {
        if (opening) {
            if (phase || cmd.start || key.generation != 1 || cmd.count != promptLength || cmd.prompt.size() != promptLength)
                throw std::logic_error("invalid opening prefill");
        } else if ((!current && phase != cmd.phase) || (current && !phase && key.generation > 1)) {
            throw std::logic_error("inactive generation phase");
        }
        RecordRange(cmd);
    }

    /**
     * 登记随多卡重新分配提交的重算首块。只记录在途范围，不提前确认资源或进入执行阶段。
     * @param begin 本次已登记在途的全部分配，后续按卡确认实际占用。
     * @param cmd 仅允许从零开始的首段历史。任何待恢复的前缀都必须先等共同确认。
     */
    void SubmittedRecompute(const ExecutorCommand &begin, const ExecutorCommand &cmd) {
        if (!IsRecomputeStart(begin, cmd) || phase || current || resources.size() < 2 ||
            begin.prompt.size() != prefillEnd || begin.step != progress.generated ||
            !std::all_of(resources.begin(), resources.end(), [](const WorkerResource &entry) {
                return entry.pending && entry.status == Resource::Unallocated;
            })) throw std::logic_error("invalid pending recompute");
        RecordRange(cmd);
    }

    /**
     * 在适配层核对所需的全部分片后确认一个连续输入段，采样另行确认。
     * @param cmd 汇总结果所属的原始指令，单卡局部回报不得直接调用。
     * @param end 前向完成应答中的实际结束位置，不含新采样的 Token。
     * @return 首次推进返回 true，重复或收尾后的反馈返回 false。错代或越段抛异常。
     */
    bool ForwardCompleted(const ExecutorCommand &cmd, uint32_t end) {
        CheckKey(cmd.key);
        const uint64_t submitted = uint64_t(cmd.start) + cmd.count;
        if (cmd.op != ExecutorOp::ExecuteBatch || cmd.release || !cmd.count || end <= cmd.start ||
            (cmd.draftCount ? end > submitted : end != submitted))
            throw std::logic_error("invalid completed range");
        if (Status() != State::Running || end <= progress.computed) return false;
        // 重算首块允许先登记在途范围。各卡占用未齐时，不能把本卡完成当作整组进度。
        if (key.generation > 1 && !cmd.start && (!phase || !AllInUse()))
            throw std::logic_error("unconfirmed recompute allocation");
        if (!current || current->start != cmd.start || current->end != submitted || current->drafts != cmd.draftCount ||
            current->step != cmd.step || current->phase != cmd.phase || (phase && phase != cmd.phase))
            throw std::logic_error("unmatched forward completion");

        if (cmd.draftCount) {
            // 以各卡恢复后的实际位置替换验证上界，未匹配后缀不属于下一轮的输入历史。
            progress.planned = current->end = end;
            current->remaining = end - cmd.start;
        }
        progress.computed = end;
        if (!cmd.step) Advance();
        return true;
    }

    /**
     * 接受已经校验的单个输出，下一次前向完成时才计入输入前缀。
     * @param ack 最终采样结果的请求身份。
     * @param step 从 1 开始的生成步号，零表示该段没有采样任务。
     * @return 首次接受返回 true，已处理或失效的采样返回 false，未完成前向时抛异常。
     */
    bool Sampled(const RequestKey &ack, uint64_t step) {
        CheckKey(ack);
        if (!step) throw std::logic_error("no sample for intermediate prefill");
        if (Status() != State::Running || step <= progress.generated) return false;
        if (!current || current->end != progress.computed || current->step != step || phase != current->phase)
            throw std::logic_error("unmatched generation sample");

        progress.generated = step;
        if (current->remaining > 1) {
            --current->remaining;
            ++current->step;
        } else Advance();
        return true;
    }

    /**
     * 只裁决本次已知的结束事件。由调度控制线程一次更新原因与状态，不等待迟到事件。
     * @param events 同一请求的候选。NONE 不参与排序，取消引发的正常中止只报 CANCELLED。
     * @return 首次进入收尾返回 true。无有效候选或已收尾返回 false，非法枚举在写入前拒绝。
     */
    bool FinishIfNeeded(std::initializer_list<FinishReason> events) {
        const auto state = Status();
        if (state == State::Finishing || state == State::Finished) return false;
        FinishReason selected = FinishReason::NONE;
        for (const auto event : events) {
            if (Priority(event) > Priority(selected)) selected = event;
        }
        if (selected == FinishReason::NONE) return false;

        Publish(State::Finishing, selected);
        phase.reset();
        current.reset();
        ahead.reset();
        // 已停止安排新计算，仍须由各卡确认是否有在途访问。
        CompleteIfReleased();
        return true;
    }

    /** 已知单一终止事件时立即收尾，不允许用空原因强制终止。 */
    void Finish(FinishReason why) {
        if (why == FinishReason::NONE) throw std::invalid_argument("missing finish reason");
        FinishIfNeeded({why});
    }

    /** 本卡确认已停止新提交且仍有在途访问。核实未知状态时也要求相同证据。 */
    void Draining(const RequestKey &ack, size_t rank) {
        RequireReclaiming();
        auto &card = Match(ack, rank);
        auto &entry = card.status;
        if (entry == Resource::Draining) return;
        if (entry != Resource::InUse && entry != Resource::Unknown)
            throw std::logic_error("unexpected draining confirmation");
        card.rechecking = false;
        entry = Resource::Draining;
    }

    /** 本卡已确认停止访问。无在途访问时可直接从使用中转入，尚不能恢复预算。 */
    void Quiescent(const RequestKey &ack, size_t rank) {
        RequireReclaiming();
        auto &card = Match(ack, rank);
        auto &entry = card.status;
        if (entry == Resource::Quiescent) return;
        if (entry != Resource::InUse && entry != Resource::Draining && entry != Resource::Unknown)
            throw std::logic_error("unexpected device completion");
        card.rechecking = false;
        entry = Resource::Quiescent;
    }

    /**
     * 正常归还只能紧接停止访问的确认。相同回执可重复消费。
     * @param ack 本次归还的请求 UUID 和资源代次。
     * @param rank 实际解除占用的 Worker 编号。
     * @return 仅首次确认归还时返回 true，供调用方防止重复恢复预算。
     */
    bool Released(const RequestKey &ack, size_t rank) {
        return ConfirmRelease(ack, rank, Resource::Quiescent);
    }

    /**
     * 在通信层已经核对每张卡的最终零占用回执后登记本代归还。
     * @param ack 已核实的组级请求键。迟到或重复回执不能再次归还，也不能覆盖部分已知状态。
     */
    void GroupReleased(const RequestKey &ack) {
        CheckKey(ack);
        if (std::all_of(resources.begin(), resources.end(), [](const WorkerResource &entry) {
                return entry.status == Resource::Released;
            })) return;
        // 先检查整个集合，防止发现未知占用前已经部分写入。已独立确认的卡不再归还。
        for (const auto &entry : resources)
            if (entry.pending || (!entry.AwaitingRelease() && entry.status != Resource::Released))
                throw std::logic_error("incomplete group release");
        for (size_t rank = 0; rank < resources.size(); ++rank) {
            if (resources[rank].status == Resource::Released) continue;
            Quiescent(ack, rank);
            Released(ack, rank);
        }
    }

    /** 将当前代次未确认的参与卡全部隔离，已经归还的资源保持原状态。 */
    void GroupLost() {
        for (size_t rank = 0; rank < resources.size(); ++rank) Lost(key, rank);
    }

    /** 仅在核实本代资源已经归还后使用。通信恢复或超时本身不构成证据。 */
    bool VerifiedReleased(const RequestKey &ack, size_t rank) {
        return ConfirmRelease(ack, rank, Resource::Unknown);
    }

    /** 仅隔离已提交分配或仍有占用的本代资源。故障不撤销已核实的归还。 */
    void Lost(const RequestKey &command, size_t rank) {
        auto &entry = Match(command, rank);
        if (entry.status == Resource::Released || (entry.status == Resource::Unallocated && !entry.pending))
            return;

        entry.pending = false;
        entry.rechecking = false; // 旧会话丢失后，禁止继续依赖本次事务的组级确认。
        entry.status = Resource::Unknown;
        Finish(FinishReason::ERROR);
    }

private:
    friend class ProcessGeneration; ///< 仅控制线程可依据全组回执裁定首次准入，或在核实旧组退出后建立新代。

    /**
     * 首发未收到任何反馈时，暂时隔离该卡本代占用。只允许当前普通归还事务继续核实。
     * @param command 原归还的请求 UUID 和代次。不能用于抢占释放或核销新代次。
     * @param rank 尚未确认且将重取原始回执的卡。
     */
    void RecheckRelease(const RequestKey &command, size_t rank) {
        Require(State::Finishing);
        auto &card = Match(command, rank);
        if (card.pending || card.status != Resource::InUse)
            throw std::logic_error("unexpected release recheck");
        card.status = Resource::Unknown;
        card.rechecking = true;
    }

    /**
     * 归还事务的在途反馈必须先于最终回执，重取时到达的原进度也须按同一身份核对。
     * @param ack 原归还的请求键。
     * @param rank 首次报告仍有在途访问的卡，禁止重复或使用已中断事务。
     */
    void ReleaseInProgress(const RequestKey &ack, size_t rank) {
        const auto &card = Match(ack, rank);
        if (!card.AwaitingRelease() || card.status == Resource::Draining)
            throw std::runtime_error("invalid independent release progress");
        Draining(ack, rank);
    }

    /**
     * 仅登记整组收尾之前的单卡证据，末卡必须经过整组一致性检查。
     * @param ack 原归还的请求 UUID 与资源代次。
     * @param rank 已确认零占用的卡。拒绝重复、迟到或会提前结束请求的记录。
     */
    void PartialRelease(const RequestKey &ack, size_t rank) {
        const auto &entry = Match(ack, rank);
        if (!entry.AwaitingRelease() ||
            std::none_of(resources.begin(), resources.end(), [&](const WorkerResource &other) {
                return &other != &entry && other.AwaitingRelease();
            }))
            throw std::runtime_error("invalid independent release receipt");
        Quiescent(ack, rank);
        Released(ack, rank);
    }

    /**
     * 连续调度首次准入时保留原等待状态，仅允许登记本次初始化。
     * 已经抢占、恢复或仍有分配记录的请求不能走这条路径。
     */
    void PrepareInitialAdmission() {
        Require(State::Waiting);
        if (admitting || key.generation != 1 || progress.planned || progress.computed || progress.generated ||
            std::any_of(resources.begin(), resources.end(), [](const WorkerResource &entry) {
                return entry.pending || entry.status != Resource::Unallocated;
            }))
            throw std::logic_error("invalid initial admission");
        admitting = true;
    }

    /**
     * 消费本代独立申请失败的逐卡证据。通信线程已核实所有成功卡停止访问并完成归还。
     * 整组预检拒绝可由调用方按原因选择延后，部分成功只允许收尾，已裁定的取消和超时保留。
     * @param rejection 与本代全部在途分配对应的拒绝和最终归还记录。
     */
    void RejectAllocation(const BeginRejected &rejection) {
        if (HasPendingStep() || !rejection.Confirmed(key, resources.size()) ||
            std::any_of(resources.begin(), resources.end(), [](const WorkerResource &entry) {
                return !entry.pending || entry.status != Resource::Unallocated;
            })) throw std::logic_error("unconfirmed allocation rejection");

        if (!rejection.released.empty()) Finish(FinishReason::ERROR);
        for (size_t rank = 0; rank < resources.size(); ++rank) {
            if (rejection.released.empty() || !rejection.released[rank]) {
                AllocationRejected(key, rank);
                continue;
            }
            Allocated(key, rank);
            Quiescent(key, rank);
            Released(key, rank);
        }
    }

    /**
     * 消费全组首次初始化结果。期间已取消或到期时保留原裁决，即使迟到的分配成功也只做收尾。
     * @param allocated 全部参与卡已确认占用为真，全部未分配或结束且完成回滚为假。
     */
    void ResolveInitialAdmission(bool allocated) {
        const auto state = Status();
        if (!admitting || std::any_of(resources.begin(), resources.end(), [&](const WorkerResource &entry) {
                if (allocated) return entry.pending || entry.status != Resource::InUse;
                return entry.pending || (entry.status != Resource::Unallocated &&
                                         !(state == State::Finished && entry.status == Resource::Released));
            }))
            throw std::logic_error("unconfirmed initial admission");
        admitting = false;
        if (allocated && state == State::Waiting) Publish(State::Running, FinishReason::NONE);
    }

    /**
     * 旧组完全退出后，为未产生输出的原始输入建立新一代等待记录。新组核验通过前只能取消或到期。
     * 只从已隔离且完成清理的旧执行记录继承 UUID 和输入长度，不复用在途区间或设备位置。
     * @param input 原始输入实际保留的 Token 数。执行器另行核对故障前没有任何对外交付。
     * @return 处于等待状态的全新执行记录。旧代仍保留自己的终止原因，禁止再次执行。
     */
    RequestLifecycle RestartPrompt(size_t input) const {
        Require(State::Finished);
        if (Reason() != FinishReason::ERROR || input != promptLength || progress.generated ||
            key.generation == std::numeric_limits<uint64_t>::max())
            throw std::logic_error("unsafe prompt recovery");
        RequestLifecycle replacement(key.uuid, resources.size(), input);
        replacement.key.generation = key.generation + 1;
        replacement.Enqueue();
        return replacement;
    }

    /** 协调器按当前代次跟踪本卡的分配应答和回收进度，不持有 Worker 的物理资源。 */
    struct WorkerResource {
        Resource status{Resource::Unallocated}; ///< 已确认的状态，故障后需核实才能离开 Unknown。
        bool pending{}; ///< 发出初始化前置位，收到分配结果或隔离时清除。期间禁止结束请求。
        bool resumeReady{}; ///< 每次抢占清空，核对原资源仍可使用及进度匹配后置位，仅重新准入时读取。
        bool rechecking{}; ///< 首次补发置位，收到本卡证据或旧组丢失时清除。其他未知占用不能凭组级结果解除。

        /** 本次有效归还事务能否凭本卡最终零占用应答核销，未取得证据时仍占用额度。 */
        bool AwaitingRelease() const {
            return !pending && (status == Resource::InUse || status == Resource::Draining ||
                                (rechecking && status == Resource::Unknown));
        }
    };

    /**
     * 校验同一代的连续输入和采样位置，全部通过后再登记当前段或提前一段。
     * @param cmd 执行阶段或首块提交条件已核实的指令。非法范围不改变已登记的进度。
     */
    void RecordRange(const ExecutorCommand &cmd) {
        Require(State::Running);
        CheckKey(cmd.key);
        if (cmd.op != ExecutorOp::ExecuteBatch || cmd.release || ahead || cmd.start != progress.planned || !cmd.count ||
            cmd.count > std::numeric_limits<uint32_t>::max() - cmd.start)
            throw std::logic_error("invalid generation range");

        const uint32_t end = cmd.start + cmd.count;
        const bool prefill = cmd.start < prefillEnd;
        // 历史重算不重新采样，末段只预测尚未生成的下一步。
        const auto step = prefill ? (end < prefillEnd ? 0 : end - promptLength + 1) :
                                   cmd.start - promptLength + 2;
        if (cmd.step != step || cmd.phase != (prefill ? Phase::Prefill : Phase::Decode) ||
            (prefill ? end > prefillEnd || cmd.draftCount : cmd.count != uint64_t(cmd.draftCount) + 1) ||
            (current && (cmd.draftCount || current->drafts)))
            throw std::logic_error("invalid generation step");
        const Range range{cmd.start, end, cmd.step, cmd.phase, cmd.draftCount};
        if (current) ahead = range;
        else current = range;
        progress.planned = range.end;
    }

    /** 优先级与协议枚举值独立，只有同一次裁决的事件才比较大小。 */
    static int Priority(FinishReason event) {
        switch (event) {
            case FinishReason::ERROR: return 6;
            case FinishReason::CANCELLED: return 5;
            case FinishReason::TIMEOUT: return 4;
            case FinishReason::EOS: return 3;
            case FinishReason::STOP: return 2;
            case FinishReason::LENGTH: return 1;
            case FinishReason::NONE: return 0;
        }
        throw std::invalid_argument("invalid finish reason");
    }

    /** 一个尚未收齐前向与采样结果的区间，归属当前请求代次。 */
    struct Range {
        uint32_t start; ///< 首个输入位置，含该位置。
        uint32_t end;   ///< 输入末尾的下一位置，前向成功时核对。
        uint64_t step;  ///< 中间分块为零，其他段须再接受对应采样结果。
        Phase phase;    ///< 提交时的阶段，提前提交 Decode 不改变当前执行阶段。
        uint32_t drafts; ///< 本次验证的候选数，结果返回前后均保持原值，禁止推测下一段位置。
        uint32_t remaining{1}; ///< 前向回执确认后待接收的输出数。逐个消费，最后一项才移除当前区间。
    };
    const size_t promptLength;           ///< 原始提示词长度，不随前缀命中、切块或后续生成改变。
    size_t prefillEnd;                   ///< 本代重算右端。完整恢复时排除末个解码输入，不随重算分块推进。
    Progress progress;                   ///< 独立于本卡资源状态，按请求计一次。
    std::optional<Range> current;         ///< 等待汇总前向结果或有效采样的当前段。
    std::optional<Range> ahead;           ///< 可选的下一段，仅在当前段完成后转为当前段。
    RequestKey key;                       ///< 本请求当前有效分配身份。
    bool admitting{};                    ///< 首次准入预检期间置位，全组明确分配或无占用后清除，等待期间禁止重复准入。
    std::optional<Phase> phase;           ///< 空表示当前无计算阶段。
    /** 状态与原因使用一次原子读写。调度器试算复制请求时只保留当时的值，副本独立变化。 */
    struct PublishedOutcome {
        std::atomic<Outcome> value{Outcome{State::Created, FinishReason::NONE}}; ///< 控制线程唯一写入的组合。
        PublishedOutcome() = default;
        PublishedOutcome(const PublishedOutcome &other) noexcept
            : value(other.value.load(std::memory_order_relaxed)) {}
    };
    PublishedOutcome outcome;            ///< 随当前执行记录存续，故障重算创建独立记录。
    std::vector<WorkerResource> resources;      ///< 按副本内的 Worker 编号索引。

    /**
     * 仅控制线程发布这两个字段，不通过它们同步资源表、执行阶段或进度。
     * @param state 已核对前置条件的目标状态。
     * @param reason 进入收尾时的裁决，结束时原样保留。
     */
    void Publish(State state, FinishReason reason) noexcept {
        outcome.value.store(Outcome{state, reason}, std::memory_order_relaxed);
    }

    void Require(State expected) const {
        if (Status() != expected) throw std::logic_error("invalid lifecycle transition");
    }

    /** 允许已抢占的请求在排队期间归还本代资源，不把归还当作请求结束。 */
    void RequireReclaiming() const {
        const auto state = Status();
        if (state != State::Waiting && state != State::Finishing)
            throw std::logic_error("request still executing or already finished");
    }

    /** 当前段所需结果已收齐，移交下一段，保持已提交位置不变。 */
    void Advance() {
        current = ahead;
        ahead.reset();
    }

    /**
     * 拒绝其他请求或旧资源代次的回执。
     * @param ack 已从指令或应答解析出的完整身份。
     */
    void CheckKey(const RequestKey &ack) const {
        if (!(ack == key)) throw std::invalid_argument("stale request acknowledgement");
    }

    WorkerResource &Match(const RequestKey &ack, size_t rank) {
        CheckKey(ack);
        return resources.at(rank);
    }

    /** 拒绝未发出的分配应答和重复应答。已隔离的分配只能通过资源核实路径处理。 */
    WorkerResource &Pending(const RequestKey &ack, size_t rank) {
        auto &entry = Match(ack, rank);
        if (!entry.pending) throw std::logic_error("unexpected allocation response");
        return entry;
    }

    /** 区分正常归还和故障后的独立核实，二者共用同一个幂等写入点。 */
    bool ConfirmRelease(const RequestKey &ack, size_t rank, Resource expected) {
        auto &card = Match(ack, rank);
        auto &entry = card.status;
        if (entry == Resource::Released) return false;
        RequireReclaiming();
        if (entry != expected) throw std::logic_error("unconfirmed device completion");
        card.rechecking = false;
        entry = Resource::Released;
        CompleteIfReleased();
        return true;
    }

    /** 仅收尾中的请求可结束。尚未确认的分配、在途访问和未知状态都不能通过。 */
    void CompleteIfReleased() {
        const auto previous = ReadOutcome();
        if (previous.state != State::Finishing) return;
        if (std::all_of(resources.begin(), resources.end(), [](const WorkerResource &entry) {
                return !entry.pending && (entry.status == Resource::Unallocated || entry.status == Resource::Released);
            })) Publish(State::Finished, previous.reason);
    }
};
}

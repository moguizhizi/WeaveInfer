#pragma once

#include "distributed/executor_command.h"
#include <algorithm>
#include <initializer_list>
#include <limits>

namespace weaveinfer::distributed {

/** 协调进程的请求记录，由调度控制线程单独写入。阶段只在运行期间有值。 */
class RequestLifecycle {
public:
    /** 请求的调度归属。进入收尾即停止接受新批次。 */
    enum class State { Created, Waiting, Running, Finishing, Finished };
    /** 单次分配在一个 Worker 上的状态，断连不能当作归还。 */
    enum class Resource { Unallocated, InUse, Draining, Quiescent, Released, Unknown };

    /** 普通自回归请求的进度快照。由协调线程更新，收尾后仍可核对末次有效位置。 */
    struct Progress {
        uint32_t planned{};   ///< 已提交连续区间的右端点，可能包含尚未完成或收尾时作废的计划。
        uint32_t computed{};  ///< 各参与卡共同确认的有效输入前缀长度，包含恢复的前缀。
        uint64_t generated{}; ///< 已接受的采样步数，包含停止 Token，不随前向或资源归还增加。
    };

    /** 按参与卡数建立空记录，UUID 属于整个请求，代次属于一次分配。 */
    RequestLifecycle(RequestId id, size_t ranks) : key{id, 1}, resources(ranks, Resource::Unallocated) {
        if (!ranks || id == RequestId{}) throw std::invalid_argument("missing participant or UUID");
    }

    const RequestKey &Key() const { return key; }
    State Status() const { return state; }
    FinishReason Reason() const { return reason; }
    std::optional<Phase> CurrentPhase() const { return phase; }
    Resource ResourceAt(size_t rank) const { return resources.at(rank); }
    /** 返回当前代次的只读进度副本，不查询设备。 */
    Progress Counts() const { return progress; }

    /** 请求校验通过后登记排队。 */
    void Enqueue() {
        Require(State::Created);
        state = State::Waiting;
    }

    /** 取得执行资格，实际计算仍需本卡上下文就绪。 */
    void Admit() {
        Require(State::Waiting);
        state = State::Running;
    }

    /** 只记录对应 Worker 的分配应答，不等待其他卡。 */
    void Allocated(const RequestKey &ack, size_t rank) {
        Require(State::Running);
        auto &entry = Match(ack, rank);
        if (entry != Resource::Unallocated) throw std::logic_error("duplicate allocation");
        entry = Resource::InUse;
    }

    /** 继续当前阶段或进入 Decode。暂缓的请求不调用本方法，保留原阶段。 */
    void Execute(size_t rank, Phase next) {
        Require(State::Running);
        if (resources.at(rank) != Resource::InUse || (phase == Phase::Decode && next == Phase::Prefill))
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
        if (progress.planned || !prefix) throw std::logic_error("invalid initial prefix");
        progress.planned = progress.computed = prefix;
    }

    /**
     * 登记本次提交的输入范围，最多保存当前段和提前提交的一段。
     * 仅保留位置、阶段及采样步号，不持有指令或设备资源。合并启动帧允许先登记后确认分配。
     * @param cmd 普通 Prefill 分块或单步 Decode，必须紧接上次提交。
     */
    void Submitted(const ExecutorCommand &cmd) {
        Require(State::Running);
        CheckKey(cmd.key);
        if (cmd.op != ExecutorOp::ExecuteBatch || ahead || cmd.start != progress.planned || !cmd.count ||
            cmd.count > std::numeric_limits<uint32_t>::max() - cmd.start)
            throw std::logic_error("invalid generation range");

        const auto previous = current ? current->step : progress.generated;
        if ((!previous && (cmd.phase != Phase::Prefill || cmd.step > 1)) ||
            (previous && (cmd.phase != Phase::Decode || cmd.count != 1 || cmd.step != previous + 1)))
            throw std::logic_error("invalid generation step");

        const Range range{cmd.start, cmd.start + cmd.count, cmd.step, cmd.phase};
        if (current) ahead = range;
        else current = range;
        progress.planned = range.end;
    }

    /**
     * 在适配层核对所需的全部分片后确认一个连续输入段，采样另行确认。
     * @param cmd 汇总结果所属的原始指令，单卡局部回报不得直接调用。
     * @param end 前向完成应答中的实际结束位置，不含新采样的 Token。
     * @return 首次推进返回 true，重复或收尾后的反馈返回 false。错代或越段抛异常。
     */
    bool ForwardCompleted(const ExecutorCommand &cmd, uint32_t end) {
        CheckKey(cmd.key);
        if (cmd.op != ExecutorOp::ExecuteBatch || !cmd.count || uint64_t(cmd.start) + cmd.count != end)
            throw std::logic_error("invalid completed range");
        if (state != State::Running || end <= progress.computed) return false;
        if (!current || current->start != cmd.start || current->end != end ||
            current->step != cmd.step || current->phase != cmd.phase)
            throw std::logic_error("unmatched forward completion");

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
        if (state != State::Running || step <= progress.generated) return false;
        if (!current || current->end != progress.computed || current->step != step)
            throw std::logic_error("unmatched generation sample");

        progress.generated = step;
        Advance();
        return true;
    }

    /**
     * 只裁决本次已知的结束事件。由调度控制线程一次更新原因与状态，不等待迟到事件。
     * @param events 同一请求的候选。NONE 不参与排序，取消引发的正常中止只报 CANCELLED。
     * @return 首次进入收尾返回 true。无有效候选或已收尾返回 false，非法枚举在写入前拒绝。
     */
    bool FinishIfNeeded(std::initializer_list<FinishReason> events) {
        if (state == State::Finishing || state == State::Finished) return false;
        FinishReason selected = FinishReason::NONE;
        for (const auto event : events) {
            if (Priority(event) > Priority(selected)) selected = event;
        }
        if (selected == FinishReason::NONE) return false;

        reason = selected;
        state = State::Finishing;
        phase.reset();
        current.reset();
        ahead.reset();
        for (auto &entry : resources)
            if (entry == Resource::InUse) entry = Resource::Draining;
        CompleteIfReleased();
        return true;
    }

    /** 已知单一终止事件时立即收尾，不允许用空原因强制终止。 */
    void Finish(FinishReason why) {
        if (why == FinishReason::NONE) throw std::invalid_argument("missing finish reason");
        FinishIfNeeded({why});
    }

    /** 访问已停止且资源仍由请求持有，暂不恢复预算。 */
    void Quiescent(const RequestKey &ack, size_t rank) {
        Require(State::Finishing);
        auto &entry = Match(ack, rank);
        if (entry != Resource::Draining && entry != Resource::Unknown)
            throw std::logic_error("unexpected device completion");
        entry = Resource::Quiescent;
    }

    /** 同一回执可重复消费，只有所有参与卡都不再持有该代次时才能终结。 */
    void Released(const RequestKey &ack, size_t rank) {
        auto &entry = Match(ack, rank);
        if (entry == Resource::Released) return;
        Require(State::Finishing);
        if (entry != Resource::Quiescent) throw std::logic_error("unconfirmed device completion");
        entry = Resource::Released;
        CompleteIfReleased();
    }

    /** 在途指令结果不明，保留隔离状态直至可信的回收证据到达。 */
    void Lost(size_t rank) {
        auto &entry = resources.at(rank);
        if (state != State::Finished && entry != Resource::Released) entry = Resource::Unknown;
        Finish(FinishReason::ERROR);
    }

private:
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
    };
    Progress progress;                   ///< 独立于本卡资源状态，按请求计一次。
    std::optional<Range> current;         ///< 等待汇总前向结果或有效采样的当前段。
    std::optional<Range> ahead;           ///< 可选的下一段，仅在当前段完成后转为当前段。
    RequestKey key;                       ///< 本请求当前有效分配身份。
    State state{State::Created};           ///< 调度归属与收尾进度。
    std::optional<Phase> phase;           ///< 空表示当前无计算阶段。
    FinishReason reason{FinishReason::NONE}; ///< 在首次进入收尾时确定。
    std::vector<Resource> resources;      ///< 按副本内的 Worker 编号索引。

    void Require(State expected) const {
        if (state != expected) throw std::logic_error("invalid lifecycle transition");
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

    Resource &Match(const RequestKey &ack, size_t rank) {
        CheckKey(ack);
        return resources.at(rank);
    }
    void CompleteIfReleased() {
        if (std::all_of(resources.begin(), resources.end(), [](Resource r) {
                return r == Resource::Unallocated || r == Resource::Released;
            })) state = State::Finished;
    }
};
}

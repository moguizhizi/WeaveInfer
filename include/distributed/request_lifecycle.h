#pragma once

#include "distributed/model_executor.h"
#include <algorithm>

namespace weaveinfer::distributed {

/** 协调进程的请求记录，由调度控制线程单独写入。阶段只在运行期间有值。 */
class RequestLifecycle {
public:
    /** 请求的调度归属。进入收尾即停止接受新批次。 */
    enum class State { Created, Waiting, Running, Finishing, Finished };
    /** 单次分配在一个 Worker 上的状态，断连不能当作归还。 */
    enum class Resource { Unallocated, InUse, Draining, Quiescent, Released, Unknown };

    /** 按参与卡数建立空记录，UUID 属于整个请求，代次属于一次分配。 */
    RequestLifecycle(RequestId id, size_t ranks) : key{id, 1}, resources(ranks, Resource::Unallocated) {
        if (!ranks || id == RequestId{}) throw std::invalid_argument("missing participant or UUID");
    }

    const RequestKey &Key() const { return key; }
    State Status() const { return state; }
    FinishReason Reason() const { return reason; }
    std::optional<Phase> CurrentPhase() const { return phase; }
    Resource ResourceAt(size_t rank) const { return resources.at(rank); }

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

    /** 首次收尾锁定原因，后续错误单独处理，已提交的设备调用仍需确认结束。 */
    void Finish(FinishReason why) {
        if (why == FinishReason::NONE) throw std::invalid_argument("missing finish reason");
        if (state == State::Finishing || state == State::Finished) return;
        reason = why;
        state = State::Finishing;
        phase.reset();
        for (auto &entry : resources)
            if (entry == Resource::InUse) entry = Resource::Draining;
        CompleteIfReleased();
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
    RequestKey key;                       ///< 本请求当前有效分配身份。
    State state{State::Created};           ///< 调度归属与收尾进度。
    std::optional<Phase> phase;           ///< 空表示当前无计算阶段。
    FinishReason reason{FinishReason::NONE}; ///< 在首次进入收尾时确定。
    std::vector<Resource> resources;      ///< 按副本内的 Worker 编号索引。

    void Require(State expected) const {
        if (state != expected) throw std::logic_error("invalid lifecycle transition");
    }
    Resource &Match(const RequestKey &ack, size_t rank) {
        if (!(ack == key)) throw std::invalid_argument("stale request acknowledgement");
        return resources.at(rank);
    }
    void CompleteIfReleased() {
        if (std::all_of(resources.begin(), resources.end(), [](Resource r) {
                return r == Resource::Unallocated || r == Resource::Released;
            })) state = State::Finished;
    }
};
}

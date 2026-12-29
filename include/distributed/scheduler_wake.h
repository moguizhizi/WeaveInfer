#pragma once

#include "distributed/model_executor.h"
#include <condition_variable>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <utility>
#include <vector>

namespace weaveinfer::distributed {

/** 单副本的事件交接锁。服务通信线程与 Worker 通信线程只写它们自己的事件，由控制线程统一等待。 */
struct SchedulerWake {
    std::mutex mutex;                  ///< 保护本副本的收件队列、取消标记和各次 Worker 事务的完成标记。
    std::condition_variable available; ///< 只唤醒控制线程，通知本身不承载事件，不能视为资源归还。
};

/** 单卡归还事件。重取回执、进行中和最终确认共用有序队列，不持有请求对象。 */
struct RankRelease {
    RequestKey key;  ///< 归还指令对应的请求 UUID 和资源代次，控制线程据此拒绝迟到回执。
    size_t rank;     ///< 已核对连接的组内编号，不依赖回执到达次序。
    uint32_t vocab;  ///< 最终回执中的词表大小，必须与加载记录相同。重取及在途通知不携带词表，填零。
    /** 首次补发前报告一次待核实，随后可收到在途报告。只有最终确认才解除本卡占用。 */
    enum class Stage { Draining, Released, Rechecking };
    Stage stage = Stage::Released; ///< 通信线程按实际消息类型设置，末卡最终确认仍由整组结果交付。
};

/** 单卡通过协议核对的计算进度。只描述本卡事实，不携带 Token、词表分数和可分配额度。 */
struct RankRowProgress {
    RequestKey key;      ///< 计划中该行的内部 UUID 与资源代次，已与连接上的回执匹配。
    uint32_t start;      ///< 本轮计划起点，区分同代不同的分块或生成步。
    uint32_t computed;   ///< 本卡核实的右端点。跳过的行填起点，不推进公共计数。
    ResourceUsage usage; ///< 本卡本行的实际占用，跳过时为空，不能据此解除其他请求的占用。
    bool skipped;        ///< 仅提前续算可能跳过，整组掩码一致后才可采信。
};

/** 一次事务内的单卡早到批次。通信线程按卡整批交付，控制线程消费后销毁。 */
struct RankBatchProgress {
    size_t rank;                        ///< 由已核实的组内连接确定，不能按到达先后编号。
    uint32_t vocab{};                   ///< 执行行使用的完整词表大小。全跳过时为零。
    std::vector<RankRowProgress> rows;  ///< 按原计划顺序保存，含提前续算的跳过行。
};

/**
 * 一次已提交事务的唤醒凭据。通信线程只持有凭据，不借用服务连接和请求对象。
 * 即使服务先断开，最后一条通知也只会到达原副本的交接区。
 */
class WorkerReceipt {
    const std::shared_ptr<SchedulerWake> wake; ///< 强引用保持交接锁存活至事务完成。
    mutable std::vector<RankRelease> releases; ///< 归还事件按到达顺序交接。操作完成与事件待取相互独立。
    mutable std::vector<RankBatchProgress> batches; ///< 本次事务中先到卡的本地计算进度，每卡最多一份。
    bool ready = false; ///< future 已保存应答或异常后置位。每次事务使用新凭据，无需复位。

public:
    explicit WorkerReceipt(std::shared_ptr<SchedulerWake> source) : wake(std::move(source)) {
        if (!wake) throw std::invalid_argument("missing scheduler signal");
    }

    /** 交接已核实的本卡进度或零占用。任一单卡事件都不能兑现整组预算。 */
    void PublishRelease(RankRelease record) {
        {
            std::lock_guard<std::mutex> lock(wake->mutex);
            if (ready) throw std::logic_error("release after transaction completion");
            releases.push_back(std::move(record));
        }
        wake->available.notify_one();
    }

    /** 持有交接锁时检查是否应唤醒控制线程，不用局部进度代替事务完成。 */
    bool HasReleases(const std::unique_lock<std::mutex> &lock) const {
        if (!lock.owns_lock() || lock.mutex() != &wake->mutex)
            throw std::logic_error("foreign scheduler receipt");
        return !releases.empty();
    }

    /** 控制线程批量取走已到达事件，在交接锁外更新请求状态。 */
    std::vector<RankRelease> TakeReleases() const {
        std::vector<RankRelease> result;
        std::lock_guard<std::mutex> lock(wake->mutex);
        result.swap(releases);
        return result;
    }

    /** 每卡只通知一次完整批次。不得因一张卡先到而兑现采样结果或标记整组完成。 */
    void PublishBatch(RankBatchProgress progress) {
        {
            std::lock_guard<std::mutex> lock(wake->mutex);
            if (ready) throw std::logic_error("batch after transaction completion");
            batches.push_back(std::move(progress));
        }
        wake->available.notify_one();
    }

    /** 控制线程在同一交接锁下检查早到的计算事件。 */
    bool HasBatches(const std::unique_lock<std::mutex> &lock) const {
        if (!lock.owns_lock() || lock.mutex() != &wake->mutex)
            throw std::logic_error("foreign scheduler receipt");
        return !batches.empty();
    }

    /** 一次取走当前已核实的逐卡计算反馈，锁外交给控制线程。 */
    std::vector<RankBatchProgress> TakeBatches() const {
        std::vector<RankBatchProgress> result;
        std::lock_guard<std::mutex> lock(wake->mutex);
        result.swap(batches);
        return result;
    }

    /** 在通信线程发布完成事件，关闭时未发送的事务也必须通知。 */
    void Publish() {
        {
            std::lock_guard<std::mutex> lock(wake->mutex);
            if (ready) return; // 窗口收尾的兜底通知不得重复唤醒已发布的首帧。
            ready = true;
        }
        wake->available.notify_one();
    }

    /** 在控制线程持有对应副本交接锁时检查。结果本身仍由本次事务的 future 交付。 */
    bool Ready(const std::unique_lock<std::mutex> &lock) const {
        if (!lock.owns_lock() || lock.mutex() != &wake->mutex)
            throw std::logic_error("foreign scheduler receipt");
        return ready;
    }
};

} // namespace weaveinfer::distributed

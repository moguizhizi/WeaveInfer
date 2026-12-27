#pragma once

#include <condition_variable>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <utility>

namespace weaveinfer::distributed {

/** 单副本的事件交接锁。服务通信线程与 Worker 通信线程只写它们自己的事件，由控制线程统一等待。 */
struct SchedulerWake {
    std::mutex mutex;                  ///< 保护本副本的收件队列、取消标记和各次 Worker 事务的完成标记。
    std::condition_variable available; ///< 只唤醒控制线程，通知本身不承载事件，不能视为资源归还。
};

/**
 * 一次已提交事务的唤醒凭据。通信线程只持有凭据，不借用服务连接和请求对象。
 * 即使服务先断开，最后一条通知也只会到达原副本的交接区。
 */
class WorkerReceipt {
    const std::shared_ptr<SchedulerWake> wake; ///< 强引用保持交接锁存活至事务完成。
    bool ready = false; ///< future 已保存应答或异常后置位。每次事务使用新凭据，无需复位。

public:
    explicit WorkerReceipt(std::shared_ptr<SchedulerWake> source) : wake(std::move(source)) {
        if (!wake) throw std::invalid_argument("missing scheduler signal");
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

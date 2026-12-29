#pragma once

#include "distributed/executor_command.h"
#include "distributed/scheduler_wake.h"

#include <cerrno>
#include <sys/eventfd.h>
#include <unistd.h>
#include <utility>

namespace weaveinfer::distributed {

/** 一个 TP 组事务的单次续算入口。调度线程发布一次，通信线程独占取出和实际发送。 */
class BatchWindow {
    std::mutex mutex; ///< 只保护计划交接和撤销掩码，不跨套接字读写持有。
    bool sealed = false; ///< 通信线程取走续算或已读到首帧时关闭，之后不再接收新计划。
    std::vector<ExecutorCommand> offered; ///< 按续算顺序保存值副本，禁止借用请求上下文。
    uint32_t revoked = 0; ///< 本窗口所有已撤销位置，只置位不复位。
    uint32_t changes = 0; ///< 尚未交给通信线程的增量，取走后清零。

    /** 合并连续通知。非阻塞计数器满时已有待处理事件。 */
    void Signal() const {
        int result;
        do { result = eventfd_write(fd, 1); } while (result < 0 && errno == EINTR);
        if (result && errno != EAGAIN) throw std::runtime_error("cannot signal batch window");
    }

public:
    using Tail = std::vector<std::optional<ExecutorReply>>; ///< 未提交时为空，逐行空值表示已安全跳过。
    const std::shared_ptr<WorkerReceipt> first; ///< 首轮核实后发布，事务提前失败也必须唤醒。
    const std::shared_ptr<WorkerReceipt> done; ///< 末帧或事务异常已写入 future，可以结束等待。
    std::vector<ExecutorReply> replies; ///< 通信线程写入后通过 first 发布，控制线程独占消费。

private:
    const int fd; ///< 仅在本事务中由调度线程唤醒通信线程，最后一份引用释放后关闭。

public:
    explicit BatchWindow(const std::shared_ptr<SchedulerWake> &wake)
        : first(std::make_shared<WorkerReceipt>(wake)), done(std::make_shared<WorkerReceipt>(wake)),
          fd(eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC)) {
        if (fd < 0) throw std::runtime_error("cannot create batch window");
    }
    ~BatchWindow() { close(fd); }
    int SignalFd() const { return fd; }

    /** 仅当首轮仍未封口时接受一份非空计划。返回假时控制线程沿用普通复核路径。 */
    bool Offer(std::vector<ExecutorCommand> plans) {
        std::lock_guard<std::mutex> lock(mutex);
        if (sealed || !offered.empty()) return false;
        if (plans.empty() || plans.size() > kMaxLocalRequests) throw std::invalid_argument("invalid batch window");
        offered = std::move(plans);
        Signal();
        return true;
    }

    /** 本轮无法追加计划时通知通信线程结束监听。已提交的计划仍由原事务核实。 */
    void Decline() {
        std::lock_guard<std::mutex> lock(mutex);
        if (sealed || !offered.empty()) return;
        sealed = true;
        Signal();
    }

    /** 按原续算行号撤销。每一行只发送一次，重复检查不产生额外唤醒。 */
    void Revoke(uint32_t mask) {
        std::lock_guard<std::mutex> lock(mutex);
        if (!(mask & ~revoked)) return;
        changes |= mask & ~revoked;
        revoked |= mask;
        Signal();
    }

    /**
     * 通信线程在唤醒或首帧返回时调用。计划和撤销同时出现时，在同一帧中交付。
     * @param delta 尚未转发的撤销位置。
     * @return 仅首次取出返回可能非空的计划。未提交时封口，不再等待调度线程。
     */
    std::vector<ExecutorCommand> Take(uint32_t &delta) {
        std::lock_guard<std::mutex> lock(mutex);
        eventfd_t value;
        int result;
        do { result = eventfd_read(fd, &value); } while (result < 0 && errno == EINTR);
        if (result && errno != EAGAIN) throw std::runtime_error("cannot drain batch window");
        delta = std::exchange(changes, 0u);
        if (sealed) return {};
        sealed = true;
        return std::move(offered);
    }
};
}

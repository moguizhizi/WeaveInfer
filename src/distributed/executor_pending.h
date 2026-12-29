#pragma once

#include "executor_result.h"
#include "process_protocol.h"

#include <cerrno>
#include <poll.h>
#include <time.h>
#include <type_traits>

namespace weaveinfer::distributed::sync_worker {

/**
 * 公共 Worker 在本卡事件循环中持有的初始化、计算或抢占释放操作。
 * 一次仅跟踪一条已经提交的指令。延迟时保留原始映射和设备引用，绝不重入模型或重复提交。
 * 普通归还有独立的跟踪记录，可以先于本条指令开始。
 */
class PendingExecution {
    using Bytes = std::vector<uint8_t>;
    std::function<std::optional<Bytes>()> next; ///< 空闲时为空，完成后移除。异常由上层隔离，不能重试。

public:
    PendingExecution() = default;
    PendingExecution(const PendingExecution &) = delete;
    PendingExecution &operator=(const PendingExecution &) = delete;

    /** 仍在跟踪已提交操作时禁止新指令修改本卡状态。 */
    bool Pending() const { return bool(next); }

    /**
     * 首次尝试取得结果，立即完成时不分配异步记录。
     * @param operation 模型交出的单消费者句柄。
     * @param finish 持有本次提交快照的终结回调，只有成功结果可以进入。
     * @param prefetch 仅普通批次可借用，一次尝试收取后继帧，禁止保存该回调或执行后继计算。
     * @param allocation 仅新代首次申请的同步返回借用请求身份，缩短重试和延迟完成均不适用。
     * @return 已编码的最终回执。空字节串只表示还需在本卡检查同一句柄。
     */
    template<class T, class Finish>
    Bytes Start(Completion<T> operation, Finish finish, const std::function<void()> &prefetch = nullptr,
                const RequestKey *allocation = nullptr) {
        if (Pending()) throw std::logic_error("overlapping executor submissions");
        if (auto value = operation.TryTake()) {
            // 只接受执行器在提交设备操作前立即返回的零占用证明。异步错误仍须隔离。
            if constexpr (std::is_same_v<T, BeginInfo>) {
                const auto *error = std::get_if<ExecutorError>(&*value);
                if (allocation && error && error->key && *error->key == *allocation &&
                    error->scope == ErrorScope::Request && error->code == ExecutorCode::RESOURCE_EXHAUSTED &&
                    !error->inputRejected && !error->nativeCode && !error->message.empty() &&
                    BeginRejected::Supported(*allocation, error->code, error->usage))
                    throw BeginRejected(*allocation, error->code, error->message, 0, error->usage);
            }
            auto result = Require(std::move(*value));
            if (prefetch) prefetch();
            return finish(std::move(result));
        }

        // std::function 的目标必须可复制。句柄仅被当前 Worker 的这一条记录消费。
        next = [handle = std::make_shared<Completion<T>>(std::move(operation)),
                finish = std::move(finish)]() mutable -> std::optional<Bytes> {
            auto value = handle->TryTake();
            if (!value) return std::nullopt;
            return finish(Require(std::move(*value)));
        };
        if (prefetch) prefetch();
        return {};
    }

    /** 每次只检查一次。没有完整结果时绝不调用终结回调。 */
    std::optional<Bytes> Poll() {
        if (!Pending()) throw std::logic_error("missing pending execution");
        auto bytes = next();
        if (bytes) next = {};
        return bytes;
    }
};

/**
 * 推进本卡已提交的任务及与之无关的通信，不要求协调器再次下发指令。
 * @param fd 当前 Worker 独占的控制连接，断连按故障隔离。
 * @param previous 可能仍未写完的上一帧。使用原截止时间，禁止发送半帧后的新结果。
 * @param take 非阻塞检查一次原始提交的结果。
 * @param progress 借用当前消息的通信上下文，只推进已获准的预取或独立归还，不进入新批次。
 * @return 唯一完整应答。设备尚未完成时定期醒来检查，控制连接未收到完整帧也能推进。
 */
template<class Take, class Progress>
std::vector<uint8_t> DriveExecution(int fd, protocol::PendingReply &previous, Take take, Progress progress) {
    if (fd < 0) throw std::invalid_argument("invalid executor connection");
    for (;;) {
        if (auto result = take()) {
            if (result->empty()) throw std::logic_error("empty executor completion");
            return std::move(*result);
        }

        if (previous.Pending()) previous.Advance();
        progress();
        // 后继帧可能只到达一部分。按固定间隔非阻塞窥读，避免对半帧持续触发可读事件。
        pollfd item{fd, short(previous.Pending() ? POLLOUT : 0), 0};
#if defined(__linux__) && defined(_GNU_SOURCE)
        // 仅在非阻塞探测仍未完成时短暂休眠，避免每个 Decode 步都按整毫秒等待。
        constexpr timespec pause{0, 50000};
        const auto ready = ppoll(&item, 1, &pause, nullptr);
#else
        const auto ready = poll(&item, 1, 1);
#endif
        if (ready < 0 && errno == EINTR) continue;
        if (ready < 0 || (item.revents & (POLLERR | POLLHUP | POLLNVAL)))
            throw std::runtime_error("executor monitor disconnected");
    }
}

} // namespace weaveinfer::distributed::sync_worker

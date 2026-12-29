#pragma once

#include "distributed/scheduler_wake.h"
#include "json11.hpp"
#include "tp_session_json.h"

#include <algorithm>
#include <arpa/inet.h>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <deque>
#include <exception>
#include <fcntl.h>
#include <future>
#include <map>
#include <mutex>
#include <poll.h>
#include <set>
#include <stdexcept>
#include <string>
#include <sys/eventfd.h>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>
#include <utility>
#include <vector>

namespace weaveinfer::distributed {

/** 接管 Python 传入的控制连接，在启动 Worker 前禁止继承，退出通信线程后关闭。 */
class SessionEndpoint {
    int fd; ///< 会话独占的流或数据报描述符，构造成功后不再替换。
public:
    /**
     * 核对描述符及套接字类型。失败时不接管描述符。
     * @param value 启动参数中的十进制描述符，不能占用标准流。
     * @param expected 生成通道使用 SOCK_STREAM，兼容取消通道使用 SOCK_DGRAM。
     */
    SessionEndpoint(const std::string &value, int expected) {
        if (value.empty() || value.find_first_not_of("0123456789") != std::string::npos)
            throw std::runtime_error("invalid session fd");
        fd = std::stoi(value);
        int type = 0;
        socklen_t size = sizeof(type);
        if (fd < 3 || getsockopt(fd, SOL_SOCKET, SO_TYPE, &type, &size) != 0 ||
            type != expected || fcntl(fd, F_SETFD, FD_CLOEXEC) != 0)
            throw std::runtime_error("invalid session socket type or descriptor");
    }
    SessionEndpoint(const SessionEndpoint &) = delete;
    SessionEndpoint &operator=(const SessionEndpoint &) = delete;
    ~SessionEndpoint() { close(fd); }
    int Descriptor() const { return fd; }
};

/** 仅在控制线程空闲且未取走下一条指令时抛出，不能用于重放在途计算。 */
struct IdleGroupFailure final : std::runtime_error {
    IdleGroupFailure() : std::runtime_error("worker group failed while awaiting service request") {}
};

/**
 * 常驻协调进程的服务通信线程。独占 Python 控制流与兼容取消通道，只负责消息交接。
 * 请求状态、资源和调度决策仍归控制线程。每帧为网络序 uint32 长度和 UTF-8 JSON。
 * 接收、发送分别保存进度，等待半帧或发送空间时仍可处理反向消息。
 */
class ServiceIO {
    using Json = json11::Json;
    /** 仅在本次会话中有效的提交记录，最终应答入队时移除。 */
    struct Submission {
        std::string uuid;       ///< 外部服务分配的内部 UUID，旧客户端可能留空。
        bool cancelled = false; ///< 已收到有效取消事件，不代表在途计算停止或资源归还。
    };

    const int stream;          ///< 借用会话字节流，外层保证存活到线程退出。
    const int legacyCancel;    ///< 借用旧数据报通道，-1 表示未提供。
    int wake = -1;             ///< 响应入队、排空或中止时通知 poll。
    int interrupt = -1;        ///< 本地取消提示，供可中止的 Worker 事务监听，不承载请求内容。
    std::thread io;            ///< 本进程内唯一直接收发 Python 会话数据的线程。
    const std::shared_ptr<SchedulerWake> signal = std::make_shared<SchedulerWake>(); ///< 本副本独享，事务只共享锁和通知。
    std::shared_ptr<WorkerReceipt> groupFailure; ///< 本次 Worker 会话的故障凭据，控制线程在启动或重建后换新。
    bool isolationSeen = false; ///< 事务等待已观察本组隔离时置位，防止反复唤醒。只有登记新组后清除。
    std::mutex &mutex = signal->mutex; ///< 保护交接队列和通知状态，不跨网络 I/O、JSON 编解码及计算。
    std::condition_variable &available = signal->available; ///< 等待完整消息、取消、断连、异常或指定 Worker 回执。
    std::deque<Json> incoming; ///< 已收齐的命令，按会话序号交给控制线程。
    std::deque<Json> outgoing; ///< 待发送的不可变响应，保持控制线程提交顺序。
    std::map<uint32_t, Submission> active; ///< 本次会话尚未交付最终结果的生成命令。
    std::set<std::string> uuids; ///< 活动 UUID 去重，空值仅兼容原有按序发送的客户端。
    std::set<uint32_t> cancellations; ///< 尚未转交控制线程的取消序号，活动请求的标记保留到最终应答。
    std::exception_ptr failure; ///< 通信失败后交给控制线程处理，禁止继续复用连接。
    bool eof = false;           ///< 帧边界收到 EOF 时通知控制线程卸载。
    bool draining = false;      ///< 控制线程已提交最后一个响应，发完后退出。
    bool aborting = false;      ///< 析构强制唤醒，放弃未发送数据并退出。

    // 以下字段只在服务通信线程内读写。
    uint64_t next = 1;          ///< 下一条命令的期望序号，不允许 uint32 回绕。
    bool earlyCancel = false;   ///< 旧客户端可能在下一条生成帧之前先发对应数据报。
    bool shutdown = false;      ///< 收到关闭命令后不再接收新命令。
    uint32_t header = 0;        ///< 网络序帧长，完整接收后才分配消息体。
    size_t received = 0;        ///< 当前头部或消息体已读取的字节数。
    std::string body;           ///< 正在接收的 JSON，空时表示下一段是头部。
    std::string frame;          ///< 正在发送的完整帧，包含四字节头。
    size_t sent = 0;            ///< 已成功写入的帧字节数，短写后从此位置续发。

    /** 非阻塞 eventfd 合并通知。句柄存活到线程退出，计数饱和时已有可读通知。 */
    static void Notify(int fd) noexcept {
        const uint64_t one = 1;
        ssize_t n;
        do { n = write(fd, &one, sizeof(one)); } while (n < 0 && errno == EINTR);
    }

    /** 读空一次本地通知，未收到通知时保持非阻塞。 */
    static void Consume(int fd) {
        uint64_t count;
        ssize_t n;
        do { n = read(fd, &count, sizeof(count)); } while (n < 0 && errno == EINTR);
        if (n < 0 && errno != EAGAIN) throw std::runtime_error("session notification read failed");
    }

    /** 在交接锁内记录一次取消，迟到的取消不再匹配后续命令。 */
    void Cancel(uint32_t id, const std::string *uuid) {
        const auto it = active.find(id);
        if (it == active.end()) return;
        if (uuid && *uuid != it->second.uuid) throw std::runtime_error("session cancellation UUID mismatch");
        if (!it->second.cancelled) {
            it->second.cancelled = true;
            cancellations.insert(id);
            Notify(interrupt);
        }
    }

    /** 兼容原有网络序 uint32 数据报，允许下一条旧客户端命令先到达取消。 */
    void Datagram() {
        uint32_t message;
        const auto n = recv(legacyCancel, &message, sizeof(message), MSG_DONTWAIT | MSG_TRUNC);
        if (n < 0 && (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK)) return;
        if (n != ssize_t(sizeof(message)) || !ntohl(message) || ntohl(message) > next)
            throw std::runtime_error("invalid cancellation message");
        const auto id = ntohl(message);
        if (id == next) {
            earlyCancel = true;
            return;
        }
        {
            std::lock_guard<std::mutex> lock(mutex);
            Cancel(id, nullptr);
        }
        available.notify_one();
    }

    /** 从请求或应答中提取本连接的正整数序号，先检查范围再转换。 */
    static uint32_t Sequence(const Json &message) {
        const auto &number = message["id"];
        const auto value = number.number_value();
        if (!number.is_number() || !std::isfinite(value) || value < 1 || value > UINT32_MAX || std::floor(value) != value)
            throw std::runtime_error("invalid session request id");
        return static_cast<uint32_t>(value);
    }

    /** 解析完整帧。取消引用原生成命令，不消耗新命令序号，也不进入执行队列。 */
    void Route(Json message) {
        const auto id = Sequence(message);
        const auto &op = message["op"].string_value();
        const auto &uuid = message["uuid"].string_value();
        std::unique_lock<std::mutex> lock(mutex);
        if (op == "cancel") {
            if (message.object_items().size() != 3 || uuid.empty() || id >= next)
                throw std::runtime_error("invalid session cancellation");
            Cancel(id, &uuid);
            lock.unlock();
            available.notify_one();
            return;
        }
        if (id != next) throw std::runtime_error("out-of-order session request id");
        ++next;
        if (op == "generate") {
            if (!uuid.empty() && !uuids.insert(uuid).second)
                throw std::runtime_error("duplicate active session UUID");
            active.emplace(id, Submission{uuid, earlyCancel});
            if (earlyCancel) cancellations.insert(id);
        }
        earlyCancel = false;
        shutdown = op == "shutdown";
        incoming.push_back(std::move(message));
        lock.unlock();
        available.notify_one();
    }

    /** 推进头部或消息体一段。截断帧是协议错误，干净 EOF 终止会话。 */
    void Receive() {
        const size_t size = body.empty() ? sizeof(header) : body.size();
        char *target = body.empty() ? reinterpret_cast<char *>(&header) : body.data();
        const auto n = recv(stream, target + received, size - received, MSG_DONTWAIT);
        if (n < 0 && (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK)) return;
        if (n < 0) throw std::runtime_error("session receive failed");
        if (!n) {
            if (received || !body.empty()) throw std::runtime_error("truncated session request");
            {
                std::lock_guard<std::mutex> lock(mutex);
                eof = true;
                Notify(interrupt);
            }
            available.notify_all();
            return;
        }
        received += size_t(n);
        if (received < size) return;
        received = 0;
        if (body.empty()) {
            const auto length = ntohl(header);
            if (!length || length > 1024 * 1024) throw std::runtime_error("session request exceeds 1 MiB or is empty");
            body.resize(length);
            return;
        }
        auto json = session::ParseSessionObject(body);
        body.clear();
        Route(std::move(json));
    }

    /** 从控制线程取得下一帧，只在消息交接时加锁。 */
    bool Prepare() {
        Json message;
        {
            std::lock_guard<std::mutex> lock(mutex);
            if (aborting || eof) return false;
            if (!frame.empty()) return true;
            if (outgoing.empty()) return !draining;
            message = std::move(outgoing.front());
            outgoing.pop_front();
        }
        frame.resize(sizeof(uint32_t));
        session::AppendSessionReport(message, frame);
        const auto length = frame.size() - sizeof(uint32_t);
        if (length > 512ULL * 1024 * 1024) throw std::runtime_error("session response exceeds 512 MiB");
        const uint32_t net = htonl(static_cast<uint32_t>(length));
        std::memcpy(frame.data(), &net, sizeof(net));
        sent = 0;
        return true;
    }

    /** 推进当前响应，遇到背压时交回 poll 等待，不阻塞收件。 */
    void Send() {
        const auto n = send(stream, frame.data() + sent, frame.size() - sent, MSG_DONTWAIT | MSG_NOSIGNAL);
        if (n < 0 && (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK)) return;
        if (n <= 0) throw std::runtime_error("session send failed");
        sent += size_t(n);
        if (sent == frame.size()) frame.clear();
    }

    /** 服务线程持续收发和检查取消，异常只通过交接区通知控制线程。 */
    void Run() {
        try {
            while (Prepare()) {
                const short events = short((shutdown ? 0 : POLLIN) | (frame.empty() ? 0 : POLLOUT));
                pollfd fds[]{{wake, POLLIN, 0}, {stream, events, 0}, {legacyCancel, POLLIN, 0}};
                const int count = poll(fds, 3, -1);
                if (count < 0 && errno == EINTR) continue;
                if (count < 0) throw std::runtime_error("session poll failed");
                for (const auto &item : fds) {
                    if (item.revents & (POLLERR | POLLNVAL)) throw std::runtime_error("session descriptor failed");
                }
                if (fds[0].revents) Consume(wake);
                if (fds[2].revents & POLLHUP) throw std::runtime_error("cancellation socket disconnected");
                if (fds[2].revents & POLLIN) Datagram();
                if (shutdown && (fds[1].revents & POLLHUP))
                    throw std::runtime_error("session closed before shutdown response");
                if (fds[1].revents & (POLLIN | POLLHUP)) Receive();
                if (fds[1].revents & POLLOUT) Send();
            }
        } catch (...) {
            {
                std::lock_guard<std::mutex> lock(mutex);
                failure = std::current_exception();
                Notify(interrupt);
            }
            available.notify_all();
        }
    }

    /** 持有交接锁时检查通信异常。 */
    void Check() const {
        if (failure) std::rethrow_exception(failure);
    }

public:
    /**
     * 启动本副本服务线程，借用描述符到会话结束。
     * @param fd Python 会话流。
     * @param cancel 旧客户端取消数据报，可传 -1。
     */
    ServiceIO(int fd, int cancel) : stream(fd), legacyCancel(cancel) {
        wake = eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK);
        interrupt = eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK);
        try {
            if (wake < 0 || interrupt < 0) throw std::runtime_error("session eventfd creation failed");
            io = std::thread(&ServiceIO::Run, this);
        } catch (...) {
            if (wake >= 0) close(wake);
            if (interrupt >= 0) close(interrupt);
            throw;
        }
    }

    ~ServiceIO() {
        if (io.joinable()) {
            {
                std::lock_guard<std::mutex> lock(mutex);
                aborting = true;
                Notify(wake);
            }
            io.join();
        }
        close(wake);
        close(interrupt);
    }

    /** 为在途事务借用本副本的事件交接区，无需持有服务连接。 */
    std::shared_ptr<SchedulerWake> Signal() const { return signal; }

    /**
     * 在同一把交接锁下复查事务、可交接的服务消息和最近绝对期限。管理命令必须等待先前请求结束。
     * @param receipt 当前唯一待确认的事务，其他通知不能令其提前返回成功。
     * @param deadline 单调时钟的绝对时刻，最大值表示只等待事件。
     * @return true 表示可读取 future，false 表示要处理消息或重新核对期限。通信失败时抛异常。
     */
    bool WaitWorker(const WorkerReceipt &receipt, std::chrono::steady_clock::time_point deadline) {
        std::unique_lock<std::mutex> lock(mutex);
        const auto isolated = [&] { return groupFailure && groupFailure->Ready(lock); };
        const auto ready = [&] {
            if (receipt.Ready(lock) || receipt.HasReleases(lock) || receipt.HasBatches(lock) ||
                failure || eof || !cancellations.empty())
                return true;
            if (isolated()) return !isolationSeen;
            return !incoming.empty() && incoming.front()["op"].string_value() == "generate";
        };
        if (deadline == std::chrono::steady_clock::time_point::max()) available.wait(lock, ready);
        else available.wait_until(lock, deadline, ready);
        Check();
        if (eof) throw std::runtime_error("session client disconnected");
        // 旧组已隔离时仍需通过原事务取得完成或异常，不能拿故障通知代替结果。
        if (isolated()) isolationSeen = true;
        return receipt.Ready(lock);
    }

    /**
     * 由控制线程在开始接单前创建本次进程组的故障凭据。旧组通知不能污染新凭据。
     * @return 转交给本组通信线程的凭据，与服务消息共用条件变量。
     */
    std::shared_ptr<WorkerReceipt> NewGroupWatch() {
        std::unique_lock<std::mutex> lock(mutex);
        if (groupFailure && !groupFailure->Ready(lock))
            throw std::logic_error("previous worker group watch still active");
        groupFailure = std::make_shared<WorkerReceipt>(signal);
        isolationSeen = false;
        return groupFailure;
    }

    /** 等待下一条完整命令。故障优先于取走新命令，干净断连时返回 false。 */
    bool Read(Json &message) {
        std::unique_lock<std::mutex> lock(mutex);
        const auto lost = [&] { return groupFailure && groupFailure->Ready(lock); };
        available.wait(lock, [&] { return failure || eof || lost() || !incoming.empty(); });
        Check();
        if (eof) return false;
        if (lost()) throw IdleGroupFailure();
        message = std::move(incoming.front());
        incoming.pop_front();
        return true;
    }

    /**
     * 在计算步边界提取已经到达的消息，不等待新数据，也不越过清缓存或关闭等管理命令。
     * @param requests 本轮生成命令，调用者提供空容器，取走后由控制线程完成准入检查。
     * @param cancelled 本轮待处理的取消序号，调用者提供空容器，运行中请求仍按自身标记检查。
     */
    void TakeReady(std::vector<Json> &requests, std::set<uint32_t> &cancelled) {
        std::unique_lock<std::mutex> lock(mutex);
        Check();
        if (eof) throw std::runtime_error("session client disconnected");
        // 新提交保留在原队列，等待新组按自身容量准入。已在控制线程的请求仍可收到取消。
        const bool isolated = groupFailure && groupFailure->Ready(lock);
        while (!isolated && !incoming.empty() && incoming.front()["op"].string_value() == "generate") {
            requests.push_back(std::move(incoming.front()));
            incoming.pop_front();
        }
        cancelled.swap(cancellations);
    }

    /**
     * 交付一个响应。生成事件入队前核对活动提交，只有最终结果入队后才解除取消关联。
     * @param response 已由控制线程确定的结果、错误、Token 或控制应答。
     */
    void Write(Json response) {
        std::lock_guard<std::mutex> lock(mutex);
        Check();
        if (eof || draining) throw std::runtime_error("session client disconnected");
        const auto &event = response["event"].string_value();
        const bool complete = event == "result";
        auto it = active.end();
        if (complete || event == "token" || event == "load") {
            it = active.find(Sequence(response));
            if (it == active.end() || it->second.uuid != response["uuid"].string_value())
                throw std::runtime_error(complete ? "unknown session completion" : "unknown session event");
        }

        // 入队成功才算完成移交。入队异常时保留原请求身份，不能提前接受重复 UUID。
        const bool notify = outgoing.empty();
        outgoing.push_back(std::move(response));
        if (complete) {
            uuids.erase(it->second.uuid);
            cancellations.erase(it->first);
            active.erase(it);
        }
        if (notify) Notify(wake);
    }

    /** 返回内部通知描述符，Worker 通信线程只监听，本函数不转移所有权。 */
    int Interrupt() const { return interrupt; }

    /** 是否保留兼容客户端的取消数据报通道，进程组更新不改变服务连接。 */
    bool HasCancelChannel() const { return legacyCancel >= 0; }

    /** 按原命令查询取消，消费唤醒计数不会移除其他请求的取消标记。 */
    bool Cancelled(uint32_t id) {
        std::lock_guard<std::mutex> lock(mutex);
        Consume(interrupt);
        Check();
        if (eof) throw std::runtime_error("session client disconnected");
        return active.at(id).cancelled;
    }

    /**
     * 回收旧组后的有界间隔等待，服务线程继续接收消息，不占用其他副本的交接锁。
     * @param delay 本次重新建组前的等待时长，零表示只检查连接和关闭状态。
     * @return 仅在客户端仍连接且未关闭服务时允许重新创建 Worker。
     */
    bool WaitRebuild(std::chrono::milliseconds delay) {
        std::unique_lock<std::mutex> lock(mutex);
        return !available.wait_for(lock, delay, [&] { return failure || eof || shutdown; });
    }

    /**
     * 控制线程等待重试时刻或启动凭据。持久取消标记随提交保留，只有通知集合在唤醒后消费。
     * @param until 重试间隔的绝对终点，启动过程中传最大时刻。
     * @param loaded 单次装载的结束凭据，间隔内为空。完成不代表成功。
     * @param poll 只有旧组已确认退出后才调用，处理停止事件并返回下一个请求时限。
     * @return 连接仍有效且未要求关闭时返回真，控制线程继续核实装载结果。
     */
    template<class Poll>
    bool WaitRecovery(std::chrono::steady_clock::time_point until, WorkerReceipt *loaded, Poll poll) {
        using Clock = std::chrono::steady_clock;
        for (;;) {
            const auto deadline = std::min(until, poll());
            std::unique_lock<std::mutex> lock(mutex);
            const auto ready = [&] {
                return failure || eof || shutdown || !cancellations.empty() || (loaded && loaded->Ready(lock));
            };
            if (deadline == Clock::time_point::max()) available.wait(lock, ready);
            else available.wait_until(lock, deadline, ready);
            if (failure || eof || shutdown) return false;
            if (!cancellations.empty()) {
                // 仅消费通知，下一轮仍逐项检查活动表。尚未登记的请求由入队路径核对同一标记。
                cancellations.clear();
                continue;
            }
            if ((loaded && loaded->Ready(lock)) || Clock::now() >= until) return true;
        }
    }

    /**
     * 仅在故障组仍有等待请求时借用一次临时启动任务，不改变正常推理的三个核心线程。
     * @param start 只执行一次新组创建及加载，不读写原请求集合。
     * @param poll 控制线程处理原提交的取消和时限。异常退出也要等启动任务停止访问借用数据。
     */
    template<class Start, class Poll>
    void StartDuringRecovery(Start start, Poll poll) {
        WorkerReceipt loaded(signal);
        auto task = std::async(std::launch::async, [&] {
            try {
                start();
            } catch (...) {
                loaded.Publish();
                throw;
            }
            loaded.Publish();
        });
        const bool connected = WaitRecovery(std::chrono::steady_clock::time_point::max(), &loaded, poll);
        task.get();
        if (!connected) throw std::runtime_error("session closed during worker recovery");
        poll();
    }

    /** 通信协议损坏或客户端已离开时不可复用会话。 */
    bool Connected() const {
        std::lock_guard<std::mutex> lock(mutex);
        return !failure && !eof;
    }

    /** 控制线程结束后排空最终应答，传播剩余写入错误。 */
    void Finish() {
        {
            std::lock_guard<std::mutex> lock(mutex);
            draining = true;
            Notify(wake);
        }
        io.join();
        Check();
    }
};

} // namespace weaveinfer::distributed

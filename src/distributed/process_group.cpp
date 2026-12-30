#include "distributed/mtp.h"
#include "distributed/qwen3_limits.h"
#include "distributed/process_group.h"
#include "distributed/batch_invariant.h"
#include "process_protocol.h"
#include "executor_protocol.h"
#include "qwen3_request_protocol.h"
#include "moe_round_protocol.h"
#include "executor_failure.h"
#include "control_replay.h"
#include "executor_window.h"
#include "weight_validation.h"
#include "weight_trace.h"
#include "pd_protocol.h"

#include <algorithm>
#include <cerrno>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <dirent.h>
#include <fcntl.h>
#include <filesystem>
#include <map>
#include <mutex>
#include <poll.h>
#include <random>
#include <set>
#include <signal.h>
#include <spawn.h>
#include <stdexcept>
#include <sys/eventfd.h>
#include <sys/ioctl.h>
#include <sys/socket.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <thread>
#include <type_traits>
#include <utility>
#include <unistd.h>

extern char **environ;

namespace weaveinfer {
namespace distributed {
namespace protocol {
namespace {
constexpr uint32_t kMagic = 0x46545031;

/**
 * 报告实际退出的 worker，并尽力保留 socket 中已经完整到达的错误回复。
 *
 * 通信线程查看尚未回收的子进程状态；WNOWAIT 保留原有统一回收路径，不增加
 * P_PIDFD 对内核版本的要求。只窥读当前事务的完整错误帧，不等待补齐消息。
 * 无法读取退出状态时保留原因，不能用诊断失败覆盖原来的退出错误。
 * @param worker 已由 pidfd 确认退出的 worker。
 * @param context 通信线程当前持有的事务。
 */
[[noreturn]] void ThrowWorkerExited(const WorkerWatch &worker, const WaitContext &context) {
    std::string reason = "rank " + std::to_string(worker.rank) + " exited during process TP control";
    reason += "; pid=" + std::to_string(worker.pid) + "; sequence=" + std::to_string(context.sequence);
    siginfo_t info{};
    int result;
    // 回收也由本线程执行，此子进程尚未被回收，因此 PID 在此期间不会被复用。
    do {
        result = waitid(P_PID, static_cast<id_t>(worker.pid), &info, WEXITED | WNOHANG | WNOWAIT);
    } while (result < 0 && errno == EINTR);
    if (result < 0) {
        reason += "; exit_status_unavailable=" + std::string(strerror(errno));
    } else if (info.si_pid == 0) {
        reason += "; exit_status_unavailable=no waitable exit";
    } else if (info.si_code == CLD_EXITED) {
        reason += "; exit_code=" + std::to_string(info.si_status);
    } else if (info.si_code == CLD_KILLED || info.si_code == CLD_DUMPED) {
        reason += "; signal=" + std::to_string(info.si_status);
        reason += info.si_code == CLD_DUMPED ? "; core_dumped=1" : "; core_dumped=0";
    } else {
        reason += "; exit_status_unavailable=unexpected si_code " + std::to_string(info.si_code);
    }

    std::vector<uint8_t> header(kHeaderBytes);
    ssize_t count = recv(worker.fd, header.data(), header.size(), MSG_PEEK | MSG_DONTWAIT);
    if (count == static_cast<ssize_t>(header.size()) && Get32(header, 0) == kMagic &&
        Get32(header, 4) == kVersion &&
        (Get32(header, 8) == uint32_t(Kind::Error) || Get32(header, 8) == uint32_t(Kind::ExecutorFailure)) &&
        Get64(header, 16) == context.session && Get64(header, 24) == context.sequence) {
        uint32_t length = Get32(header, 12);
        // 正式 worker 的错误文本上限为 4096 字节；诊断路径不得分配任意大小的帧。
        if (length <= 4096) {
            std::vector<uint8_t> frame(kHeaderBytes + length);
            count = recv(worker.fd, frame.data(), frame.size(), MSG_PEEK | MSG_DONTWAIT);
            if (count == static_cast<ssize_t>(frame.size())) {
                if (Get32(header, 8) == uint32_t(Kind::ExecutorFailure)) {
                    // 此处只掌握退出事件，无法复核指令正文。仅保留可信的诊断，不能作为业务回执。
                    try {
                        Message failure{Kind::ExecutorFailure, context.session, context.sequence,
                                        {frame.begin() + kHeaderBytes, frame.end()}};
                        reason += "; worker: " + std::string(DecodeExecutorFailure(
                            failure, context.session, context.sequence, worker.rank).what());
                    } catch (const std::exception &) {
                        reason += "; invalid executor failure";
                    }
                } else {
                    reason += "; worker: " + std::string(frame.begin() + kHeaderBytes, frame.end());
                }
            }
        }
    }
    throw WorkerExited(reason);
}

/**
 * 检查退出监听事件；句柄异常和进程退出均终止当前事务。
 * @param worker 被监听的 worker，不转移其句柄所有权。
 * @param events poll 返回的事件位。
 * @return true 表示进程已退出；无退出事件返回 false；无效句柄抛出异常。
 */
bool HasExited(const WorkerWatch &worker, short events) {
    if (events & (POLLERR | POLLNVAL)) {
        throw WorkerExited("rank " + std::to_string(worker.rank) + " process TP pidfd poll error");
    }
    return events & (POLLIN | POLLHUP);
}

/**
 * 在共同截止时间内传输完整帧片段，同时响应整组 worker 的退出。
 *
 * 在本次事务内借用退出句柄，所有退出异常仍由上层统一清理。当前接收端退出后允许
 * 读完已经缓冲的数据，以保留错误回复；遇到 EOF 或需要继续等待时立即失败。
 * @param fd 非阻塞 Unix socket。
 * @param bytes 待发送或接收的字节数组。
 * @param size 数组长度，不解释张量或指针。
 * @param sending true 发送，false 接收。
 * @param deadline 整个操作共用的单调时钟截止时间。
 * @param context 父进程的退出监听集合；worker 收发和正常关闭时传 nullptr。
 */
void Transfer(int fd, uint8_t *bytes, size_t size, bool sending, Deadline deadline,
              const WaitContext *context) {
    if (size == 0) {
        return;
    }
    pollfd item{fd, static_cast<short>(sending ? POLLOUT : POLLIN), 0};
    std::vector<pollfd> items;
    if (context) {
        items.reserve(context->workers.size() + 2);
        items.push_back(item);
        for (const auto &worker : context->workers) {
            items.push_back({worker.pidfd, POLLIN, 0});
        }
        if (context->cancelFd >= 0) items.push_back({context->cancelFd, POLLIN, 0});
    }

    size_t done = 0;
    while (done < size) {
        auto now = Clock::now();
        if (now >= deadline) {
            throw std::runtime_error("process TP control timeout");
        }
        auto remaining = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count();
        int timeout = static_cast<int>(std::min<int64_t>(INT_MAX, std::max<int64_t>(1, remaining)));
        int ready = poll(context ? items.data() : &item, context ? items.size() : 1, timeout);
        if (ready < 0 && errno == EINTR) {
            continue;
        }
        if (ready < 0) {
            throw std::runtime_error(std::string("process TP poll: ") + strerror(errno));
        }
        if (ready == 0) {
            continue;
        }

        const WorkerWatch *exitedReader = nullptr;
        if (context) {
            for (size_t i = 0; i < context->workers.size(); ++i) {
                const auto &worker = context->workers[i];
                if (HasExited(worker, items[i + 1].revents)) {
                    if (!sending && worker.fd == fd) {
                        exitedReader = &worker;
                    } else {
                        ThrowWorkerExited(worker, *context);
                    }
                }
            }
            if (context->cancelFd >= 0 && items.back().revents) {
                if (items.back().revents & (POLLERR | POLLHUP | POLLNVAL))
                    throw std::runtime_error("process TP cancellation channel failed");
                context->onCancel();
                items.back().fd = context->cancelFd;
            }
        }

        ssize_t count = sending ? send(fd, bytes + done, size - done, MSG_NOSIGNAL | MSG_DONTWAIT)
                                : recv(fd, bytes + done, size - done, MSG_DONTWAIT);
        if (count < 0 && errno == EINTR) {
            continue;
        }
        if (count <= 0 && exitedReader) {
            ThrowWorkerExited(*exitedReader, *context);
        }
        if (count < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
            continue;
        }
        if (count <= 0) {
            throw std::runtime_error(count == 0 ? "process TP worker disconnected"
                                               : std::string("process TP socket: ") + strerror(errno));
        }
        done += static_cast<size_t>(count);
    }
}
} // namespace

void Put32(std::vector<uint8_t> &bytes, uint32_t value) {
    for (int shift = 0; shift < 32; shift += 8) {
        bytes.push_back(static_cast<uint8_t>(value >> shift));
    }
}

uint32_t Get32(const std::vector<uint8_t> &bytes, size_t offset) {
    if (offset > bytes.size() || bytes.size() - offset < 4) {
        throw std::runtime_error("truncated process TP integer");
    }
    uint32_t value = 0;
    for (int i = 0; i < 4; i++) {
        value |= uint32_t(bytes[offset + i]) << (i * 8);
    }
    return value;
}

void Put64(std::vector<uint8_t> &bytes, uint64_t value) {
    Put32(bytes, static_cast<uint32_t>(value));
    Put32(bytes, static_cast<uint32_t>(value >> 32));
}

uint64_t Get64(const std::vector<uint8_t> &bytes, size_t offset) {
    return uint64_t(Get32(bytes, offset)) | (uint64_t(Get32(bytes, offset + 4)) << 32);
}

/**
 * 在发送和接收端执行同一套与模型无关的帧头检查。连接和在途事务仍由收件方单独核对。
 * @param message 仅使用消息类型、会话及指令序号。启动失败可先于 Hello 上报。
 * @param length 待发送或头部声明的字节数，发送时尚未窄化为 32 位。
 * @param limit 本次收发阶段允许的消息体上限，不能放宽全局限制。
 */
static void CheckFrameFields(const Message &message, size_t length, uint32_t limit) {
    if (message.kind < Kind::Hello || message.kind > Kind::ExecutorUnload)
        throw std::runtime_error("unknown process TP frame kind");
    const bool validSequence = message.kind == Kind::Hello ? message.sequence == 0 :
                               message.kind == Kind::Error || message.sequence != 0;
    if (!message.session || !validSequence)
        throw std::runtime_error("process TP session/sequence mismatch");
    if (length > kMaxPayload || length > limit)
        throw std::runtime_error("process TP payload exceeds limit");
    if (message.kind == Kind::ExecutorUnload && length)
        throw std::runtime_error("unexpected process TP unload payload");
}

/** 构造统一小端控制头。普通发送和可延后写完的结果共用格式和长度检查。 */
static std::vector<uint8_t> Header(const Message &message) {
    CheckFrameFields(message, message.payload.size(), kMaxPayload);
    std::vector<uint8_t> header;
    header.reserve(kHeaderBytes);
    Put32(header, kMagic);
    Put32(header, kVersion);
    Put32(header, static_cast<uint32_t>(message.kind));
    Put32(header, static_cast<uint32_t>(message.payload.size()));
    Put64(header, message.session);
    Put64(header, message.sequence);
    return header;
}

/**
 * 仅在显式的多卡 Eager 诊断中记录完整发出的指令，供离线核对本卡层序和归约。
 * @param fd 本次实际写入的 Worker 连接。
 * @param message 只记录控制标识、长度和计算区间，不记录提示词、权重、地址或激活。
 * @param context 由通信线程持有的当前组成员快照。
 */
static void TraceDispatch(int fd, const Message &message, const WaitContext &context) {
    const auto worker = std::find_if(context.workers.begin(), context.workers.end(),
                                     [&](const auto &item) { return item.fd == fd; });
    if (worker == context.workers.end()) throw std::logic_error("unknown plan trace target");

    const auto &body = message.payload;
    const char *action = "control";
    uint32_t start = 0, count = 0;
    switch (message.kind) {
        case Kind::BeginCancellable:
        case Kind::BeginQwen3Request:
        case Kind::PrefillQwen3: {
            const size_t offset = message.kind == Kind::PrefillQwen3 ? 8 : 12;
            action = "prefill";
            if (body.size() > offset) {
                start = Get32(body, 0);
                count = uint32_t((body.size() - offset) / 4);
            }
            break;
        }
        case Kind::DecodeQwen3:
            // 兼容指令只下发上一 Token，绝对位置由本卡上下文维护。
            action = "decode";
            count = 1;
            break;
        case Kind::ExecutorCommand:
            if (body.size() >= 8 && Get32(body, 0) == uint32_t(ExecutorOp::ExecuteBatch) && Get32(body, 4)) {
                const auto plans = DecodePlans(body, IsAhead(body));
                if (plans.size() == 1) {
                    action = plans.front().phase == Phase::Prefill ? "prefill" : "decode";
                    start = plans.front().start;
                    count = plans.front().count;
                } else {
                    action = "batch";
                    count = uint32_t(plans.size());
                }
            }
            break;
        case Kind::Initialize: action = "initialize"; break;
        case Kind::ForwardLayer:
        case Kind::ForwardMoeLayer: action = "layer"; break;
        default: break;
    }
    WriteWeightTrace("[worker-plan] coordinator=%d session=%llu rank=%d pid=%d sequence=%llu kind=%u "
                     "action=%s start=%u count=%u bytes=%zu\n",
                     int(getpid()), static_cast<unsigned long long>(message.session), worker->rank, worker->pid,
                     static_cast<unsigned long long>(message.sequence), uint32_t(message.kind), action, start, count,
                     body.size());
}

void Send(int fd, const Message &message, Deadline deadline, const WaitContext *context) {
    auto header = Header(message);
    Transfer(fd, header.data(), header.size(), true, deadline, context);
    // send 不会修改输入；统一传输函数的接收方向需要可写缓冲。
    Transfer(fd, const_cast<uint8_t*>(message.payload.data()), message.payload.size(), true, deadline, context);
    if (context) {
        static thread_local const bool trace = [] {
            const auto *root = std::getenv("WEAVEINFER_WORKER_SUM_TRACE_DIR");
            return root && *root;
        }();
        if (trace) TraceDispatch(fd, message, *context);
    }
}

/**
 * 只解析完整消息头，调用者可在等待正文或分配缓冲区前拒绝非法帧。
 * @param header 单条连接上收齐的六字段消息头。
 * @param limit 当前阶段的消息体上限，单位为字节。
 * @param length 返回通过校验的正文长度。
 * @return 仅填充信封的消息。校验失败时抛错，不消费后续字节。
 */
static Message DecodeHeader(const std::vector<uint8_t> &header, uint32_t limit, uint32_t &length) {
    if (header.size() != kHeaderBytes || Get32(header, 0) != kMagic || Get32(header, 4) != kVersion)
        throw std::runtime_error("process TP protocol magic/version mismatch");
    Message message{static_cast<Kind>(Get32(header, 8)), Get64(header, 16), Get64(header, 24), {}};
    const auto bytes = Get32(header, 12);
    CheckFrameFields(message, bytes, limit);
    length = bytes;
    return message;
}

/** 收到合法消息头后才为正文分配空间，握手阶段同时遵守更小的阶段限制。 */
static Message ParseHeader(const std::vector<uint8_t> &header, uint32_t limit = kMaxPayload) {
    uint32_t length;
    auto message = DecodeHeader(header, limit, length);
    message.payload.resize(length);
    return message;
}

/**
 * 在设备计算边界取出一条已经完整到达的本地控制消息。
 * @param fd Worker 独占读取的流式套接字。窥读不会消费未到齐的帧。
 * @param message 仅成功时写入，完整消息仍经正常帧头解码。
 * @return 暂无完整消息返回 false，连接和协议错误抛出异常。
 */
bool TryReceive(int fd, Message &message) {
    int bytes = 0;
    if (ioctl(fd, FIONREAD, &bytes) < 0) throw std::runtime_error("worker inbox size failed");
    if (bytes < static_cast<int>(kHeaderBytes)) return false;

    std::vector<uint8_t> header(kHeaderBytes);
    const auto n = recv(fd, header.data(), header.size(), MSG_PEEK | MSG_DONTWAIT);
    if (n < 0 && errno != EINTR && errno != EAGAIN && errno != EWOULDBLOCK)
        throw std::runtime_error("worker peek failed");
    if (n != static_cast<ssize_t>(kHeaderBytes)) return false;

    uint32_t length;
    DecodeHeader(header, kMaxPayload, length);
    if (size_t(bytes) < kHeaderBytes + length) return false;

    message = Receive(fd, Deadline::max());
    return true;
}

/** 读取一条新应答。关闭阶段允许进程退出，仍须核对已发送的重试帧。 */
static Message ReceiveCurrent(int fd, Deadline deadline, const WaitContext *context, ControlTail *tail) {
    std::vector<uint8_t> header(kHeaderBytes);
    for (;;) {
        Transfer(fd, header.data(), header.size(), false, deadline, context);
        auto message = ParseHeader(header);
        Transfer(fd, message.payload.data(), message.payload.size(), false, deadline, context);
        // 契约测试只记录两行普通批次的原始帧，不写入提示词、模型路径或输出。
        constexpr size_t mixedBytes = 8 + 2 * (16 + 2 * 8 + 4 * 4); // 操作及行数，每行 UUID、代次、步号和四个字段。
        if (!context && fd == kWorkerFd && message.kind == Kind::ExecutorCommand && message.payload.size() == mixedBytes) {
            static const bool trace = [] {
                const auto *flag = std::getenv("WEAVEINFER_TEST_MIXED_FRAME");
                return flag && std::strcmp(flag, "1") == 0;
            }();
            if (trace && Get32(message.payload, 0) == uint32_t(ExecutorOp::ExecuteBatch) &&
                Get32(message.payload, 4) == 2) {
                constexpr char digits[] = "0123456789abcdef";
                std::string frame;
                for (const auto *part : {&header, &message.payload}) {
                    for (const auto byte : *part) {
                        frame.push_back(digits[byte >> 4]);
                        frame.push_back(digits[byte & 15]);
                    }
                }
                WriteWeightTrace("WORKER_MIXED_FRAME %d %s\n", int(getpid()), frame.c_str());
            }
        }
        if (!tail || !tail->Consume(message)) return message;
    }
}

Message Receive(int fd, Deadline deadline, const WaitContext *context) {
    if (context) {
        for (const auto &worker : context->workers)
            if (worker.fd == fd) return ReceiveCurrent(fd, deadline, context, worker.tail);
    }
    return ReceiveCurrent(fd, deadline, context, nullptr);
}

/**
 * 在事务返回成功前检查已回复的 worker 是否也发生了退出。
 * @param context 当前事务的退出监听集合；必须在进程组锁保护下调用。
 */
void CheckWorkerExits(const WaitContext &context) {
    std::vector<pollfd> items;
    items.reserve(context.workers.size());
    for (const auto &worker : context.workers) {
        items.push_back({worker.pidfd, POLLIN, 0});
    }
    int ready;
    do {
        ready = poll(items.data(), items.size(), 0);
    } while (ready < 0 && errno == EINTR);
    if (ready < 0) {
        throw std::runtime_error(std::string("process TP pidfd poll: ") + strerror(errno));
    }
    for (size_t i = 0; i < items.size(); ++i) {
        if (HasExited(context.workers[i], items[i].revents)) {
            ThrowWorkerExited(context.workers[i], context);
        }
    }
}

std::string ErrorText(const Message &message) {
    return std::string(message.payload.begin(), message.payload.end());
}

void Validate(const Message &message, Kind kind, uint64_t session, uint64_t sequence) {
    if (message.session != session || message.sequence != sequence) {
        throw std::runtime_error("process TP session/sequence mismatch");
    }
    if (message.kind == Kind::Error) {
        throw std::runtime_error("process TP worker: " + ErrorText(message));
    }
    if (message.kind != kind) {
        throw std::runtime_error("unexpected process TP response");
    }
    if ((kind == Kind::Ready || kind == Kind::Pong || kind == Kind::Bye) && !message.payload.empty()) {
        throw std::runtime_error("unexpected process TP response payload");
    }
}

namespace {
/** 连接唯一读者在一次收包期间持有的帧头和分段进度。消息体由调用者保管至收齐或断连。 */
struct PendingFrame {
    std::vector<uint8_t> header = std::vector<uint8_t>(kHeaderBytes); ///< 定长控制头，解析后清空。
    size_t received{}; ///< 当前段累计已读字节数，切换到消息体时归零。

    /** 已消费帧头或进入正文时必须用本对象续读，不可重新从帧头开始。 */
    bool Started() const { return received != 0 || header.empty(); }

    /**
     * 每次至多读取一个头和一段消息体，短读时立即让其他连接继续。
     * @param fd 当前 Worker 连接。
     * @param result 当前帧，读到完整头后才分配消息体。
     * @param limit 当前阶段允许的最大消息体字节数，身份握手仅需容纳身份或错误。
     * @return 收齐一帧时返回真。断连或超长消息中止本次操作。
     */
    bool Read(int fd, Message &result, uint32_t limit = kMaxPayload) {
        for (;;) {
            auto &part = header.empty() ? result.payload : header;
            auto n = recv(fd, part.data() + received, part.size() - received, MSG_DONTWAIT);
            if (n < 0 && (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK)) return false;
            if (n <= 0) throw std::runtime_error(n == 0 ? "process TP worker disconnected" :
                                               std::string("process TP socket: ") + strerror(errno));
            received += size_t(n);
            if (received < part.size()) return false;
            if (header.empty()) return true;
            result = ParseHeader(header, limit);
            header.clear();
            received = 0;
            if (result.payload.empty()) return true;
        }
    }
};

/** 定向查询独占的一帧。外层批次先结束时将半帧交还原查询，不重置读偏移。 */
struct QueryFrame {
    PendingFrame reader; ///< 已收的帧头和正文偏移，迟到副本逐帧核销后重置。
    Message response{};  ///< 当前连接的应答，只有完整帧通过验证后才能交付。
};

/**
 * 单次控制操作的跟踪记录，仅由连接所属的通信线程读写。
 * 每次补发都覆盖当时仍未确认的连接，已确认卡只保留其确认时已发出的序号。
 */
struct ControlAttempts {
    uint64_t &sequence; ///< 进程组指令计数器，每次发包前递增。
    ControlRetryPolicy policy; ///< 仅本操作生效，不能重置总时限。
    std::optional<size_t> target; ///< 定向查询和 EP 独立归还只激活一条连接，其余卡仍监听进程退出。
    std::vector<uint8_t> body; ///< 首次指令号和不可变的原始消息体。
    std::vector<uint64_t> sent; ///< 首发和各次补发的序号，按发送顺序记录。
    Deadline next; ///< 本轮允许补发的最早时刻。机会耗尽取总截止时刻，全组归还已确认但仍等计算时取最大值。

    std::vector<size_t> frozen; ///< 各卡反馈进行中时已发出的序号个数，零表示仍允许补发。

    bool release = true; ///< 仅归还可接收一次进行中反馈，查询须直接给出最终状态。
    std::function<void(size_t)> onRecheck{}; ///< 普通归还首次补发前通知该卡结果未明，不代表已回收。
    std::function<void(size_t)> onDraining{}; ///< 仅普通归还设置，在首发身份核实后通知所属事务。
    const std::vector<uint8_t> *owners{}; ///< 部分初始化回滚期间借用已核实的持有卡位图，首发和重发使用同一范围。
    uint64_t lookup{}; ///< 仅最后一次重试改为只读核实时设置。序号仍来自原事务的预算。
    QueryFrame *partial{}; ///< 仅交错查询转回独立收包时临时借用，接收循环接管后立即清空。

    /** 接受本卡对首发归还的一次进度通知。后续继续监视这张卡的最终回执。 */
    void Progress(size_t rank, const Message &reply, uint64_t session) {
        if (!release || sent.empty() || frozen.at(rank) || reply.payload != body)
            throw std::runtime_error("invalid release progress");
        Validate(reply, Kind::ReleasePending, session, sent.front());
        frozen[rank] = sent.size();
        if (onDraining) onDraining(rank);
    }

    /**
     * 核对本卡实际发送范围，仅对有效的最终控制应答登记在途的重复序号。
     * @param watch 本组连接和会话，补发序号记录保留至对应尾帧到达。
     * @param rank 由本次可读连接确定的卡号。
     * @param cmd 归还或只读查询的原始指令。
     * @param reply 当前连接收到的完整应答。
     * @param expectedRoom 空前缀回滚时，本卡初始化确认的空闲及安全可用页数。其他控制操作传空。
     * @return 归还成功时返回本卡词表大小，查询返回零。归还身份或占用不符时抛出异常。
     */
    uint32_t Confirm(WaitContext &watch, size_t rank, const ExecutorCommand &cmd, const Message &reply,
                     const std::pair<uint32_t, uint32_t> *expectedRoom = nullptr) const {
        const auto count = frozen[rank] ? frozen[rank] : sent.size();
        const auto limit = sent.begin() + count;
        const auto accepted = std::find(sent.begin(), limit, reply.sequence);
        if (accepted == limit) throw std::runtime_error("unmatched control reply sequence");
        const auto worker = uint32_t(watch.workers[rank].rank);
        if (lookup && *accepted == lookup)
            ValidateExecution(reply, watch.session, *accepted, worker, ExecutorCommand{ExecutorOp::QueryState, cmd.key});
        else
            ValidateExecution(reply, watch.session, *accepted, worker, cmd);
        // 未命中的查询交给调用方按原类型处理。归还则逐卡立即验证身份和零占用。
        uint32_t vocab = 0;
        if (release) {
            const auto ack = DecodeReply(cmd, reply.payload, rank);
            if (owners && ack.sharedPages) throw std::runtime_error("unexpected shared pages on rollback");
            if (expectedRoom && (ack.readyPages != expectedRoom->first || ack.safePages != expectedRoom->second))
                throw std::runtime_error("changed partial prefix capacity");
            vocab = ack.vocab;
        }
        if (count == 1) return vocab;
        auto &tail = *watch.workers[rank].tail;
        tail.accepted = reply;
        tail.outstanding.assign(sent.begin(), limit);
        tail.outstanding.erase(tail.outstanding.begin() + (accepted - sent.begin()));
        return vocab;
    }

    /**
     * 首发或补发未确认的操作。查询仅使用指定连接，归还按本轮未确认位图选择。
     * @param watch 当前会话及原连接，查询期间仍监听整组进程退出。
     * @param end 本操作固定截止时刻。
     * @param fds 外层监听位。查询借用已空闲的卡，其外层监听位已经关闭。
     * @param writeBy 交错发送还须遵守外层事务时限，不能借此重置查询计时。
     */
    void SendPending(WaitContext &watch, Deadline end, const std::vector<pollfd> &fds,
                     Deadline writeBy = Deadline::max()) {
        const auto now = Clock::now();
        if (now < next || now >= end) return;
        const auto eligible = [&](size_t i) {
            return release ? fds[i].fd >= 0 && !frozen[i] : target == i;
        };
        size_t rank = 0;
        while (rank < frozen.size() && !eligible(rank)) ++rank;
        if (rank == frozen.size()) {
            next = end;
            return;
        }
        if (sequence == UINT64_MAX) throw std::overflow_error("control retry sequence exhausted");
        // 首发和首次幂等补发均无反馈时，用最后一次机会查模型回收记录。仍受原操作总时限约束。
        // 部分初始化回滚仅有已分配卡参与，继续沿用原回滚凭证检查。
        const bool query = release && !owners && sent.size() >= 2 && sent.size() == policy.retries;
        sent.push_back(++sequence);
        if (query) lookup = sequence;
        watch.sequence = sequence;
        next = sent.size() > policy.retries ? end : std::min(end, now + std::chrono::milliseconds(policy.intervalMs));
        const Message message{Kind::ExecutorCommand, watch.session, sequence, query ? ReleaseQuery(body) : body};
        for (size_t i = 0; i < watch.workers.size(); ++i) {
            if (!eligible(i)) continue;
            if (sent.size() == 2 && onRecheck) onRecheck(i);
            Send(watch.workers[i].fd, message, std::min(end, writeBy), &watch);
        }
    }
};

/** 普通 TP 在计算等待期间发起的一次全组心跳。仅通信线程读写，跨批次返回保留半帧。 */
struct HeartbeatProbe {
    uint64_t sequence;                 ///< 首张卡可探测时分配，其他卡沿用同一序号。
    Deadline deadline;                 ///< 首次发送时确定，批次结束不能延长。
    std::vector<uint8_t> sent;         ///< 每卡成功发送后置一，恢复时仅补发未发送的卡。
    std::vector<uint8_t> confirmed;    ///< 仅本卡完整 Pong 经校验后置一。
    std::vector<PendingFrame> readers; ///< 分别持有应答读取位置，完成批次后转交普通收帧循环。
    std::vector<Message> replies;      ///< 与 readers 按连接一一对应，不与原计算共用。

    HeartbeatProbe(uint64_t id, Deadline end, size_t ranks)
        : sequence(id), deadline(end), sent(ranks), confirmed(ranks), readers(ranks), replies(ranks) {}

    /**
     * 只在本卡上一条操作已确认后发送。发送失败由外层隔离整个会话。
     * @param watch 当前副本控制连接和退出句柄。
     * @param rank 目标连接在本组的下标。
     * @param limit 当前批次或恢复阶段的绝对时限。
     */
    void StartRank(const WaitContext &watch, size_t rank, Deadline limit) {
        if (sent[rank]) return;
        Send(watch.workers[rank].fd, {Kind::Ping, watch.session, sequence, {}}, std::min(limit, deadline), &watch);
        sent[rank] = 1;
    }

    /**
     * 在就绪的连接上推进一次收帧。保留未读完的头和正文，已知补发尾帧不计作心跳。
     * @param worker 本张卡的连接和尾帧核销记录。
     * @param rank 当前应答在本次探测中的下标。
     * @param session 本次启动的会话编号，旧会话的消息必须拒绝。
     */
    void ReadRank(const WorkerWatch &worker, size_t rank, uint64_t session) {
        auto &reply = replies[rank];
        if (!readers[rank].Read(worker.fd, reply)) return;
        if (worker.tail && worker.tail->Consume(reply)) {
            readers[rank] = PendingFrame{};
            return;
        }
        Validate(reply, Kind::Pong, session, sequence);
        confirmed[rank] = 1;
    }
};

using HeartbeatMonitor = std::function<Deadline(std::vector<pollfd> &, bool, Deadline)>;

/**
 * 多卡同一指令按连接就绪顺序读取和校验，输出保持原有 Rank 布局。
 * @param context 当前指令借用的连接、退出监听及可选取消通知。
 * @param deadline 当前截止时间。两帧交错时，通信线程在核实首组应答后切换到第二组时限。
 * @param validate 一帧收齐即传入连接下标和完整应答，检查序号与响应类型，错误不等待慢卡。
 * @param attempts 仅控制操作提供。跨补发保留所有连接的半帧和已确认的结果。
 * @param paired 联合接收时按原指令分发消息。返回真表示本卡已不再需要任何应答。
 * @param limit 握手只接收身份和错误帧，其他事务默认沿用协议上限。
 * @param shutdown 仅关闭时允许已发送完整回执的进程先退出，退出码由回收阶段核验。
 * @param waiting 提前续算窗口在每次监听前复核各连接是否仍需读取，已读半帧仍由原读者持有。
 * @param query 普通批次及整组归还可在本卡操作均确认后接收队首只读查询。传入零事件时选择描述符，非零时处理就绪事件。
 * @param heartbeat 普通批次额外监听已空闲卡的心跳。监听前更新描述符和唤醒时间，返回后只收就绪帧。
 * @param resume 批次先完成时交回同一次心跳的读取进度。已确认的卡不再监听。
 * @param probe 仅多卡窗口的受压连接在首次可读后短暂停读，不影响其他卡或进程退出检测。
 * @return 按 Worker 顺序排列的完整回复，任一失败由调用方隔离进程组。
 */
std::vector<Message> ReceiveGroup(WaitContext &context, const Deadline &deadline,
                                  const std::function<void(size_t, const Message&)> &validate,
                                  ControlAttempts *attempts = nullptr,
                                  const std::function<bool(size_t, Message&)> &paired = nullptr,
                                  uint32_t limit = kMaxPayload, bool shutdown = false,
                                  const std::function<bool(size_t)> &waiting = nullptr,
                                  const QueryMonitor &query = nullptr,
                                  const HeartbeatMonitor &heartbeat = nullptr, HeartbeatProbe *resume = nullptr,
                                  WindowReadProbe *probe = nullptr) {
    const size_t size = context.workers.size();
    auto pending = resume ? std::move(resume->readers) : std::vector<PendingFrame>(size);
    auto messages = resume ? std::move(resume->replies) : std::vector<Message>(size);
    std::vector<pollfd> fds;
    fds.reserve((heartbeat ? 3 : 2) * size + 1);
    for (const auto &w : context.workers) fds.push_back({w.fd, POLLIN, 0});
    // 关闭时先读尽各连接已缓冲的尾帧和 Bye。提前断连仍会报错，不能用进程退出替代回执。
    for (const auto &w : context.workers) fds.push_back({shutdown ? -1 : w.pidfd, POLLIN, 0});
    if (query && (context.cancelFd >= 0 || (waiting && !attempts) || shutdown ||
                  (attempts && (!attempts->release || attempts->target)) || (paired && !attempts)))
        throw std::logic_error("unexpected worker query window");
    if (heartbeat) fds.resize(3 * size, pollfd{-1, POLLIN, 0});
    fds.push_back({context.cancelFd, POLLIN, 0});

    size_t remaining = size;
    if (resume) {
        for (size_t i = 0; i < size; ++i) {
            if (!resume->confirmed[i]) continue;
            fds[i].fd = -1;
            --remaining;
        }
    }
    if (attempts && attempts->target) {
        if (auto *partial = std::exchange(attempts->partial, nullptr)) {
            pending.at(*attempts->target) = std::move(partial->reader);
            messages.at(*attempts->target) = std::move(partial->response);
        }
        remaining = 1;
        for (size_t i = 0; i < size; ++i)
            if (i != *attempts->target) fds[i].fd = -1;
    }
    if (attempts && attempts->owners) {
        if (!attempts->release || attempts->target || attempts->owners->size() != size ||
            waiting || paired || query || heartbeat || resume || shutdown)
            throw std::logic_error("invalid rollback participants");
        // 仍监听全部 pidfd，未取得资源的卡不接收归还，也不等待这些卡的应答。
        for (size_t i = 0; i < size; ++i) {
            if ((*attempts->owners)[i]) continue;
            fds[i].fd = -1;
            --remaining;
        }
        if (!remaining || remaining == size) throw std::logic_error("expected partial rollback");
    }
    if (attempts) attempts->SendPending(context, deadline, fds);
    while (remaining) {
        if (waiting) {
            // 首轮先到的卡暂时停读。续算计划被接受后重新监听，归还期间仍需持续接收未决回执。
            remaining = 0;
            for (size_t i = 0; i < size; ++i) {
                const bool active = waiting(i);
                fds[i].fd = active ? context.workers[i].fd : -1;
                remaining += active;
            }
            if (!remaining) break;
        }
        const auto wake = heartbeat ? heartbeat(fds, false, deadline) : deadline;
        auto queryWake = deadline;
        if (query) fds.back().fd = query(fds, 0, queryWake);
        const auto now = Clock::now();
        if (now >= deadline) throw std::runtime_error("process TP control timeout");
        auto until = std::min(queryWake, attempts ? attempts->next : wake);
        if (probe && probe->rank < size && now < probe->resume) {
            // 仍计入 remaining，下一轮由 waiting 恢复监听。只缩短本次 poll，不改变原始超时。
            fds[probe->rank].fd = -1;
            until = std::min(until, probe->resume);
        }
        const auto ms = std::chrono::ceil<std::chrono::milliseconds>(until - now).count();
        auto ready = poll(fds.data(), fds.size(), int(std::clamp<int64_t>(ms, 0, INT_MAX)));
        if (ready < 0 && errno == EINTR) continue;
        if (ready < 0) throw std::runtime_error(std::string("process TP poll: ") + strerror(errno));
        if (Clock::now() >= deadline) throw std::runtime_error("process TP control timeout");
        if (heartbeat) heartbeat(fds, true, deadline);
        if (query && fds.back().revents) {
            query(fds, fds.back().revents, queryWake);
        } else if (fds.back().revents) {
            if (fds.back().revents & (POLLERR | POLLHUP | POLLNVAL))
                throw std::runtime_error("process TP cancellation channel failed");
            context.onCancel();
            fds.back().fd = context.cancelFd;
        }

        for (size_t i = 0; i < size; ++i) {
            const auto &worker = context.workers[i];
            bool exited = HasExited(worker, fds[size + i].revents);
            if (probe && probe->rank == i && !exited && fds[i].revents == POLLIN && probe->resume == Deadline{}) {
                probe->resume = std::min(deadline, Clock::now() + std::chrono::milliseconds(200));
                continue;
            }
            if (fds[i].revents) {
                bool complete = false;
                try {
                    complete = pending[i].Read(worker.fd, messages[i], limit);
                    if (complete) {
                        if (worker.tail && worker.tail->Consume(messages[i])) {
                            pending[i] = PendingFrame{};
                        } else if (paired) {
                            if (paired(i, messages[i])) {
                                fds[i].fd = -1;
                                --remaining;
                            } else {
                                pending[i] = PendingFrame{};
                            }
                        } else if (attempts && messages[i].kind == Kind::ReleasePending) {
                            attempts->Progress(i, messages[i], context.session);
                            pending[i] = PendingFrame{};
                        } else {
                            validate(i, messages[i]);
                            fds[i].fd = -1;
                            --remaining;
                        }
                    }
                } catch (const ExecutorFailure &) {
                    throw;
                } catch (const GroupControlError &) {
                    throw;
                } catch (const WarmupCapacityError &error) {
                    throw WarmupCapacityError("rank " + std::to_string(worker.rank) + ": " + error.what(), error.slotsOnly, error.contextOnly);
                } catch (const std::exception &error) {
                    // 子进程退出时 socket 可比 pidfd 先就绪，保留真实退出码。
                    if (!complete && !exited && (fds[i].revents & POLLHUP)) {
                        pollfd process{worker.pidfd, POLLIN, 0};
                        if (poll(&process, 1, 10) > 0) exited = HasExited(worker, process.revents);
                    }
                    // 读完头部就会清空 header，正文断在最后一个字节时仍须保留退出身份。
                    // 完整帧的语义错误已经有更精确的诊断，不能用随后退出的状态覆盖。
                    if (exited && !complete) ThrowWorkerExited(worker, context);
                    throw std::runtime_error("rank " + std::to_string(worker.rank) + ": " + error.what());
                }
            }
            if (exited) ThrowWorkerExited(worker, context);
        }
        if (remaining && attempts) attempts->SendPending(context, deadline, fds);
    }
    if (!shutdown) CheckWorkerExits(context);
    return messages;
}
} // namespace

void ReceiveWindowGroup(WaitContext &context, const Deadline &deadline,
                        const std::function<bool(size_t)> &waiting,
                        const std::function<void(size_t, Message &)> &observe, WindowReadProbe *probe) {
    ReceiveGroup(context, deadline, {}, nullptr, [&](size_t rank, Message &message) {
        observe(rank, message);
        return false; // 下轮监听前由窗口按两份指令共同确定仍在途的连接。
    }, kMaxPayload, false, waiting, nullptr, nullptr, nullptr, probe);
}

bool ReceiveDuringRelease(int fd, Message &message, const std::function<bool()> &finish) {
    PendingFrame reader;
    bool completed = false;
    for (;;) {
        if (!completed && finish()) {
            completed = true;
            if (!reader.Started()) return false;
        }

        // 仍有设备事件时定期检查。已确认归还但读入了部分帧时，沿用空闲接收的阻塞语义。
        pollfd item{fd, POLLIN, 0};
        const auto ready = poll(&item, 1, completed ? -1 : 1);
        if (ready < 0 && errno == EINTR) continue;
        if (ready < 0 || (item.revents & (POLLERR | POLLHUP | POLLNVAL)))
            throw std::runtime_error("release monitor disconnected");
        if ((item.revents & POLLIN) && reader.Read(fd, message)) return true;
    }
}

/**
 * 每卡第一次确认归还已收到时发送同一独立批次。批次序号高于所有预留的归还补发序号，
 * 未反馈的卡可继续补发，已经收到批次的卡绝不会再收到较小的指令号。
 * @param watch 同组有序连接和退出监听，通信线程独占。
 * @param sequence 当前指令号，成功后推进到统一的独立批次号。
 * @param timeoutMs 每条指令从首次发送起计算的时限，毫秒。续算、进度反馈和重试均不延长归还时限。
 * @param policy 归还的重试策略，不重放独立批次。
 * @param end 只针对正在退出的请求。
 * @param plans 已扣除原请求占用的独立计算计划。
 * @param window 首项通过整组校验即可通知控制线程。错误向调用者抛出，由进程组隔离。
 * @param graphs 当前实例的共同图，仅供独立计算使用。
 */
void ExchangeReleaseBatch(WaitContext watch, uint64_t &sequence, int timeoutMs, ControlRetryPolicy policy,
                          const ExecutorCommand &end, const std::vector<ExecutorCommand> &plans,
                          ReleaseBatchWindow &window, DecodeGraphs graphs, const QueryMonitor &monitor, uint32_t mtpLimit) {
    const auto size = watch.workers.size();
    if (!size || !watch.session || watch.cancelFd >= 0 || !policy.Valid(timeoutMs) ||
        sequence > UINT64_MAX - policy.retries - 2 || end.op != ExecutorOp::EndRequest ||
        window.published != ReleaseBatchWindow::First::None || !window.batchLast.empty() ||
        std::any_of(plans.begin(), plans.end(), [&](const auto &plan) {
            return plan.key.uuid == end.key.uuid || plan.trace || plan.release;
        })) throw std::invalid_argument("invalid release batch");
    for (const auto &worker : watch.workers)
        if (!worker.tail) throw std::invalid_argument("missing control reply tracker");

    const auto body = EncodeCommand(end);
    DecodeCommand(body);
    Message batch{Kind::ExecutorCommand, watch.session, sequence + policy.retries + 2,
                        EncodeScheduledPlans(plans, graphs)};
    // 预留本次归还的所有补发号及独立批次号。已交付两帧的卡可以先接收更大的查询号，
    // 其余卡仍只在预留区间内重试。结束时不能用批次号覆盖已经使用的查询号。
    auto releaseSequence = sequence;
    sequence = batch.sequence;
    ControlAttempts attempts{releaseSequence, policy, std::nullopt,
                             policy.retries ? WrapControl(releaseSequence + 1, body) : body,
                             {}, Clock::now(), std::vector<size_t>(size)};
    attempts.onRecheck = [&](size_t rank) {
        // 尚未收到该卡首条反馈，独立批次尚未向它下发，首个凭据仍有效。
        window.first->PublishRelease({end.key, rank, 0, RankRelease::Stage::Rechecking});
    };
    attempts.onDraining = [&](size_t rank) {
        // 本卡报告在途或归还后才会下发独立计算，故此时两个操作都尚未收齐整组回执。
        window.first->PublishRelease({end.key, rank, 0, RankRelease::Stage::Draining});
    };
    const auto timeout = std::chrono::milliseconds(timeoutMs);
    auto deadline = attempts.next + timeout;
    Deadline batchDeadline{};
    std::vector<ExecutorCommand> additional;
    std::optional<RankBatchReplies<ExecutorReply>> arrivals(std::in_place, plans, size);
    std::shared_ptr<ReleaseBatchWindow::Step> offered, active;
    bool queryPending = false;
    std::vector<Message> releases(size), results(size);
    size_t released = 0, computed = 0;
    window.batchLast.resize(size);

    // 归还仍在途时，它的截止时间一定更早。末卡确认后仅等待当前批次，不能从确认时重新计时。
    auto startBatch = [&] {
        batchDeadline = Clock::now() + timeout;
        if (released == size) deadline = batchDeadline;
    };

    // 归还先完成时也必须原子取走已经受理的计划。封口后到达的计划保留给普通调度。
    auto takeNext = [&] {
        auto slot = std::move(offered);
        uint32_t changes = 0;
        auto next = slot->Take(changes);
        if (changes) throw std::runtime_error("unexpected release continuation mask");
        if (next.empty()) return;
        ValidatePlans(next);
        CheckMtpPlans(next, mtpLimit);
        if (computed != size || sequence == UINT64_MAX ||
            std::any_of(next.begin(), next.end(), [&](const auto &cmd) {
                return cmd.key.uuid == end.key.uuid || cmd.trace || cmd.release;
            })) throw std::runtime_error("invalid release continuation");

        active = std::move(slot);
        additional = std::move(next);
        batch = {Kind::ExecutorCommand, watch.session, ++sequence, EncodeScheduledPlans(additional, graphs)};
        watch.sequence = sequence;
        computed = 0;
        results.assign(size, Message{});
        arrivals.emplace(additional, size);
        startBatch();
        for (const auto &worker : watch.workers) Send(worker.fd, batch, deadline, &watch);
    };

    // 同一监听位只交接一种事件。已有诊断正在收帧时保留其读者，不重开该连接。
    auto listen = [&](const std::vector<pollfd> &fds, short events, Deadline &endTime) {
        if (offered) {
            if (!events) return offered->SignalFd();
            takeNext();
            return -1;
        }
        if (!monitor) return -1;
        const int fd = monitor(fds, events, endTime);
        if (!events) {
            queryPending = fd >= 0 && std::any_of(watch.workers.begin(), watch.workers.end(),
                                                  [&](const auto &worker) { return fd == worker.fd; });
        }
        return fd;
    };

    ReceiveGroup(watch, deadline, {}, &attempts, [&](size_t rank, Message &message) {
        auto &release = releases[rank];
        auto &result = results[rank];
        const bool sent = attempts.frozen[rank] != 0;
        if (message.sequence == batch.sequence) {
            if (!sent || result.sequence) throw std::runtime_error("unexpected independent batch reply");
            const auto &commands = active ? additional : plans;
            ValidateExecution(message, watch.session, batch.sequence, uint32_t(watch.workers[rank].rank), commands);
            const auto &signal = active ? (active->releaseFirst ? active->done : active->first) :
                (window.published == ReleaseBatchWindow::First::None ? window.first : window.done);
            arrivals->Observe(rank, message, signal.get());
            result = std::move(message);
            window.batchLast[rank] = release.sequence != 0;
            if (++computed == size) {
                auto rows = DecodeGroupPlanReplies(commands, results, size, false, &*arrivals);
                CheckWorkerExits(watch);
                if (released < size && !queryPending) offered = window.OpenNext();
                if (active) {
                    active->replies = std::move(rows);
                    window.latest = active;
                    active->first->Publish();
                    active->done->Publish();
                } else {
                    window.batch = std::move(rows);
                    window.Publish(ReleaseBatchWindow::First::Batch);
                }
            }
        } else if (message.kind == Kind::ReleasePending) {
            attempts.Progress(rank, message, watch.session);
        } else {
            if (release.sequence) throw std::runtime_error("duplicate final release");
            const auto vocab = attempts.Confirm(watch, rank, end, message);
            release = std::move(message);
            if (++released == size) {
                window.released = DecodeGroupControlReply(end, releases, size);
                CheckWorkerExits(watch);
                // 已无可补发的归还。停用原重试唤醒，避免后到的计算继续被归还时限截断。
                attempts.next = Deadline::max();
                if (computed < size && batchDeadline != Deadline{}) deadline = batchDeadline;
                window.Publish(ReleaseBatchWindow::First::Release);
                if (offered) takeNext();
                if (active && computed < size) {
                    active->releaseFirst = true;
                    active->first->Publish();
                }
            } else {
                // 独立批次可能已经完成，不能再向控制线程已取走的首个凭据投递。
                const auto &signal = window.published == ReleaseBatchWindow::First::None ? window.first : window.done;
                signal->PublishRelease({end.key, rank, vocab});
            }
        }

        if (!sent) {
            if (batchDeadline == Deadline{}) startBatch();
            attempts.frozen[rank] = attempts.sent.size();
            Send(watch.workers[rank].fd, batch, deadline, &watch);
        }
        return false; // 监听范围由本卡归还与最新一批的应答共同决定。
    }, kMaxPayload, false, [&](size_t rank) {
        return !releases[rank].sequence || !results[rank].sequence;
    }, listen);
}

std::vector<Message> ExchangeRetryControl(WaitContext watch, uint64_t &sequence, int timeoutMs,
                                          ControlRetryPolicy policy, const std::vector<uint8_t> &body,
                                          std::optional<size_t> target, WorkerReceipt *progress,
                                          const QueryMonitor &monitor) {
    const auto cmd = DecodeCommand(body);
    if (watch.workers.empty() || !watch.session || !policy.Valid(timeoutMs) ||
        !Replayable(cmd.op) || (cmd.op == ExecutorOp::QueryState && (!target || !policy.retries)) ||
        (target && *target >= watch.workers.size()) ||
        sequence >= UINT64_MAX - policy.retries || watch.cancelFd >= 0)
        throw std::invalid_argument("invalid control retry transaction");
    for (const auto &worker : watch.workers)
        if (!worker.tail) throw std::invalid_argument("missing control reply tracker");

    ControlAttempts attempts{sequence, policy, target, policy.retries ? WrapControl(sequence + 1, body) : body,
                             {}, Clock::now(), std::vector<size_t>(watch.workers.size())};
    attempts.release = cmd.op == ExecutorOp::EndRequest;
    if (progress && attempts.release) {
        attempts.onRecheck = [&](size_t rank) {
            progress->PublishRelease({cmd.key, rank, 0, RankRelease::Stage::Rechecking});
        };
        attempts.onDraining = [&](size_t rank) {
            progress->PublishRelease({cmd.key, rank, 0, RankRelease::Stage::Draining});
        };
    }
    const auto end = attempts.next + std::chrono::milliseconds(timeoutMs);
    size_t completed = 0;
    auto replies = ReceiveGroup(watch, end, [&](size_t rank, const Message &reply) {
        const auto vocab = attempts.Confirm(watch, rank, cmd, reply);
        if (!target && progress && ++completed < watch.workers.size())
            progress->PublishRelease({cmd.key, rank, vocab});
    }, &attempts, nullptr, kMaxPayload, false, nullptr, monitor);
    if (!target) return replies;
    std::vector<Message> single;
    single.push_back(std::move(replies[*target]));
    return single;
}

/**
 * 普通 TP 本代首次申请部分成功时，仅向已确认分配的卡归还本代上下文。
 * 收齐初始化回执且逐卡验证后才允许发出归还。未确认的前缀、身份冲突、缺失或损坏的回执均交给组隔离。
 * @param watch 通信线程借用本次初始化的会话与按 Rank 排列的连接。
 * @param sequence 入口为原初始化指令号，归还首发及补发各自递增。
 * @param timeoutMs 本次归还事务的总时限，单位毫秒，收到进行中回执不会延长。
 * @param policy 已配置的归还重试策略，不重发初始化。
 * @param begin 首次申请。发生部分拒绝时，求交结果必须为空，且不能含已提交的计算。
 * @param replies 原始初始化最终回执，按连接编号排列。
 * @return 只有所有持有卡确认本代零占用才返回请求级拒绝，其他异常由调用方隔离进程组。
 */
static BeginRejected RollbackPartialBegin(WaitContext watch, uint64_t &sequence, int timeoutMs,
                                           ControlRetryPolicy policy, const ExecutorCommand &begin,
                                           const std::vector<Message> &replies) {
    const auto world = watch.workers.size();
    if (begin.op != ExecutorOp::BeginRequest || !begin.key.generation || begin.retryPrefix ||
        world < 2 || world > INT_MAX || replies.size() != world ||
        !watch.session || watch.sequence != sequence || !policy.Valid(timeoutMs) ||
        sequence >= UINT64_MAX - policy.retries)
        throw std::runtime_error("invalid partial begin");

    std::vector<uint8_t> owners(world);
    std::vector<std::pair<uint32_t, uint32_t>> rooms(begin.restoreLimit ? world : 0);
    std::string reason;
    uint32_t vocab = 0;
    for (size_t rank = 0; rank < world; ++rank) {
        const auto &reply = replies[rank];
        if (!watch.workers[rank].tail || watch.workers[rank].rank != int(rank))
            throw std::runtime_error("invalid rollback connection");
        if (reply.kind == Kind::ExecutorRejected) {
            const auto refusal = ConfirmBeginRejection(begin, {reply}, watch.session, sequence, 1, uint32_t(rank));
            if (refusal.code != ExecutorCode::RESOURCE_EXHAUSTED)
                throw std::runtime_error("inconsistent process TP replies");
            if (reason.empty()) reason = refusal.what();
            continue;
        }
        ValidateExecution(reply, watch.session, sequence, uint32_t(rank), begin);
        const auto ack = DecodeReply(begin, reply.payload, rank);
        if (vocab && vocab != ack.vocab) throw std::runtime_error("inconsistent rollback vocabulary");
        // 拒绝卡提交全零候选。若任一卡领取了快照或容量证据不全，不能只按空槽撤回。
        if (begin.restoreLimit) {
            if (ack.computed || ack.declinedPrefix || ack.sharedPages || ack.usage.pages || ack.usage.bytes ||
                !ack.readyPages || !ack.safePages)
                throw std::runtime_error("inconsistent partial prefix allocation");
            rooms[rank] = {*ack.readyPages, *ack.safePages};
        }
        vocab = ack.vocab;
        owners[rank] = 1;
    }
    if (!vocab || reason.empty()) throw std::runtime_error("expected mixed begin replies");

    ExecutorCommand end{ExecutorOp::EndRequest, begin.key};
    end.reason = FinishReason::ERROR;
    const auto body = EncodeCommand(end);
    ControlAttempts attempts{sequence, policy, std::nullopt, policy.retries ? WrapControl(sequence + 1, body) : body,
                             {}, Clock::now(), std::vector<size_t>(world)};
    attempts.owners = &owners;
    const auto deadline = attempts.next + std::chrono::milliseconds(timeoutMs);
    ReceiveGroup(watch, deadline, [&](size_t rank, const Message &reply) {
        const auto *room = begin.restoreLimit ? &rooms.at(rank) : nullptr;
        if (!owners[rank] || attempts.Confirm(watch, rank, end, reply, room) != vocab)
            throw std::runtime_error("inconsistent rollback receipt");
    }, &attempts);
    return BeginRejected(begin.key, ExecutorCode::RESOURCE_EXHAUSTED, reason, world, ResourceUsage{},
                         std::move(owners));
}

/**
 * 先发送全组初始化指令，再按本卡成功回执的到达顺序发送批次。两帧在每条连接中严格有序。
 * 只有从零重算才可包含重新分配的请求。所有卡收到相同的批次，后续集合通信自然遵循既有依赖。
 * @param watch 通信线程借用的同组连接和退出监听，本次调用不会转移句柄。
 * @param sequence 上一次下发的指令号。本次独占后续两个序号，错误时不得复用。
 * @param timeout 每条指令的时限。第二条从第一张卡开始接收该指令时计时。
 * @param begin 需要重新准入的请求。
 * @param plans 已就绪的独立请求和可选的重算首块，只允许非诊断批次。
 * @param graphs 全组确认的共同图。含重算首块的批次执行普通前向。
 * @param progress 与本次恢复绑定的交接凭据。早到卡进度不得替代共同前缀确认。
 * @return 两份完整的逐卡核对结果。任一卡失败都由调用方隔离，不能只补发给部分卡。
 */
RestoreBatchReply ExchangeRestoreBatch(WaitContext watch, uint64_t &sequence, std::chrono::milliseconds timeout,
                                       const ExecutorCommand &begin, const std::vector<ExecutorCommand> &plans,
                                       DecodeGraphs graphs, WorkerReceipt *progress) {
    // 停止条件随本代重新下发，与初始化是否依赖已缓存的前缀无关。
    if (watch.workers.size() < 2 || sequence > UINT64_MAX - 2 || begin.op != ExecutorOp::BeginRequest ||
        begin.key.generation < 2 || begin.retryPrefix ||
        std::any_of(plans.begin(), plans.end(), [&](const auto &cmd) {
            return cmd.trace || (cmd.key.uuid == begin.key.uuid && !IsRecomputeStart(begin, cmd));
        })) throw std::invalid_argument("invalid independent restore batch");

    // 两次编码均须在首次发送之前完成，不能让计划错误留下半次事务。
    Message init{Kind::ExecutorCommand, watch.session, sequence + 1, EncodeCommand(begin)};
    Message batch{Kind::ExecutorCommand, watch.session, sequence + 2, EncodeScheduledPlans(plans, graphs)};
    sequence = batch.sequence;
    watch.sequence = init.sequence;
    const auto initDeadline = Clock::now() + timeout;
    for (const auto &worker : watch.workers) Send(worker.fd, init, initDeadline, &watch);

    const auto world = watch.workers.size();
    auto deadline = initDeadline;
    auto batchDeadline = Deadline::max();
    std::vector<Message> initialized(world), completed(world);
    ExecutorReply result;
    RankBatchReplies<ExecutorReply> arrivals(plans, world);
    size_t confirmed = 0;
    ReceiveGroup(watch, deadline, {}, nullptr, [&](size_t rank, Message &message) {
        const auto &worker = watch.workers[rank];
        if (!initialized[rank].sequence) {
            ValidateExecution(message, watch.session, init.sequence, uint32_t(worker.rank), begin);
            DecodeReply(begin, message.payload, rank);
            initialized[rank] = std::move(message);
            if (batchDeadline == Deadline::max()) batchDeadline = Clock::now() + timeout;
            Send(worker.fd, batch, batchDeadline, &watch);
            if (++confirmed == world) {
                // 共同恢复位置冲突须立即隔离，不能被尚未返回的计算超时掩盖。
                result = DecodeGroupControlReply(begin, initialized, world, true);
                watch.sequence = batch.sequence;
                deadline = batchDeadline;
            }
            return false;
        }

        // 本卡初始化完成并发出独立批次后即可接收计算进度，不占用其他卡的恢复凭据。
        ValidateExecution(message, watch.session, batch.sequence, uint32_t(worker.rank), plans);
        arrivals.Observe(rank, message, progress);
        completed[rank] = std::move(message);
        return true;
    });
    auto replies = DecodeGroupPlanReplies(plans, completed, world, false, &arrivals);
    const bool retried = result.declinedPrefix != 0;
    // 先收完已经发出的独立批次。即使需要多次撤销恢复，也不得重放其中任何一行。
    auto restored = CompletePrefixRestore(begin, std::move(result), [&](const ExecutorCommand &next) {
        if (sequence == UINT64_MAX || Clock::now() >= initDeadline)
            throw std::runtime_error("prefix recovery expired");
        watch.sequence = ++sequence;
        Message retry{Kind::ExecutorCommand, watch.session, sequence, EncodeCommand(next)};
        for (const auto &worker : watch.workers) Send(worker.fd, retry, initDeadline, &watch);
        auto received = ReceiveGroup(watch, initDeadline, [&](size_t rank, const Message &message) {
            ValidateExecution(message, watch.session, retry.sequence, uint32_t(watch.workers[rank].rank), next);
        });
        return DecodeGroupControlReply(next, received, watch.workers.size(), true);
    });
    return {std::move(restored), std::move(replies), retried};
}

bool TestReplyPressure() {
    static const bool enabled = [] {
        const auto *trace = std::getenv("WEAVEINFER_GENERATION_PROGRESS_TRACE");
        const auto *probe = std::getenv("WEAVEINFER_TEST_REPLY_PRESSURE");
        return trace && probe && std::strcmp(trace, "1") == 0 && std::strcmp(probe, "1") == 0;
    }();
    return enabled;
}

/**
 * 仅允许显式进度诊断和写端受阻测试共同指定一条连接。普通会话不延迟任何读写。
 * @param world 本次会话固定的 Worker 数，单卡保留原压力测试入口。
 * @return 有效组内编号，未启用时返回 world。非法编号拒绝执行测试。
 */
size_t ReplyPressureRank(size_t world) {
    if (!TestReplyPressure()) return world;
    const auto *target = std::getenv("WEAVEINFER_TEST_REPLY_RANK");
    if (!target) return world == 1 ? 0 : world;
    for (size_t i = 0; i < world; ++i)
        if (std::to_string(i) == target) return i;
    throw std::invalid_argument("invalid reply pressure rank");
}

/**
 * 仅在续算已发出的压力测试中等待首字节并暂缓读取，避免小帧被立即排空。
 * @param fd 正式 Worker 套接字，不读写或替换任何帧。
 * @param deadline 原始首轮时限。等首字节至多一秒，暂缓读取至多 200 毫秒，
 *                 给慢卡留出一次完整续算的时间，不能延长原始时限。
 */
void HoldReplyReader(int fd, Deadline deadline) {
    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - Clock::now()).count();
    if (ms <= 0) return;
    pollfd item{fd, POLLIN, 0};
    if (poll(&item, 1, int(std::min<int64_t>(ms, 1000))) == 1 && item.revents == POLLIN)
        std::this_thread::sleep_until(std::min(deadline, Clock::now() + std::chrono::milliseconds(200)));
}

/**
 * 提交一帧本卡计算结果，快路径一次写完头和消息体。禁止覆盖尚在回传的前序结果。
 * @param connection 当前 Worker 的流式控制连接，生命周期长于本次发送。
 * @param reply 仅接受公共执行应答，调用后原消息可立即销毁。
 * @param until 单调时钟下的绝对写入时限，超时沿用 Worker 会话隔离。
 * @param pressureProbe 仅限独立测试会话。缩小本连接发送缓冲并逐字节写入原帧直到受阻。
 * @return 只有 send 实际返回 EAGAIN 或 EWOULDBLOCK 时返回真。剩余数据仍由 Pending 判断。
 */
bool PendingReply::Start(int connection, const Message &reply, Deadline until, bool pressureProbe) {
    if (Pending() || connection < 0 || reply.kind != Kind::ExecutorReply || reply.payload.empty())
        throw std::logic_error("invalid pending worker reply");
    auto frame = Header(reply);
    frame.insert(frame.end(), reply.payload.begin(), reply.payload.end());
    bytes = std::move(frame);
    sent = 0;
    fd = connection;
    deadline = until;
    if (!pressureProbe) return !Progress();

    const int limit = 4096;
    if (setsockopt(fd, SOL_SOCKET, SO_SNDBUF, &limit, sizeof(limit)) != 0)
        throw std::runtime_error("cannot constrain worker reply buffer");
    while (Pending()) {
        if (!Progress(true)) return true;
    }
    return false;
}

bool PendingReply::Progress(bool fragment) {
    ssize_t n;
    do {
        if (Clock::now() >= deadline) throw std::runtime_error("process TP control timeout");
        n = send(fd, bytes.data() + sent, fragment ? 1 : bytes.size() - sent, MSG_NOSIGNAL | MSG_DONTWAIT);
    } while (n < 0 && errno == EINTR);
    if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) return false;
    if (n <= 0) throw std::runtime_error("process TP worker reply failed");
    sent += size_t(n);
    if (sent == bytes.size()) bytes.clear();
    return true;
}

void PendingReply::Drain() {
    if (!Pending()) return;
    Transfer(fd, bytes.data() + sent, bytes.size() - sent, true, deadline, nullptr);
    bytes.clear();
}

/**
 * 写端暂不可用时同时等待反向计划。一旦读入半帧，即使原回执已写完也要收齐同一帧。
 * @param incoming 成功接收时交付的下一条控制消息，调用者负责核对会话及指令序号。
 * @return 已收到下一帧时为真。仅排空原应答时为假。超时、关闭和帧损坏均抛异常。
 */
bool PendingReply::ReceiveOrDrain(Message &incoming) {
    PendingFrame reader;
    while (Pending() || reader.Started()) {
        const auto now = Clock::now();
        if (now >= deadline) throw std::runtime_error("process TP control timeout");
        const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count();
        pollfd item{fd, short(POLLIN | (Pending() ? POLLOUT : 0)), 0};
        const int ready = poll(&item, 1, int(std::clamp<int64_t>(ms, 1, INT_MAX)));
        if (ready < 0 && errno == EINTR) continue;
        if (ready < 0 || (item.revents & (POLLERR | POLLHUP | POLLNVAL)))
            throw std::runtime_error("process TP reply channel failed");
        if ((item.revents & POLLIN) && reader.Read(fd, incoming)) return true;
        if (item.revents & POLLOUT) Progress();
    }
    return false;
}
} // namespace protocol

using namespace protocol;

/** 单副本的 Worker 通信与生命周期。运行期间仅通信线程使用连接、序号和子进程句柄。 */
struct ProcessGroup::Impl {
    /** 创建后归本组所有，直到通信结束并确认子进程已退出。 */
    struct Child {
        ProcessWorkerInfo info; ///< 创建时记下进程身份，握手成功后补齐设备信息。
        int fd = -1;            ///< 非阻塞控制连接，强制清理时先关闭。
        int pidfd = -1;         ///< Linux 进程句柄，回收前用于监听退出和发送信号。
        bool reaped = false;    ///< 确认退出或已由外部回收后置位，禁止再次发信号。
        std::optional<int> exitStatus{}; ///< waitpid 取得的原始状态，外部回收时不可用。
        std::optional<int> signalError{}; ///< 强制终止时记录 pidfd 发信结果，不作为进程已退出的证明。
        bool timedOut = false;  ///< 首次强制回收超时时仍未退出，后续回收保留该记录。
        ControlTail tail{};     ///< 仅本连接在途重试对应的历史应答，重启后重新创建。
    };

    /** 执行逐卡协议，通信线程独占，显式分组和调度器自动分发共用。 */
    std::vector<std::vector<ExecutorReply>> ExpertRound(
        const std::vector<std::vector<ExecutorCommand>> &plans, uint32_t width);

    // Start/Stop 持有 lifecycle，通信线程不获取它。交接锁不跨越通信、回收或 future 等待。
    std::mutex lifecycle;                    ///< 保护创建、加入线程及跨会话复用。
    mutable std::mutex mailbox;              ///< 仅保护待办队列、停止标志和对外快照。
    /** 通信线程独占的单卡只读查询。提交时复制目标及消息体，提前发送后随原任务保留半帧。 */
    struct WorkerQuery {
        size_t rank{};                  ///< 当前副本的连接下标，初始化以后不变。
        std::vector<uint8_t> payload;   ///< 原查询编码，只有实际下发时才分配指令号。
        Deadline deadline{};            ///< 发送时固定，无论批次先后均不得重置。
        std::optional<ControlAttempts> attempts; ///< 首发前建立。借用通信线程的序号计数器，交接后沿用已发送序号。
        QueryFrame frame;               ///< 独占本卡收包位置，批次和查询分别推进。
        bool complete{};                ///< 收齐一帧时置位，仍须核对会话、序号和查询目标。
    };

    /** 信箱交给本副本通信线程的一次工作，停止时仍通过原凭据结束等候。 */
    struct Task {
        std::function<void(bool)> run;       ///< 仅调用一次，传假通知未执行或已失去连接。
        std::shared_ptr<WorkerQuery> query;  ///< 只有单卡查询才附带，完成前由任务和结果处理函数共同持有。
        bool ping{};                        ///< 仅显式心跳置位，允许在队首提前发送到已确认的卡。
    };
    using Queue = std::deque<Task>;
    Task activeQuery;                         ///< 已出队的提前查询，批次先完成时在下一次出队前续读。
    Deadline heartbeat{};                    ///< 通信线程下一次自动探测时刻，启动时重设。
    std::optional<HeartbeatProbe> probe;      ///< 仅通信线程持有，整组确认或故障清理后销毁。
    Task activePing;                          ///< 显式心跳已从队首取出时保存其完成凭据，自动心跳为空。
    Queue pending;                            ///< 按提交顺序出队，false 仅通知未发送任务终止。
    bool closing = true;                     ///< 启动成功后清除，关闭或故障时停止收件。
    ProcessGroupState visibleState = ProcessGroupState::Stopped; ///< 已公布的生命周期状态。
    std::string visibleError;                ///< 最近一次故障或退出诊断，重新启动时清空。
    std::vector<ProcessWorkerInfo> visibleWorkers; ///< 已公布的进程身份，不含文件描述符。
    std::vector<WorkerStopInfo> visibleStops; ///< 强制回收结束或超时后整体发布，下一次启动清空。
    std::shared_ptr<WorkerReceipt> failureWatch; ///< 交接锁内登记，发布故障时取走，正常停止时丢弃。
    bool reapTimedOut = false;                ///< 仅通信线程和加入线程后的生命周期所有者写，下一次显式启动时清除。
    bool rebuilding = false;                 ///< 仅 StopForRebuild 交接的自动启动须复核上次成功建组的设备。
    bool checkingDevices = false;            ///< 在生命周期锁内借用子进程表检查设备，不向服务发布这些临时进程。
    std::string unsafeReason;                ///< 缺少退出凭据或设备检查失败时禁止自动重试，普通停止时清除。
    std::vector<std::pair<uint64_t, uint64_t>> deviceIds; ///< 按 Rank 保留首次成功握手的 16 字节 CUDA UUID，重建期间只读。
    int wakeFd = -1;                         ///< 当前会话的 eventfd，线程退出后才可关闭。
    std::thread io;                          ///< 本副本唯一的控制连接读写线程，兼管心跳和退出监听。
    inline static thread_local Impl *owner = nullptr; ///< 回调期间防止同步等待本线程自己的任务。

    ProcessGroupOptions options;             ///< 启动时复制，整个会话内不变。
    /// 仅通信线程持有。初始化成功后绑定 UUID 到本卡和资源代次，归还确认前禁止重新分配。
    std::map<RequestId, std::pair<size_t, uint64_t>> expertOwners;
    size_t expertCursor{}; ///< 仅通信线程在自动准入成功时前移，下次加载从首卡开始。
    uint32_t expertVocab{}; ///< 仅通信线程在 EP 整组加载确认后设置，卸载或重新启动时归零。
    SamplingCapability sampling; ///< 通信线程在模型加载确认后更新，卸载及重启时清空。
    uint32_t mtpLimit{}; ///< 仅通信线程维护当前模型的共同候选上限。未加载或已卸载时为零。
    DecodeGraphs graphs;                     ///< 仅通信线程在模型加载确认后发布。跨控制事务不复用失效规格。
    ProcessGroupState state = ProcessGroupState::Stopped; ///< 通信线程内部状态，退出后由 Stop 接管。
    std::string error;                       ///< 隔离时公布首个原因，回收超时则在最终快照追加诊断。
    std::vector<Child> children;              ///< 按 Rank 排列，回收未确认时保留所有权。
    uint64_t session = 0;                    ///< 每次启动生成非零会话号，整组共用。
    uint64_t sequence = 0;                   ///< 仅在实际下发事务前递增，重启清零。
    bool moeStateReplies{}; ///< 当前加载的所有 EP 卡均支持随轮返回状态时启用，卸载或组重建后清零。
    uint32_t moeSamplingVocab = 0; ///< 联合 EP 全组加载核对后的完整词表宽度，卸载或组重建后清零。
    bool moeModel = false;                   ///< 成功加载 MoE 后置位，卸载或重新启动时清除。

    ~Impl() {
        if (wakeFd >= 0) close(wakeFd);
        for (auto &child : children) {
            if (child.fd >= 0) close(child.fd);
            if (child.pidfd >= 0) close(child.pidfd);
        }
    }

    /** 在交接锁内唤醒 poll。计数饱和时已有可读事件，仍可安全合并通知。 */
    void Wake() const {
        const uint64_t one = 1;
        ssize_t n;
        do {
            n = write(wakeFd, &one, sizeof(one));
        } while (n < 0 && errno == EINTR);
        if (n != sizeof(one) && !(n < 0 && errno == EAGAIN))
            throw std::runtime_error("cannot wake process TP communication thread");
    }

    /**
     * 提交一个完整事务。调用者等待自己的结果，异常沿同一个 future 返回。
     * @param run 只有通信线程出队后才可读写本组连接。异步接口按值保存输入。
     * @param receipt 服务路径可附带本次事务的通知凭据，先完成 future 再唤醒调度器。
     * @param initial 双帧窗口在未发送或首帧异常时也要唤醒首轮等待者。
     * @param query 只读目标及消息体，非空时可在普通批次等待其他卡时提前收发。
     * @param ping 仅全组心跳允许提前向已完成批次的卡发出同序号探测。
     * @return 未发送的事务在停止或故障时也会收到异常，不能跨会话重放。
     */
    template<class Run>
    auto Submit(Run run, std::shared_ptr<WorkerReceipt> receipt = nullptr,
                std::shared_ptr<WorkerReceipt> initial = nullptr, std::shared_ptr<WorkerQuery> query = nullptr,
                bool ping = false) {
        if (owner == this) throw std::logic_error("recursive process TP communication");
        using Result = std::invoke_result_t<Run &>;
        auto task = std::make_shared<std::packaged_task<Result(bool)>>(
            [run = std::move(run), query, ping, this](bool send) mutable -> Result {
                if (!send && ping && owner == this && probe)
                    throw std::runtime_error(error);
                // 只有首发序号已登记的查询才可能在等待应答时失去连接。
                if (!send && query && query->attempts && !query->attempts->sent.empty())
                    throw std::runtime_error("process TP group failed during worker query");
                if (!send) throw std::runtime_error("process TP group closed before dispatch");
                return run();
            });
        auto reply = task->get_future();
        {
            std::lock_guard<std::mutex> lock(mailbox);
            if (closing || visibleState != ProcessGroupState::Ready)
                throw std::runtime_error("process TP group not ready: " + visibleError);
            // 空队列转为非空时只通知一次。读端取任务也要经过同一把锁。
            if (pending.empty()) Wake();
            pending.push_back({[task, receipt = std::move(receipt), initial = std::move(initial)](bool send) {
                (*task)(send);
                if (initial) initial->Publish();
                if (receipt) receipt->Publish();
            }, std::move(query), ping});
        }
        return reply;
    }

    /**
     * 拒绝后续提交，取走尚未交给通信线程的任务。已出队事务沿用原截止时间。
     * @param stopping 主动停止时唤醒空闲线程，故障时由通信线程自行完成清理。
     * @return 由调用方在锁外通知的未发送任务，故障时先发布回收结果再通知。
     */
    Queue CloseQueue(bool stopping) {
        Queue abandoned;
        std::shared_ptr<WorkerReceipt> notify;
        {
            std::lock_guard<std::mutex> lock(mailbox);
            if (!stopping) {
                // 关闭提交与对外标记故障在同一临界区。保持已发布的进程身份直至完成回收。
                visibleError = error;
                visibleState = ProcessGroupState::Failed;
                notify.swap(failureWatch);
            } else if (!closing) {
                Wake();
                visibleState = ProcessGroupState::Stopping;
            }
            closing = true;
            abandoned.swap(pending);
        }
        // 服务端可立即暂停接单。不能在持有 mailbox 时再获取调度锁。
        if (notify) notify->Publish();
        return abandoned;
    }

    /** 一次发布进程状态、错误和仍由本组持有的进程身份。正常指令无需复制快照。 */
    void Publish() {
        std::vector<ProcessWorkerInfo> workers;
        for (const auto &child : children) workers.push_back(child.info);

        std::shared_ptr<WorkerReceipt> notify;
        {
            std::lock_guard<std::mutex> lock(mailbox);
            visibleWorkers.swap(workers);
            if (state == ProcessGroupState::Starting) visibleStops.clear();
            visibleError = error;
            visibleState = state;
            closing = state != ProcessGroupState::Ready;
            if (state == ProcessGroupState::Failed) notify.swap(failureWatch);
            if (state == ProcessGroupState::Stopped) failureWatch.reset();
        }
        // 凭据使用调度器的交接锁，不能在本组收件锁内通知。通知本身不代表回收成功。
        if (notify) notify->Publish();
    }

    /**
     * 回收已退出的自有子进程，避免向已复用的 PID 发送信号。
     * @param child 本组通过 posix_spawn 创建的子进程。
     * @return true 表示已退出或已由外部 SIGCHLD 处理器回收。
     */
    bool Reap(Child &child) {
        if (child.reaped) {
            return true;
        }
        if (child.pidfd >= 0) {
            pollfd item{child.pidfd, POLLIN, 0};
            if (poll(&item, 1, 0) <= 0 || !(item.revents & (POLLIN | POLLHUP))) {
                return false;
            }
        }
        int status = 0;
        pid_t result = waitpid(child.info.pid, &status, WNOHANG);
        if (result == child.info.pid || (result < 0 && errno == ECHILD)) {
            child.reaped = true;
            if (result == child.info.pid) child.exitStatus = status;
        }
        return child.reaped;
    }

    /**
     * 在清空进程句柄前保留当前会话的逐卡退出证据。回收超时后重试只刷新本次会话。
     * 只在强制回收路径调用，交接锁不覆盖信号发送和 waitpid。
     */
    void PublishStops() {
        std::vector<WorkerStopInfo> stops;
        stops.reserve(children.size());
        for (auto &child : children) {
            child.timedOut |= !child.reaped;
            stops.push_back({session, child.info.rank, child.info.device, child.info.pid, child.signalError,
                             child.reaped, child.exitStatus, child.timedOut});
        }
        std::lock_guard<std::mutex> lock(mailbox);
        visibleStops.swap(stops);
    }

    /**
     * 有界等待进程退出，失败时保留未回收 PID，禁止丢失所有权后重启。
     * @param force true 先终止尚未回收的 worker。
     * @return 全部退出并回收返回 true；到期仍未退出返回 false。
     */
    bool ReapAll(bool force) {
        if (force) {
            for (auto &child : children) {
                if (child.fd >= 0) {
                    close(child.fd);
                    child.fd = -1;
                }
                if (!Reap(child) && child.pidfd >= 0 && (!child.signalError || *child.signalError != 0)) {
                    long result;
                    do {
                        result = syscall(SYS_pidfd_send_signal, child.pidfd, SIGKILL, nullptr, 0);
                    } while (result < 0 && errno == EINTR);
                    child.signalError = result == 0 ? 0 : errno;
                }
            }
        }
        auto deadline = Clock::now() + std::chrono::milliseconds(options.shutdownTimeoutMs);
        do {
            bool complete = true;
            for (auto &child : children) {
                complete = Reap(child) && complete;
            }
            if (complete) {
                if (force && !checkingDevices) PublishStops();
                for (auto &child : children) {
                    // pidfd 可读且 waitpid 返回 ECHILD 只说明无需再次回收，缺少本组的退出状态。
                    if (!child.exitStatus && unsafeReason.empty())
                        unsafeReason = "missing worker exit status at rank " + std::to_string(child.info.rank);
                    if (!force && child.exitStatus.value_or(0) != 0 && error.empty()) {
                        error = "rank " + std::to_string(child.info.rank) + " exited abnormally after shutdown";
                    }
                    if (child.fd >= 0) {
                        close(child.fd);
                    }
                    if (child.pidfd >= 0) {
                        close(child.pidfd);
                    }
                }
                children.clear();
                return true;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        } while (Clock::now() < deadline);
        if (force) {
            reapTimedOut = true;
            if (!checkingDevices) PublishStops();
        }
        return false;
    }

    /**
     * 隔离故障会话，未发送的任务不再使用旧连接。
     * @param reason 原始事务或监控错误，回收失败时追加诊断。
     */
    void Fail(const std::string &reason) {
        state = ProcessGroupState::Failed;
        error = reason;
        auto abandoned = CloseQueue(false);
        if (!ReapAll(true)) error += "; worker reap timeout";
        Publish();
        if (activeQuery.run) std::exchange(activeQuery, Task{}).run(false);
        if (activePing.run) std::exchange(activePing, Task{}).run(false);
        probe.reset();
        for (auto &task : abandoned) task.run(false);
    }

    /**
     * 在通信线程中为本次事务借用全组退出句柄，清理前必须结束使用。
     * @return 包含 rank、socket、pidfd 及当前消息标识的上下文，不拥有句柄。
     */
    WaitContext WatchWorkers() {
        WaitContext context;
        context.session = session;
        context.sequence = sequence;
        context.workers.reserve(children.size());
        for (auto &child : children) {
            context.workers.push_back({child.info.rank, child.fd, child.pidfd, child.info.pid, &child.tail});
        }
        return context;
    }

    /** 清除当前会话的信箱唤醒计数。只有通信线程读取，队列内容仍由交接锁保护。 */
    void DrainWake() {
        uint64_t count;
        ssize_t n;
        do {
            n = read(wakeFd, &count, sizeof(count));
        } while (n < 0 && errno == EINTR);
        if (n != sizeof(count)) throw std::runtime_error("invalid process TP wake event");
    }

    /**
     * 在通信线程中建立定向查询事务。交错和独立收包共用同一首发身份与重试预算。
     * @param q 已核对目标卡的只读查询，任何重试均不可重建此事务。
     */
    void StartQuery(WorkerQuery &q) {
        const auto policy = options.queryRetry;
        if (q.attempts || sequence >= UINT64_MAX - policy.retries)
            throw std::overflow_error("worker query sequence exhausted");
        const auto start = Clock::now();
        q.deadline = start + std::chrono::milliseconds(options.operationTimeoutMs);
        q.attempts.emplace(ControlAttempts{sequence, policy, q.rank,
            policy.retries ? WrapControl(sequence + 1, q.payload) : std::move(q.payload),
            {}, start, std::vector<size_t>(children.size()), false});
    }

    /**
     * 只在队首查询的目标已交付本轮回执时借用该连接，不越过其他控制操作。
     * 批次和查询各用自己的指令号及截止时间，任一半帧仅由原读者继续读取。
     * @param fds 前段为原批次的逐卡监听位，负值代表该卡已完成校验。
     * @param events 零表示选择监听目标，非零表示上次指定的描述符已就绪。
     * @param wake 传入本轮原操作时限，仅为下一次补发提前唤醒本次监听。
     * @param inspect 信箱为空时只监听唤醒事件，避免逐段收包时反复获取交接锁。
     * @return 下次应监听的描述符，负值表示本次不监听。通信故障交给原批次隔离。
     */
    int MonitorQuery(const std::vector<pollfd> &fds, short events, Deadline &wake, bool &inspect) {
        if (events) {
            if (!activeQuery.run) {
                DrainWake();
                inspect = true;
                return -1;
            }
            auto &q = *activeQuery.query;
            auto &child = children[q.rank];
            try {
                if (Clock::now() >= q.deadline) throw std::runtime_error("worker query timeout");
                if (!q.frame.reader.Read(child.fd, q.frame.response)) return -1;
                if (child.tail.Consume(q.frame.response)) {
                    q.frame = QueryFrame{};
                    return -1;
                }
            } catch (const std::exception &err) {
                CheckWorkerExits(WatchWorkers());
                throw std::runtime_error("query rank " + std::to_string(q.rank) + ": " + err.what());
            }

            q.complete = true;
            std::exchange(activeQuery, Task{}).run(true);
            if (state != ProcessGroupState::Ready) throw std::runtime_error(error);
            return -1;
        }

        if (!activeQuery.run) {
            if (!inspect) return wakeFd;
            std::lock_guard<std::mutex> lock(mailbox);
            if (closing) return -1;
            if (pending.empty()) {
                inspect = false;
                return wakeFd;
            }
            // 心跳可能恰好在本轮探测检查之后入队，保留这次信箱通知。
            if (pending.front().ping) return wakeFd;
            const auto &candidate = pending.front().query;
            if (!candidate || candidate->rank >= children.size() || fds[candidate->rank].fd >= 0) return -1;
            activeQuery = std::move(pending.front());
            pending.pop_front();
        }

        auto &q = *activeQuery.query;
        if (!q.attempts) StartQuery(q);
        if (fds.at(q.rank).fd >= 0) throw std::logic_error("worker query lost exclusive reader");
        if (Clock::now() >= q.attempts->next) {
            if (Clock::now() >= q.deadline) throw std::runtime_error("worker query timeout");
            auto watch = WatchWorkers();
            q.attempts->SendPending(watch, q.deadline, fds, wake);
        }
        wake = std::min(wake, q.attempts->next);
        return children[q.rank].fd;
    }

    /**
     * 仅在本卡完成普通批次后允许心跳提前使用本卡连接。一个批次最多交错一次全组探测。
     * 已经出队的定向查询先读完。显式探测只取队首，自动探测仍按既有周期触发。
     * @param watch 当前批次借用的连接、会话和退出句柄。
     * @param fds 前两组为计算及退出，第三组专供心跳，尾项保留给信箱或单卡查询。
     * @param ready 监听后为真，只消费就绪帧。监听前为假，向新空闲的卡发送。
     * @param end 原批次时限，探测不可延长原批次。
     * @return 下一个唤醒时刻，包括没有新应答时到期的自动探测。
     */
    Deadline MonitorHeartbeat(const WaitContext &watch, std::vector<pollfd> &fds, bool ready, Deadline end) {
        const auto n = children.size();
        if (activeQuery.run) return end;
        if (!probe) {
            if (ready || std::none_of(fds.begin(), fds.begin() + n, [](const auto &p) { return p.fd < 0; }))
                return end;
            {
                std::lock_guard<std::mutex> lock(mailbox);
                if (closing) return end;
                if (!pending.empty() && pending.front().ping) {
                    activePing = std::move(pending.front());
                    pending.pop_front();
                } else if (Clock::now() < heartbeat) return std::min(end, heartbeat);
            }
            if (sequence == UINT64_MAX) throw std::overflow_error("worker heartbeat sequence exhausted");
            probe.emplace(++sequence, Clock::now() + std::chrono::milliseconds(options.operationTimeoutMs), n);
        }

        if (Clock::now() >= probe->deadline) throw std::runtime_error("worker heartbeat timeout");
        for (size_t i = 0; i < n; ++i) {
            auto &slot = fds[2 * n + i];
            if (!ready) {
                if (fds[i].fd < 0) probe->StartRank(watch, i, end);
                slot.fd = probe->sent[i] && !probe->confirmed[i] ? children[i].fd : -1;
            } else if (slot.revents) {
                try {
                    probe->ReadRank(watch.workers[i], i, session);
                } catch (const std::exception &e) {
                    CheckWorkerExits(watch);
                    throw std::runtime_error("heartbeat rank " + std::to_string(i) + ": " + e.what());
                }
            }
        }
        return std::min(end, probe->deadline);
    }

    /** 批次已向调用方交付，继续原心跳的半帧和剩余连接。成功后才重新计时。 */
    void FinishHeartbeat() {
        auto watch = WatchWorkers();
        for (size_t i = 0; i < children.size(); ++i)
            probe->StartRank(watch, i, probe->deadline);
        ReceiveGroup(watch, probe->deadline, [&](size_t, const Message &message) {
            Validate(message, Kind::Pong, session, probe->sequence);
        }, nullptr, nullptr, kMaxPayload, false, nullptr, nullptr, nullptr, &*probe);
        probe.reset();
        heartbeat = Clock::now() + std::chrono::milliseconds(options.heartbeatIntervalMs);
    }

    /** 普通多卡复用信箱唤醒。已开始全组探测时不插入更高序号的查询。 */
    QueryMonitor Queries() {
        if (children.size() < 2 || options.expertParallel) return {};
        return [this, inspect = true](const auto &fds, short events, Deadline &deadline) mutable {
            if (probe) return -1;
            return MonitorQuery(fds, events, deadline, inspect);
        };
    }

    /**
     * 向整组发送相同命令，按就绪顺序读取，按 rank 返回结果。
     *
     * 先发送全部请求再接收，允许 worker 同时进入 NCCL；整个批次共用截止时间。
     * @param kind 请求类型。
     * @param reply 预期响应类型。
     * @param payload 不含进程指针的序列化数据。
     * @param deadline 整组操作的截止时间。
     * @param cancelFd 可取消 Begin 借用的数据报描述符，其他命令为 -1。
     * @param cancelled 由会话过滤过期 ID，命中本请求才转发给全组。
     * @param forwarded 本次是否已转发取消，仅可取消 Begin 提供。
     * @param onValidated 多卡应答通过信封校验后在通信线程内同步调用，回调自行校验消息体。
     * @param allowQuery 普通多卡执行批次或抢占归还允许已回复的连接交错处理只读查询和心跳。
     * @param partialBegin 仅本代独立申请允许收齐不同类型的应答，随后必须逐卡核实和回滚。
     * @return 按 rank 排列的响应；失败包含 rank 信息并抛异常。
     */
    std::vector<Message> Exchange(Kind kind, Kind reply, const std::vector<uint8_t> &payload,
                                  Deadline deadline, int cancelFd = -1,
                                  const std::function<bool()> &cancelled = nullptr, bool *forwarded = nullptr,
                                  const std::function<void(size_t, const Message &)> &onValidated = nullptr,
                                  bool allowQuery = false, bool partialBegin = false) {
        if (owner != this) throw std::logic_error("process TP control connection used outside I/O thread");
        if (sequence == UINT64_MAX) throw std::overflow_error("process TP sequence exhausted");
        const auto originalSequence = ++sequence;
        auto context = WatchWorkers();
        // Shutdown 的 Bye 后退出是预期行为，由 Stop 验证回复并回收。
        const auto *watch = kind == Kind::Shutdown ? nullptr : &context;
        const auto outbound = WireCommand({kind, session, originalSequence, payload});
        for (auto &child : children) {
            try {
                Send(child.fd, outbound, deadline, watch);
            } catch (const WorkerExited &) {
                throw;
            } catch (const std::exception &e) {
                throw std::runtime_error("rank " + std::to_string(child.info.rank) + ": " + e.what());
            }
        }
        // 必须先发完所有 Begin，再允许同序号的取消帧进入各 Rank 控制连接。
        if (kind == Kind::BeginCancellable) {
            if (!forwarded || cancelFd < 0 || !cancelled)
                throw std::logic_error("missing process TP cancellation context");
            context.cancelFd = cancelFd;
            context.onCancel = [&]() {
                if (!cancelled()) return;
                context.cancelFd = -1;
                *forwarded = true;
                for (const auto &child : children)
                    Send(child.fd, {Kind::CancelReload, session, originalSequence, {}}, deadline, &context);
            };
        }
        std::optional<Kind> received;
        auto validate = [&](uint32_t rank, const Message &message) {
            if (message.kind == Kind::ReloadCancelled && forwarded && *forwarded) {
                Validate(message, Kind::ReloadCancelled, session, originalSequence);
                if (!message.payload.empty()) throw std::runtime_error("invalid reload cancellation payload");
            } else if (reply == Kind::ExecutorReply && message.kind == Kind::ExecutorRejected) {
                const auto original = DecodeCommand(payload);
                const bool newAllocation = original.op == ExecutorOp::BeginRequest && original.key.generation &&
                                           !original.retryPrefix;
                if (!newAllocation && original.op != ExecutorOp::LoadModel && original.op != ExecutorOp::UnloadModel &&
                    original.op != ExecutorOp::ClearCache)
                    throw std::runtime_error("unexpected executor rejection");
                Validate(message, Kind::ExecutorRejected, session, originalSequence);
            } else if (reply == Kind::ExecutorReply) {
                ValidateExecution(message, session, originalSequence, rank, payload);
            } else {
                Validate(message, reply, session, originalSequence);
            }
            if (received && message.kind != *received && !partialBegin)
                throw std::runtime_error("inconsistent process TP replies");
            received = message.kind;
        };
        if (children.size() > 1) {
            HeartbeatMonitor monitor;
            if (allowQuery && !options.expertParallel) {
                monitor = [&](auto &fds, bool ready, Deadline end) {
                    return MonitorHeartbeat(context, fds, ready, end);
                };
            }
            return ReceiveGroup(context, deadline, [&](size_t i, const Message &message) {
                validate(uint32_t(context.workers[i].rank), message);
                if (onValidated) onValidated(i, message);
            }, nullptr, nullptr, kMaxPayload, kind == Kind::Shutdown, nullptr, allowQuery ? Queries() : QueryMonitor{}, monitor);
        }

        // 单连接仍须先核对重试尾帧。
        std::vector<Message> results;
        for (auto &child : children) {
            try {
                auto message = ReceiveCurrent(child.fd, deadline, watch, &child.tail);
                validate(uint32_t(child.info.rank), message);
                results.push_back(std::move(message));
            } catch (const ExecutorFailure &) {
                throw;
            } catch (const WorkerExited &) {
                throw;
            } catch (const std::exception &e) {
                throw std::runtime_error("rank " + std::to_string(child.info.rank) + ": " + e.what());
            }
        }
        if (watch) {
            CheckWorkerExits(*watch);
        }
        return results;
    }

    /** 串行执行 Prefill/Begin/Decode，复用分片连续性和有限值验证；错误终止整组。 */
    std::vector<float> Logits(Kind kind, const std::vector<uint8_t> &payload, int timeoutMs,
                              int cancelFd = -1, const std::function<bool()> &cancelled = {}) {
        return Submit([&]() -> std::vector<float> {
            if (state != ProcessGroupState::Ready || options.controlOnly) {
                throw std::runtime_error("Qwen3 prefill requires a ready CUDA process TP group");
            }
            try {
                bool forwarded = false;
                if (kind == Kind::BeginQwen3Request && options.prefixCache && !moeModel &&
                    cancelFd >= 0 && cancelled) kind = Kind::BeginCancellable;
                auto replies = Exchange(kind, Kind::PrefillLogits, payload,
                                        Clock::now() + std::chrono::milliseconds(timeoutMs),
                                        cancelFd, cancelled, &forwarded);
                if (!replies.empty() && replies.front().kind == Kind::ReloadCancelled) return {};
                std::vector<float> logits;
                uint64_t vocabulary = 0;
                for (const auto &reply : replies) {
                    if (reply.payload.size() < 24) {
                        throw std::runtime_error("invalid Qwen3 prefill reply header");
                    }
                    uint64_t begin = Get64(reply.payload, 0), count = Get64(reply.payload, 8);
                    uint64_t total = Get64(reply.payload, 16);
                    if (!total || total > 1048576 || (vocabulary && total != vocabulary) ||
                        begin != logits.size() || begin >= total || !count || count > total - begin ||
                        count > (kMaxPayload - 24) / 4 || reply.payload.size() != 24 + count * 4) {
                        throw std::runtime_error("invalid Qwen3 prefill vocabulary slices");
                    }
                    vocabulary = total;
                    for (uint64_t i = 0; i < count; ++i) {
                        uint32_t bits = Get32(reply.payload, 24 + i * 4);
                        float value;
                        memcpy(&value, &bits, sizeof(value));
                        if (!std::isfinite(value)) {
                            throw std::runtime_error("nonfinite Qwen3 prefill logits");
                        }
                        logits.push_back(value);
                    }
                }
                if (!vocabulary || logits.size() != vocabulary) {
                    throw std::runtime_error("incomplete Qwen3 prefill vocabulary");
                }
                // 取消可能晚于全组提交决议。完整校验普通回复后仍须阻止采样。
                if (forwarded) return {};
                return logits;
            } catch (const std::exception &failure) {
                Fail(failure.what());
                throw std::runtime_error(error);
            }
        }).get();
    }

    /**
     * 统一核对独立查询和联合轮次中的逐卡 KV、前缀、通信与图状态，不发送额外指令。
     * @param replies 按本组连接顺序排列的完整状态帧。
     * @param end 是否要求所有请求都已结束。
     * @param clearAll 是否要求前缀目录已经清空。
     * @return 已核实的逐卡状态。普通 TP 还须对前缀目录求交集。
     */
    std::vector<Qwen3RequestInfo> DecodeRequestStates(const std::vector<Message> &replies,
                                                      bool end, bool clearAll) const {
        if (replies.size() != children.size()) throw std::runtime_error("incomplete worker states");
        std::vector<Qwen3RequestInfo> result;
        for (const auto &reply : replies) {
            const auto &bytes = reply.payload;
            if (bytes.size() < 184 || (Get32(bytes, 176) != 1 && Get32(bytes, 176) != 2) || Get32(bytes, 0) > 1 || Get32(bytes, 104) > 1 ||
                Get32(bytes, 24) > 1 || Get32(bytes, 28) > 1 ||
                Get32(bytes, 72) > 1 || Get32(bytes, 76) > 1) {
                throw std::runtime_error("invalid Qwen3 request state header; rebuild coordinator and worker together");
            }
            Qwen3RequestInfo info{Get32(bytes, 0) != 0, Get32(bytes, 4), Get32(bytes, 8),
                                  Get32(bytes, 12), Get64(bytes, 16)};
            info.graph = {Get32(bytes, 24) != 0, Get32(bytes, 28) != 0,
                Get64(bytes, 32), Get64(bytes, 40), Get64(bytes, 48), Get64(bytes, 56), Get64(bytes, 64)};
            info.allReduce = {Get32(bytes, 72) != 0, Get32(bytes, 76) != 0,
                Get64(bytes, 80), Get64(bytes, 88), Get64(bytes, 96)};
            info.prefix = {Get32(bytes, 104) != 0, Get32(bytes, 108), Get64(bytes, 112),
                Get64(bytes, 120), Get64(bytes, 128), Get64(bytes, 136), Get64(bytes, 144),
                Get64(bytes, 152), Get64(bytes, 160), Get64(bytes, 168)};
            info.prefix.directoryVersion = Get32(bytes, 176);
            const bool paged = info.prefix.directoryVersion == 2;
            if (moeModel && !paged)
                throw std::runtime_error("Attention DP/EP requires paged workers; rebuild worker and coordinator");
            const uint32_t entries = Get32(bytes, 180);
            if ((!paged && entries > 8) || entries > (bytes.size() - 184) / 12 || entries != info.prefix.entries) {
                throw std::runtime_error("invalid Qwen3 prefix directory count");
            }
            size_t offset = 184;
            for (uint32_t i = 0; i < entries; ++i) {
                const uint32_t position = Get32(bytes, offset), length = Get32(bytes, offset + 4);
                offset += 8;
                if (!length || length > kQwen3MaxPromptTokens || position > 1048576 || length - 1 > 1048576 - position ||
                    offset > bytes.size() || length > (bytes.size() - offset) / 4) {
                    throw std::runtime_error("invalid Qwen3 prefix directory entry");
                }
                std::vector<uint32_t> ids;
                for (uint32_t j = 0; j < length; ++j, offset += 4) ids.push_back(Get32(bytes, offset));
                auto snapshot = std::make_pair(position, ids);
                if (std::find(info.prefix.snapshots.begin(), info.prefix.snapshots.end(), snapshot) != info.prefix.snapshots.end()) {
                    throw std::runtime_error("duplicate Qwen3 prefix directory entry");
                }
                info.prefix.snapshots.push_back(std::move(snapshot));
            }
            info.reservedKVBytes = Get64(bytes, offset);
            offset += 8;
            if (paged) {
                info.prefix.pageLen = Get32(bytes, offset); info.prefix.maxPages = Get32(bytes, offset + 4);
                info.prefix.poolBytes = Get64(bytes, offset + 8); info.prefix.activePages = Get64(bytes, offset + 16);
                info.prefix.cachedPages = Get64(bytes, offset + 24);
                auto length = Get32(bytes, offset + 32); offset += 36;
                if (length > bytes.size() - offset) throw std::runtime_error("invalid paged backend name");
                info.prefix.backend.assign(bytes.begin() + offset, bytes.begin() + offset + length); offset += length;
                if (moeModel) {
                    info.freePages = Get32(bytes, offset);
                    info.contextLimit = Get32(bytes, offset + 4);
                    offset += 8;
                    if (info.freePages > info.prefix.maxPages || !info.contextLimit ||
                        info.contextLimit > kQwen3MaxContextTokens ||
                        info.contextLimit > uint64_t(info.prefix.maxPages) * info.prefix.pageLen ||
                        info.capacity > info.contextLimit || !info.prefix.poolBytes ||
                        info.reservedKVBytes != info.prefix.poolBytes)
                        throw std::runtime_error("invalid Attention DP paged capacity");
                }
                if (!info.prefix.pageLen || !info.prefix.maxPages || info.prefix.deviceBytes > info.prefix.poolBytes ||
                    info.deviceBytes > info.prefix.poolBytes) throw std::runtime_error("invalid FT paged resources");
            }
            if (options.batchInvariant) {
                info.expertGemmSubmissions = Get64(bytes, offset);
                offset += 8;
            }
            if (offset != bytes.size()) throw std::runtime_error("trailing Qwen3 prefix directory bytes");
            const auto &prefix = info.prefix;
            const auto &ar = info.allReduce;
            const auto &g = info.graph;
            bool invalid = info.active ?
                (end || !info.capacity || info.tokens > info.capacity || info.capacity > kQwen3MaxContextTokens ||
                 info.positionBegin > 1048576 || info.capacity - 1 > 1048576 - info.positionBegin ||
                 (info.tokens && !info.deviceBytes) || (!paged && info.deviceBytes > (moeModel ? 512ULL : 256ULL) * 1024 * 1024)) :
                (info.tokens || info.capacity || info.positionBegin || info.deviceBytes);
            invalid = invalid || ar.enabled != options.customAllReduce || ar.active != ar.enabled ||
                !ar.workspaceBytes || ar.workspaceBytes > 3ULL * 1024 * 1024 ||
                (!ar.enabled && ar.customCalls) || g.enabled != options.cudaGraph ||
                g.captures != g.warmups || g.replays < g.captures ||
                g.active != (g.workspaceBytes != 0) || g.workspaceBytes > (moeModel ? 512ULL : 256ULL) * 1024 * 1024 ||
                (g.active && ((!moeModel && !info.active) || !g.captures)) ||
                (g.enabled ? (!moeModel && g.eagerDecodes != 0) : (g.active || g.captures || g.replays || g.warmups)) ||
                (!moeModel && info.reservedKVBytes);
            invalid = invalid || prefix.enabled != options.prefixCache || (!paged && (prefix.entries > 8 ||
                prefix.deviceBytes > (moeModel ? 512ULL : 64ULL) * 1024 * 1024 || bool(prefix.entries) != bool(prefix.deviceBytes))) ||
                prefix.hits > prefix.lookups || prefix.reusedTokens < prefix.hits ||
                prefix.lastReusedTokens >= kQwen3MaxPromptTokens || prefix.lastComputedTokens > kQwen3MaxPromptTokens ||
                prefix.lastReusedTokens + prefix.lastComputedTokens > kQwen3MaxPromptTokens ||
                (prefix.lookups && !prefix.lastComputedTokens) ||
                (clearAll && (prefix.entries || prefix.deviceBytes)) ||
                (!prefix.enabled && (prefix.entries || prefix.deviceBytes || prefix.lookups || prefix.hits ||
                    prefix.reusedTokens || prefix.lastReusedTokens || prefix.lastComputedTokens || prefix.evictions || prefix.clears));
            if (moeModel && !result.empty()) {
                const auto &first = result.front().graph;
                invalid = invalid || prefix.pageLen != result.front().prefix.pageLen ||
                          prefix.maxPages != result.front().prefix.maxPages ||
                          info.contextLimit != result.front().contextLimit;
                invalid = invalid || g.active != first.active || g.captures != first.captures ||
                    g.replays != first.replays || g.warmups != first.warmups;
            }
            if (!moeModel && !result.empty()) {
                const auto &first = result.front();
                invalid = invalid || info.active != first.active || info.tokens != first.tokens ||
                          info.capacity != first.capacity || info.positionBegin != first.positionBegin ||
                          g.active != first.graph.active || g.captures != first.graph.captures ||
                          g.replays != first.graph.replays || g.warmups != first.graph.warmups ||
                          g.eagerDecodes != first.graph.eagerDecodes ||
                          ar.customCalls != first.allReduce.customCalls || ar.ncclCalls != first.allReduce.ncclCalls ||
                          ar.workspaceBytes != first.allReduce.workspaceBytes;
                const auto &f = first.prefix;
                invalid = invalid || (!paged && prefix.entries != f.entries) || prefix.lookups != f.lookups ||
                    prefix.hits != f.hits || prefix.reusedTokens != f.reusedTokens ||
                    prefix.lastReusedTokens != f.lastReusedTokens || prefix.lastComputedTokens != f.lastComputedTokens ||
                    (!paged && (prefix.clears != f.clears || prefix.evictions != f.evictions || prefix.snapshots != f.snapshots)) ||
                    prefix.directoryVersion != f.directoryVersion || prefix.pageLen != f.pageLen || prefix.maxPages != f.maxPages;
            }
            if (invalid) {
                throw std::runtime_error("invalid/inconsistent Qwen3 request state");
            }
            result.push_back(info);
        }
        // 路由目录必须是整个TP组的交集；各rank的物理页和淘汰计数可不同。
        if (!moeModel && !result.empty() && result.front().prefix.directoryVersion == 2) {
            std::vector<std::pair<uint32_t, std::vector<uint32_t>>> common;
            const auto page = result.front().prefix.pageLen;
            for (auto entry : result.front().prefix.snapshots) {
                size_t length = entry.second.size();
                for (const auto &rank : result) {
                    size_t best = 0;
                    for (const auto &candidate : rank.prefix.snapshots) {
                        if (candidate.first != entry.first) continue;
                        size_t matched = 0;
                        while (matched < length && matched < candidate.second.size() &&
                               entry.second[matched] == candidate.second[matched]) ++matched;
                        best = std::max(best, matched / page * page);
                    }
                    length = std::min(length, best);
                }
                if (length) { entry.second.resize(length); common.push_back(std::move(entry)); }
            }
            std::sort(common.begin(), common.end());
            common.erase(std::unique(common.begin(), common.end()), common.end());
            for (auto &rank : result) { rank.prefix.snapshots = common; rank.prefix.entries = common.size(); }
        }
        return result;
    }

    /** 查询或释放请求缓存；验证各 rank 的活动状态、长度和容量一致。 */
    std::vector<Qwen3RequestInfo> RequestStates(bool end, bool clearPrefix = false, int clearRank = -1,
                                                 int clearLayer = -1, const ExecutorCommand *finish = nullptr) {
        return Submit([&]() -> std::vector<Qwen3RequestInfo> {
            if (state != ProcessGroupState::Ready || options.controlOnly) {
                throw std::runtime_error("Qwen3 request requires a ready CUDA process TP group");
            }
            if (clearRank < -1 || clearRank >= int(options.devices.size()) || clearLayer < -1 ||
                (moeModel && (clearRank >= 0 || clearLayer >= 0))) throw std::invalid_argument("invalid selective prefix clear");
            const bool clearAll = clearPrefix && clearRank < 0 && clearLayer < 0;
            std::vector<uint8_t> payload;
            if (finish) {
                if (!end || clearPrefix || finish->op != ExecutorOp::EndRequest || finish->reason == FinishReason::NONE ||
                    finish->reason > FinishReason::ERROR || !finish->key.generation || finish->key.uuid == RequestId{})
                    throw std::invalid_argument("invalid Qwen3 finish command");
                payload = EncodeCommand(*finish);
            } else if (clearPrefix && !clearAll) {
                Put32(payload, uint32_t(clearRank));
                Put32(payload, uint32_t(clearLayer));
            }
            try {
                auto replies = Exchange(clearPrefix ? Kind::ClearQwen3Prefix : end ? Kind::EndQwen3Request : Kind::QueryQwen3Request,
                    clearPrefix ? Kind::Qwen3PrefixCleared : end ? Kind::Qwen3RequestEnded : Kind::Qwen3RequestState, payload,
                    Clock::now() + std::chrono::milliseconds(options.operationTimeoutMs));
                return DecodeRequestStates(replies, end, clearAll);
            } catch (const std::exception &failure) {
                Fail(failure.what());
                throw std::runtime_error(error);
            }
        }).get();
    }

    /**
     * 创建独立 worker 并重定向指定控制 socket。
     * @param rank 连续的组内编号。
     * @return 含父端 socket 和自有 PID 的子进程记录；失败关闭临时描述符。
     */
    Child Spawn(int rank) {
        int sockets[2];
        if (socketpair(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC | SOCK_NONBLOCK, 0, sockets) != 0) {
            throw std::runtime_error(std::string("socketpair: ") + strerror(errno));
        }
        // 先复制到高位 CLOEXEC fd，避免原端点恰好等于固定 worker fd 3。
        int source = fcntl(sockets[1], F_DUPFD_CLOEXEC, 4);
        close(sockets[1]);
        if (source < 0) {
            close(sockets[0]);
            throw std::runtime_error("cannot duplicate worker socket");
        }
        std::vector<std::string> args{options.workerPath, "--control-fd", std::to_string(kWorkerFd),
            "--rank", std::to_string(rank), "--world-size", std::to_string(options.devices.size()),
            "--device", std::to_string(options.devices[rank]), "--session", std::to_string(session),
            "--parent-pid", std::to_string(getpid()), "--control-only", options.controlOnly ? "1" : "0",
            "--cuda-graph", options.cudaGraph ? "1" : "0",
            "--custom-allreduce", options.customAllReduce ? "1" : "0",
            "--prefix-cache", options.prefixCache ? "1" : "0"};
        if (checkingDevices) {
            const auto &id = deviceIds.at(rank);
            args.insert(args.end(), {"--check-device-low", std::to_string(id.first),
                                     "--check-device-high", std::to_string(id.second)});
        }
        if (options.expertParallel) args.insert(args.end(), {"--executor-ep", "1"});
        if (options.auditSampling) args.insert(args.end(), {"--audit-tp-sampling", "1"});
        if (options.samplingBenchmark != SamplingBenchmark::Disabled)
            args.insert(args.end(), {"--sampling-benchmark", std::to_string(uint32_t(options.samplingBenchmark))});
        if (!options.startupModelType.empty()) {
            args.insert(args.end(), {"--startup-model-type", options.startupModelType,
                                     "--startup-model-dir", options.startupModelDir});
        }
        if (options.cudaGraph && !options.graphPadding) args.insert(args.end(), {"--cuda-graph-padding", "0"});
        if (options.batchInvariant) { args.push_back("--batch-invariant"); args.push_back("1"); }
        if (options.reportCompatFeatures) { args.push_back("--report-compat-features"); args.push_back("1"); }
        if (options.reportDeviceMemory) { args.push_back("--report-device-memory"); args.push_back("1"); }
        if (options.pageSize) { args.push_back("--page-size"); args.push_back(std::to_string(options.pageSize)); }
        if (options.legacyContext) {
            args.push_back("--max-context-length");
            args.push_back(std::to_string(options.legacyContext));
        }
        if (options.cacheTokens) { args.push_back("--tokens"); args.push_back(std::to_string(options.cacheTokens)); }
        std::vector<char*> argv;
        for (auto &arg : args) {
            argv.push_back(&arg[0]);
        }
        argv.push_back(nullptr);

        posix_spawn_file_actions_t actions;
        int result = posix_spawn_file_actions_init(&actions);
        bool initialized = result == 0;
        if (result == 0) {
            result = posix_spawn_file_actions_adddup2(&actions, source, kWorkerFd);
        }
        if (result == 0) {
            // 在 exec 前关闭父进程描述符，避免误关动态库初始化中新打开的资源。
            DIR *directory = opendir("/proc/self/fd");
            if (directory == nullptr) {
                result = errno;
            } else {
                int directoryFd = dirfd(directory);
                while (dirent *entry = readdir(directory)) {
                    int fd = std::atoi(entry->d_name);
                    if (fd > kWorkerFd && fd != directoryFd) {
                        result = posix_spawn_file_actions_addclose(&actions, fd);
                        if (result != 0) {
                            break;
                        }
                    }
                }
                closedir(directory);
            }
        }
        pid_t pid = -1;
        if (result == 0) {
            result = posix_spawn(&pid, options.workerPath.c_str(), &actions, nullptr, argv.data(), environ);
        }
        if (initialized) {
            posix_spawn_file_actions_destroy(&actions);
        }
        close(source);
        if (result != 0) {
            close(sockets[0]);
            throw std::runtime_error("spawn rank " + std::to_string(rank) + ": " + strerror(result));
        }
        int pidfd = static_cast<int>(syscall(SYS_pidfd_open, pid, 0));
        if (pidfd < 0) {
            // socket 关闭会触发 worker 的父连接监控退出；不向不稳定的裸 PID 发信号。
            close(sockets[0]);
            children.push_back({{rank, options.devices[rank], static_cast<int>(pid)}, -1, -1, false});
            throw std::runtime_error("pidfd_open failed; process TP requires Linux 5.3+ and pidfd permission");
        }
        return {{rank, options.devices[rank], static_cast<int>(pid)}, sockets[0], pidfd, false};
    }

    /**
     * 旧组已回收后，逐卡并行检查原设备，临时进程不加入通信组、不加载模型。
     * 在原启动期限内收齐本次检查的成功退出码，才允许创建替代组。失败先回收所有检查进程，
     * 无法收齐时保留句柄供后续停止处理。协调进程不持有 CUDA 上下文。
     * @param next 待重建配置，必须与原组使用相同的设备顺序和 Worker 程序。
     */
    void CheckRebuildDevices(const ProcessGroupOptions &next) {
        if (!unsafeReason.empty() || reapTimedOut)
            throw std::runtime_error("automatic rebuild blocked: " + unsafeReason);
        if (options.controlOnly != next.controlOnly || options.devices != next.devices ||
            options.workerPath != next.workerPath || (!options.controlOnly && deviceIds.size() != options.devices.size())) {
            unsafeReason = "changed or unknown worker device mapping";
            throw std::runtime_error(unsafeReason);
        }
        if (options.controlOnly) return;

        checkingDevices = true;
        try {
            const auto deadline = Clock::now() + std::chrono::milliseconds(options.startupTimeoutMs);
            children.reserve(deviceIds.size());
            for (size_t rank = 0; rank < deviceIds.size(); ++rank) {
                const auto &id = deviceIds[rank];
                if (!id.first && !id.second) throw std::runtime_error("missing original CUDA device UUID");
                children.push_back(Spawn(int(rank)));
            }
            for (;;) {
                bool complete = true;
                for (auto &child : children) {
                    if (!Reap(child)) {
                        complete = false;
                        continue;
                    }
                    if (!child.exitStatus || !WIFEXITED(*child.exitStatus) || WEXITSTATUS(*child.exitStatus) != 0)
                        throw std::runtime_error("device check failed at rank " + std::to_string(child.info.rank));
                }
                if (Clock::now() >= deadline) throw std::runtime_error("device check timeout");
                if (complete) break;
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
            }
            ReapAll(false); // 已收齐退出码，仅关闭临时连接和 pidfd。
            checkingDevices = false;
            std::fprintf(stderr, "WEAVEINFER_REBUILD_DEVICES %llu %zu\n",
                         static_cast<unsigned long long>(session), deviceIds.size());
        } catch (const std::exception &failure) {
            unsafeReason = failure.what();
            if (ReapAll(true)) checkingDevices = false;
            throw;
        }
    }

    /**
     * 在同一线程处理前台指令、空闲心跳和进程退出。每次只取一个事务，保持集合通信顺序。
     * 等待一条事务时由 ReceiveGroup 继续接收其他就绪连接，唤醒计数不代表请求条数。
     */
    void Dispatch() {
        std::vector<pollfd> handles{{wakeFd, POLLIN, 0}};
        for (const auto &child : children) handles.push_back({child.pidfd, POLLIN, 0});

        heartbeat = Clock::now() + std::chrono::milliseconds(options.heartbeatIntervalMs);
        while (state == ProcessGroupState::Ready) {
            if (probe) {
                if (activePing.run) std::exchange(activePing, Task{}).run(true);
                else FinishHeartbeat();
                continue;
            }
            if (activeQuery.run) {
                std::exchange(activeQuery, Task{}).run(true);
                continue;
            }
            std::function<void(bool)> task;
            {
                std::lock_guard<std::mutex> lock(mailbox);
                if (closing) return;
                if (!pending.empty() && Clock::now() < heartbeat) {
                    task = std::move(pending.front().run);
                    pending.pop_front();
                }
            }
            if (task) {
                task(true);
                continue;
            }

            const auto remaining = std::chrono::ceil<std::chrono::milliseconds>(heartbeat - Clock::now()).count();
            const int timeout = static_cast<int>(std::min<int64_t>(INT_MAX, std::max<int64_t>(0, remaining)));
            const int ready = poll(handles.data(), handles.size(), timeout);
            if (ready < 0) {
                if (errno == EINTR) continue;
                throw std::runtime_error(std::string("process TP poll: ") + strerror(errno));
            }
            if (handles.front().revents) DrainWake();

            {
                std::lock_guard<std::mutex> lock(mailbox);
                if (closing) return;
            }
            CheckWorkerExits(WatchWorkers());
            if (Clock::now() >= heartbeat) {
                Exchange(Kind::Ping, Kind::Pong, {},
                         Clock::now() + std::chrono::milliseconds(options.operationTimeoutMs));
                heartbeat = Clock::now() + std::chrono::milliseconds(options.heartbeatIntervalMs);
            }
        }
    }

    /** 在通信线程完成进程创建、身份核对和通信组握手，期间拒绝前台提交。 */
    void Connect();

    /**
     * 控制连接从握手到关闭始终归本线程所有。启动失败也必须唤醒 Start。
     * @param started 仅传递启动结果，运行期间的错误通过事务和状态快照发布。
     */
    void Run(std::promise<void> started) {
        owner = this;
        try {
            Connect();
            state = ProcessGroupState::Ready;
            Publish();
            started.set_value();
        } catch (const std::exception &e) {
            Fail(e.what());
            started.set_exception(std::make_exception_ptr(std::runtime_error(error)));
            return;
        }

        try {
            Dispatch();
            if (state == ProcessGroupState::Ready) {
                state = ProcessGroupState::Stopping;
                Exchange(Kind::Shutdown, Kind::Bye, {},
                         Clock::now() + std::chrono::milliseconds(options.shutdownTimeoutMs));
                if (!ReapAll(false)) Fail("worker exit timeout after shutdown acknowledgement");
            }
        } catch (const std::exception &e) {
            Fail(e.what());
        }
    }
};

ProcessGroup::ProcessGroup() : impl(new Impl) {}

ProcessGroup::~ProcessGroup() {
    try {
        Stop();
    } catch (...) {
        // 析构不能抛异常；Stop 已尝试 SIGKILL 和有界回收。
    }
}

void ProcessGroup::Start(const ProcessGroupOptions &options) {
    if (Impl::owner == impl.get()) throw std::logic_error("cannot start the group on its communication thread");
    std::lock_guard<std::mutex> lifecycleLock(impl->lifecycle);
    if (impl->io.joinable() || impl->state != ProcessGroupState::Stopped || !impl->children.empty()) {
        throw std::runtime_error("Stop the previous process TP group before Start");
    }
    std::set<int> unique(options.devices.begin(), options.devices.end());
    if (options.workerPath.empty() || options.devices.empty() || options.devices.size() > 1024 ||
        unique.size() != options.devices.size() || *unique.begin() < 0 ||
        options.startupTimeoutMs <= 0 || options.operationTimeoutMs <= 0 ||
        options.shutdownTimeoutMs <= 0 || options.heartbeatIntervalMs <= 0 ||
        !options.releaseRetry.Valid(options.operationTimeoutMs) || !options.queryRetry.Valid(options.operationTimeoutMs) ||
        (options.expertRoundRobin && !options.expertParallel) ||
        (options.samplingBenchmark != SamplingBenchmark::Disabled &&
            (options.auditSampling || (options.devices.size() != 2 && options.devices.size() != 4) ||
             (options.samplingBenchmark != SamplingBenchmark::Cpu && options.samplingBenchmark != SamplingBenchmark::Independent))) ||
        ((options.auditSampling || options.samplingBenchmark != SamplingBenchmark::Disabled) &&
            (options.devices.size() < 2 || options.controlOnly || options.cudaGraph ||
            options.expertParallel || options.customAllReduce || options.batchInvariant || options.prefixCache ||
            options.startupModelType != "qwen3_5")) ||
        (options.expertParallel && (options.controlOnly || options.cudaGraph || options.prefixCache ||
            options.customAllReduce || options.batchInvariant || options.devices.size() < 2 ||
            options.startupModelType != "qwen3_5_moe" || (options.pageSize && options.pageSize != 128))) ||
        (options.reportCompatFeatures && (options.controlOnly || !options.startupModelType.empty())) ||
        options.startupModelType.empty() != options.startupModelDir.empty() ||
        (!options.startupModelDir.empty() && options.startupModelDir.front() != '/') ||
        options.startupModelDir.find('\0') != std::string::npos ||
        options.startupModelType.find('\0') != std::string::npos ||
        (options.controlOnly && (!options.startupModelType.empty() || options.cudaGraph ||
                                 options.customAllReduce || options.prefixCache ||
                                 options.batchInvariant || options.reportDeviceMemory)) ||
        (options.customAllReduce && options.devices.size() != 2)) {
        throw std::invalid_argument("invalid process TP worker path, devices or timeout");
    }
    if (impl->rebuilding) impl->CheckRebuildDevices(options);
    impl->options = options;
    impl->graphs = {};
    impl->sampling = {};
    impl->mtpLimit = 0;
    impl->expertVocab = 0;
    impl->expertOwners.clear();
    impl->state = ProcessGroupState::Starting;
    impl->reapTimedOut = false;
    impl->error.clear();
    impl->sequence = 0;
    impl->moeModel = false;
    impl->moeSamplingVocab = 0;
    impl->moeStateReplies = false;
    impl->Publish();

    std::promise<void> started;
    auto ready = started.get_future();
    try {
        impl->wakeFd = eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK);
        if (impl->wakeFd < 0)
            throw std::runtime_error(std::string("process TP eventfd: ") + strerror(errno));
        impl->io = std::thread(&Impl::Run, impl.get(), std::move(started));
    } catch (const std::exception &e) {
        impl->Fail(e.what());
        throw;
    }
    ready.get();
}

void ProcessGroup::Impl::Connect() {
    if (owner != this) throw std::logic_error("process TP handshake outside I/O thread");
    std::random_device random;
    session = (uint64_t(random()) << 32) | random();
    if (session == 0) {
        session = 1;
    }
    // 在 spawn 前检查 pidfd 能力，避免旧内核或 seccomp 拒绝后留下无法跟踪的 worker。
    int selfPidFd = static_cast<int>(syscall(SYS_pidfd_open, getpid(), 0));
    if (selfPidFd < 0) {
        throw std::runtime_error("process TP requires Linux 5.3+ with pidfd_open permission");
    }
    int signalResult = static_cast<int>(syscall(SYS_pidfd_send_signal, selfPidFd, 0, nullptr, 0));
    close(selfPidFd);
    if (signalResult != 0) {
        throw std::runtime_error("process TP requires pidfd_send_signal permission");
    }

    auto deadline = Clock::now() + std::chrono::milliseconds(options.startupTimeoutMs);
    children.reserve(options.devices.size());
    for (size_t rank = 0; rank < options.devices.size(); rank++) {
        children.push_back(Spawn(static_cast<int>(rank)));
    }
    auto startupWatch = WatchWorkers();
    std::set<std::vector<uint8_t>> deviceUuids;
    std::vector<std::pair<uint64_t, uint64_t>> identities(children.size());
    // 先就绪的连接先核验。慢卡的半帧不能遮住另一张卡的身份错误或初始化失败。
    ReceiveGroup(startupWatch, deadline, [&](size_t index, const Message &hello) {
        auto &child = children.at(index);
        Validate(hello, Kind::Hello, session, 0);
        if (hello.payload.size() < 40 || hello.payload.size() > 512 ||
            Get32(hello.payload, 0) != uint32_t(child.info.rank) ||
            Get32(hello.payload, 4) != uint32_t(child.info.device) ||
            Get32(hello.payload, 8) != uint32_t(child.info.pid) ||
            Get32(hello.payload, 12) != uint32_t(!options.controlOnly)) {
            throw std::runtime_error("worker identity/CUDA capability mismatch");
        }
        child.info.cudaRuntimeVersion = static_cast<int>(Get32(hello.payload, 16));
        child.info.ncclVersion = static_cast<int>(Get32(hello.payload, 20));
        if (options.reportDeviceMemory) child.info.deviceTotal = HelloDeviceMemory(hello.payload);
        child.info.deviceName.assign(hello.payload.begin() + (options.reportDeviceMemory ? 52 : 40),
                                     hello.payload.end());
        std::vector<uint8_t> uuid(hello.payload.begin() + 24, hello.payload.begin() + 40);
        identities[index] = {Get64(hello.payload, 24), Get64(hello.payload, 32)};
        if (rebuilding && !options.controlOnly && identities[index] != deviceIds.at(index)) {
            unsafeReason = "CUDA device changed at rank " + std::to_string(index);
            throw std::runtime_error(unsafeReason);
        }
        if (!options.controlOnly && !deviceUuids.insert(uuid).second) {
            throw std::runtime_error("multiple process TP ranks refer to the same CUDA device UUID");
        }
    }, nullptr, nullptr, 4096); // Hello 最长 512 字节，启动失败时的错误诊断最长 4096 字节。

    if (!rebuilding) deviceIds = std::move(identities);
    std::vector<uint8_t> id;
    if (!options.controlOnly) {
        ++sequence;
        startupWatch.sequence = sequence;
        Send(children[0].fd, {Kind::CreateId, session, sequence, {}}, deadline, &startupWatch);
        auto reply = Receive(children[0].fd, deadline, &startupWatch);
        Validate(reply, Kind::UniqueId, session, sequence);
        id = std::move(reply.payload);
    }
    Exchange(Kind::Initialize, Kind::Ready, id, deadline);
}

void ProcessGroup::Ping() {
    return PingAsync().get();
}

std::future<void> ProcessGroup::PingAsync() {
    return impl->Submit([this]() -> void {
        if (impl->state != ProcessGroupState::Ready) {
            throw std::runtime_error("process TP group not ready: " + impl->error);
        }
        try {
            if (impl->probe) return impl->FinishHeartbeat();
            impl->Exchange(Kind::Ping, Kind::Pong, {},
                           Clock::now() + std::chrono::milliseconds(impl->options.operationTimeoutMs));
        } catch (const std::exception &e) {
            impl->Fail(e.what());
            throw std::runtime_error(impl->error);
        }
    }, nullptr, nullptr, nullptr, true);
}

std::vector<float> ProcessGroup::CheckAllReduce(uint32_t count, uint32_t salt) {
    if (!count || count > 131072 || salt > 1024) throw std::invalid_argument("invalid AllReduce check shape/salt");
    return impl->Submit([&]() -> std::vector<float> {
        if (impl->state != ProcessGroupState::Ready || impl->options.controlOnly) {
            throw std::runtime_error("NCCL check requires a ready CUDA process TP group");
        }
        try {
            std::vector<uint8_t> payload;
            Put32(payload, count);
            Put32(payload, salt);
            auto replies = impl->Exchange(Kind::AllReduce, Kind::AllReduceResult, payload,
                                          Clock::now() + std::chrono::milliseconds(impl->options.operationTimeoutMs));
            std::vector<float> values;
            for (auto &reply : replies) {
                if (reply.payload.size() != size_t(count) * 4) {
                    throw std::runtime_error("invalid NCCL check result size");
                }
                for (uint32_t i = 0; i < count; ++i) {
                    uint32_t bits = Get32(reply.payload, size_t(i) * 4);
                    float value;
                    static_assert(sizeof(value) == sizeof(bits), "FP32 required");
                    memcpy(&value, &bits, sizeof(value));
                    values.push_back(value);
                }
            }
            return values;
        } catch (const std::exception &e) {
            impl->Fail(e.what());
            throw std::runtime_error(impl->error);
        }
    }).get();
}

ExecutorReply ProcessGroup::ExecuteModel(const ExecutorCommand &command) {
    return ExecuteModelAsync(command).get();
}

std::future<ExecutorReply> ProcessGroup::ExecuteModelAsync(
        ExecutorCommand command, std::shared_ptr<WorkerReceipt> receipt) {
    if (command.retryPrefix) throw std::invalid_argument("prefix retry requires an active restore");
    auto payload = protocol::EncodeCommand(command);
    const auto progress = receipt;
    return impl->Submit([this, command = std::move(command), payload = std::move(payload), progress]() mutable -> ExecutorReply {
        if (impl->state != ProcessGroupState::Ready || impl->options.controlOnly || impl->children.empty())
            throw std::logic_error("executor requires a ready GPU group");
        if (impl->options.expertParallel && !impl->expertOwners.empty())
            throw ModelBusy("expert requests in use");
        if (impl->options.expertParallel && command.op != ExecutorOp::UnloadModel &&
            command.op != ExecutorOp::ClearCache && (command.op != ExecutorOp::LoadModel ||
            command.modelType != impl->options.startupModelType || command.mtp))
            throw std::invalid_argument("expert requests must target their owner");
        // BeginRequest 的停止条件随同一代上下文发往所有 TP 卡，供提前续算和 MTP 接受判断使用。
        // 只读查询仍应明确指定目标连接，不能将某张卡的应答当作整组状态。
        if (impl->children.size() > 1 && command.op == ExecutorOp::QueryState)
            throw std::invalid_argument("multi-worker query requires a target rank");
        impl->sampling.CheckBegin(command);
        try {
            const int timeout = command.op == ExecutorOp::LoadModel ? 300000 : impl->options.operationTimeoutMs;
            const auto deadline = Clock::now() + std::chrono::milliseconds(timeout);
            const auto policy = command.op == ExecutorOp::EndRequest ? impl->options.releaseRetry :
                                command.op == ExecutorOp::QueryState ? impl->options.queryRetry : ControlRetryPolicy{};
            const std::optional<size_t> target = command.op == ExecutorOp::QueryState ?
                                                 std::optional<size_t>(0) : std::nullopt;
            // 抢占释放使用批次指令，不允许重发，仍需在逐卡核实后尽早转交控制线程。
            size_t received = 0;
            std::function<void(size_t, const Message &)> partial;
            if (impl->options.expertParallel && command.op == ExecutorOp::LoadModel) {
                // 任一卡在进入专家通信前已报告容量不足，其他卡可能等不到预热结果。
                // 保留容量错误类型，交由统一故障路径终止整组后再评估下一档参数。
                partial = [&](size_t, const Message &message) {
                    if (message.kind == Kind::ExecutorReply) protocol::CheckWarmupCapacity(command, message.payload);
                };
            }
            if (command.release && impl->children.size() > 1) {
                partial = [&](size_t rank, const Message &message) {
                    const auto ack = protocol::DecodeReply(command, message.payload, rank);
                    if (progress && ++received < impl->children.size())
                        progress->PublishRelease({command.key, rank, ack.vocab});
                };
            }

            if (!impl->graphs.Empty() && DecodeGraphs::Eligible(command))
                payload = protocol::EncodeScheduledPlans({command}, impl->graphs);
            const bool partialBegin = command.op == ExecutorOp::BeginRequest && command.key.generation &&
                                      !command.retryPrefix && impl->children.size() > 1;
            auto messages = (command.op == ExecutorOp::EndRequest || policy.retries) ?
                protocol::ExchangeRetryControl(impl->WatchWorkers(), impl->sequence, timeout, policy, payload,
                                               target, progress.get(), impl->Queries()) :
                impl->Exchange(Kind::ExecutorCommand, Kind::ExecutorReply, payload, deadline, -1, {}, nullptr,
                               partial, command.op == ExecutorOp::ExecuteBatch, partialBegin);
            if (partialBegin && std::any_of(messages.begin(), messages.end(), [&](const Message &message) {
                    return message.kind != messages.front().kind;
                }))
                throw RollbackPartialBegin(impl->WatchWorkers(), impl->sequence, timeout, impl->options.releaseRetry,
                                           command, messages);
            if (!messages.empty() && messages.front().kind == Kind::ExecutorRejected) {
                if (command.op == ExecutorOp::BeginRequest)
                    throw ConfirmBeginRejection(command, messages, impl->session, impl->sequence, impl->children.size());
                if (command.op == ExecutorOp::ClearCache)
                    throw ConfirmClearRejection(messages, impl->session, impl->sequence, impl->children.size());
                throw ConfirmModelBusy(command.op, messages, impl->session, impl->sequence, impl->children.size());
            }
            if (command.op == ExecutorOp::LoadModel) {
                // 收齐同一指令的应答后才可另发卸载。通信中断时由外层 Fail 直接隔离并回收进程。
                auto loaded = ConfirmWeightLoad(command, impl->options.devices, messages, [&] {
                    ExecutorCommand unload{ExecutorOp::UnloadModel};
                    auto results = impl->Exchange(Kind::ExecutorCommand, Kind::ExecutorReply,
                        protocol::EncodeCommand(unload), Clock::now() +
                        std::chrono::milliseconds(impl->options.operationTimeoutMs));
                    if (!results.empty() && results.front().kind == Kind::ExecutorRejected)
                        throw std::runtime_error("model rollback not confirmed");
                    protocol::DecodeGroupControlReply(unload, results, impl->children.size());
                });
                impl->sampling = SamplingCapability(loaded.enabled);
                impl->mtpLimit = ReplicaMtpLimit(command.mtp, loaded.rankFeatures, impl->children.size());
                impl->graphs = impl->options.cudaGraph ?
                    DecodeGraphs::Read(loaded.enabled, command.requestSlots, impl->options.graphPadding,
                                       impl->mtpLimit) : DecodeGraphs{};
                if (impl->options.expertParallel) {
                    impl->expertVocab = loaded.vocab;
                    impl->expertCursor = 0;
                }
                return loaded;
            }
            if (command.op == ExecutorOp::ExecuteBatch && !command.release) {
                auto results = protocol::DecodeGroupPlanReplies({command}, messages, impl->children.size());
                return std::move(results.front());
            }
            if (command.op == ExecutorOp::QueryState)
                return protocol::DecodeReply(command, messages.at(0).payload);
            auto result = protocol::DecodeGroupControlReply(command, messages, impl->children.size(), true);
            if (command.op == ExecutorOp::UnloadModel) {
                impl->graphs = {};
                impl->sampling = {};
                impl->mtpLimit = 0;
                impl->expertVocab = 0;
            }
            return protocol::CompletePrefixRestore(command, std::move(result), [&](const ExecutorCommand &next) {
                if (impl->sequence == UINT64_MAX || Clock::now() >= deadline)
                    throw std::runtime_error("prefix recovery expired");
                auto received = impl->Exchange(Kind::ExecutorCommand, Kind::ExecutorReply,
                                               protocol::EncodeCommand(next), deadline);
                return protocol::DecodeGroupControlReply(next, received, impl->children.size(), true);
            });
        } catch (const CacheClearRejected &) {
            // 只有逐卡核实的操作拒绝可继续使用本组，终止帧无法进入此分支。
            throw;
        } catch (const ModelBusy &) {
            // 仅公开加载与卸载的统一拒绝到达这里，已开始的卸载故障仍由终止路径隔离。
            throw;
        } catch (const BeginRejected &) {
            // 全部拒绝或已逐卡完成本次分配的回滚，已有请求继续执行。
            throw;
        } catch (const RequestQueryError &) {
            // 只读查询明确未命中，原调用方处理。未知状态、身份冲突和损坏帧仍由下方隔离。
            throw;
        } catch (const WarmupCapacityError &error) {
            // 失败实例不可复用。旧进程没有确认退出时按回收故障处理，禁止重试。
            impl->Fail(error.what());
            if (!impl->children.empty()) throw std::runtime_error(impl->error);
            throw;
        } catch (const ExecutorFailure &error) {
            impl->Fail(error.what());
            throw;
        } catch (const std::exception &error) {
            if (impl->state != ProcessGroupState::Failed) impl->Fail(error.what());
            throw std::runtime_error(impl->error);
        }
    }, std::move(receipt));
}

bool ProcessGroup::ExpertParallel() const {
    std::lock_guard<std::mutex> lock(impl->lifecycle);
    return impl->options.expertParallel;
}

/** 沿用生成进度诊断开关。只记录已确认的请求归属及计算区间，不发送额外控制指令。 */
static bool TraceExpertProgress() {
    static const bool enabled = [] {
        const auto *value = std::getenv("WEAVEINFER_GENERATION_PROGRESS_TRACE");
        return value && std::strcmp(value, "1") == 0;
    }();
    return enabled;
}

std::future<ExecutorReply> ProcessGroup::ExecuteExpertControlAsync(
        std::optional<size_t> target, ExecutorCommand command, std::shared_ptr<WorkerReceipt> receipt) {
    const bool begin = command.op == ExecutorOp::BeginRequest;
    if ((!begin && command.op != ExecutorOp::EndRequest &&
         !(command.op == ExecutorOp::ExecuteBatch && command.release)) ||
        command.retryPrefix || (!begin && (command.restoreLimit || command.restorePages ||
                                           !command.expertRestorePages.empty())))
        throw std::invalid_argument("expected request-local expert control");
    const auto progress = receipt;
    return impl->Submit([this, target, begin, cmd = std::move(command), progress]() mutable {
        const auto world = impl->children.size();
        if (impl->state != ProcessGroupState::Ready || !impl->options.expertParallel || !impl->expertVocab ||
            world < 2 || (target && *target >= world) || impl->sequence == UINT64_MAX)
            throw std::logic_error("no active expert worker");
        impl->sampling.CheckBegin(cmd);
        const auto owner = impl->expertOwners.find(cmd.key.uuid);
        auto rank = target.value_or(impl->expertCursor);
        if (!target && !begin && owner != impl->expertOwners.end()) rank = owner->second.first;
        if (!cmd.expertEligible.empty() && (!begin || target || cmd.expertEligible.size() != world))
            throw std::invalid_argument("invalid expert eligibility");
        if (!target && begin) {
            // 等待队列归调度器统一持有。仅在本轮确实能容纳首块的卡中比较负载，同分按游标轮转。
            std::vector<size_t> active(world);
            for (const auto &entry : impl->expertOwners) ++active.at(entry.second.first);
            rank = world;
            for (size_t i = 0; i < world; ++i) {
                const auto other = (impl->expertCursor + i) % world;
                if (!cmd.expertEligible.empty() && !cmd.expertEligible[other]) continue;
                if (rank == world || active[other] < active[rank]) rank = other;
                if (impl->options.expertRoundRobin) break;
            }
            if (rank == world) throw std::invalid_argument("no eligible expert worker");
        }
        if (begin) {
            if (owner != impl->expertOwners.end())
                throw std::invalid_argument("expert request already assigned");
        } else if (owner == impl->expertOwners.end() || owner->second.first != rank ||
                   owner->second.second != cmd.key.generation) {
            throw std::invalid_argument("incorrect expert request owner or generation");
        }

        // 选卡后才编码本卡可领取页数，禁止从其他卡借用余量。低层定向操作由调用方给出本卡上限。
        if (!cmd.expertRestorePages.empty()) {
            if (target || !cmd.restoreLimit || cmd.expertRestorePages.size() != world ||
                cmd.expertRestorePages[rank] > cmd.restorePages)
                throw std::invalid_argument("invalid expert prefix allowance");
            cmd.restorePages = cmd.expertRestorePages[rank];
        } else if (cmd.restoreLimit && !target) {
            throw std::invalid_argument("missing expert prefix allowances");
        }
        const auto body = protocol::EncodeCommand(cmd);
        try {
            const auto timeout = impl->options.operationTimeoutMs;
            Message reply{};
            if (cmd.op == ExecutorOp::EndRequest) {
                auto results = protocol::ExchangeRetryControl(impl->WatchWorkers(), impl->sequence, timeout,
                                                              impl->options.releaseRetry, body, rank, progress.get());
                reply = std::move(results.front());
            } else {
                const auto deadline = Clock::now() + std::chrono::milliseconds(timeout);
                const auto seq = ++impl->sequence;
                auto watch = impl->WatchWorkers();
                auto fd = impl->children[rank].fd;
                Send(fd, {Kind::ExecutorCommand, impl->session, seq, body}, deadline, &watch);
                reply = Receive(fd, deadline, &watch);
                CheckWorkerExits(watch);
                if (begin && reply.kind == Kind::ExecutorRejected)
                    throw ConfirmBeginRejection(cmd, {reply}, impl->session, seq, 1, uint32_t(rank));
                ValidateExecution(reply, impl->session, seq, uint32_t(rank), cmd);
            }

            auto result = protocol::DecodeReply(cmd, reply.payload, rank);
            if (result.vocab != impl->expertVocab) throw std::runtime_error("expert vocabulary mismatch");
            result.expertOwner = rank;
            if (begin) {
                impl->expertOwners.emplace(cmd.key.uuid, std::make_pair(rank, cmd.key.generation));
                if (!target) impl->expertCursor = (rank + 1) % world;
            } else {
                impl->expertOwners.erase(owner);
            }
            if (TraceExpertProgress())
                std::fprintf(stderr, "WEAVEINFER_EP_OWNER %s %zu %s %llu %llu %llu\n",
                             begin ? "bind" : "release", rank, RequestIdText(cmd.key.uuid).data(),
                             static_cast<unsigned long long>(cmd.key.generation),
                             static_cast<unsigned long long>(result.usage.pages),
                             static_cast<unsigned long long>(result.usage.slots));
            return result;
        } catch (const BeginRejected &) {
            throw;
        } catch (const std::exception &error) {
            impl->Fail(error.what());
            throw;
        }
    }, std::move(receipt));
}

std::vector<std::vector<ExecutorReply>> ProcessGroup::Impl::ExpertRound(
        const std::vector<std::vector<ExecutorCommand>> &plans, uint32_t width) {
    if (state != ProcessGroupState::Ready || !options.expertParallel || !expertVocab ||
        plans.size() != children.size() || this->sequence == UINT64_MAX)
        throw std::logic_error("invalid expert batch group");

    // 先核对整轮身份并生成全部帧，避免本地编码错误导致只有部分卡进入专家通信。
    const auto world = uint32_t(plans.size());
    const auto nextSequence = sequence + 1;
    std::vector<Message> frames(world);
    std::vector<std::vector<ExecutorReply>> replies(world);
    for (uint32_t rank = 0; rank < world; ++rank) {
        for (const auto &plan : plans[rank]) {
            const auto owner = expertOwners.find(plan.key.uuid);
            if (owner == expertOwners.end() || owner->second.first != rank ||
                owner->second.second != plan.key.generation)
                throw std::invalid_argument("incorrect expert plan owner or generation");
        }
        frames[rank] = {Kind::ExecutorCommand, session, nextSequence,
                        protocol::EncodeExpertBatch({rank, world, width}, plans[rank])};
    }

    try {
        sequence = nextSequence;
        auto watch = WatchWorkers();
        const auto deadline = Clock::now() + std::chrono::milliseconds(options.operationTimeoutMs);
        for (uint32_t rank = 0; rank < world; ++rank)
            Send(children[rank].fd, frames[rank], deadline, &watch);
        ReceiveGroup(watch, deadline, [&](size_t rank, const Message &message) {
            ValidateExecution(message, session, nextSequence, uint32_t(rank), frames[rank].payload);
            replies[rank] = protocol::DecodeExpertReplies({uint32_t(rank), world, width}, plans[rank],
                                                         message.payload);
            for (auto &reply : replies[rank]) {
                if (reply.vocab != expertVocab || reply.nextDraftLimit)
                    throw std::runtime_error("unexpected expert execution capability");
                reply.expertOwner = rank;
            }
        });
        // 整批通过校验后按原卡号记录，空闲卡也要有该轮专家通信的完成证据。
        if (TraceExpertProgress()) {
            for (uint32_t rank = 0; rank < world; ++rank) {
                std::fprintf(stderr, "WEAVEINFER_EP_BATCH %llu %u %u %zu\n",
                             static_cast<unsigned long long>(nextSequence), rank, width, plans[rank].size());
                for (size_t i = 0; i < plans[rank].size(); ++i) {
                    const auto &cmd = plans[rank][i];
                    const auto &reply = replies[rank][i];
                    std::fprintf(stderr, "WEAVEINFER_EP_ROW %llu %u %s %llu %u %u %llu %llu\n",
                                 static_cast<unsigned long long>(nextSequence), rank, RequestIdText(cmd.key.uuid).data(),
                                 static_cast<unsigned long long>(cmd.key.generation), cmd.start, reply.computed,
                                 static_cast<unsigned long long>(cmd.step),
                                 static_cast<unsigned long long>(reply.usage.pages));
                }
            }
        }
        return replies;
    } catch (const std::exception &error) {
        Fail(error.what());
        throw;
    }
}

std::future<std::vector<std::vector<ExecutorReply>>> ProcessGroup::ExecuteExpertBatchAsync(
        std::vector<std::vector<ExecutorCommand>> plans) {
    const auto width = protocol::ExpertRows(plans);
    return impl->Submit([this, width, plans = std::move(plans)] { return impl->ExpertRound(plans, width); });
}

std::future<std::vector<ExecutorReply>> ProcessGroup::ExecuteRoutedBatchAsync(
        std::vector<ExecutorCommand> plans, std::shared_ptr<WorkerReceipt> receipt) {
    // 先限制整个调度批次的大小。单行诊断的限制针对每张卡的应答帧，
    // 在分卡后由 ExpertRows 统一校验行字段、重复身份和 MTP 能力，再发出首帧。
    if (plans.empty() || plans.size() > kMaxLocalRequests) throw std::invalid_argument("invalid batch size");
    return impl->Submit([this, plans = std::move(plans)] {
        const auto world = impl->children.size();
        std::vector<std::vector<ExecutorCommand>> local(world);
        std::vector<std::pair<size_t, size_t>> order;
        for (const auto &cmd : plans) {
            const auto owner = impl->expertOwners.find(cmd.key.uuid);
            if (owner == impl->expertOwners.end()) throw std::invalid_argument("missing expert owner");
            const auto rank = owner->second.first;
            order.emplace_back(rank, local.at(rank).size());
            local[rank].push_back(cmd);
        }

        auto replies = impl->ExpertRound(local, protocol::ExpertRows(local));
        std::vector<ExecutorReply> result;
        result.reserve(order.size());
        for (const auto &pos : order) result.push_back(std::move(replies.at(pos.first).at(pos.second)));
        return result;
    }, std::move(receipt));
}

ExecutorReply ProcessGroup::QueryWorker(size_t rank, const ExecutorCommand &query) {
    return QueryWorkerAsync(rank, query).get();
}

std::future<ExecutorReply> ProcessGroup::QueryWorkerAsync(
        size_t rank, ExecutorCommand query, std::shared_ptr<WorkerReceipt> receipt) {
    if (query.op != ExecutorOp::QueryState) throw std::invalid_argument("expected read-only worker query");
    auto ticket = std::make_shared<Impl::WorkerQuery>();
    ticket->rank = rank;
    ticket->payload = protocol::EncodeCommand(query);
    return impl->Submit([this, rank, query = std::move(query), ticket]() -> ExecutorReply {
        if (impl->state != ProcessGroupState::Ready || impl->options.controlOnly || rank >= impl->children.size())
            throw std::invalid_argument("invalid query worker or group state");
        try {
            if (!ticket->attempts) impl->StartQuery(*ticket);
            auto &attempts = *ticket->attempts;
            auto watch = impl->WatchWorkers();
            const auto confirm = [&](size_t source, const Message &message) {
                if (attempts.policy.retries) attempts.Confirm(watch, source, query, message);
                else ValidateExecution(message, watch.session, attempts.sent.at(0), uint32_t(source), query);
            };
            if (ticket->complete) {
                confirm(rank, ticket->frame.response);
                CheckWorkerExits(watch);
                return protocol::DecodeReply(query, ticket->frame.response.payload, rank);
            }

            // 可能已读到首帧的一部分。沿用原读者及剩余补发次数，不重发首个指令。
            attempts.partial = &ticket->frame;
            auto messages = ReceiveGroup(watch, ticket->deadline, confirm, &attempts);
            return protocol::DecodeReply(query, messages[rank].payload, rank);
        } catch (const RequestQueryError &) {
            throw;
        } catch (const ExecutorFailure &error) {
            impl->Fail(error.what());
            throw;
        } catch (const std::exception &error) {
            impl->Fail("query rank " + std::to_string(rank) + ": " + error.what());
            throw std::runtime_error(impl->error);
        }
    }, std::move(receipt), nullptr, ticket);
}

/**
 * 将各卡按需查询组成单次通信事务，避免其他计算或重新分配穿插到同一组证据中。
 * @param key 必须同时指定请求及代次，禁止用 UUID 当前指向的请求代替旧代次。
 * @param receipt 由调度线程选用的完成通知。
 * @return 只读的逐卡查询结果或组故障，未找到目标不触发清理，也不增加调度额度。
 */
std::future<std::vector<RequestReference>> ProcessGroup::QueryRequestReferencesAsync(
        RequestKey key, std::shared_ptr<WorkerReceipt> receipt) {
    if (key.uuid == RequestId{} || !key.generation)
        throw std::invalid_argument("request reference query requires UUID and generation");
    auto payload = protocol::EncodeCommand({ExecutorOp::QueryState, key});
    return impl->Submit([this, key, payload = std::move(payload)]() {
        if (impl->state != ProcessGroupState::Ready || impl->options.controlOnly || impl->children.empty())
            throw std::logic_error("request reference query requires a ready GPU group");
        try {
            const auto deadline = Clock::now() + std::chrono::milliseconds(impl->options.operationTimeoutMs);
            auto messages = impl->Exchange(Kind::ExecutorCommand, Kind::ExecutorReply, payload, deadline);
            return protocol::DecodeRequestReferences(key, messages, impl->session, impl->sequence, impl->children.size());
        } catch (const std::exception &error) {
            impl->Fail(error.what());
            throw;
        }
    }, std::move(receipt));
}

std::vector<ExecutorReply> ProcessGroup::ExecuteModelBatch(const std::vector<ExecutorCommand> &plans) {
    return ExecuteModelBatchAsync(plans).get();
}

std::future<std::vector<ExecutorReply>> ProcessGroup::ExecuteModelBatchAsync(
        std::vector<ExecutorCommand> plans, std::shared_ptr<WorkerReceipt> receipt) {
    protocol::ValidatePlans(plans);
    const auto progress = receipt;
    return impl->Submit([this, plans = std::move(plans), progress]() -> std::vector<ExecutorReply> {
        if (impl->state != ProcessGroupState::Ready || impl->options.controlOnly ||
            impl->options.expertParallel || impl->children.empty())
            throw std::logic_error("executor requires a ready GPU group");
        protocol::CheckMtpPlans(plans, impl->mtpLimit);
        try {
            const auto payload = protocol::EncodeScheduledPlans(plans, impl->graphs);
            protocol::RankBatchReplies<ExecutorReply> arrivals(plans, impl->children.size());
            const auto messages = impl->Exchange(Kind::ExecutorCommand, Kind::ExecutorReply, payload,
                Clock::now() + std::chrono::milliseconds(impl->options.operationTimeoutMs), -1, {}, nullptr,
                [&](size_t rank, const Message &message) { arrivals.Observe(rank, message, progress.get()); }, true);
            auto replies = protocol::DecodeGroupPlanReplies(plans, messages, impl->children.size(), true, &arrivals);
            if (replies.front().failedSample) throw BatchSamplingFailure(std::move(replies));
            return replies;
        } catch (const BatchSamplingFailure &) {
            // 只有整组同一位置报告非有限分数且所有资源凭据完整时，才保留其余请求和通信组。
            throw;
        } catch (const ExecutorFailure &error) {
            impl->Fail(error.what());
            throw;
        } catch (const std::exception &error) {
            if (impl->state != ProcessGroupState::Failed) impl->Fail(error.what());
            throw std::runtime_error(impl->error);
        }
    }, std::move(receipt));
}

std::future<void> ProcessGroup::ExecuteReleaseBatchAsync(
        ExecutorCommand end, std::vector<ExecutorCommand> plans, std::shared_ptr<ReleaseBatchWindow> window) {
    if (!window) throw std::invalid_argument("missing release batch window");
    ValidatePlans(plans);
    return impl->Submit([this, end = std::move(end), plans = std::move(plans), window] {
        if (impl->state != ProcessGroupState::Ready || impl->options.controlOnly ||
            impl->options.expertParallel || impl->children.empty())
            throw std::logic_error("release batch requires a ready GPU group");
        protocol::CheckMtpPlans(plans, impl->mtpLimit);
        try {
            protocol::ExchangeReleaseBatch(impl->WatchWorkers(), impl->sequence, impl->options.operationTimeoutMs,
                                           impl->options.releaseRetry, end, plans, *window, impl->graphs,
                                           impl->Queries(), impl->mtpLimit);
        } catch (const ExecutorFailure &error) {
            window->Interrupt();
            impl->Fail(error.what());
            throw;
        } catch (const std::exception &error) {
            window->Interrupt();
            if (impl->state != ProcessGroupState::Failed) impl->Fail(error.what());
            throw std::runtime_error(impl->error);
        }
    }, window->done, window->first);
}

/**
 * 同一通信线程独占恢复与独立批次的两个序号，确保中间不会插入心跳或其他控制帧。
 * @param begin 已登记在途的重新准入请求。
 * @param plans 已提交的批次，不依赖待恢复的前缀。
 * @param receipt 服务事件交接凭据。异常和正常返回均只发布一次。
 * @return 两帧完成后的结果。部分发送或回执异常时隔离当前组。
 */
std::future<RestoreBatchReply> ProcessGroup::ExecuteRestoreBatchAsync(
        ExecutorCommand begin, std::vector<ExecutorCommand> plans, std::shared_ptr<WorkerReceipt> receipt) {
    const auto progress = receipt;
    return impl->Submit([this, begin = std::move(begin), plans = std::move(plans), progress] {
        if (impl->state != ProcessGroupState::Ready || impl->options.controlOnly ||
            impl->options.expertParallel || impl->children.size() < 2)
            throw std::logic_error("restore batch requires a ready TP group");
        impl->sampling.CheckBegin(begin);
        protocol::CheckMtpPlans(plans, impl->mtpLimit);
        try {
            return protocol::ExchangeRestoreBatch(impl->WatchWorkers(), impl->sequence,
                std::chrono::milliseconds(impl->options.operationTimeoutMs), begin, plans, impl->graphs, progress.get());
        } catch (const ExecutorFailure &error) {
            impl->Fail(error.what());
            throw;
        } catch (const std::exception &error) {
            impl->Fail(error.what());
            throw std::runtime_error(impl->error);
        }
    }, std::move(receipt));
}

/**
 * 在普通 TP 批次仍在途时送出唯一的续算帧。两条指令独立编号，整段由同一通信线程独占。
 * @param plans 本轮已核实的非诊断批次。
 * @param window 由控制线程按原计划行号提交或撤销，通信线程不访问请求状态。
 * @return 提前批次的独立回执。首帧发布后仍需等待本 future，任何通信异常都隔离进程组。
 */
std::future<BatchWindow::Tail> ProcessGroup::ExecuteWindowAsync(
        std::vector<ExecutorCommand> plans, std::shared_ptr<BatchWindow> window) {
    if (!window) throw std::invalid_argument("missing continuation window");
    ValidatePlans(plans);
    return impl->Submit([this, window, plans = std::move(plans)]() -> BatchWindow::Tail {
        if (impl->state != ProcessGroupState::Ready || impl->options.controlOnly ||
            impl->options.expertParallel || impl->children.empty())
            throw std::logic_error("window requires a ready TP GPU group");
        protocol::CheckMtpPlans(plans, 0);
        try {
            return ExchangeWindow(impl->WatchWorkers(), impl->sequence,
                                  std::chrono::milliseconds(impl->options.operationTimeoutMs), plans, *window, impl->graphs);
        } catch (const ExecutorFailure &error) {
            impl->Fail(error.what());
            throw;
        } catch (const std::exception &error) {
            impl->Fail(error.what());
            throw std::runtime_error(impl->error);
        }
    }, window->done, window->first);
}

std::vector<ProcessModelInfo> ProcessGroup::LoadQwen3(const std::string &directory,
        uint64_t maxTensorBytes, uint64_t maxDeviceBytes, int timeoutMs) {
    return LoadModel(directory, maxTensorBytes, maxDeviceBytes, timeoutMs, false);
}

std::vector<ProcessModelInfo> ProcessGroup::LoadQwenMoe(const std::string &directory,
        uint64_t maxTensorBytes, uint64_t maxDeviceBytes, int timeoutMs) {
    return LoadModel(directory, maxTensorBytes, maxDeviceBytes, timeoutMs, true);
}

std::vector<ProcessModelInfo> ProcessGroup::LoadModel(const std::string &directory,
        uint64_t maxTensorBytes, uint64_t maxDeviceBytes, int timeoutMs, bool moe) {
    if (directory.empty() || directory.find('\0') != std::string::npos ||
        !maxTensorBytes || !maxDeviceBytes || timeoutMs <= 0) {
        throw std::invalid_argument("invalid Qwen3 loading options");
    }
    const std::string absolute = std::filesystem::absolute(directory).string();
    if (absolute.size() > kMaxPayload - 16) {
        throw std::invalid_argument("Qwen3 model path exceeds protocol limit");
    }
    std::vector<uint8_t> payload;
    Put64(payload, maxTensorBytes);
    Put64(payload, maxDeviceBytes);
    payload.insert(payload.end(), absolute.begin(), absolute.end());

    return impl->Submit([&]() -> std::vector<ProcessModelInfo> {
        if (impl->state != ProcessGroupState::Ready || impl->options.controlOnly) {
            throw std::runtime_error("Qwen3 loading requires a ready CUDA process TP group");
        }
        try {
            if (moe && impl->options.customAllReduce) {
                throw std::invalid_argument("MoE execution requires NCCL");
            }
            if (impl->options.batchInvariant && !moe)
                throw std::invalid_argument("batch-invariant currently supports Qwen2 MoE only");
            auto replies = impl->Exchange(moe ? Kind::LoadQwenMoe : Kind::LoadQwen3, Kind::ModelLoaded, payload,
                                          Clock::now() + std::chrono::milliseconds(timeoutMs));
            const bool features = impl->options.reportCompatFeatures && !moe;
            const bool epSampling = impl->options.reportCompatFeatures && moe;
            uint32_t moeVocab = 0;
            bool withState = epSampling;
            std::vector<ProcessModelInfo> results;
            for (const auto &reply : replies) {
                const auto expectedConfig = MoeBatchInvariantConfig();
                const size_t expectedSize = impl->options.batchInvariant ? 24 + 4 * expectedConfig.size() : 20;
                if (epSampling) {
                    moeVocab = ConfirmMoeSampling(reply.payload, expectedSize, moeVocab);
                    withState = withState && Get32(reply.payload, expectedSize) == kMoeRoundDeviceV2;
                }
                if ((features ? reply.payload.size() <= expectedSize : reply.payload.size() != expectedSize + (epSampling ? 8 : 0)) ||
                    !Get32(reply.payload, 0) || (!Get64(reply.payload, 4) &&
                    (!std::getenv("WEAVEINFER_WORKER_WEIGHT_OFFLOAD") || !Get64(reply.payload, 12)))) {
                    throw std::runtime_error("invalid Qwen3 loading result");
                }
                results.push_back({Get32(reply.payload, 0), Get64(reply.payload, 4), Get64(reply.payload, 12)});
                if (epSampling && moeVocab <= 250000) results.back().enabled = {"gpu_sampling", "random_sampling"};
                if (features) {
                    try {
                        auto local = ReadCompatFeatures(reply.payload, impl->options.cudaGraph, impl->options.prefixCache);
                        const auto &root = results.front().enabled;
                        if (results.size() > 1 && (root.size() != local.size() ||
                            !std::is_permutation(root.begin(), root.end(), local.begin())))
                            throw std::runtime_error("inconsistent compatibility model across ranks");
                        results.back().enabled = std::move(local);
                    } catch (const std::exception &e) {
                        throw std::runtime_error("rank=" + std::to_string(results.size() - 1) + " " + e.what());
                    }
                }
                if (impl->options.batchInvariant) {
                    if (Get32(reply.payload, 20) != 1)
                        throw std::runtime_error("worker did not enable requested batch-invariant mode");
                    std::vector<uint32_t> actual;
                    for (size_t i = 0; i < expectedConfig.size(); ++i)
                        actual.push_back(Get32(reply.payload, 24 + 4 * i));
                    if (actual != expectedConfig)
                        throw std::runtime_error("worker batch-invariant GEMM configuration mismatch");
                    results.back().batchInvariant = true;
                    results.back().batchInvariantConfig = actual;
                }
            }
            impl->moeModel = moe;
            impl->moeSamplingVocab = moeVocab;
            impl->moeStateReplies = withState;
            return results;
        } catch (const std::exception &e) {
            impl->Fail(e.what());
            throw std::runtime_error(impl->error);
        }
    }).get();
}

std::vector<uint8_t> ProcessGroup::ReadQwen3Weight(int rank, uint32_t tensorIndex,
                                                uint64_t offset, uint32_t bytes) {
    return impl->Submit([&]() -> std::vector<uint8_t> {
        if (rank < 0 || size_t(rank) >= impl->children.size() || !bytes || bytes > kMaxPayload ||
            bytes % 2 || offset % 2) {
            throw std::invalid_argument("invalid Qwen3 readback range");
        }
        if (impl->state != ProcessGroupState::Ready || impl->options.controlOnly) {
            throw std::runtime_error("Qwen3 readback requires a ready CUDA process TP group");
        }
        std::vector<uint8_t> payload;
        Put32(payload, static_cast<uint32_t>(rank));
        Put32(payload, tensorIndex);
        Put64(payload, offset);
        Put32(payload, bytes);
        try {
            auto replies = impl->Exchange(Kind::ReadWeight, Kind::WeightData, payload,
                                          Clock::now() + std::chrono::milliseconds(impl->options.operationTimeoutMs));
            for (size_t i = 0; i < replies.size(); ++i) {
                if (replies[i].payload.size() != (i == size_t(rank) ? bytes : 0)) {
                    throw std::runtime_error("invalid Qwen3 readback response size");
                }
            }
            return std::move(replies[rank].payload);
        } catch (const std::exception &e) {
            impl->Fail(e.what());
            throw std::runtime_error(impl->error);
        }
    }).get();
}

void ProcessGroup::UnloadQwen3() {
    return impl->Submit([&]() -> void {
        if (impl->state != ProcessGroupState::Ready || impl->options.controlOnly) {
            throw std::runtime_error("Qwen3 unload requires a ready CUDA process TP group");
        }
        try {
            auto replies = impl->Exchange(Kind::UnloadQwen3, Kind::ModelUnloaded, {},
                                          Clock::now() + std::chrono::milliseconds(impl->options.operationTimeoutMs));
            for (const auto &reply : replies) {
                if (!reply.payload.empty()) {
                    throw std::runtime_error("invalid Qwen3 unload response");
                }
            }
            impl->moeModel = false;
            impl->moeSamplingVocab = 0;
            impl->moeStateReplies = false;
        } catch (const std::exception &e) {
            impl->Fail(e.what());
            throw std::runtime_error(impl->error);
        }
    }).get();
}

std::vector<std::vector<float>> ProcessGroup::ForwardQwen3Layer(uint32_t layer, uint32_t tokens,
        uint32_t hidden, uint32_t positionBegin, Qwen3LayerStage stage, const std::vector<float> &input,
        int timeoutMs) {
    if (!tokens || tokens > kQwen3MaxPromptTokens || !hidden || uint64_t(tokens) * hidden != input.size() ||
        input.size() > (kMaxPayload - 24) / 4 || positionBegin > 1048576 || uint32_t(stage) > 2 || timeoutMs <= 0) {
        throw std::invalid_argument("invalid Qwen3 layer request shape/stage/position/timeout");
    }
    std::vector<uint8_t> payload;
    for (uint32_t field : {layer, tokens, hidden, positionBegin, uint32_t(stage), uint32_t(timeoutMs)}) {
        Put32(payload, field);
    }
    for (float value : input) {
        if (!std::isfinite(value) || std::fabs(value) > 65504) {
            throw std::invalid_argument("Qwen3 layer input outside finite FP16 range");
        }
        uint32_t bits;
        memcpy(&bits, &value, sizeof(bits));
        Put32(payload, bits);
    }
    return impl->Submit([&]() -> std::vector<std::vector<float>> {
        if (impl->state != ProcessGroupState::Ready || impl->options.controlOnly) {
            throw std::runtime_error("Qwen3 forward requires a ready CUDA process TP group");
        }
        try {
            auto replies = impl->Exchange(Kind::ForwardLayer, Kind::LayerOutput, payload,
                                          Clock::now() + std::chrono::milliseconds(timeoutMs));
            std::vector<std::vector<float>> results;
            for (const auto &reply : replies) {
                if (reply.payload.size() != input.size() * 4) {
                    throw std::runtime_error("invalid Qwen3 layer output length");
                }
                std::vector<float> output(input.size());
                for (size_t i = 0; i < output.size(); ++i) {
                    uint32_t bits = Get32(reply.payload, i * 4);
                    memcpy(&output[i], &bits, sizeof(bits));
                    if (!std::isfinite(output[i])) {
                        throw std::runtime_error("nonfinite Qwen3 layer output");
                    }
                }
                results.push_back(std::move(output));
            }
            return results;
        } catch (const std::exception &error) {
            impl->Fail(error.what());
            throw std::runtime_error(impl->error);
        }
    }).get();
}

std::vector<QwenMoeLayerResult> ProcessGroup::ForwardQwenMoeLayer(uint32_t layer, uint32_t hidden,
        Qwen3LayerStage stage, const std::vector<QwenMoeLayerInput> &inputs, int timeoutMs) {
    return impl->Submit([&]() -> std::vector<QwenMoeLayerResult> {
        if (impl->state != ProcessGroupState::Ready || impl->options.controlOnly) {
            throw std::runtime_error("MoE layer requires ready CUDA workers");
        }
        if (!hidden || inputs.size() != impl->children.size() || uint32_t(stage) > 2 || timeoutMs <= 0) {
            throw std::invalid_argument("invalid MoE layer shape/stage/timeout");
        }
        std::vector<uint8_t> payload;
        for (uint32_t field : {layer, hidden, uint32_t(stage), uint32_t(inputs.size()), uint32_t(timeoutMs)}) {
            Put32(payload, field);
        }
        for (const auto &input : inputs) {
            const auto count = input.hidden.size();
            if (count % hidden || count / hidden > kQwen3MaxPromptTokens || input.positionBegin > 1048576 ||
                count > (kMaxPayload - 8) / 4 || payload.size() > kMaxPayload - 8 - count * 4) {
                throw std::invalid_argument("invalid MoE layer input/protocol size");
            }
            Put32(payload, count / hidden);
            Put32(payload, input.positionBegin);
            for (float value : input.hidden) {
                if (!std::isfinite(value) || std::fabs(value) > 65504) {
                    throw std::invalid_argument("MoE input outside finite FP16 range");
                }
                uint32_t bits;
                memcpy(&bits, &value, sizeof(bits));
                Put32(payload, bits);
            }
        }

        try {
            auto replies = impl->Exchange(Kind::ForwardMoeLayer, Kind::MoeLayerOutput, payload,
                                          Clock::now() + std::chrono::milliseconds(timeoutMs));
            std::vector<QwenMoeLayerResult> results;
            for (size_t rank = 0; rank < replies.size(); ++rank) {
                const auto &bytes = replies[rank].payload;
                QwenMoeLayerResult result;
                result.allGatherCalls = Get32(bytes, 0);
                result.reduceScatterCalls = Get32(bytes, 4);
                result.indexedDecode = Get32(bytes, 8) != 0;
                size_t offset = 12;
                for (auto target : {&result.output, &result.routerLogits, &result.routingWeights,
                                    &result.routedOutput, &result.sharedOutput}) {
                    uint32_t count = Get32(bytes, offset);
                    offset += 4;
                    if (count > (bytes.size() - offset) / 4) throw std::runtime_error("invalid MoE float response");
                    target->resize(count);
                    for (float &value : *target) {
                        uint32_t bits = Get32(bytes, offset);
                        offset += 4;
                        memcpy(&value, &bits, sizeof(bits));
                        if (!std::isfinite(value)) throw std::runtime_error("nonfinite MoE response");
                    }
                }
                for (auto target : {&result.selectedExperts, &result.expertTokens}) {
                    uint32_t count = Get32(bytes, offset);
                    offset += 4;
                    if (count > (bytes.size() - offset) / 4) throw std::runtime_error("invalid MoE index response");
                    for (uint32_t i = 0; i < count; ++i, offset += 4) target->push_back(Get32(bytes, offset));
                }
                if (offset != bytes.size() || result.output.size() != inputs[rank].hidden.size()) {
                    throw std::runtime_error("invalid MoE response length");
                }
                results.push_back(std::move(result));
            }
            return results;
        } catch (const std::exception &error) {
            impl->Fail(error.what());
            throw std::runtime_error(impl->error);
        }
    }).get();
}

std::vector<std::vector<float>> ProcessGroup::StepQwenMoe(const std::vector<QwenMoeStep> &steps,
                                                       bool graph, int timeoutMs) {
    for (const auto &step : steps)
        if (step.sampleStep) throw std::invalid_argument("device samples require a typed MoE round result");
    auto replies = RunQwenMoeRound(steps, graph, timeoutMs);
    std::vector<std::vector<float>> scores;
    for (auto &reply : replies) scores.push_back(std::move(reply.logits));
    return scores;
}

std::vector<QwenMoeResult> ProcessGroup::RunQwenMoeRound(const std::vector<QwenMoeStep> &steps,
                                                         bool graph, int timeoutMs, QwenMoeRoundState *states) {
    return impl->Submit([&]() -> std::vector<QwenMoeResult> {
        if (impl->state != ProcessGroupState::Ready || !impl->moeModel || steps.size() != impl->children.size() ||
            timeoutMs <= 0 || (graph && !impl->options.cudaGraph)) {
            throw std::invalid_argument("invalid joint MoE round state");
        }
        std::vector<uint8_t> payload;
        if (states && ((!states->ranks.empty() && states->ranks.size() != steps.size()) ||
                       std::any_of(steps.begin(), steps.end(), [](const auto &step) {
                           return step.action == QwenMoeAction::Hold || step.action == QwenMoeAction::Prepared;
                       })))
            throw std::invalid_argument("invalid MoE state tracking context");
        // 兼容路径可能回传完整词表和 16 字节 UUID，先确保结果本身放得下追加的长度标记。
        const bool withState = states && impl->moeStateReplies &&
            impl->moeSamplingVocab <= (kMaxPayload - 20 - kMoeStateTail) / 4;
        Put32(payload, steps.size());
        Put32(payload, uint32_t(graph) | (withState ? kMoeWithState : 0u));
        Put32(payload, timeoutMs);
        std::set<RequestId> roundIds;
        for (const auto &step : steps) {
            ValidateMoeStep(step, graph);
            if (step.sampleStep && (!impl->moeSamplingVocab || impl->moeSamplingVocab > 250000))
                throw std::runtime_error("missing MoE sampling capability");
            const bool identified = step.uuid != RequestId{};
            if (identified && !roundIds.insert(step.uuid).second) throw std::invalid_argument("duplicate MoE request UUID");
            Put32(payload, uint32_t(step.action) | (identified ? kMoeStepUuid : 0u) |
                           (step.sampleStep ? kMoeStepSample : 0u));
            for (uint32_t value : {step.capacity, step.positionBegin, uint32_t(step.tokenIds.size())}) Put32(payload, value);
            for (auto id : step.tokenIds) Put32(payload, id);
            Put64(payload, step.transferKey);
            Put32(payload, step.notifyPath.size());
            payload.insert(payload.end(), step.notifyPath.begin(), step.notifyPath.end());
            if (identified) payload.insert(payload.end(), step.uuid.begin(), step.uuid.end());
            PutMoeSampling(payload, step);
        }
        if (payload.size() > kMaxPayload) throw std::invalid_argument("MoE round exceeds protocol limit");
        try {
            const auto deadline = Clock::now() + std::chrono::milliseconds(timeoutMs);
            auto replies = impl->Exchange(Kind::StepMoe, Kind::MoeLogits, payload, deadline);
            std::vector<uint32_t> sizes;
            bool complete = withState;
            std::vector<QwenMoeResult> result;
            uint32_t vocabulary = 0;
            if (replies.size() != steps.size()) throw std::runtime_error("incomplete MoE round");
            for (size_t rank = 0; rank < replies.size(); ++rank) {
                auto &frame = replies[rank].payload;
                std::vector<uint8_t> state;
                if (withState) {
                    sizes.push_back(TakeMoeState(frame, state));
                    if (state.empty()) complete = false;
                }
                auto row = DecodeMoeResult(steps[rank], frame);
                frame.swap(state);
                if (row.vocab && ((vocabulary && row.vocab != vocabulary) ||
                                  (impl->moeSamplingVocab && row.vocab != impl->moeSamplingVocab)))
                    throw std::runtime_error("inconsistent MoE vocabulary");
                if (row.vocab) vocabulary = row.vocab;
                result.push_back(std::move(row));
            }

            if (states) {
                // 旧版连接和确实超出单帧的目录仍按原查询核对。保持同一次通信任务和绝对截止时间。
                if (!complete) {
                    auto queried = impl->Exchange(Kind::QueryQwen3Request, Kind::Qwen3RequestState, {}, deadline);
                    if (queried.size() != steps.size()) throw std::runtime_error("incomplete MoE states");
                    for (size_t rank = 0; rank < sizes.size(); ++rank) {
                        const auto &attached = replies[rank].payload;
                        if (queried[rank].payload.size() != sizes[rank] ||
                            (!attached.empty() && attached != queried[rank].payload))
                            throw std::runtime_error("changed MoE round state");
                    }
                    replies.swap(queried);
                }
                auto current = impl->DecodeRequestStates(replies, false, false);
                const Qwen3RequestInfo empty{};
                for (size_t rank = 0; rank < current.size(); ++rank)
                    CheckMoeProgress(steps[rank], states->ranks.empty() ? empty : states->ranks[rank], current[rank]);
                states->ranks.swap(current);
                states->inlineReply = complete;
            }
            return result;
        } catch (const std::exception &error) {
            impl->Fail(error.what());
            throw std::runtime_error(impl->error);
        }
    }).get();
}

std::vector<float> ProcessGroup::PrefillQwen3(const std::vector<uint32_t> &tokenIds,
                                            uint32_t positionBegin, int timeoutMs) {
    if (tokenIds.empty() || tokenIds.size() > kQwen3MaxPromptTokens || positionBegin > 1048576 || timeoutMs <= 0) {
        throw std::invalid_argument("invalid Qwen3 prefill request count/position/timeout");
    }
    std::vector<uint8_t> payload;
    Put32(payload, positionBegin);
    Put32(payload, uint32_t(timeoutMs));
    for (auto id : tokenIds) {
        Put32(payload, id);
    }

    return impl->Logits(Kind::PrefillQwen3, payload, timeoutMs);
}

std::vector<float> ProcessGroup::BeginQwen3Request(const std::vector<uint32_t> &tokenIds,
                                                 uint32_t capacity, uint32_t positionBegin, int timeoutMs,
                                                 int cancelFd, const std::function<bool()> &cancelled) {
    if (tokenIds.empty() || tokenIds.size() > kQwen3MaxPromptTokens || !capacity || capacity > kQwen3MaxContextTokens ||
        tokenIds.size() > capacity || positionBegin > 1048576 ||
        capacity - 1 > 1048576 - positionBegin || timeoutMs <= 0) {
        throw std::invalid_argument("invalid Qwen3 request capacity/position/timeout");
    }
    std::vector<uint8_t> payload;
    Put32(payload, positionBegin);
    Put32(payload, uint32_t(timeoutMs));
    Put32(payload, capacity);
    for (auto id : tokenIds) {
        Put32(payload, id);
    }
    return impl->Logits(Kind::BeginQwen3Request, payload, timeoutMs, cancelFd, cancelled);
}

std::optional<ExecutorReply> ProcessGroup::SampleCompatPlan(const ExecutorCommand &plan,
        const SamplingParameters &sampling, int cancelFd, const std::function<bool()> &cancelled) {
    constexpr int timeoutMs = 300000;
    auto payload = EncodeQwen3Plan(plan, std::nullopt, timeoutMs, &sampling);
    return impl->Submit([&]() -> std::optional<ExecutorReply> {
        if (impl->state != ProcessGroupState::Ready || !impl->options.reportCompatFeatures || impl->moeModel)
            throw std::runtime_error("device sampling requires a ready compatibility group");
        const bool begin = plan.phase == Phase::Prefill;
        auto kind = begin ? Kind::BeginQwen3Request : Kind::DecodeQwen3;
        if (begin && impl->options.prefixCache && cancelFd >= 0 && cancelled) kind = Kind::BeginCancellable;
        try {
            bool forwarded = false;
            auto responses = impl->Exchange(kind, Kind::PrefillLogits, payload,
                Clock::now() + std::chrono::milliseconds(timeoutMs), cancelFd, cancelled, &forwarded);
            if (!responses.empty() && responses.front().kind == Kind::ReloadCancelled) return std::nullopt;
            auto reply = DecodeCompatSamples(plan, responses, impl->children.size(), impl->options.pageSize);
            // 取消可能晚于回载表决。先核实各卡结果，再丢弃本次输出并由上层发起收尾。
            if (forwarded) return std::nullopt;
            return reply;
        } catch (const std::exception &failure) {
            impl->Fail(failure.what());
            throw std::runtime_error(impl->error);
        }
    }).get();
}

std::vector<float> ProcessGroup::ExecuteQwen3Plan(const ExecutorCommand &plan, std::optional<uint32_t> previous,
                                                   int cancelFd, const std::function<bool()> &cancelled) {
    constexpr int timeoutMs = 300000;
    auto payload = EncodeQwen3Plan(plan, previous, timeoutMs);
    if (plan.phase == Phase::Prefill)
        return impl->Logits(Kind::BeginQwen3Request, payload, timeoutMs, cancelFd, cancelled);
    return impl->Logits(Kind::DecodeQwen3, payload, timeoutMs);
}

std::vector<float> ProcessGroup::DecodeQwen3(uint32_t tokenId, int timeoutMs) {
    if (timeoutMs <= 0) {
        throw std::invalid_argument("invalid Qwen3 decode timeout");
    }
    std::vector<uint8_t> payload;
    Put32(payload, tokenId);
    Put32(payload, uint32_t(timeoutMs));
    return impl->Logits(Kind::DecodeQwen3, payload, timeoutMs);
}

std::vector<std::vector<PDRegion>> ProcessGroup::PDStorage(const PDCommand &command) {
    const auto payload = EncodePD(command);
    DecodePD(payload);
    return impl->Submit([&]() -> std::vector<std::vector<PDRegion>> {
        if (impl->state != ProcessGroupState::Ready || impl->options.controlOnly)
            throw std::runtime_error("PD storage requires ready CUDA process group");
        if (command.targetRank < -1 || command.targetRank >= int(impl->options.devices.size()) ||
            (!impl->moeModel && command.targetRank != -1))
            throw std::invalid_argument("PD target rank must address an Attention rank or the whole TP group");
        try {
            auto replies = impl->Exchange(Kind::PDStorage, Kind::PDStorageResult, payload,
                Clock::now() + std::chrono::seconds(300));
            std::vector<std::vector<PDRegion>> result;
            for (const auto &reply : replies) result.push_back(DecodePDRegions(reply.payload));
            return result;
        } catch (const std::exception &error) {
            impl->Fail(error.what());
            throw std::runtime_error(impl->error);
        }
    }).get();
}

void ProcessGroup::PDPrefill(const std::vector<uint32_t> &tokens, uint64_t key, const std::string &path) {
    if (!key || path.empty() || path.size() > 107 || tokens.empty() || tokens.size() > kQwen3MaxPromptTokens)
        throw std::invalid_argument("invalid PD prepared Prefill");
    std::vector<uint8_t> payload;
    Put64(payload, key); Put32(payload, path.size()); Put32(payload, tokens.size());
    payload.insert(payload.end(), path.begin(), path.end());
    for (auto id : tokens) Put32(payload, id);
    return impl->Submit([&]() -> void {
        if (impl->state != ProcessGroupState::Ready || impl->options.controlOnly)
            throw std::runtime_error("PD Prefill requires ready CUDA workers");
        try {
            auto replies = impl->Exchange(Kind::PDPrefill, Kind::PDPrefillDone, payload,
                Clock::now() + std::chrono::seconds(300));
            for (const auto &reply : replies) if (!reply.payload.empty()) throw std::runtime_error("invalid PD Prefill reply");
        } catch (const std::exception &error) {
            impl->Fail(error.what());
            throw std::runtime_error(impl->error);
        }
    }).get();
}

void ProcessGroup::EndQwen3Request() {
    EndQwen3RequestWithState();
}

std::vector<Qwen3RequestInfo> ProcessGroup::EndQwen3RequestWithState() {
    return impl->RequestStates(true);
}

std::vector<Qwen3RequestInfo> ProcessGroup::EndQwen3RequestWithState(const ExecutorCommand &end) {
    return impl->RequestStates(true, false, -1, -1, &end);
}

void ProcessGroup::ClearQwen3PrefixCache(int rank, int layer) {
    impl->RequestStates(false, true, rank, layer);
}

std::vector<Qwen3RequestInfo> ProcessGroup::Qwen3Requests() {
    return impl->RequestStates(false);
}

std::vector<Qwen3KVUsage> ProcessGroup::Qwen3KVUsages() {
    return impl->Submit([&]() -> std::vector<Qwen3KVUsage> {
        if (impl->state != ProcessGroupState::Ready || impl->options.controlOnly)
            throw std::runtime_error("KV pressure requires a ready CUDA group");
        try {
            auto replies = impl->Exchange(Kind::QueryQwen3KVUsage, Kind::Qwen3KVUsageState, {},
                Clock::now() + std::chrono::milliseconds(impl->options.operationTimeoutMs));
            std::vector<Qwen3KVUsage> result;
            for (const auto &reply : replies) {
                if (reply.payload.size() != 8) throw std::runtime_error("invalid KV pressure payload");
                Qwen3KVUsage usage;
                usage.totalPages = Get32(reply.payload, 0);
                usage.freePages = Get32(reply.payload, 4);
                if (usage.freePages > usage.totalPages) throw std::runtime_error("invalid KV pressure pages");
                result.push_back(usage);
            }
            return result;
        } catch (const std::exception &failure) {
            impl->Fail(failure.what());
            throw;
        }
    }).get();
}

void ProcessGroup::WatchFailure(std::shared_ptr<WorkerReceipt> receipt) {
    if (!receipt) throw std::invalid_argument("missing worker group failure receipt");
    {
        std::lock_guard<std::mutex> lock(impl->mailbox);
        if (impl->visibleState == ProcessGroupState::Ready && !impl->failureWatch) {
            impl->failureWatch = std::move(receipt);
            return;
        }
        if (impl->visibleState != ProcessGroupState::Failed)
            throw std::logic_error("worker group unavailable or already watched");
    }
    // 空闲故障可能早于控制线程进入等待，不得因迟登记漏掉已经发生的隔离。
    receipt->Publish();
}

void ProcessGroup::Stop() { StopSession(false); }
void ProcessGroup::StopForRebuild() { StopSession(true); }

/**
 * 加入本组的通信线程，再核实旧会话已经没有进程和控制连接。
 * @param rebuilding 自动重建必须保留首次强制回收超时，普通退出仍可重复收尾。
 */
void ProcessGroup::StopSession(bool rebuilding) {
    if (Impl::owner == impl.get()) throw std::logic_error("cannot stop the group on its communication thread");
    std::lock_guard<std::mutex> lifecycleLock(impl->lifecycle);
    for (auto &task : impl->CloseQueue(true)) task.run(false);
    if (impl->io.joinable()) impl->io.join();
    if (impl->wakeFd >= 0) {
        close(impl->wakeFd);
        impl->wakeFd = -1;
    }

    // 通信线程已退出。故障时仅重试尚未完成的进程回收，不再收发协议消息。
    if (!impl->children.empty() && !impl->ReapAll(true)) {
        impl->state = ProcessGroupState::Failed;
        impl->error += "; worker reap timeout";
        impl->Publish();
        throw std::runtime_error(impl->error);
    }
    impl->state = ProcessGroupState::Stopped;
    impl->Publish();
    impl->checkingDevices = false;
    impl->rebuilding = rebuilding;
    if (!rebuilding) {
        impl->deviceIds.clear();
        impl->unsafeReason.clear();
        return;
    }
    if (impl->reapTimedOut)
        throw std::runtime_error("automatic rebuild blocked by worker reap timeout: " + impl->error);
    if (!impl->unsafeReason.empty())
        throw std::runtime_error("automatic rebuild blocked: " + impl->unsafeReason);
}

ProcessGroupState ProcessGroup::State() const {
    std::lock_guard<std::mutex> lock(impl->mailbox);
    return impl->visibleState;
}

std::string ProcessGroup::LastError() const {
    std::lock_guard<std::mutex> lock(impl->mailbox);
    return impl->visibleError;
}

std::vector<ProcessWorkerInfo> ProcessGroup::Workers() const {
    std::lock_guard<std::mutex> lock(impl->mailbox);
    return impl->visibleWorkers;
}

std::vector<WorkerStopInfo> ProcessGroup::ForcedStops() const {
    std::lock_guard<std::mutex> lock(impl->mailbox);
    return impl->visibleStops;
}

} // namespace distributed
} // namespace weaveinfer

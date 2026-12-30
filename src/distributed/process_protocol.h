#ifndef WEAVEINFER_PROCESS_PROTOCOL_H
#define WEAVEINFER_PROCESS_PROTOCOL_H

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

namespace weaveinfer {
namespace distributed {
namespace protocol {

using Clock = std::chrono::steady_clock;
using Deadline = Clock::time_point;
constexpr int kWorkerFd = 3;
constexpr uint32_t kVersion = 7;
constexpr size_t kHeaderBytes = 32; ///< 四个 32 位字段及两个 64 位标识，按小端逐字段编码。
constexpr uint32_t kMaxPayload = 1024 * 1024;
// 初始化单帧预留请求标识、恢复参数、采样和控制头。变长停止词列表仍按实际大小独立检查。
constexpr uint32_t kMaxInlinePromptTokens = (kMaxPayload - 256) / sizeof(uint32_t);
/** 控制帧类型。取消帧复用所属 Begin 的会话和序号，不单独推进命令序列。 */
enum class Kind : uint32_t {
    Hello = 1, CreateId, UniqueId, Initialize, Ready,
    Ping, Pong, Shutdown, Bye, Error, AllReduce, AllReduceResult,
    LoadQwen3, ModelLoaded, ReadWeight, WeightData, UnloadQwen3, ModelUnloaded,
    ForwardLayer, LayerOutput, PrefillQwen3, PrefillLogits,
    BeginQwen3Request, DecodeQwen3, EndQwen3Request, Qwen3RequestEnded,
    QueryQwen3Request, Qwen3RequestState, ClearQwen3Prefix, Qwen3PrefixCleared,
    LoadQwenMoe, ForwardMoeLayer, MoeLayerOutput, StepMoe, MoeLogits,
    QueryQwen3KVUsage, Qwen3KVUsageState, PDStorage, PDStorageResult, PDPrefill, PDPrefillDone,
    BeginCancellable, // 与普通 Begin 负载一致，允许协调器追加一次 CancelReload。
    CancelReload,     // 仅取消仍在提交的回载。迟到时由 worker 在下一条命令前消费。
    ReloadCancelled,  // 全组放弃绑定回载目标，无 logits。协调器仍需发 End。
    ExecutorCommand, ExecutorReply, // 公共执行接口，保留所有旧指令编号。
    CancelAhead, ///< TP 组提前批次的撤销掩码，沿用该批的序号，无单独回执。
    ReleasePending, ///< 原归还尚在进行，回显首发序号和消息体。本帧不确认释放或恢复容量。
    ExecutorFailure, ///< 公共执行器的终止错误，原会话、指令序号和来源卡必须匹配。
    ExecutorRejected, ///< 执行前拒绝，未修改已有执行器或请求资源。各操作独立核对拒绝依据。
    ExecutorUnload   ///< 独立的公共模型卸载，操作由帧头标识，线上消息体必须为空。
};
/** 协调器与单个 Worker 连接上的一帧消息。来源由已核验的连接确定，批次内请求共享信封。 */
struct Message {
    Kind kind; ///< 当前协议版本的指令或应答编号，线上按 32 位小端整数编码。
    uint64_t session; ///< 本次进程组启动生成的非零会话，重建后不可沿用。
    uint64_t sequence; ///< 会话内的指令序号，关联应答及附属通知。零仅用于启动握手及启动错误。
    std::vector<uint8_t> payload; ///< 本帧独占的消息体，长度从字节数生成。请求标识、代次与进度按条目编码。
};

struct ControlTail;

/** 通信线程为本次事务借用的 Worker 身份和句柄，事务结束后才可关闭或回收。 */
struct WorkerWatch {
    int rank;   ///< 本次启动的组内编号，按此编号归属响应。
    int fd;     ///< 当前会话的非阻塞控制连接。
    int pidfd;  ///< 对应子进程的 Linux 退出监听句柄。
    int pid;    ///< 本次创建的子进程号，用于读取退出诊断。
    ControlTail *tail{}; ///< 通信线程借用本连接的迟到回执记录。无重试的独立检查可为空。
};

/** 单次控制事务的退出监控上下文；session/sequence 用于识别退出前留下的错误回复。 */
struct WaitContext {
    std::vector<WorkerWatch> workers; // 借用各 Rank 的控制连接和进程退出句柄。
    uint64_t session = 0; // 当前进程组会话，重启时更换。
    uint64_t sequence = 0; // 当前整组命令序号。
    int cancelFd = -1; ///< 可取消 Begin 或提前批次的通知描述符，未监听时为 -1。
    std::function<void()> onCancel; ///< 由通信线程在读帧等待期间转发取消或续算，不能递归监听自身。
};

/** 携带实际故障 rank 的退出异常；上层不得改写成当前正在收发的 rank。 */
class WorkerExited : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

void Put32(std::vector<uint8_t> &bytes, uint32_t value);

// 联合轮次动作最高位置位时，动作体末尾和对应应答末尾各携带 16 字节请求 UUID。
// 旧版及 P/D 帧保持原布局，旧 Worker 会在执行前拒绝未知动作。
inline constexpr uint32_t kMoeStepUuid = 0x80000000u;
uint32_t Get32(const std::vector<uint8_t> &bytes, size_t offset);
void Put64(std::vector<uint8_t> &bytes, uint64_t value);
uint64_t Get64(const std::vector<uint8_t> &bytes, size_t offset);
/** 在双方约定扩展后，Hello 的 UUID 和设备名之间包含此标记及总显存字节数。 */
inline constexpr uint32_t kHelloDeviceMemory = 0x314d5047; // GPM1

/**
 * 在已核对身份的启动帧中读取单卡硬件信息，不允许用缺失的读数选择默认档位。
 * @param payload 含固定 40 字节身份与设备 UUID 的完整 Hello 消息体。
 * @return 本卡设备总显存字节数。无设备名、标记错误或总量无效时拒绝启动。
 */
inline uint64_t HelloDeviceMemory(const std::vector<uint8_t> &payload) {
    if (payload.size() <= 52 || Get32(payload, 40) != kHelloDeviceMemory || !Get64(payload, 44))
        throw std::runtime_error("missing worker GPU memory capacity");
    return Get64(payload, 44);
}

/**
 * 普通 TP Worker 的单帧发送缓冲。只保留上一轮已编码的主机结果，不持有设备槽或请求对象。
 * 工作线程独占，归还资源、发送下一轮应答或更换会话前必须写完。失败后禁止重放。
 */
class PendingReply {
    std::vector<uint8_t> bytes; ///< 控制头和应答体的独立副本，整帧写完后清空。
    size_t sent{}; ///< 已交给本机套接字的字节数，短写时只续写剩余部分。
    Deadline deadline{}; ///< 首次发送前确定，执行续算不会重置该时限。
    int fd = -1; ///< 仅在帧未完成期间借用 Worker 的控制连接，不负责关闭。

    /** 尝试非阻塞写入，只有内核明确报告暂不可写时返回假。 */
    bool Progress(bool fragment = false);

public:
    PendingReply() = default;
    PendingReply(const PendingReply &) = delete;
    PendingReply &operator=(const PendingReply &) = delete;
    bool Pending() const { return !bytes.empty(); }
    /** 将完整结果复制到独立缓冲并尝试发送，不等待对端读取。 */
    bool Start(int connection, const Message &reply, Deadline until, bool pressureProbe = false);
    /** 仅在没有已排队的续算时调用，接收先到达的下一帧或写完上一轮结果。 */
    bool ReceiveOrDrain(Message &incoming);
    /** 检查本卡计算句柄时最多续写一次上一帧，暂时不可写则交回本卡事件循环。 */
    void Advance() { if (Pending()) Progress(); }
    /** 发送下一个应答之前按原时限写完上一帧，禁止交错两个消息体。 */
    void Drain();
};

/** 仅在进度跟踪与独立故障注入同时启用时，对多请求续算制造写端压力。 */
bool TestReplyPressure();
/** 返回本次测试唯一受压的组内卡号。未指定多卡目标或未开启诊断时返回 world。 */
size_t ReplyPressureRank(size_t world);
/** 诊断模式下短暂延迟读端，保持原事务时限和校验不变。 */
void HoldReplyReader(int fd, Deadline deadline);

void Send(int fd, const Message &message, Deadline deadline, const WaitContext *context = nullptr);
/** 只取已完整到达的帧。单读者独占连接，半帧保留给后续读取。 */
bool TryReceive(int fd, Message &message);
/**
 * Worker 在跟踪一次归还时增量读取下一帧，连接上的数据由当前线程独占消费。
 * @param fd 借用本卡的控制连接。
 * @param message 收齐后交付调用者做会话、指令号和业务校验。
 * @param finish 检查一次原句柄并在就绪时发送最终回执。返回真后不再调用。
 * @return 已读完整消息时为真。归还先完成且没有消费下一帧时为假。断连或协议错误抛异常。
 */
bool ReceiveDuringRelease(int fd, Message &message, const std::function<bool()> &finish);
Message Receive(int fd, Deadline deadline, const WaitContext *context = nullptr);
void CheckWorkerExits(const WaitContext &context);
void Validate(const Message &message, Kind kind, uint64_t session, uint64_t sequence);
std::string ErrorText(const Message &message);

} // namespace protocol
} // namespace distributed
} // namespace weaveinfer
#endif

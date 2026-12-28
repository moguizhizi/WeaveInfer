#pragma once

#include "distributed/process_allreduce.h"
#include "distributed/executor_protocol.h"
#include "distributed/worker_forward_trace.h"
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <unistd.h>

namespace weaveinfer::distributed {

/**
 * 显式启用的单 Worker Eager 归约诊断。仅用于短请求，在同一前向线程按命令收集原始向量。
 * 不改变通信顺序，不向控制连接传输张量。异常时禁止提前释放尚有设备访问的主机缓冲。
 */
class WorkerSumTrace final : public ProcessSumObserver {
    static constexpr size_t capacity = 32u << 20; ///< 每进程一次申请 32 MiB，超限停止诊断，禁止截取部分向量。
    std::filesystem::path directory; ///< 单次运行中本进程独占的证据目录，拒绝覆盖。
    char *host{};                    ///< 页锁定主机存储，在首个计算命令前申请，正常关闭时释放。
    size_t used{};                   ///< 当前命令已经安排复制的字节数，完成并写盘后才可复用。
    uint64_t sequence{};             ///< 当前控制指令序号，零表示没有绑定本线程。
    std::ostringstream records;      ///< 按提交顺序记录本条指令的输入、输出和布局。
    std::ostringstream layers;       ///< 本卡实际前向区间和层序，逐条命令清空，按序号与归约记录关联。

public:
    /**
     * 绑定本进程诊断目录，不创建额外设备流。
     * @param root 本次运行独占的输出目录，按进程号隔离各卡。
     */
    explicit WorkerSumTrace(const char *root) : directory(std::filesystem::path(root) / std::to_string(getpid())) {
        if (!std::filesystem::create_directory(directory)) throw std::runtime_error("stale worker sum trace");
    }

    /** 失败时由 Worker 进程退出回收仍可能被访问的页。 */
    ~WorkerSumTrace() override {
        if (sequence) {
            ForwardTrace() = nullptr;
            ProcessAllReduce::ObserveSums(nullptr);
        }
    }
    WorkerSumTrace(const WorkerSumTrace &) = delete;
    WorkerSumTrace &operator=(const WorkerSumTrace &) = delete;

    /**
     * 仅记录真实前向命令，排除加载预热、抢占归还与状态查询。
     * @param message 已核验会话及指令序号的命令。
     */
    void Begin(const protocol::Message &message) {
        using protocol::Kind;
        const auto &body = message.payload;
        const bool plan = message.kind == Kind::ExecutorCommand && body.size() >= 8 &&
                          protocol::Get32(body, 0) == uint32_t(ExecutorOp::ExecuteBatch) && protocol::Get32(body, 4);
        if (!plan && message.kind != Kind::BeginQwen3Request && message.kind != Kind::PrefillQwen3 &&
            message.kind != Kind::DecodeQwen3) return;

        if (sequence || !message.sequence) throw std::logic_error("invalid trace sequence");
        if (!host && cudaMallocHost(reinterpret_cast<void**>(&host), capacity) != cudaSuccess)
            throw std::runtime_error("cannot reserve sum trace");
        layers.str(std::string{});
        records.str(std::string{});
        records << (plan ? "batch" : message.kind == Kind::DecodeQwen3 ? "decode" : "prefill") << '\n';
        used = 0;
        ProcessAllReduce::ObserveSums(this);
        ForwardTrace() = &layers;
        sequence = message.sequence;
    }

    /** 复制连续向量到尚未使用的区域。输入与结果各占独立区间，层间不做等待。 */
    void Observe(const void *data, size_t count, ncclDataType_t type, cudaStream_t stream,
                 bool custom, bool output) override {
        const size_t width = type == ncclFloat16 ? 2 : type == ncclFloat32 ? 4 : 0;
        if (!sequence || stream != cudaStreamPerThread || !width || !count || count > (capacity - used) / width)
            throw std::runtime_error("invalid or oversized worker sum trace");
        const size_t bytes = count * width;
        if (cudaMemcpyAsync(host + used, data, bytes, cudaMemcpyDeviceToHost, stream) != cudaSuccess)
            throw std::runtime_error("cannot copy worker sum");
        records << (output ? "out " : "in ") << width << ' ' << count << (custom ? " ipc\n" : " nccl\n");
        used += bytes;
    }

    /** 本条诊断命令返回前确认复制完成。未记录 SUM 的命令仍保留空记录，供验收发现缺失。 */
    void Finish() {
        if (!sequence) return;
        ForwardTrace() = nullptr;
        ProcessAllReduce::ObserveSums(nullptr);
        if (cudaStreamSynchronize(cudaStreamPerThread) != cudaSuccess)
            throw std::runtime_error("cannot confirm worker sum trace");
        const auto path = directory / std::to_string(sequence);
        if (!std::filesystem::create_directory(path)) throw std::runtime_error("duplicate worker sum sequence");

        std::ofstream raw(path / "data.bin", std::ios::binary);
        raw.write(host, used);
        raw.close();
        std::ofstream index(path / "layout.txt");
        index << records.str();
        index.close();
        std::ofstream forward(path / "layers.txt");
        forward << layers.str();
        forward.close();
        if (!raw || !index || !records || !forward || !layers)
            throw std::runtime_error("cannot save worker forward trace");
        sequence = 0;
    }

    /** 所有诊断指令完成后释放本进程专有页。 */
    void Close() {
        if (sequence || (host && cudaFreeHost(host) != cudaSuccess)) throw std::runtime_error("sum trace still in use");
        host = nullptr;
    }
};
} // namespace weaveinfer::distributed

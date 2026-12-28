#pragma once

#include "devices/cuda/linear_swiglu_trace.h"
#include "fastllm.h"
#include "distributed/process_allreduce.h"
#include "distributed/executor_protocol.h"
#include "distributed/worker_forward_trace.h"
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <utility>
#include <vector>
#include <unistd.h>

namespace weaveinfer::distributed {

/**
 * 显式启用的单 Worker Eager 归约诊断。仅用于短请求，在同一前向线程按命令收集原始向量。
 * 不改变通信顺序，不向控制连接传输张量。异常时禁止提前释放尚有设备访问的主机缓冲。
 */
class WorkerSumTrace final : public ProcessSumObserver, public LinearSwigluTrace {
    static constexpr size_t capacity = 32u << 20; ///< 每进程一次申请 32 MiB，超限停止诊断，禁止截取部分向量。
    std::filesystem::path directory; ///< 单次运行中本进程独占的证据目录，拒绝覆盖。
    char *host{};                    ///< 页锁定主机存储，在首个计算命令前申请，正常关闭时释放。
    size_t used{};                   ///< 当前命令已经安排复制的字节数，完成并写盘后才可复用。
    uint64_t sequence{};             ///< 当前控制指令序号，零表示没有绑定本线程。
    std::ostringstream records;      ///< 按提交顺序记录本条指令的输入、输出和布局。
    std::ostringstream layers;       ///< 本卡实际前向区间和层序，逐条命令清空，按序号与归约记录关联。

    const bool traceMlp;            ///< 仅在单独开启稠密 MLP 诊断时借用同一页锁定区尾部。
    const bool traceNorm;           ///< 与门控专项分开采集，每次归一化记录之前已提交的归约次数。
    const bool traceHeads;          ///< 只保存逐头专项的连续 FP16 区间，与隐藏向量和门控专项互斥。
    size_t tail{capacity};          ///< 每条命令自后向前保存各层输入和激活，始终不低于归约数据末尾。
    size_t sums{};                  ///< 本条指令已经提交输出复制的归约次数，用于确定投影所在层。
    std::ostringstream mlp;         ///< 各层的实际算子路径、形状与归约次序，随当前指令清空。

    using Region = std::pair<size_t, size_t>; ///< 本命令页锁定区的字节起点和长度，复制完成后按文件顺序读取。
    std::vector<Region> gates;       ///< 门控输入和输出区间，落盘保留原先从末层到首层的顺序。
    std::vector<Region> states;      ///< 其他激活按提交顺序读取，每条命令开始前清空。
    std::ostringstream stages;       ///< 各激活的实际层号、阶段、前置归约次数和连续布局。

    /** 普通激活须为连续 FP16[1,T,H]。逐头专项还接受本卡连续的 [头数,T,D]。 */
    static bool ValidActivation(const Data &t, bool heads = false) {
        return t.dataDevice == DataDevice::CUDA && t.dataType == DataType::FLOAT16 && t.cudaData &&
               t.dims.size() == 3 && (heads ? t.dims[0] > 0 : t.dims[0] == 1) && t.dims[1] > 0 && t.dims[2] > 0 &&
               t.strides.size() == 3 && t.strides[2] == 1 && t.strides[1] == uint64_t(t.dims[2]) &&
               (t.dims[0] == 1 || t.strides[0] == uint64_t(t.dims[1]) * t.dims[2]);
    }

    /** 将本卡中间张量写入诊断区尾部。前向失败时不生成不完整的设备证据。 */
    void Capture(int layer, const char *stage, const Data &tensor) {
        const bool vector = traceNorm && tensor.dataDevice == DataDevice::CUDA && tensor.cudaData &&
                            tensor.dataType == DataType::FLOAT32 && tensor.dims.size() == 1 && tensor.dims[0] > 0 &&
                            tensor.strides.size() == 1 && tensor.strides[0] == 1;
        if (!sequence || layer < 0 || !stage || !*stage || (!vector && !ValidActivation(tensor, traceHeads)))
            throw std::runtime_error("invalid activation trace");

        const int rows = vector ? 1 : tensor.dims[1];
        const int width = tensor.dims.back();
        const size_t unit = vector ? sizeof(float) : sizeof(uint16_t);
        const size_t groups = traceHeads ? tensor.dims[0] : 1;
        const uint64_t elements = uint64_t(rows) * width;
        if (elements > (tail - used) / unit / groups)
            throw std::runtime_error("oversized activation trace");

        const size_t bytes = elements * unit * groups;
        tail -= bytes;
        if (cudaMemcpyAsync(host + tail, tensor.cudaData, bytes, cudaMemcpyDeviceToHost,
                            cudaStreamPerThread) != cudaSuccess)
            throw std::runtime_error("cannot copy activation trace");
        states.emplace_back(tail, bytes);
        stages << layer << ' ' << stage << ' ' << sums;
        if (traceHeads) stages << ' ' << groups;
        stages << ' ' << rows << ' ' << width;
        if (traceNorm) stages << (vector ? " f32" : " f16");
        stages << '\n';
    }

    /** 解绑本命令的借用入口，所有主机区间保留到设备完成。 */
    void Detach() {
        if (traceMlp) {
            ForwardActivationTrace() = nullptr;
            LinearSwigluTrace::Current() = nullptr;
        }
        if (traceNorm) ForwardNormTrace() = nullptr;
        if (traceHeads) ForwardHeadTrace() = nullptr;
        ForwardTrace() = nullptr;
        ProcessAllReduce::ObserveSums(nullptr);
    }

public:
    /**
     * 绑定本进程诊断目录，不创建额外设备流。
     * @param root 本次运行独占的输出目录，按进程号隔离各卡。
     * @param gateUp 是否额外记录 LinearSwiglu 调用及其本卡激活。
     * @param norms 是否转为采集本卡归一化，复用门控专项的有界暂存区和落盘顺序。
     * @param heads 是否采集逐头归一化相关的实际投影与旋转、门控结果。
     */
    explicit WorkerSumTrace(const char *root, bool gateUp, bool norms, bool heads)
        : directory(std::filesystem::path(root) / std::to_string(getpid())), traceMlp(gateUp),
          traceNorm(norms), traceHeads(heads) {
        if (int(traceNorm) + int(traceMlp) + int(traceHeads) > 1)
            throw std::invalid_argument("select one activation trace");
        if (!std::filesystem::create_directory(directory)) throw std::runtime_error("stale worker sum trace");
    }

    /** 失败时由 Worker 进程退出回收仍可能被访问的页。 */
    ~WorkerSumTrace() override {
        if (sequence) Detach();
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
        if (traceMlp || traceNorm || traceHeads) {
            if (LinearSwigluTrace::Current() || ForwardActivationTrace() || ForwardNormTrace() || ForwardHeadTrace())
                throw std::logic_error("nested activation trace");
            gates.clear();
            states.clear();
            stages.str(std::string{});
            mlp.str(std::string{});
            tail = capacity;
            sums = 0;
            auto &observer = traceHeads ? ForwardHeadTrace() :
                (traceNorm ? ForwardNormTrace() : ForwardActivationTrace());
            observer = [this](int layer, const char *stage, const Data &tensor) {
                Capture(layer, stage, tensor);
            };
            if (traceMlp) LinearSwigluTrace::Current() = this;
        }
        ProcessAllReduce::ObserveSums(this);
        ForwardTrace() = &layers;
        sequence = message.sequence;
    }

    /** 复制连续向量到尚未使用的区域。输入与结果各占独立区间，层间不做等待。 */
    void Observe(const void *data, size_t count, ncclDataType_t type, cudaStream_t stream,
                 bool custom, bool output) override {
        const size_t width = type == ncclFloat16 ? 2 : type == ncclFloat32 ? 4 : 0;
        if (!sequence || stream != cudaStreamPerThread || !width || !count || count > (tail - used) / width)
            throw std::runtime_error("invalid or oversized worker sum trace");
        const size_t bytes = count * width;
        if (cudaMemcpyAsync(host + used, data, bytes, cudaMemcpyDeviceToHost, stream) != cudaSuccess)
            throw std::runtime_error("cannot copy worker sum");
        records << (output ? "out " : "in ") << width << ' ' << count << (custom ? " ipc\n" : " nccl\n");
        used += bytes;
        if (output) ++sums;
    }

    /**
     * 按本卡前向流保留 Gate/Up 输入与激活，归约记录由缓冲区另一端写入。
     * @param input 连续 FP16[1,T,H]，读取发生在本层投影提交后、工作区复用前。
     * @param output 连续 FP16[1,T,K]，K 为本卡通道数。
     * @param fused 算子返回的实际路径标志。
     */
    void Submitted(const Data &input, const Data &output, bool fused) override {
        if (!traceMlp || !sequence || !ValidActivation(input) || !ValidActivation(output) ||
            input.dims[1] != output.dims[1])
            throw std::runtime_error("invalid MLP trace input");

        const uint64_t rows = input.dims[1];
        const uint64_t width = uint64_t(input.dims[2]) + output.dims[2];
        if (rows * width > (tail - used) / sizeof(uint16_t))
            throw std::runtime_error("oversized MLP trace");
        const size_t bytes = rows * width * sizeof(uint16_t);
        const size_t x = rows * input.dims[2] * sizeof(uint16_t);
        tail -= bytes;
        if (cudaMemcpyAsync(host + tail, input.cudaData, x, cudaMemcpyDeviceToHost, cudaStreamPerThread) != cudaSuccess ||
            cudaMemcpyAsync(host + tail + x, output.cudaData, bytes - x, cudaMemcpyDeviceToHost,
                            cudaStreamPerThread) != cudaSuccess)
            throw std::runtime_error("cannot copy MLP trace");
        gates.emplace_back(tail, bytes);
        mlp << sums << ' ' << rows << ' ' << input.dims[2] << ' ' << output.dims[2]
            << (fused ? " fused\n" : " separate\n");
    }

    /** 本条诊断命令返回前确认复制完成。未记录 SUM 的命令仍保留空记录，供验收发现缺失。 */
    void Finish() {
        if (!sequence) return;
        Detach();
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
        if (traceMlp) {
            std::ofstream values(path / "mlp.bin", std::ios::binary);
            for (auto it = gates.rbegin(); it != gates.rend(); ++it)
                values.write(host + it->first, it->second);
            values.close();
            std::ofstream paths(path / "mlp.txt");
            paths << mlp.str();
            paths.close();
            if (!values || !paths || !mlp) throw std::runtime_error("cannot save MLP trace");
        }
        if (traceMlp || traceNorm || traceHeads) {
            const std::string name = traceHeads ? "heads" : (traceNorm ? "norms" : "activations");
            std::ofstream tensors(path / (name + ".bin"), std::ios::binary);
            for (const auto &region : states) tensors.write(host + region.first, region.second);
            tensors.close();
            std::ofstream order(path / (name + ".txt"));
            order << stages.str();
            order.close();
            if (!tensors || !order || !stages) throw std::runtime_error("cannot save activation trace");
        }
        sequence = 0;
    }

    /** 所有诊断指令完成后释放本进程专有页。 */
    void Close() {
        if (sequence || (host && cudaFreeHost(host) != cudaSuccess)) throw std::runtime_error("sum trace still in use");
        host = nullptr;
    }
};
} // namespace weaveinfer::distributed

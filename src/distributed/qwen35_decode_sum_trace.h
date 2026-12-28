#pragma once

#include "distributed/model_executor.h"
#include "distributed/process_allreduce.h"
#include "worker_cuda.h"

#include <algorithm>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

namespace weaveinfer::distributed::qwen35 {

/**
 * 稠密进程执行器的单行 Decode 诊断。只在显式开启时借用公共 SUM 观察器。
 * 每卡独占一块页锁定主机内存。图捕获将相同流上的拷贝固化为节点，回放不调用观察器。
 * 已确认的回放或普通前向才能读出该区域；异常隔离时由退出的 Worker 回收未确认的页。
 */
class DecodeSumTrace final : public ProcessSumObserver {
    std::string directory;       ///< 本实例的逐卡输出目录，文件按请求和输入位置区分。
    ParallelConfig parallel;     ///< 加载时复制的本组身份，记录本卡编号和参与卡数。
    size_t hidden;               ///< 完整隐藏维度，每个输入或输出均为连续 FP16[1,1,H]。
    size_t vectors;              ///< 查表一次、每层两次归约，各记录本地输入与求和结果。
    uint16_t *host{};           ///< 仅在已确认图销毁且设备访问结束后显式释放。
    size_t used{};              ///< 每次捕获或普通前向重新计数，回放沿用最近一次捕获的布局。
    uint64_t epoch{};           ///< 每次成功捕获单行图加一，零表示普通前向。
    bool capturing{};           ///< 仅在准备图期间为真，跳过临时前缀及非捕获预热。

public:
    /**
     * 为一轮诊断预分配固定地址，限制每卡最多使用 64 MiB。
     * @param path 由本进程独占的目录。
     * @param group 已完成通信器身份检查的 TP 组。
     * @param width FP16 隐藏向量元素数。
     * @param layers 已校验的稠密层数。
     */
    DecodeSumTrace(std::string path, ParallelConfig group, size_t width, size_t layers)
        : directory(std::move(path)), parallel(group), hidden(width), vectors(2 + 4 * layers) {
        constexpr size_t limit = (64u << 20) / sizeof(uint16_t);
        if (directory.empty() || parallel.world < 2 || !width || !layers ||
            layers > (limit - 2) / 4 || vectors > limit / width)
            throw std::invalid_argument("invalid single-row TP sum diagnostic");
        RequireWorkerCuda(cudaMallocHost(reinterpret_cast<void **>(&host), hidden * vectors * sizeof(uint16_t)),
                          "allocate decode SUM trace");
    }
    DecodeSumTrace(const DecodeSumTrace &) = delete;
    DecodeSumTrace &operator=(const DecodeSumTrace &) = delete;

    /**
     * 只在指定前向期间绑定观察器。遇到异常先解除借用，再交还现有故障隔离流程。
     * @param capture 真表示单行图捕获，假表示普通单行解码。
     * @param forward 正式模型前向或预热捕获，在本线程内提交。
     */
    template<class Forward>
    void Record(bool capture, Forward forward) {
        if (!capture && epoch) throw std::logic_error("unexpected eager single-row SUM");
        capturing = capture;
        used = 0;
        ProcessAllReduce::ObserveSums(this);
        try {
            forward();
        } catch (...) {
            ProcessAllReduce::ObserveSums(nullptr);
            throw;
        }
        ProcessAllReduce::ObserveSums(nullptr);
        if (used != vectors) throw std::runtime_error("incomplete decode SUM trace");
        if (capture) ++epoch;
    }

    /** 用非有限哨兵覆盖上一轮完整结果，缺失的图内拷贝不能伪装成相邻轮次。 */
    void Prepare() {
        std::fill_n(host, hidden * vectors, uint16_t(0xffff));
    }

    /**
     * 获取真实 NCCL 调用前后的设备数据，不改变计算精度或在层间等待。
     * @param data 本次原地归约的 FP16[1,1,H] 缓冲区。
     * @param count 本卡完整隐藏维度。
     * @param type 当前归约类型，应为 FP16。
     * @param stream 正式前向流，保证在覆盖前完成拷贝。
     * @param custom 单行稠密归约必须使用 NCCL。
     * @param output 假表示归约前的本卡贡献，真表示归约输出。
     */
    void Observe(const void *data, size_t count, ncclDataType_t type, cudaStream_t stream,
                 bool custom, bool output) override {
        if (capturing) {
            cudaStreamCaptureStatus status{};
            RequireWorkerCuda(cudaStreamIsCapturing(stream, &status), "inspect decode capture");
            if (status == cudaStreamCaptureStatusNone) return;
            if (status != cudaStreamCaptureStatusActive) throw std::runtime_error("invalid SUM capture");
        }
        if (!data || stream != cudaStreamPerThread || custom || type != ncclFloat16 ||
            count != hidden || used >= vectors || output != bool(used % 2))
            throw std::runtime_error("inconsistent decode SUM operation");
        RequireWorkerCuda(cudaMemcpyAsync(host + used * hidden, data, hidden * sizeof(uint16_t),
                                          cudaMemcpyDeviceToHost, stream), "record decode SUM");
        ++used;
    }

    /**
     * 只在本卡前向及流完成后落盘，逐次按输入、输出顺序保存。
     * @param item 当前已通过身份校验的单行 Decode 计划。
     * @param replay 已确认的实际执行模式，必须与捕获代次一致。
     */
    void Save(const BatchItem &item, bool replay) const {
        if (used != vectors || replay != bool(epoch)) throw std::runtime_error("wrong SUM mode");
        const auto path = directory + "/sums_" + std::to_string(item.context) + "_" +
                          std::to_string(item.key.generation) + "_" + std::to_string(item.start) + ".bin";
        const uint64_t header[]{parallel.rank, parallel.world, epoch, item.context, item.key.generation,
                                item.start, hidden, vectors / 2};
        std::unique_ptr<std::FILE, decltype(&std::fclose)> file(std::fopen(path.c_str(), "wbx"), std::fclose);
        if (!file || std::fwrite(header, sizeof(header), 1, file.get()) != 1 ||
            std::fwrite(item.key.uuid.data(), item.key.uuid.size(), 1, file.get()) != 1 ||
            std::fwrite(host, hidden * vectors * sizeof(uint16_t), 1, file.get()) != 1 ||
            std::fclose(file.release()) != 0)
            throw std::runtime_error("cannot save decode SUM trace");
    }

    /** 调用方须先确认本卡流空闲并销毁图，否则保留页锁定地址直到进程退出。 */
    void Close() {
        RequireWorkerCuda(cudaFreeHost(host), "free decode SUM trace");
        host = nullptr;
    }
};

} // namespace weaveinfer::distributed::qwen35

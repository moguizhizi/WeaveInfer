#pragma once

#include "distributed/process_group.h"
#include <cuda_runtime_api.h>
#include <nccl.h>
#include <memory>

namespace weaveinfer { namespace distributed {

/**
 * Worker 在普通前向或图捕获诊断期间借用的本线程观察器。仅能按流序读取张量，不能改写设备地址。
 * 调用方持有实例，须在解绑并确认复制完成后释放主机缓冲区。图内目标地址保留到图销毁。
 */
class ProcessSumObserver {
public:
    virtual ~ProcessSumObserver() = default;

    /**
     * 在同一生产流记录一次原地 SUM 的输入或输出。
     * @param data 本次调用期间有效的连续设备向量。
     * @param count 有效元素数。
     * @param type 仅支持 FP16、FP32。
     * @param stream 本轮的本卡执行流。
     * @param custom 本次是否实际使用共享显存后端。
     * @param output 假为提交前的本卡贡献，真为归约后结果。
     */
    virtual void Observe(const void *data, size_t count, ncclDataType_t type, cudaStream_t stream,
                         bool custom, bool output) = 0;
};

/** 单机进程通信器；固定 IPC 缓冲属于通信组，晚于全部请求图释放。 */
class ProcessAllReduce {
public:
    /**
     * 集体创建通信资源并交换 IPC 句柄；失败由父进程终止整组，不局部回退。
     * @param stream 生产执行 stream；所有调用必须串行提交到它。
     * @param comm 已初始化的 NCCL 组，用于引导、较大消息和关闭屏障。
     * @param custom true 要求 TP=2、SM70+ 且至少 16 SM、双向 P2P 和原生跨卡原子能力。
     */
    ProcessAllReduce(cudaStream_t stream, ncclComm_t comm, bool custom);
    ~ProcessAllReduce();
    ProcessAllReduce(const ProcessAllReduce&) = delete;
    ProcessAllReduce &operator=(const ProcessAllReduce&) = delete;

    /**
     * 原地执行 FP32 SUM；与生产层共用，Eager/Graph 使用同一实现。
     * @param data 当前设备连续 FP32[count]，不能与通信工作区重叠。
     * @param count 正整数；custom 开启时 <=65536 元素走 IPC，其余走 NCCL。
     * 无分配、同步或 host 序号更新；运行失败终止整组，不能重试本次规约。
     */
    void Sum(float *data, size_t count);

    /**
     * 使用已核验的 Worker 通信组，将连续 FP16[count] 在当前线程默认流原地求和。
     * @param data 由调用方持有至同流消费完成的设备输出。
     * @param count 有效元素数，范围为 1 至 INT32_MAX。
     * @param group 仅借用，单卡传空时只校验布局。通信失败直接抛出。
     */
    static void SumFp16(void *data, size_t count, ncclComm_t group);

    /** 仅诊断时绑定当前前向线程的观察器。传空解除借用，禁止覆盖尚未解绑的观察器。 */
    static void ObserveSums(ProcessSumObserver *observer);

    /**
     * 同步生产 stream 后读取 GPU 实际调用次数；不能在 capture 中调用。
     * @return 组级路径、计数和本地分配字节；关闭后或屏障未完成时抛异常。
     */
    ProcessAllReduceInfo Info();

    /** 普通路径等待本卡流结束。共享显存路径另行确认所有对端停止访问并解除映射。 */
    void Close();

private:
    struct Impl;
    static void Submit(void *data, size_t count, ncclDataType_t type, ncclComm_t group,
                       cudaStream_t stream, Impl *workspace);
    std::unique_ptr<Impl> impl; ///< FP32 固定工作区和本卡流，独占到 Close 完成。
};

}} // namespace weaveinfer::distributed

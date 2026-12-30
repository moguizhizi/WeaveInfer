#pragma once

#include "worker_cuda.h"
#include "worker_graph.h"

namespace weaveinfer::distributed {

/**
 * 公共进程图的 CUDA Runtime 实现。只负责当前设备上的图句柄，由 WorkerGraph 管理调用顺序。
 * 设备执行失败时保留原错误码，正常卸载显式销毁，不在异常析构中等待通信组。
 */
class WorkerCudaGraphBackend {
    cudaGraph_t graph{};          ///< 当前流捕获的操作集合，销毁可执行实例后释放。
    cudaGraphExec_t executable{}; ///< 实例化后的本卡执行句柄，不跨模型或工作进程共享。

public:
    using Stream = cudaStream_t;

    /** 开始本线程捕获，失败时不得继续提交模型操作。 */
    void Begin(Stream stream) {
        RequireWorkerCuda(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "begin graph capture");
    }

    /** 模型在捕获中抛错时结束捕获，尽力清理废图，不覆盖最初的错误。 */
    void Abort(Stream stream) noexcept {
        cudaGraph_t abandoned{};
        cudaStreamEndCapture(stream, &abandoned);
        if (abandoned) cudaGraphDestroy(abandoned);
    }

    /** 结束捕获并实例化，任一阶段失败后均不可回放。 */
    void Instantiate(Stream stream) {
        RequireWorkerCuda(cudaStreamEndCapture(stream, &graph), "end graph capture");
#if CUDART_VERSION >= 12000
        RequireWorkerCuda(cudaGraphInstantiate(&executable, graph, 0), "instantiate graph");
#else
        RequireWorkerCuda(cudaGraphInstantiate(&executable, graph, nullptr, nullptr, 0), "instantiate graph");
#endif
    }

    /** 只提交回放，访问完成由模型执行器按本卡原有边界确认。 */
    void Launch(Stream stream) {
        RequireWorkerCuda(cudaGraphLaunch(executable, stream), "launch graph");
    }

    /** 仅在所有依赖已解除后执行，任一销毁失败时停止释放后续资源。 */
    void Destroy() {
        RequireWorkerCuda(cudaGraphExecDestroy(executable), "destroy executable graph");
        executable = nullptr;
        RequireWorkerCuda(cudaGraphDestroy(graph), "destroy captured graph");
        graph = nullptr;
    }
};

using WorkerCudaGraph = WorkerGraph<WorkerCudaGraphBackend>;

} // namespace weaveinfer::distributed

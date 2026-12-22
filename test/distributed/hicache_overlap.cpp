// 仅链接到 KV-19D 的 TP1 测试进程，正式构建不引用本文件。
#include "distributed/qwen3_layer.h"
#include <cstdlib>
#include <fstream>
#include <stdexcept>
#ifdef KV_CUPTI
#include <cupti.h>
#include <atomic>
#include <mutex>
#include <sstream>
#endif

using Executor = weaveinfer::distributed::Qwen3LayerExecutor;
using Reload = weaveinfer::hicache::Reload;
using Views = std::vector<weaveinfer::Data*>;
using Begin = std::vector<float>(Executor*, const std::vector<uint32_t>&, uint32_t, uint32_t,
                                 const std::function<bool()>&);
extern Begin RealBegin asm("__real_" BEGIN_SYMBOL);
extern Begin TestBegin asm("__wrap_" BEGIN_SYMBOL);
void RealEnd(Executor*) asm("__real_" END_SYMBOL);
void TestEnd(Executor*) asm("__wrap_" END_SYMBOL);
void RealBind(Reload*, const Views&) asm("__real_" BIND_SYMBOL);
void TestBind(Reload*, const Views&) asm("__wrap_" BIND_SYMBOL);

namespace {
/** TP1 单会话的对照信息。每个请求在进入前向时重置计数，在结束后才写证据。 */
struct Observation {
    bool serial = false; // 仅对照组在绑定后等待所有分量。
    bool profile = false; // 仅时间线采样进程启用 CUDA Profiler API。
    unsigned ordinal = 0; // 当前 worker 中从 1 起算的 Prefill 次序。
    size_t parts = 0; // 本次绑定的 K/V 分量数，无回载时为 0。
    size_t waited = 0; // 在首层计算前由对照组主动等待的分量数。
};
thread_local Observation current;

#ifdef KV_CUPTI
// 只在单请求时间线副本启用，不给计时进程加载 CUPTI。
std::mutex traceMutex;
std::ostringstream events;
std::atomic<bool> incomplete{false};

void Check(CUptiResult result) {
    if (result == CUPTI_SUCCESS) return;
    const char *reason = nullptr;
    cuptiGetResultString(result, &reason);
    throw std::runtime_error(reason ? reason : "CUPTI activity error");
}

void CUPTIAPI Allocate(uint8_t **buffer, size_t *size, size_t *limit) {
    *size = 8u << 20;
    *buffer = static_cast<uint8_t*>(std::malloc(*size));
    *limit = 0;
    if (!*buffer) incomplete = true;
}

/** 由 CUPTI 回调交还活动缓冲区。仅保留设备执行记录，丢失或损坏的记录让本次采样失败。 */
void CUPTIAPI Collect(CUcontext context, uint32_t stream, uint8_t *buffer, size_t, size_t valid) {
    try {
        std::lock_guard<std::mutex> guard(traceMutex);
        CUpti_Activity *r = nullptr;
        while (valid) {
            auto status = cuptiActivityGetNextRecord(buffer, valid, &r);
            if (status == CUPTI_ERROR_MAX_LIMIT_REACHED) break;
            Check(status);
            if (r->kind == CUPTI_ACTIVITY_KIND_MEMCPY) {
                auto m = reinterpret_cast<CUpti_ActivityMemcpy5*>(r);
                if (m->copyKind == CUPTI_ACTIVITY_MEMCPY_KIND_HTOD)
                    events << "H " << m->start << ' ' << m->end << ' ' << m->streamId << ' '
                           << m->contextId << ' ' << m->deviceId << ' ' << m->bytes << '\n';
            } else if (r->kind == CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL) {
                auto k = reinterpret_cast<CUpti_ActivityKernel9*>(r);
                events << "K " << k->start << ' ' << k->end << ' ' << k->streamId << ' '
                       << k->contextId << ' ' << k->deviceId << ' ' << (k->name ? k->name : "?") << '\n';
            }
        }
        size_t lost = 0;
        Check(cuptiActivityGetNumDroppedRecords(context, stream, &lost));
        if (lost || !events) incomplete = true;
    } catch (...) {
        incomplete = true;
    }
    std::free(buffer);
}

void BeginCapture() {
    Check(cuptiActivityRegisterCallbacks(Allocate, Collect));
    Check(cuptiActivityEnable(CUPTI_ACTIVITY_KIND_MEMCPY));
    Check(cuptiActivityEnable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL));
}

void FinishCapture() {
    Check(cuptiActivityDisable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL));
    Check(cuptiActivityDisable(CUPTI_ACTIVITY_KIND_MEMCPY));
    Check(cuptiActivityFlushAll(0));
    std::lock_guard<std::mutex> guard(traceMutex);
    const auto path = std::getenv("WEAVEINFER_HICACHE_METRICS_DIR");
    if (!path || incomplete) throw std::runtime_error("incomplete GPU events");
    std::ofstream output;
    output.exceptions(std::ios::failbit | std::ios::badbit);
    output.open(std::string(path) + "/gpu.txt");
    output << events.str();
    output.close();
}
#endif
}

/** 仅在时间线用例的目标 Prefill 开启采集。原样传递执行器、请求、位置和取消检查。 */
std::vector<float> TestBegin(Executor *executor, const std::vector<uint32_t> &ids, uint32_t capacity,
                             uint32_t position, const std::function<bool()> &cancelled) {
    if (++current.ordinal == 1) {
        const char *mode = std::getenv("KV_OVERLAP_MODE");
        if (!mode || (std::string(mode) != "serial" && std::string(mode) != "layer"))
            throw std::runtime_error("missing KV overlap mode");
        current.serial = std::string(mode) == "serial";
        current.profile = std::getenv("KV_OVERLAP_PROFILE") != nullptr;
    }
    current.parts = current.waited = 0;
#ifdef KV_CUPTI
    const bool capture = current.profile && current.ordinal == 3;
    if (capture) BeginCapture();
#endif
    auto logits = RealBegin(executor, ids, capacity, position, cancelled);
#ifdef KV_CUPTI
    if (capture) FinishCapture();
#endif
    return logits;
}

/** 两组均保留正式绑定和逐层依赖检查。串行对照在首次前向之前额外排空已有回载。 */
void TestBind(Reload *load, const Views &views) {
    RealBind(load, views);
    current.parts = views.size();
    if (current.serial) {
        for (size_t i = 0; i < views.size(); ++i) {
            load->Wait(i);
            ++current.waited;
        }
    }
}

/** 首 Token 已返回后才落盘，避免证据写入影响测量。 */
void TestEnd(Executor *executor) {
    RealEnd(executor);
    if (!current.parts) return;
    const auto path = std::getenv("WEAVEINFER_HICACHE_METRICS_DIR");
    if (!path) throw std::runtime_error("missing metrics directory");
    std::ofstream file;
    file.exceptions(std::ios::failbit | std::ios::badbit);
    file.open(std::string(path) + "/sync.txt", std::ios::app);
    file << current.ordinal << ' ' << current.parts << ' ' << current.waited << '\n';
    file.close();
}

// Linux TP1 Eager 专项。只链接到独立测试 worker，无需修改生产对象或估时器。
// GNU ld --wrap 的符号由驱动从同一构建的未解析引用读取，实际调用保留原 this 参数。
#include "distributed/qwen3_layer.h"
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <stdexcept>
#include <string>

using Executor = weaveinfer::distributed::Qwen3LayerExecutor;
using weaveinfer::hicache::Cache;
using weaveinfer::hicache::Reload;
using weaveinfer::hicache::Request;
using Managers = std::vector<weaveinfer::PagedCacheManager*>;
using Views = std::vector<weaveinfer::Data*>;
using Ids = std::vector<uint32_t>;
using Logits = std::vector<float>;
using Clock = std::chrono::steady_clock;

Logits RealBegin(Executor*, const Ids&, uint32_t, uint32_t) asm("__real_" BEGIN_SYMBOL);
Logits TestBegin(Executor*, const Ids&, uint32_t, uint32_t) asm("__wrap_" BEGIN_SYMBOL);
void RealEnd(Executor*) asm("__real_" END_SYMBOL);
void TestEnd(Executor*) asm("__wrap_" END_SYMBOL);
using PlanCall = int(Reload*, const std::shared_ptr<Cache>&, const std::shared_ptr<Request>&,
                     const Managers&, const std::vector<int>&, uint32_t, int, size_t);
extern PlanCall RealPlan asm("__real_" PLAN_SYMBOL);
extern PlanCall TestPlan asm("__wrap_" PLAN_SYMBOL);
void RealBind(Reload*, const Views&) asm("__real_" BIND_SYMBOL);
void TestBind(Reload*, const Views&) asm("__wrap_" BIND_SYMBOL);

namespace {

/** 单个 TP1 worker 只测一个目标请求。输入和输出由测试线程保留到请求结束，执行器始终归 worker。 */
struct Trial {
    size_t ordinal = 0; // 从 1 开始的本进程 BeginRequest 次序，预热请求也计入。
    size_t target = 0; // 驱动约定的唯一正式请求序号。
    Executor *executor = nullptr; // 仅在目标 BeginRequest 调用期间借用，不能跨请求持有。
    Ids companion; // 独立无历史 Prefill 的真实输入；空向量表示串行。
    Logits extra; // 独立 Prefill 输出，形状为 TP1 完整词表，非空表示已执行一次。
    Logits primary; // 目标请求首步 FP32 logits，供首 Token 回调后导出。
    int planned = -1; // 当前请求原始决策边界，-1 表示尚未规划。
    weaveinfer::hicache::Cost estimate; // 决策前的实测速率快照，只用于事后核对，不回写缓存。
    long long prefillNs = 0; // 独立计算的主机耗时，含其同步，不代表已隐藏的传输时间。
    long long beginNs = 0; // 目标 BeginRequest 耗时，含伴随计算，未含输出证据保存。
};
thread_local Trial trial;

/** 只在主请求未进入逐层计算时运行独立的无历史 Prefill，使用正式临时页池和同一套权重。 */
void RunCompanion() {
    if (trial.companion.empty()) return;
    if (!trial.executor || !trial.extra.empty()) throw std::logic_error("bad companion lifetime");
    auto start = Clock::now();
    trial.extra = trial.executor->Prefill(trial.companion, 0);
    trial.prefillNs = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count();
}

} // namespace

/**
 * 预热时准备输入，正式请求保留模型原始输出，不改写主请求、采样或全局配置。
 * @param executor 当前进程的单卡执行器。
 * @param ids 原始 Prompt ID。
 * @param capacity 原始请求容量。
 * @param position 原始起始位置。
 * @return 主请求首步完整 FP32 logits。
 */
Logits TestBegin(Executor *executor, const Ids &ids, uint32_t capacity, uint32_t position) {
    if (++trial.ordinal == 1) {
        auto target = std::getenv("KV_BENEFIT_TARGET");
        auto count = std::getenv("KV_BENEFIT_COMPANION");
        if (!target || !count) throw std::invalid_argument("missing KV benchmark parameters");
        trial.target = std::stoul(target);
        auto tokens = std::stoul(count);
        if (tokens > 2048 || trial.target <= 1) throw std::invalid_argument("invalid KV benchmark shape");
        trial.companion.assign(tokens, 23);
        if (tokens) executor->Prefill(trial.companion, 0);
    }
    if (trial.ordinal != trial.target) return RealBegin(executor, ids, capacity, position);

    trial.executor = executor;
    auto start = Clock::now();
    auto result = RealBegin(executor, ids, capacity, position);
    trial.beginNs = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count();
    trial.executor = nullptr;
    trial.primary = result;
    return result;
}

/**
 * 将真实待执行的 Token 数传给正式规划器。无回载时也在目标计算前完成相同的独立工作。
 * @param reload 本次请求的规划对象。
 * @param cache 正式 CPU 缓存及其原始标定数据。
 * @param request 本次访问的生命周期对象。
 * @param layers 各层 K/V 管理器。
 * @param ids 目标完整输入。
 * @param position 位置起点。
 * @param maximum 可恢复上限。
 * @param concurrent 原调用者已安排的并行 Token，专项要求为零。
 * @return 原规划器选择的恢复边界，不覆盖策略选择。
 */
int TestPlan(Reload *reload, const std::shared_ptr<Cache> &cache, const std::shared_ptr<Request> &request,
             const Managers &layers, const std::vector<int> &ids, uint32_t position, int maximum, size_t concurrent) {
    if (!trial.executor) return RealPlan(reload, cache, request, layers, ids, position, maximum, concurrent);
    if (concurrent || trial.planned != -1) throw std::logic_error("unexpected TP1 plan");
    trial.estimate = cache->Estimate();
    trial.planned = RealPlan(reload, cache, request, layers, ids, position, maximum, trial.companion.size());
    if (!trial.planned) RunCompanion();
    return trial.planned;
}

/**
 * 物理页绑定成功后、主请求首次读 KV 前执行独立 Prefill，原有逐层等待由主请求正常执行。
 * @param reload 已提交回载的当前请求。
 * @param views 目标请求 K/V 视图，独立计算使用自己的临时页。
 */
void TestBind(Reload *reload, const Views &views) {
    RealBind(reload, views);
    if (trial.executor) RunCompanion();
}

/**
 * 正常结束请求后才落盘，首 Token 回调之前没有日志或文件操作。
 * @param executor 由原 worker 持有的执行器。
 */
void TestEnd(Executor *executor) {
    RealEnd(executor);
    if (trial.primary.empty()) return;
    auto dir = std::getenv("WEAVEINFER_HICACHE_METRICS_DIR");
    if (!dir || trial.planned < 0 || (!trial.companion.empty() && trial.extra.size() != trial.primary.size()))
        throw std::runtime_error("incomplete KV trial");

    std::ofstream file;
    file.exceptions(std::ios::badbit | std::ios::failbit);
    file.open(std::string(dir) + "/prefill.bin", std::ios::binary);
    file << trial.planned << ' ' << trial.companion.size() << ' ' << trial.beginNs << ' '
         << trial.prefillNs << ' ' << trial.primary.size() << '\n'
         << std::setprecision(17) << trial.estimate.bytesPerMs << ' ' << trial.estimate.tokensPerMs
         << ' ' << trial.estimate.pending << '\n';
    for (const auto *values : {&trial.primary, &trial.extra}) {
        if (!values->empty()) file.write(reinterpret_cast<const char*>(values->data()), values->size() * sizeof(float));
    }
    file.close();
    trial.primary.clear();
}

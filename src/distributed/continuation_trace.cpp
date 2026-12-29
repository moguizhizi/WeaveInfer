#include "continuation_trace.h"
#include <cstdlib>
#include <string_view>

#ifdef WEAVEINFER_HAVE_NVTX3
#include <nvtx3/nvToolsExt.h>
#endif

namespace weaveinfer::distributed {
namespace {
/** 仅在独立对照进程显式启用时间线。缺少 NVTX3 时明确拒绝，不能将无标记的会话计为零重叠。 */
bool Enabled() {
    static const bool enabled = [] {
        const auto *value = std::getenv("WEAVEINFER_CONTINUATION_TIMELINE");
        if (!value || std::string_view(value) != "1" || !std::getenv("WEAVEINFER_BENCH_CONTINUATION"))
            return false;
#ifndef WEAVEINFER_HAVE_NVTX3
        throw std::runtime_error("continuation timeline requires NVTX3");
#endif
        return true;
    }();
    return enabled;
}

#ifdef WEAVEINFER_HAVE_NVTX3
/**
 * 编码同一轮的全部真实请求行，排除批次槽位重用与抢占前旧代次。
 * @param label 区分普通批次、提前批次与试排。
 * @param plans 本轮按实际下发顺序排列的命令。
 * @return 只包含请求身份与进度的临时标签，不含输入 Token。
 */
std::string Label(std::string label, const std::vector<ExecutorCommand> &plans) {
    for (const auto &p : plans) {
        label += "|";
        label += RequestIdText(p.key.uuid).data();
        label += ":" + std::to_string(p.key.generation) + ":" + std::to_string(p.start) +
                 ":" + std::to_string(p.count) + ":" + std::to_string(p.step);
    }
    return label;
}
#endif
} // namespace

ContinuationTrace::ContinuationTrace(bool batch) : pushed(batch && Enabled()) {
#ifdef WEAVEINFER_HAVE_NVTX3
    if (pushed) nvtxRangePushA("wi.worker");
#endif
}

ContinuationTrace::ContinuationTrace(const std::vector<ExecutorCommand> &current) : pushed(Enabled()) {
#ifdef WEAVEINFER_HAVE_NVTX3
    if (pushed) nvtxRangePushA(Label("wi.prepare", current).c_str());
#else
    (void)current;
#endif
}

void ContinuationTrace::MarkBatch(const std::vector<ExecutorCommand> &plans, bool ahead) {
#ifdef WEAVEINFER_HAVE_NVTX3
    if (Enabled()) nvtxMarkA(Label(ahead ? "wi.ahead" : "wi.batch", plans).c_str());
#else
    (void)plans;
    (void)ahead;
#endif
}

ContinuationTrace::~ContinuationTrace() {
#ifdef WEAVEINFER_HAVE_NVTX3
    if (pushed) nvtxRangePop();
#endif
}
} // namespace weaveinfer::distributed

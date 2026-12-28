#pragma once

#include <ostream>

namespace weaveinfer::distributed {

/**
 * 获取当前 Worker 前向线程的可选层序记录目标。
 * @return 仅在一条受诊断的计算指令内借用本卡输出流。各模型自行记录真实分派次序，
 *         不经由协调器或集合通信模块传递模型层信息，普通执行和预热时为空。
 */
inline std::ostream *&ForwardTrace() {
    static thread_local std::ostream *trace = nullptr;
    return trace;
}
} // namespace weaveinfer::distributed

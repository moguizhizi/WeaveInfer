#pragma once

#include <functional>
#include <ostream>

namespace weaveinfer { class Data; }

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

/**
 * 借用当前线程的可选中间张量诊断回调。模型提供层号和阶段，Worker 只记录顺序与形状。
 * @return 每条命令绑定期间可用的同流复制入口。回调不得保留张量或跨线程访问。
 */
inline std::function<void(int, const char *, const Data &)> &ForwardActivationTrace() {
    static thread_local std::function<void(int, const char *, const Data &)> trace;
    return trace;
}

/**
 * 取得本次指令的本卡归一化观察入口，仅在显式诊断时借用向量或激活。
 * @return 未绑定时为空，回调只在提交前向的线程内有效。
 */
inline std::function<void(int, const char *, const Data &)> &ForwardNormTrace() {
    static thread_local std::function<void(int, const char *, const Data &)> trace;
    return trace;
}

/**
 * 按本次指令借用逐头计算证据。输入和输出均来自实际执行路径，不保留设备指针。
 * @return 默认未绑定，只在本线程的多卡 Eager 逐头诊断中有效。
 */
inline std::function<void(int, const char *, const Data &)> &ForwardHeadTrace() {
    static thread_local std::function<void(int, const char *, const Data &)> trace;
    return trace;
}
} // namespace weaveinfer::distributed

#pragma once

namespace weaveinfer {
class Data;

/**
 * CUDA LinearSwiglu 提交诊断。仅由显式启用诊断的 Eager 调用线程临时绑定。
 * 观察器归调用方所有，当前算子不等待设备完成，不持有观察器或张量。
 */
class LinearSwigluTrace {
public:
    virtual ~LinearSwigluTrace() = default;

    /** 返回当前线程借用的观察器，普通执行及计算图捕获时为空。 */
    static LinearSwigluTrace *&Current() {
        static thread_local LinearSwigluTrace *observer = nullptr;
        return observer;
    }

    /**
     * 在实际提交成功后按算子调用顺序记录。调用方须在后续复用前提交同流复制。
     * @param input 本卡输入 [..., H]。
     * @param output 本卡 SiLU(Gate) × Up 输出 [..., K]。
     * @param fused 真实使用融合实现时为真，独立 Linear 与 Swiglu 时为假。
     */
    virtual void Submitted(const Data &input, const Data &output, bool fused) = 0;
};
} // namespace weaveinfer

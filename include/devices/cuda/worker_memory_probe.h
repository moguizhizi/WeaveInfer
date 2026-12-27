#pragma once

#include <cstddef>

namespace weaveinfer {

/**
 * 在单卡 Eager 预热期间记录调用线程观察到的最小空闲显存。
 * 同一线程只允许一个活动实例。采样点包括起止边界和受检 CUDA 分配成功后，
 * 不拦截库内申请，也不把其他线程的分配当成本线程的采样点。
 */
class CudaWarmupProbe {
public:
    /** 采样结束后由调用者按值读取，本次预热之外无效。 */
    struct Result {
        std::size_t total{};    ///< 绑定设备的总容量，单位字节，采样期间必须保持一致。
        std::size_t minFree{};  ///< 各次成功采样中最小的空闲字节数。
        std::size_t samples{};  ///< 包含起止边界的有效采样次数。
    };

    explicit CudaWarmupProbe(int device);
    ~CudaWarmupProbe();
    CudaWarmupProbe(const CudaWarmupProbe &) = delete;
    CudaWarmupProbe &operator=(const CudaWarmupProbe &) = delete;

    /** 分配成功或前向结束时调用，采样错误留到结束时报告，不改变原操作的结果。 */
    static void Checkpoint() noexcept;
    /** 预热同步后再采样并解除注册，任一读数异常时拒绝返回部分结果。 */
    Result Finish();

private:
    static thread_local CudaWarmupProbe *active; ///< 仅在本线程的预热作用域内借用，异常退出时清除。
    int device;        ///< 当前 Worker 绑定的 CUDA 逻辑设备号。
    Result readings;   ///< 仅当前线程写入，结束时复制给调用方。
    bool failed{};     ///< 首次设备不匹配或查询失败时置位，不允许后续读数掩盖错误。

    void Sample() noexcept;
};
}

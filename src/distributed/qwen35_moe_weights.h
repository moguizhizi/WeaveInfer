#pragma once

#include "distributed/qwen35_moe_shard_loader.h"

namespace weaveinfer::distributed {

/** 单卡 Qwen3.5 MoE 前向只读的权重视图。地址由模型持有，卸载后失效，不能单独释放。 */
struct Qwen35MoeWeight {
    std::vector<uint64_t> shape; ///< 行主序，专家按全局编号独立提供二维矩阵。
    bool fp32 = false;           ///< 归一化、卷积和线性注意力的状态参数采用 FP32，其余采用 FP16。
    size_t bytes = 0;            ///< 转换后的有效字节，不含对齐空隙。
    size_t offset = 0;           ///< 设备常驻块内偏移，目标起点按 256 字节对齐。
    const void *data = nullptr;  ///< 全部复制完成后方可交给执行器。
};

/** 进程后端单卡常驻权重。读取线程只写各自的区间，成功加载后脱离文件读取器独立生存。 */
class Qwen35MoeDeviceWeights {
public:
    /**
     * 核对本卡预算后并行读取和传输。任一目标失败时等待读取者退出并回收整块分配。
     * @param loader 仅在构造期借用的本卡读取器。
     * @param device 调用线程当前绑定的 CUDA 逻辑设备号。
     * @param readers 并行线程上限，1 到 32。
     * @param sourceLimit 单个本卡源片可占用的主机字节上限。
     * @param deviceLimit 当前 Worker 给权重的显存上限，包括对齐空隙。
     */
    Qwen35MoeDeviceWeights(const Qwen35MoeShardLoader &loader, int device, size_t readers,
                           uint64_t sourceLimit, uint64_t deviceLimit);
    ~Qwen35MoeDeviceWeights();
    Qwen35MoeDeviceWeights(const Qwen35MoeDeviceWeights &) = delete;
    Qwen35MoeDeviceWeights &operator=(const Qwen35MoeDeviceWeights &) = delete;

    /** @return 本地权重视图；绑定输出通过 lm_head.weight 别名查找，非本卡专家抛出异常。 */
    const Qwen35MoeWeight &At(const std::string &name) const;
    /** @return 去重后的本卡目标表，绑定输出不另列。 */
    const std::map<std::string, Qwen35MoeWeight> &Tensors() const { return tensors; }
    /** @return 计入 Worker 模型预算的设备常驻字节数。 */
    size_t DeviceBytes() const { return bytes; }
    /** @return 校验完成的主机实际读取字节数。 */
    uint64_t SourceBytes() const { return read; }
    /** 在归属设备上确认所有计算结束后调用。已释放时可重复调用，驱动失败抛出异常。 */
    void Release();

private:
    int device;                                    ///< 构造和卸载时绑定的本卡设备号。
    std::string output;                            ///< 输出词表实际指向的目标名。
    std::map<std::string, Qwen35MoeWeight> tensors; ///< 名称到本地视图，卸载时清空。
    uint8_t *storage = nullptr;                     ///< 本模型独占的分配，所有视图共同依赖。
    size_t bytes = 0;                               ///< 成功分配后持有的常驻字节数，释放时清零。
    uint64_t read = 0;                              ///< 加载成功时写入的源字节总量，释放时清零。
};

} // namespace weaveinfer::distributed

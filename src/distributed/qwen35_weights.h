#pragma once
#include "qwen35_checkpoint.h"

namespace weaveinfer {
class Qwen3_5Model;

namespace distributed::qwen35 {
/**
 * 在当前 Worker 设备构造稠密文本权重。调用方在预热成功后才发布模型。
 * @param model 未加载过的新实例，持有全部目标缓冲，异常时由调用方销毁。
 * @param layout 已校验的本卡分片及目标投影计划。
 * @param device 当前进程可见的 CUDA 设备号。
 * @param limit 本卡目标权重预算，按转换后的字节数检查。
 * @param weightBytes 仅成功时写入去重后的常驻权重字节数。
 * @return 全部目标写入成功后的实际分片，异常时不发布。
 */
std::vector<ShardSlice> LoadWeights(Qwen3_5Model &model, const DenseLayout &layout, int device,
                                    uint64_t limit, uint64_t &weightBytes);
} // namespace distributed::qwen35
} // namespace weaveinfer

#pragma once

#include "distributed/model_executor.h"
#include <algorithm>
#include <array>
#include <cstring>
#include <vector>

namespace weaveinfer::distributed {

/** 显式多卡采样诊断的一行主机记录。仅在该步核对期间有效，不是请求状态或控制协议帧。 */
using SamplingProof = std::array<uint64_t, 6>;
static_assert(sizeof(SamplingProof) == 6 * sizeof(uint64_t), "unexpected sampling proof padding");

/**
 * 固定按 UUID、资源代次、生成步、抽样整数、全局 ID 的顺序构造核对记录。
 * @param key 本次分配的完整身份，禁止使用本卡槽号匹配。
 * @param step 从一开始的本次生成步。
 * @param draw 真实抽样使用的高 53 位，贪心时为 UINT64_MAX。
 * @param token 已经过本卡范围校验的实际设备结果。
 * @return 六个 64 位字，UUID 占前两个，组内只做逐位相等比较。
 */
inline SamplingProof MakeSamplingProof(const RequestKey &key, uint64_t step, uint64_t draw, uint32_t token) {
    SamplingProof proof{0, 0, key.generation, step, draw, token};
    std::memcpy(proof.data(), key.uuid.data(), key.uuid.size());
    return proof;
}

/**
 * 逐卡核对同一请求同一步的执行证据。禁止用候选范围或浮点阈值接受不同的 ID。
 * @param local 本卡发出的原始证据。
 * @param observed 组内按 Rank 收到的记录，包括本卡。
 * @param world 本次校验的固定 TP 组大小。
 * @return 所有卡的记录完整、合法且与本卡完全一致时返回真。
 */
inline bool MatchingSamples(const SamplingProof &local, const std::vector<SamplingProof> &observed, uint32_t world) {
    return world > 1 && observed.size() == world && (local[0] || local[1]) && local[2] && local[3] &&
           (local[4] == UINT64_MAX || local[4] < (uint64_t{1} << 53)) &&
           std::all_of(observed.begin(), observed.end(), [&](const auto &value) { return value == local; });
}

} // namespace weaveinfer::distributed

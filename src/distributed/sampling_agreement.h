#pragma once

#include "distributed/model_executor.h"
#include "distributed/sampling_parameters.h"
#include <algorithm>
#include <array>
#include <cstring>
#include <optional>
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

/**
 * 单并发重复生成的组内一致性基准。每卡在预热时保存全组确认的本卡结果，卸载即清空。
 * 后续请求必须重新执行采样，参考 ID 只用于校验，不能作为模型输入或生成结果返回。
 */
class SamplingWarmup {
public:
    /**
     * 只接受与第一个请求相同的固定输入和参数，禁止抢占重放或并发改变本次对照。
     * @param key 本轮请求身份，要求首次分配。
     * @param prompt 由当前 Worker 接收的提示序列，预热时独立复制。
     * @param params 本请求实际采样参数，含种子。
     */
    void Begin(const RequestKey &key, const std::vector<uint32_t> &prompt, const SamplingParameters &params) {
        if (key.generation != 1 || prompt.empty() || !params.Valid())
            throw std::invalid_argument("invalid sampling comparison request");
        if (!first) {
            input = prompt;
            sampling = params;
            first = key;
            return;
        }
        if (key == *first || input != prompt || tokens.empty() || sampling.temperature != params.temperature ||
            sampling.topK != params.topK || sampling.topP != params.topP || sampling.seed != params.seed ||
            sampling.repeatPenalty != params.repeatPenalty)
            throw std::invalid_argument("changed sampling comparison request");
    }

    /**
     * 核对本卡真正选中的 ID。先检查步号，预热时全组核对成功才将本步纳入基准。
     * @param key 当前采样行的请求身份。
     * @param step 从一开始的连续生成步。
     * @param token 本次采样已同步读出的全局 ID。
     * @param confirm 预热各卡确认身份、步号、随机数与 ID 的操作，失败抛出。
     * @return 实际结果与已确认的基准一致时返回真，缺少基准或不一致时返回假。
     */
    template<class Verify>
    bool Check(const RequestKey &key, uint64_t step, uint32_t token, Verify confirm) {
        if (!first || !step || key.generation != 1) return false;
        if (!(key == *first)) return step <= tokens.size() && tokens[step - 1] == token;
        if (step != tokens.size() + 1) return false;
        confirm();
        tokens.push_back(token);
        return true;
    }

private:
    std::optional<RequestKey> first;  ///< 本次加载的首个请求，只有它能扩展一致性基准。
    std::vector<uint32_t> input;      ///< 仅用于拒绝改变提示的后续对照，不保留首个请求上下文。
    SamplingParameters sampling{};   ///< 预热参数及种子，后续请求分别初始化自己的随机流。
    std::vector<uint32_t> tokens;     ///< 按生成步保存已确认的一致 ID，不参与输入回填。
};

} // namespace weaveinfer::distributed

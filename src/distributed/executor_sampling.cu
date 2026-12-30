#include "executor_sampling.h"
#include "distributed/process_sampling.h"
#include "worker_cuda.h"
#include <cub/device/device_radix_sort.cuh>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <cmath>
#include <stdexcept>

namespace weaveinfer::distributed {
namespace {
/**
 * 单行贪心归约，非法输入通过保留 ID 报告给 Worker。
 * @param scores 本卡连续 FP32 有效分数，不含填充列。
 * @param vocab 有效列数。
 * @param output 本卡 FP32[1] 输出槽，写入嵌入层所需的精确整数 ID，非法值为 -1。
 */
__global__ void GreedyRow(const float *scores, uint32_t vocab, float *output) {
    __shared__ float maxima[256];
    __shared__ uint32_t ids[256];
    const auto lane = threadIdx.x;
    float best = -CUDART_INF_F;
    uint32_t id = UINT32_MAX;
    bool invalid = false;
    for (uint32_t col = lane; col < vocab; col += blockDim.x) {
        const float value = scores[col];
        invalid |= !isfinite(value);
        if (value > best) {
            id = col;
            best = value;
        }
    }
    maxima[lane] = best;
    ids[lane] = id;
    if (__syncthreads_or(invalid)) {
        if (lane == 0) *output = -1.0f;
        return;
    }

    for (int delta = 128; delta; delta /= 2) {
        if (lane < delta && (maxima[lane + delta] > maxima[lane] ||
            (maxima[lane + delta] == maxima[lane] && ids[lane + delta] < ids[lane]))) {
            maxima[lane] = maxima[lane + delta];
            ids[lane] = ids[lane + delta];
        }
        __syncthreads();
    }
    if (lane == 0) *output = float(ids[0]);
}

/**
 * 在有限 FP32 位模式与降序分数键间双向转换，调用者先把负零规范成正零。
 * 保留符号位，让所有非负分数排在负分数之前。非负分数只翻转低 31 位，
 * 负分数的原始位模式已按数值降序排列。再次应用同一变换即可还原。
 * @param bits 规范化后的分数位模式或排序键的高 32 位。
 * @return 对应的排序键高位或原始分数位模式。
 */
__host__ __device__ constexpr uint32_t OrderedScoreBits(uint32_t bits) {
    return bits & 0x80000000u ? bits : bits ^ 0x7fffffffu;
}

static_assert(OrderedScoreBits(0x40000000u) < OrderedScoreBits(0x3f800000u) &&
              OrderedScoreBits(0x3f800000u) < OrderedScoreBits(0u) &&
              OrderedScoreBits(0u) < OrderedScoreBits(0xbf800000u) &&
              OrderedScoreBits(0xbf800000u) < OrderedScoreBits(0xc0000000u));
static_assert(OrderedScoreBits(OrderedScoreBits(0x3f800000u)) == 0x3f800000u);

/**
 * 构造升序基数排序键，高位对应降序 FP32 分数，低位对应升序 Token ID。
 * 正负零并列。非有限值排在所有有效值之前，即使只取 Top-1 也拒绝整行。
 * @param scores 完整有效分数 FP32[vocab]。
 * @param vocab 有效列数。
 * @param keys 本卡工作区中的输入键 uint64[vocab]，零保留给非法值。
 */
__global__ void RankKeys(const float *scores, uint32_t vocab, uint64_t *keys) {
    const uint32_t id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= vocab) return;
    const uint32_t bits = __float_as_uint(scores[id]);
    const uint32_t magnitude = bits & 0x7fffffffu;
    const uint32_t rank = OrderedScoreBits(magnitude ? bits : 0u);
    keys[id] = magnitude >= 0x7f800000u ? 0 : (uint64_t(rank) << 32) | id;
}

/**
 * 在临时行上按出现次数修改历史分数。一个 ID 仅由首次出现的线程写回，避免重复 ID 竞争。
 * @param scores 已复制到本卡排序工作区的连续 FP32[vocab]，主机已检查所有历史 ID。
 * @param history 按值传入最近输出，单个线程块覆盖全部有效记录。
 * @param penalty 有限正 FP32 系数，逐次运算与 CPU 参考保持一致。
 */
__global__ void PenalizeRow(float *scores, RepeatHistory history, float penalty) {
    const uint32_t i = threadIdx.x;
    if (i >= history.count) return;
    const auto id = history.ids[i];
    for (uint32_t j = 0; j < i; ++j)
        if (history.ids[j] == id) return;

    float value = scores[id];
    for (uint32_t j = i; j < history.count; ++j) {
        if (history.ids[j] == id)
            value = value < 0 ? __fmul_rn(value, penalty) : __fdiv_rn(value, penalty);
    }
    scores[id] = value;
}

/** 逆转 RankKeys 的高位编码，正负零均恢复成正零。非法键已在调用前排除。 */
__device__ float ScoreFromKey(uint64_t key) {
    const auto rank = uint32_t(key >> 32);
    return __uint_as_float(OrderedScoreBits(rank));
}

/**
 * 按排好序的 ID 并行计算未归一化权重，减去最大值后再除温度。
 * @param scores FP32 有效分数行，不写回。惩罚路径的暂存区已复用，传空指针从排序键还原分数。
 * @param sorted 按分数及 ID 排序的 uint64[vocab]。
 * @param count Top-K 截断后保留的列数，至少一列。
 * @param temperature 有限正温度，极小值允许次优项下溢为零。
 * @param weights 复用已完成排序的输入键空间，写入 FP64[count]。
 */
__global__ void CandidateWeights(const float *scores, const uint64_t *sorted, uint32_t count,
                                 double temperature, double *weights) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count || !sorted[0]) return;
    const double peak = scores ? scores[uint32_t(sorted[0])] : ScoreFromKey(sorted[0]);
    const double score = scores ? scores[uint32_t(sorted[i])] : ScoreFromKey(sorted[i]);
    weights[i] = exp((score - peak) / temperature);
}

/**
 * 单块按排序顺序累加设备 FP64 权重，保持普通抽样的截断边界。
 * @param weights 连续权重，返回时原地替换为前缀和。
 * @param count 有效元素数。
 * @return 仅线程零读取最后一个使前缀和增长的位置，用于舍入到上界的情形。
 */
__device__ uint32_t PrefixWeights(double *weights, uint32_t count) {
    constexpr uint32_t width = 256;
    __shared__ double tile[width];
    const uint32_t lane = threadIdx.x;
    double value = lane < count ? weights[lane] : 0.0;
    double total = 0.0;
    uint32_t lastPositive = 0;
    for (uint32_t base = 0; base < count; base += width) {
        tile[lane] = value;
        const auto next = base + width + lane;
        value = next < count ? weights[next] : 0.0;
        __syncthreads();
        if (!lane) {
            const uint32_t n = count - base < width ? count - base : width;
            for (uint32_t j = 0; j < n; ++j) {
                const double sum = __dadd_rn(total, tile[j]);
                if (sum > total) lastPositive = base + j;
                total = sum;
                tile[j] = total;
            }
        }
        __syncthreads();
        if (base + lane < count) weights[base + lane] = tile[lane];
    }
    __syncthreads();
    return lastPositive;
}

/**
 * 普通抽样与 MTP 共用同一排序、温度、Top-K 和 Top-P 语义。
 * @param sorted 已排序的全局 ID 键，首项为零表示非法分数。
 * @param weights FP64[count] 临时权重，拒绝时复用作残差前缀和。
 * @param count Top-K 截断后的列数。
 * @param topP 累计概率阈值。
 * @param uniform 候选抽样、普通采样或拒绝后补采样的随机数。
 * @param output 设备 FP32[1] 输出，负值表示错误。
 * @param mtp 预测时保存 q，验证时按 p/q 接受或按正残差补采样。
 */
__global__ void SelectCandidate(const uint64_t *sorted, double *weights, uint32_t count,
                                double topP, double uniform, float *output, MtpSamplingRow mtp) {
    const uint32_t lane = threadIdx.x;
    if (!sorted[0]) {
        if (!lane) *output = -1.0f;
        return;
    }

    uint32_t lastPositive = PrefixWeights(weights, count);
    double total = weights[count - 1];
    if (topP < 1.0) {
        const double limit = topP * total;
        uint32_t first = 0, end = count - 1;
        while (first < end) {
            const auto mid = first + (end - first) / 2;
            if (weights[mid] < limit) first = mid + 1;
            else end = mid;
        }
        lastPositive = first;
        total = weights[first];
        count = first + 1;
    }
    if (mtp.probabilities) {
        const bool verify = mtp.candidate != UINT32_MAX;
        if (verify && !(mtp.probabilities[mtp.candidate] > 0)) {
            if (!lane) *output = -2.0f;
            return;
        }
        // 截断后支持集可能不同。先让全块读完 q(x)，再按唯一的全局 ID 覆盖 q。
        __syncthreads();
        bool accepted = false;
        for (uint32_t i = lane; i < count; i += blockDim.x) {
            const uint32_t id = uint32_t(sorted[i]);
            const double p = (weights[i] - (i ? weights[i - 1] : 0.0)) / total;
            if (!verify) {
                mtp.probabilities[id] = p;
            } else {
                const double q = mtp.probabilities[id];
                if (id == mtp.candidate) accepted = p >= q || mtp.acceptance < p / q;
                mtp.probabilities[id] = p > q ? p - q : 0.0;
            }
        }
        if (__syncthreads_or(accepted)) {
            if (!lane) *output = float(mtp.candidate);
            return;
        }

        if (verify) {
            // x 不在主模型支持集时也进入这里。残差只可能在 p 的支持集上为正。
            for (uint32_t i = lane; i < count; i += blockDim.x)
                weights[i] = mtp.probabilities[uint32_t(sorted[i])];
            __syncthreads();
            lastPositive = PrefixWeights(weights, count);
            total = weights[count - 1];
            if (!(total > 0.0)) {
                if (!lane) *output = -2.0f;
                return;
            }
        }
    }
    if (lane) return;
    const double target = uniform * total;
    uint32_t first = 0, end = count;
    while (first < end) {
        const auto mid = first + (end - first) / 2;
        if (weights[mid] <= target) first = mid + 1;
        else end = mid;
    }
    *output = float(uint32_t(sorted[first < count ? first : lastPositive]));
}

/** 设备错误交给 Worker，禁止继续使用未经确认的 ID。 */
void Check(cudaError_t status) {
    RequireWorkerCuda(status, "CUDA sampling");
}
} // namespace

SamplingWorkspace PlanSampling(uint32_t vocab, size_t draftRows) {
    if (!vocab || vocab > 250000) throw std::invalid_argument("invalid sampling vocabulary");
    const size_t stride = ((sizeof(uint64_t) * vocab + 255) / 256) * 256;
    size_t temporary = 0;
    uint64_t *keys = nullptr;
    Check(cub::DeviceRadixSort::SortKeys(nullptr, temporary, keys, keys, int(vocab), 0, 64, cudaStreamPerThread));
    if (!temporary || temporary > SIZE_MAX - 2 * stride || draftRows > (SIZE_MAX - temporary - 2 * stride) / stride)
        throw std::runtime_error("invalid sampling workspace");
    return {vocab, stride, temporary, draftRows};
}

/** 本卡分数就绪后共用的选择、广播与校验过程。调用方保证输入已按全局词表排列。 */
static uint32_t SampleScores(const SamplingGroup &group, const float *scores, uint32_t vocab, float *output,
                             const SamplingParameters &params, double uniform,
                             const SamplingWorkspace &plan, void *scratch, std::vector<float> *trace,
                             const DeviceBuffer *dependency, const RepeatHistory &history, MtpSamplingRow mtp = {}) {
    if (!scores || !output || !vocab || vocab > 250000 || !params.Valid() || !(uniform >= 0.0 && uniform < 1.0))
        throw std::invalid_argument("invalid device sampling input");
    if (mtp.probabilities && (!group.NeedsDraw(params) || group.CpuReference() ||
        !(mtp.acceptance >= 0 && mtp.acceptance < 1) || (mtp.candidate != UINT32_MAX && mtp.candidate >= vocab)))
        throw std::invalid_argument("invalid random mtp row");
    const bool adjust = group.Samples() && params.Penalizes() && history.count;
    if (history.count > RepeatHistory::window) throw std::invalid_argument("invalid sampling history size");
    for (uint32_t i = 0; i < history.count; ++i)
        if (history.ids[i] >= vocab) throw std::invalid_argument("sampling history outside vocabulary");
    if ((group.NeedsDraw(params) || adjust) && (!scratch || plan.vocab != vocab || !plan.temporary ||
        plan.stride != ((sizeof(uint64_t) * vocab + 255) / 256) * 256 || plan.temporary > SIZE_MAX - 2 * plan.stride ||
        plan.draftRows > (SIZE_MAX - plan.temporary - 2 * plan.stride) / plan.stride))
        throw std::invalid_argument("invalid device sampling workspace");
    if (!group.Samples() && (uniform != 0.0 || scratch))
        throw std::invalid_argument("unexpected sampling state on receiving rank");

    if (trace) trace->resize(vocab);
    if (dependency && dependency->wait) dependency->wait();
    // 固定输入对照中的主机路径使用相同有效词表、请求历史与抽样值。
    // 只有根卡读回 FP32[vocab]，设备槽仍是后续广播和下一步 Decode 唯一的结果来源。
    float hostId;
    if (group.CpuReference()) {
        std::vector<float> raw(vocab);
        Check(cudaMemcpyAsync(raw.data(), scores, sizeof(float) * vocab, cudaMemcpyDeviceToHost, cudaStreamPerThread));
        Check(cudaStreamSynchronize(cudaStreamPerThread));
        try {
            hostId = float(SampleCpuRow(raw, params, uniform, history));
        } catch (const NonfiniteCpuLogits &) {
            // 有限的原始分数也可能在重复惩罚后溢出。沿用设备的失败标记，其他异常仍上抛。
            hostId = -1.0f;
        }
        Check(cudaMemcpyAsync(output, &hostId, sizeof(hostId), cudaMemcpyHostToDevice, cudaStreamPerThread));
    } else if (group.Samples()) {
        auto *base = static_cast<uint8_t *>(scratch);
        const float *effective = scores;
        if (adjust) {
            // 第二段键区在生成输入键之前空闲。所有操作同流，排序开始后无需再访问该临时分数行。
            auto *copy = reinterpret_cast<float *>(base + plan.stride);
            Check(cudaMemcpyAsync(copy, scores, sizeof(float) * vocab, cudaMemcpyDeviceToDevice, cudaStreamPerThread));
            PenalizeRow<<<1, RepeatHistory::window, 0, cudaStreamPerThread>>>(copy, history, float(params.repeatPenalty));
            Check(cudaGetLastError());
            effective = copy;
        }
        if (params.temperature == 0) {
            GreedyRow<<<1, 256, 0, cudaStreamPerThread>>>(effective, vocab, output);
        } else {
            auto *keys = reinterpret_cast<uint64_t *>(base);
            auto *sorted = reinterpret_cast<uint64_t *>(base + plan.stride);
            auto *weights = reinterpret_cast<double *>(base);
            auto bytes = plan.temporary;
            const uint32_t count = params.topK && params.topK < vocab ? params.topK : vocab;
            RankKeys<<<(vocab + 255) / 256, 256, 0, cudaStreamPerThread>>>(effective, vocab, keys);
            Check(cudaGetLastError());
            Check(cub::DeviceRadixSort::SortKeys(base + plan.stride * (2 + plan.draftRows), bytes, keys, sorted, int(vocab),
                                                  0, 64, cudaStreamPerThread));
            CandidateWeights<<<(count + 255) / 256, 256, 0, cudaStreamPerThread>>>(
                adjust ? nullptr : scores, sorted, count, params.temperature, weights);
            Check(cudaGetLastError());
            if (mtp.probabilities && mtp.candidate == UINT32_MAX)
                Check(cudaMemsetAsync(mtp.probabilities, 0, sizeof(double) * vocab, cudaStreamPerThread));
            SelectCandidate<<<1, 256, 0, cudaStreamPerThread>>>(sorted, weights, count, params.topP, uniform, output, mtp);
        }
        Check(cudaGetLastError());
    }
    // 两种根卡路径均从设备槽广播，不经协调器回传 ID。
    group.Publish(output);

    float id = -2.0f;
    Check(cudaMemcpyAsync(&id, output, sizeof(id), cudaMemcpyDeviceToHost, cudaStreamPerThread));
    if (trace) {
        Check(cudaMemcpyAsync(trace->data(), scores, sizeof(float) * vocab,
                              cudaMemcpyDeviceToHost, cudaStreamPerThread));
    }
    Check(cudaStreamSynchronize(cudaStreamPerThread));
    // 两种采样核只在发现非有限输入时写 -1。必须先确认广播、回读与流同步成功。
    if (id == -1.0f) throw NonfiniteLogits();
    if (!(id >= 0 && id < vocab) || id != float(uint32_t(id)))
        throw std::runtime_error("invalid sampled token or nonfinite model logits");
    return uint32_t(id);
}

uint32_t SelectDraftToken(const SamplingGroup &group, const float *scores, uint32_t vocab, float *output) {
    return SampleScores(group, scores, vocab, output, SamplingParameters{}, 0.0, {}, nullptr, nullptr, nullptr, {});
}

uint32_t SampleDraftToken(const SamplingGroup &group, const float *scores, float *output,
                          const SamplingParameters &params, double uniform, const SamplingWorkspace &plan,
                          void *scratch, const RepeatHistory &history, size_t index) {
    MtpSamplingRow draft{};
    if (group.Samples()) draft.probabilities = plan.Draft(scratch, index);
    return SampleScores(group, scores, plan.vocab, output, params, uniform, plan, scratch,
                        nullptr, nullptr, history, draft);
}

uint32_t SampleDeviceRow(const SamplingGroup &group, const LogitsView &view, float *output,
                         const SamplingParameters &params, double uniform,
                         const SamplingWorkspace &plan, void *scratch, std::vector<float> *trace,
                         const RepeatHistory &history, MtpSamplingRow verification) {
    if (view.rows.size() != 1 || !view.buffer.data || view.vocabBegin || view.stride < view.vocabCount ||
        view.buffer.bytes < sizeof(float) * view.vocabCount)
        throw std::invalid_argument("invalid device sampling view");
    if (verification.probabilities && verification.candidate == UINT32_MAX)
        throw std::invalid_argument("missing verification candidate");
    return SampleScores(group, static_cast<const float *>(view.buffer.data.get()), view.vocabCount,
                        output, params, uniform, plan, scratch, trace, &view.buffer, history, verification);
}
}

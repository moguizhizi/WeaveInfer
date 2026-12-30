#include "distributed/mtp.h"
#include "distributed/qwen3_shard_loader.h"
#include "distributed/qwen35_moe_shard_loader.h"
#include "weight_validation.h"
#include "executor_protocol.h"
#include "qwen35_checkpoint.h"
#include <algorithm>
#include <limits>
#include <utility>

namespace weaveinfer::distributed {

namespace {
/**
 * 核对普通 TP 常驻路径的加载回执。每卡按原始索引独立重建分片，既检查稠密权重，
 * 也检查路由专家与共享专家的实际区间。仅重读元数据，不在协调进程读取权重数据。
 * @param cmd 显式批次入口的加载指令，禁用前缀和预测。
 * @param devices 按逻辑 Rank 排列的设备，包含容量不足的成员。
 * @param replies 按连接归属排列的已解码回执，只跳过明确报告容量不足的卡。
 * @param model 要求的分片类型，防止兼容加载器自动识别的其他架构被接受。
 */
void ValidateFullAttentionTP(const ExecutorCommand &cmd, const std::vector<int> &devices,
                             const std::vector<std::optional<ExecutorReply>> &replies, ShardModel model) {
    if (cmd.prefix || cmd.mtp || devices.size() > size_t(std::numeric_limits<int>::max()))
        throw std::runtime_error("unsupported scheduled TP load configuration");
    const int world = static_cast<int>(devices.size());
    for (int rank = 0; rank < world; ++rank) {
        if (!replies[rank]) continue;
        const auto &reply = *replies[rank];
        const auto where = "rank=" + std::to_string(rank) + " gpu=" + std::to_string(devices[rank]) + " ";
        const Qwen3ShardLoader source(cmd.modelDir, rank, world, model);
        const auto &plan = source.Plan();
        if (plan.model != model || !plan.forwardUnsupportedReason.empty() || reply.vocab != plan.vocabSize)
            throw std::runtime_error(where + "scheduled TP model mismatch");
        if (!reply.prefill || reply.kvPages < ContextPages(cmd.contextLimit) ||
            reply.kvPages > uint64_t(ContextPages(cmd.contextLimit)) * cmd.requestSlots ||
            reply.rankKVPools.size() != 1 || reply.rankKVPools.front().size() != plan.layerCount)
            throw std::runtime_error(where + "invalid scheduled TP capacity");
        const auto &pools = reply.rankKVPools.front();
        for (size_t i = 0; i < pools.size(); ++i) {
            const auto &pool = pools[i];
            if (pool.layer != i || pool.keys != reply.kvPages || pool.values != reply.kvPages ||
                pool.keyPageTokens != 128 || pool.valuePageTokens != 128)
                throw std::runtime_error(where + "scheduled TP pool mismatch at layer " + std::to_string(i));
        }

        size_t index = 0;
        for (const auto &tensor : plan.tensors) {
            for (const auto &expected : tensor.slices) {
                if (index == reply.weights.size())
                    throw std::runtime_error(where + "missing TP weight " + expected.source);
                const auto &actual = reply.weights[index++];
                if (expected.source != actual.source || expected.rowBegin != actual.rowBegin ||
                    expected.rowEnd != actual.rowEnd || expected.columnBegin != actual.columnBegin ||
                    expected.columnEnd != actual.columnEnd)
                    throw std::runtime_error(where + "TP weight mismatch " + expected.source);
            }
        }
        if (index != reply.weights.size()) throw std::runtime_error(where + "unexpected TP weight");
    }
}

/**
 * 按连接绑定的逻辑 Rank 复算整组 MoE 源区间。执行器能力已在解码时逐卡核对。
 * @param cmd 已解码的原始模型加载请求。
 * @param devices 按组内编号排列的实际设备号，不用物理卡号分配专家。
 * @param replies 成功加载的卡携带回执，容量不足的空项仍占用原来的 Rank。
 */
void ValidateMoe(const ExecutorCommand &cmd, const std::vector<int> &devices,
                 const std::vector<std::optional<ExecutorReply>> &replies) {
    if (devices.size() > size_t(std::numeric_limits<int>::max()) ||
        (cmd.mtp && devices.size() != 1))
        throw std::runtime_error("unsupported Qwen3.5 MoE load configuration");
    if (std::none_of(replies.begin(), replies.end(), [](const auto &r) { return r.has_value(); })) return;

    const Qwen35MoeShardLoader expected(cmd.modelDir, 0, 1, cmd.mtp);
    const auto world = static_cast<int>(devices.size());
    for (int rank = 0; rank < world; ++rank) {
        if (!replies[rank]) continue;
        const auto &reply = *replies[rank];
        const auto where = "rank=" + std::to_string(rank) + " gpu=" + std::to_string(devices[rank]) + " ";
        if (LocalMtpLimit(reply.enabled, cmd.mtp) != expected.Plan().draftLimit)
            throw std::runtime_error(where + "unexpected MoE prediction limit");
        if (reply.vocab != expected.Plan().vocab)
            throw std::runtime_error(where + "MoE vocabulary expected=" + std::to_string(expected.Plan().vocab) +
                                     " actual=" + std::to_string(reply.vocab));
        if (!reply.prefill || reply.kvPages < ContextPages(cmd.contextLimit) ||
            reply.kvPages > uint64_t(ContextPages(cmd.contextLimit)) * cmd.requestSlots)
            throw std::runtime_error(where + "invalid MoE cache or Prefill limits");

        if (!reply.rankKVPools.empty()) {
            const auto &pools = reply.rankKVPools.front();
            const auto &plan = expected.Plan();
            if (pools.size() != plan.fullLayers)
                throw std::runtime_error(where + "unexpected MoE KV pool count");
            for (const auto &pool : pools) {
                if (pool.layer >= plan.layers.size() || !plan.layers[pool.layer].full)
                    throw std::runtime_error(where + "invalid MoE KV layer=" + std::to_string(pool.layer));
                if ((pool.keyPageTokens || pool.valuePageTokens) &&
                    (pool.keyPageTokens != 128 || pool.valuePageTokens != 128))
                    throw std::runtime_error(where + "unexpected MoE KV page length");
                if (std::max(pool.keys, pool.values) > uint64_t(ContextPages(cmd.contextLimit)) * cmd.requestSlots)
                    throw std::runtime_error(where + "oversized MoE KV pool");
            }
        }

        const auto slices = expected.WeightReport(rank, world);
        const auto describe = [](const ShardSlice &s) {
            return s.source + " rows=[" + std::to_string(s.rowBegin) + "," + std::to_string(s.rowEnd) +
                   ") cols=[" + std::to_string(s.columnBegin) + "," + std::to_string(s.columnEnd) + ")";
        };
        for (size_t i = 0; i < slices.size(); ++i) {
            const auto &a = slices[i];
            if (i == reply.weights.size()) throw std::runtime_error(where + "missing MoE weight " + describe(a));
            const auto &b = reply.weights[i];
            if (a.source != b.source || a.rowBegin != b.rowBegin || a.rowEnd != b.rowEnd ||
                a.columnBegin != b.columnBegin || a.columnEnd != b.columnEnd)
                throw std::runtime_error(where + "MoE weight expected=" + describe(a) + " actual=" + describe(b));
        }
        if (reply.weights.size() > slices.size())
            throw std::runtime_error(where + "unexpected MoE weight " + describe(reply.weights[slices.size()]));
    }
}
} // namespace

ExecutorReply ConfirmWeightLoad(const ExecutorCommand &cmd, const std::vector<int> &devices,
                                const std::vector<protocol::Message> &messages, const std::function<void()> &unload) {
    if (cmd.op != ExecutorOp::LoadModel) throw std::logic_error("expected load command");
    if (devices.empty() || devices.size() != messages.size())
        throw std::runtime_error("LOAD_FAILED scope=Group incomplete TP weight reports");

    const auto location = [&](size_t rank) {
        return "rank=" + std::to_string(rank) + " gpu=" + std::to_string(devices[rank]) + " ";
    };

    // 先识别全部容量帧。未装载模型的 Worker 不能参与全组卸载，交由调用方回收整组进程。
    std::optional<WarmupCapacityError> shortage;
    std::vector<bool> unavailable(devices.size());
    for (size_t rank = 0; rank < devices.size(); ++rank) {
        try {
            protocol::CheckWarmupCapacity(cmd, messages[rank].payload);
        } catch (const WarmupCapacityError &error) {
            unavailable[rank] = true;
            // 先处理单请求历史不足，再处理固定槽不足，二者都无法通过缩小 Prefill 块解决。
            if (!shortage || (error.contextOnly && !shortage->contextOnly) ||
                (error.slotsOnly && !shortage->slotsOnly && !shortage->contextOnly)) {
                const auto prefix = devices.size() == 1 ? std::string{} : location(rank);
                shortage.emplace(prefix + error.what(), error.slotsOnly, error.contextOnly);
            }
        } catch (const std::exception &error) {
            throw std::runtime_error("LOAD_FAILED scope=Group " + location(rank) + error.what());
        }
    }

    try {
        std::vector<std::optional<ExecutorReply>> replies(devices.size());
        std::optional<bool> detailedPools;
        std::optional<std::pair<bool, bool>> prefixTiers;
        for (size_t rank = 0; rank < devices.size(); ++rank) {
            if (unavailable[rank]) continue;
            try {
                replies[rank] = protocol::DecodeReply(cmd, messages[rank].payload);
                const auto &reply = *replies[rank];
                if (devices.size() > 1 && !reply.kvPages)
                    throw std::runtime_error("missing loaded KV capacity");
                const bool detailed = !reply.rankKVPools.empty();
                if (detailedPools && *detailedPools != detailed)
                    throw std::runtime_error("incomplete TP KV pool reports");
                detailedPools = detailed;
                const auto &features = reply.enabled;
                // 先逐卡拒绝畸形规格，避免与其他卡求交时掩盖单卡报告错误。
                const auto mtp = std::min(cmd.mtp, LocalMtpLimit(features, cmd.mtp));
                DecodeGraphs::Read(features, cmd.requestSlots, true, mtp);
                auto has = [&](const char *name) {
                    return std::find(features.begin(), features.end(), name) != features.end();
                };
                if (features.empty()) throw std::runtime_error("missing model feature report");
                for (const auto *name : {"text", "greedy", "gpu_sampling"})
                    if (!has(name)) throw std::runtime_error(std::string("unsupported model feature: ") + name);
                if (cmd.prefillLimit && !has("chunked_prefill"))
                    throw std::runtime_error("unsupported model feature: chunked_prefill");
                if (cmd.requestSlots > 1 && !has("preempt_release"))
                    throw std::runtime_error("unsupported model feature: preempt_release");
                if ((cmd.modelType == "qwen3" || cmd.modelType == "qwen2_moe") &&
                    (has("expert_parallel") || has("single_request") || has("host_logits") ||
                     !has("preempt_release") || !has("random_sampling") ||
                     has("moe") != (cmd.modelType == "qwen2_moe")))
                    throw std::runtime_error("inconsistent scheduled TP capabilities");
                if (cmd.modelType == "qwen3_5" && has("expert_parallel"))
                    throw std::runtime_error("unexpected expert parallel capability on dense model");
                if (cmd.modelType == "qwen3_5_moe" && has("expert_parallel") != (devices.size() > 1))
                    throw std::runtime_error("inconsistent MoE expert parallel capability");
                if (bool(cmd.prefix) != has("prefix_cache") || (has("host_prefix") && !cmd.prefix))
                    throw std::runtime_error("inconsistent model feature: prefix_cache");
                if (has("disk_prefix") && !has("host_prefix"))
                    throw std::runtime_error("disk_prefix requires host_prefix");

                // Rank 0 也可能因容量不足缺席。只比较已加载的卡，协议错误优先于降档重试。
                const auto local = std::make_pair(has("host_prefix"), has("disk_prefix"));
                if (prefixTiers && prefixTiers->first != local.first)
                    throw std::runtime_error("inconsistent model feature: host_prefix");
                if (prefixTiers && prefixTiers->second != local.second)
                    throw std::runtime_error("inconsistent model feature: disk_prefix");
                prefixTiers = local;
            } catch (const std::exception &error) {
                throw std::runtime_error(location(rank) + error.what());
            }
        }

        // 容量不足不能掩盖其他卡的协议或分片故障。校验仍按原组规模和各卡的实际 Rank 计算。
        if (cmd.modelType == "qwen3_5") qwen35::ValidateWeightReports(cmd, devices, replies);
        else if (cmd.modelType == "qwen3_5_moe") ValidateMoe(cmd, devices, replies);
        else if (cmd.modelType == "qwen3") ValidateFullAttentionTP(cmd, devices, replies, ShardModel::DenseQwen3);
        else if (cmd.modelType == "qwen2_moe") ValidateFullAttentionTP(cmd, devices, replies, ShardModel::Qwen2MoeTP);
        else throw std::runtime_error("unregistered weight validator: " + cmd.modelType);
        if (shortage) throw *shortage;

        auto result = std::move(replies.front().value());
        result.rankFeatures.reserve(devices.size());
        result.rankFeatures.push_back(result.enabled);
        if (devices.size() > 1) {
            result.rankKVPages.reserve(devices.size());
            result.rankKVPages.push_back(result.kvPages);
            for (size_t rank = 1; rank < devices.size(); ++rank) {
                const auto &local = replies[rank].value();
                result.rankFeatures.push_back(local.enabled);
                auto &common = result.enabled;
                common.erase(std::remove_if(common.begin(), common.end(), [&](const auto &feature) {
                    return std::find(local.enabled.begin(), local.enabled.end(), feature) == local.enabled.end();
                }), common.end());
                if (bool(local.prefill) != bool(result.prefill))
                    throw std::runtime_error(location(rank) + "incomplete TP Prefill limits");
                if (local.prefill) result.prefill->Intersect(*local.prefill);
                if (!local.rankKVPools.empty())
                    result.rankKVPools.push_back(std::move(replies[rank]->rankKVPools.front()));
                const auto pages = local.kvPages;
                result.rankKVPages.push_back(pages);
                result.kvPages = std::min(result.kvPages, pages);
            }
        }
        return result;
    } catch (const WarmupCapacityError &) {
        throw;
    } catch (const std::exception &error) {
        std::string reason = std::string("LOAD_FAILED scope=Group ") + error.what();
        if (!shortage) {
            try {
                unload();
            } catch (const std::exception &cleanup) {
                reason += "; unload unconfirmed: ";
                reason += cleanup.what();
            }
        }
        throw std::runtime_error(reason);
    }
}
} // namespace weaveinfer::distributed

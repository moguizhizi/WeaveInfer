#include "distributed/mtp.h"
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
 * 按连接绑定的逻辑 Rank 复算整组 MoE 源区间。执行器能力已在解码时逐卡核对。
 * @param cmd 已解码的原始模型加载请求。
 * @param devices 按组内编号排列的实际设备号，不用物理卡号分配专家。
 * @param replies 成功加载的卡携带回执，容量不足的空项仍占用原来的 Rank。
 */
void ValidateMoe(const ExecutorCommand &cmd, const std::vector<int> &devices,
                 const std::vector<std::optional<ExecutorReply>> &replies) {
    if (devices.size() > size_t(std::numeric_limits<int>::max()) || cmd.prefix || cmd.mtp)
        throw std::runtime_error("unsupported Qwen3.5 MoE load configuration");
    if (std::none_of(replies.begin(), replies.end(), [](const auto &r) { return r.has_value(); })) return;

    const Qwen35MoeShardLoader expected(cmd.modelDir, 0, 1);
    const auto world = static_cast<int>(devices.size());
    for (int rank = 0; rank < world; ++rank) {
        if (!replies[rank]) continue;
        const auto &reply = *replies[rank];
        const auto where = "rank=" + std::to_string(rank) + " gpu=" + std::to_string(devices[rank]) + " ";
        if (reply.vocab != expected.Plan().vocab)
            throw std::runtime_error(where + "MoE vocabulary expected=" + std::to_string(expected.Plan().vocab) +
                                     " actual=" + std::to_string(reply.vocab));
        if (!reply.prefill || reply.kvPages < 16 || reply.kvPages > 16ull * cmd.requestSlots)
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
                if (std::max(pool.keys, pool.values) > 16ull * cmd.requestSlots)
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
            // 任何一张卡装不下固定槽位时，缩小 Prefill 块都不能解决该问题。
            if (!shortage || (error.slotsOnly && !shortage->slotsOnly)) {
                const auto prefix = devices.size() == 1 ? std::string{} : location(rank);
                shortage.emplace(prefix + error.what(), error.slotsOnly);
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

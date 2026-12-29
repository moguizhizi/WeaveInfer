#pragma once

#include "distributed/model_executor.h"
#include <algorithm>
#include <charconv>
#include <stdexcept>
#include <string_view>

namespace weaveinfer::distributed {

/**
 * 读取进程后端每请求的预测上限。正数由调度器结合执行能力逐轮缩小。
 * @param text 十进制非负整数。零关闭 MTP，超出协议范围或包含非数字时拒绝。
 * @return 用户配置的原始值。与具体模型的预测深度无关。
 */
inline uint32_t ParseMtpLimit(std::string_view text) {
    uint32_t value = 0;
    if (text.empty()) throw std::invalid_argument("empty --mtp");
    const auto result = std::from_chars(text.data(), text.data() + text.size(), value);
    if (result.ec != std::errc{} || result.ptr != text.data() + text.size())
        throw std::invalid_argument("--mtp must be a nonnegative uint32");
    return value;
}

/**
 * 从当前卡的加载能力读取预测上限。模型须同时确认预测能力及唯一的正整数上限。
 * @param features 本次加载的本卡能力，关闭时不得启用预测。
 * @param requested 用户指定的候选上限，零表示关闭。
 * @return 本卡实际能力上限。缺失、冲突或非规范表示均抛出异常。
 */
inline uint32_t LocalMtpLimit(const FeatureSet &features, uint32_t requested) {
    constexpr std::string_view prefix = "mtp_max_";
    uint32_t limit = 0;
    bool enabled = false;
    for (std::string_view feature : features) {
        if (feature == "mtp") {
            if (enabled) throw std::runtime_error("duplicate mtp capability");
            enabled = true;
        } else if (feature.substr(0, prefix.size()) == prefix) {
            const auto suffix = feature.substr(prefix.size());
            if (limit || suffix.empty() || suffix.front() == '0')
                throw std::runtime_error("invalid mtp maximum");
            limit = ParseMtpLimit(suffix);
        }
    }

    if (enabled != bool(requested) || enabled != bool(limit))
        throw std::runtime_error("missing or inconsistent mtp capability");
    return limit;
}

/**
 * 汇总整个推理副本的预测上限。不同卡的数值可能不同，不能只取能力名称交集。
 * @param requested 启动配置上限。
 * @param ranks 各卡本次加载回执，按组内编号排列。
 * @param world 本次应参与的卡数。
 * @return 所有卡及配置均允许的最大候选数，关闭时为零。
 */
inline uint32_t ReplicaMtpLimit(uint32_t requested, const std::vector<FeatureSet> &ranks, size_t world) {
    if (!world || ranks.size() != world) throw std::runtime_error("incomplete mtp rank reports");
    auto limit = requested;
    for (const auto &rank : ranks) limit = std::min(limit, LocalMtpLimit(rank, requested));
    return limit;
}

} // namespace weaveinfer::distributed

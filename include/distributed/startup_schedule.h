#pragma once

#include <cstdint>
#include <stdexcept>
#include <string>

namespace weaveinfer::distributed {

/** 协调器按调用入口确定使用场景，常驻的离线会话仍按离线推理选档。 */
enum class ScheduleMode { Offline, Online };

/** 单卡启动评估的第一组候选上限。仅供资源核算，实际并发和调度预算需另行验证。 */
struct ScheduleCandidate {
    uint32_t maxBatch;         ///< 当前候选允许的并发请求数，未扣除其他资源约束。
    uint32_t maxBatchedTokens; ///< 当前候选共享的每轮计算位置数，不等于单请求分块大小。
};

/**
 * 在显存预留之前按单卡选择调度参数，调用方逐卡评估，不能合计各卡显存。
 * @param name Worker 从 CUDA 取得的设备名，型号按不区分大小写的完整单词匹配。
 * @param total 当前设备总显存字节数，不使用实时空闲量或引擎预算。
 * @param mode 在线服务或离线生成。
 * @return 自动参数的初值。缺少型号或容量时拒绝规划。
 */
inline ScheduleCandidate InitialSchedule(const std::string &name, uint64_t total, ScheduleMode mode) {
    if (!total || name.empty() || name.find('\0') != std::string::npos)
        throw std::invalid_argument("missing GPU name or memory for startup schedule");
    constexpr uint64_t gib = uint64_t{1} << 30;
    if (total >= 160 * gib) return {1024, 16384};

    // 按 CUDA 型号边界识别 A100-SXM4 和 GB10，避免把 A1000 或 GB100 归入例外。
    std::string part;
    bool exception = false;
    for (unsigned char ch : name) {
        if (ch >= 'a' && ch <= 'z') ch -= 'a' - 'A';
        if ((ch >= 'A' && ch <= 'Z') || (ch >= '0' && ch <= '9')) {
            part += char(ch);
        } else {
            if (part == "A100" || part == "GB10") exception = true;
            part.clear();
        }
    }
    const bool online = mode == ScheduleMode::Online;
    if (total >= 70 * gib && !exception && part != "A100" && part != "GB10")
        return {1024, online ? 8192u : 16384u};
    return {256, online ? 2048u : 8192u};
}

} // namespace weaveinfer::distributed

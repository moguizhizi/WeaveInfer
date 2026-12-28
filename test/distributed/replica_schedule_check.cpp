#include "distributed/process_group.h"
#include "distributed/startup_schedule.h"

#include <iostream>
#include <string>
#include <vector>

using namespace weaveinfer::distributed;

namespace {
constexpr uint64_t GiB = uint64_t{1} << 30;

/** 构造不持有实际进程或设备的组内硬件快照。 */
ProcessWorkerInfo Profile(int rank, std::string name, uint64_t total) {
    ProcessWorkerInfo info{};
    info.rank = info.device = rank;
    info.deviceName = std::move(name);
    info.deviceTotal = total * GiB;
    return info;
}

/** 以实际选择结果和重建次数判定，发布构建中也保留检查。 */
void Check(bool valid) {
    if (!valid) throw std::runtime_error("unexpected replica schedule");
}

/**
 * 覆盖最小档位与最小显存来自不同卡、独立副本和无效快照。
 * @param name 主机用例名。
 */
void Hardware(const std::string &name) {
    std::vector<ProcessWorkerInfo> group{Profile(0, "H100", 79), Profile(1, "A100-SXM4", 80)};
    if (name == "reverse") {
        std::swap(group[0], group[1]);
        group[0].rank = 0;
        group[1].rank = 1;
    } else if (name == "four") {
        group.push_back(Profile(2, "B200", 180));
        group.push_back(Profile(3, "H200", 140));
    } else if (name == "empty") group.clear();
    else if (name == "rank") group[1].rank = 0;
    else if (name == "unknown") group[1].deviceName.clear();
    else if (name == "zero") group[1].deviceTotal = 0;
    else Check(name == "online" || name == "offline" || name == "replicas" || name == "override");

    const auto mode = name == "offline" ? ScheduleMode::Offline : ScheduleMode::Online;
    const auto first = InitialReplicaSchedule(group, mode);
    Check(first.minimumBytes == 79 * GiB && first.common.maxBatch == 256 &&
          first.common.maxBatchedTokens == (mode == ScheduleMode::Online ? 2048u : 8192u));
    if (name == "replicas") {
        group[1] = Profile(1, "H200", 140);
        const auto second = InitialReplicaSchedule(group, mode);
        Check(second.common.maxBatch == 1024 && second.common.maxBatchedTokens == 8192 &&
              first.common.maxBatchedTokens == 2048);
    }
    if (name == "override") {
        const auto applied = ApplyScheduleLimits(first.common, 3, 4096, 1);
        Check(applied.maxBatch == 3 && applied.maxBatchedTokens == 4096);
    }
}

/**
 * 通过正式选择器模拟后到卡要求更大块长以及固定槽或工作区不足。
 * @param name 指定显式配置、容量约束及失败类型。
 */
void Retry(const std::string &name) {
    const bool fixed = name == "retry_fixed";
    const bool locked = name == "retry_locked";
    const auto slots = fixed || locked ? 16 : -1;
    const auto tokens = fixed ? 130 : -1;
    uint32_t attempts = 0, restarts = 0;
    auto load = [&](ScheduleCandidate plan, uint32_t limit) {
        ++attempts;
        Check(attempts == restarts + 1 && limit == plan.maxBatchedTokens);
        if (attempts == 1) {
            Check(plan.maxBatch == 16 && limit == 130);
            throw PrefillBudgetError(name == "retry_chunk" ? 257 : 128);
        }
        Check(plan.maxBatch + 127 <= limit);
        if (name == "retry_repeat") throw PrefillBudgetError(128);
        if (name == "retry_memory" && (plan.maxBatch > 1 || limit > 128))
            throw WarmupCapacityError("peer workspace");
        if (name == "retry_slots" && plan.maxBatch > 1)
            throw WarmupCapacityError("peer slots", true);
    };
    auto restart = [&] { Check(++restarts <= 3); };
    try {
        const auto result = SelectSingleSchedule({16, 130}, slots, tokens, 256, load, restart, 16);
        if (locked) Check(result.maxBatch == 16 && result.maxBatchedTokens == 143 && attempts == 2);
        else if (name == "retry_auto") Check(result.maxBatch == 3 && result.maxBatchedTokens == 130 && attempts == 2);
        else if (name == "retry_memory") Check(result.maxBatch == 1 && result.maxBatchedTokens == 128 && attempts == 4);
        else if (name == "retry_slots") Check(result.maxBatch == 1 && result.maxBatchedTokens == 130 && attempts == 3);
        else Check(false);
    } catch (const std::invalid_argument &) {
        Check(fixed && attempts == 1 && !restarts);
        throw;
    } catch (const PrefillBudgetError &) {
        Check((name == "retry_repeat" && attempts == 2 && restarts == 1) ||
              (name == "retry_chunk" && attempts == 1 && !restarts));
        throw;
    }
}
} // namespace

int main(int argc, char **argv) {
    if (argc != 3) return 2;
    const std::string name = argv[1], expected = argv[2];
    std::string result = "ok";
    try {
        if (name.find("retry_") == 0) Retry(name);
        else Hardware(name);
    } catch (const std::exception &error) {
        result = error.what();
    }
    std::cout << name << " " << result << "\n";
    return result == expected ? 0 : 1;
}

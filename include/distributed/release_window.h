#pragma once

#include "distributed/executor_command.h"
#include "distributed/scheduler_wake.h"

#include <algorithm>
#include <optional>

namespace weaveinfer::distributed {

/**
 * 常驻生成的一次普通归还和一批独立计算共用的交接记录。
 * 通信线程独占写，调度线程等首个凭据后只读先完成的一项，等事务 future 成功后再读取其余结果。
 * 任一侧失败都由进程组收尾通知唤醒，不用空结果伪造成功。
 */
struct ReleaseBatchWindow {
    /** 第一项完成整组校验的结果类型。故障时首个凭据也会被唤醒，类型可保持为空。 */
    enum class First { None, Release, Batch };
    const std::shared_ptr<WorkerReceipt> first; ///< 任一组回执已核实或整个事务异常结束。
    const std::shared_ptr<WorkerReceipt> done;  ///< 通信线程已结束本次事务，须再取得 future 判定成功。
    First published{First::None};              ///< 首次发布前设置，第二项完成时不再改写。
    ExecutorReply released;                   ///< 按归还指令核验的所有卡最终零占用证据。
    std::vector<ExecutorReply> batch;          ///< 按原计划行序排列的整批计算结果。
    std::vector<uint8_t> batchLast;            ///< 每卡最后一帧为计算时置一，为归还时置零。仅事务成功后可读。

    explicit ReleaseBatchWindow(const std::shared_ptr<SchedulerWake> &wake)
        : first(std::make_shared<WorkerReceipt>(wake)), done(std::make_shared<WorkerReceipt>(wake)) {}

    /**
     * 两个结果的页池证据均经逐卡校验后，按本卡最后完成的操作重建下一轮空闲快照。
     * @param ranks 当前副本的实际参与卡数量。
     * @return 未启用页池反馈时为空。缺卡或两份证据不配套时拒绝更新。
     */
    std::optional<uint32_t> LatestReadyPages(size_t ranks) const {
        if (!ranks || batch.empty() || batchLast.size() != ranks ||
            released.readyPages.has_value() != batch.back().readyPages.has_value())
            throw std::runtime_error("missing release batch page evidence");
        if (!released.readyPages) return std::nullopt;
        uint32_t available = UINT32_MAX;
        for (size_t rank = 0; rank < ranks; ++rank) {
            const auto &last = batchLast[rank] ? batch.back() : released;
            available = std::min(available, ranks == 1 ? *last.readyPages : last.rankReadyPages.at(rank));
        }
        return available;
    }

    /**
     * 按与空闲量相同的逐卡顺序提取安全回收后总量，避免混用归还前的旧占用。
     * @param ranks 副本卡数。
     * @param perRank 多卡时保存逐卡快照，旧帧或单卡清空。
     * @return 共同安全余量。旧帧不提供该证据。
     */
    std::optional<uint32_t> LatestSafePages(size_t ranks, std::vector<uint32_t> &perRank) const {
        if (!ranks || batch.empty() || batchLast.size() != ranks ||
            released.safePages.has_value() != batch.back().safePages.has_value())
            throw std::runtime_error("missing release batch safe capacity");
        perRank.clear();
        if (!released.safePages) return std::nullopt;
        if (ranks == 1) return batchLast[0] ? batch.back().safePages : released.safePages;
        for (size_t rank = 0; rank < ranks; ++rank) {
            const auto &last = batchLast[rank] ? batch.back() : released;
            perRank.push_back(last.rankSafePages.at(rank));
        }
        return *std::min_element(perRank.begin(), perRank.end());
    }

    /** 每项完成时由唯一通信线程调用。第二项由事务的完成通知交付。 */
    void Publish(First part) {
        if (published != First::None) return;
        published = part;
        first->Publish();
    }
};

} // namespace weaveinfer::distributed

#pragma once

#include "distributed/batch_window.h"
#include "distributed/executor_command.h"
#include "distributed/scheduler_wake.h"

#include <algorithm>
#include <memory>
#include <optional>

namespace weaveinfer::distributed {

/**
 * 常驻生成的一次普通归还和独立计算共用的交接记录。首批先完成后可逐批交接新计划。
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

    /** 一批追加计划的独立交接凭据。只在通信线程收到归还和计算中较早的一项时通知首项。 */
    struct Step : BatchWindow {
        using BatchWindow::BatchWindow;
        bool releaseFirst{}; ///< 末卡在本批计算完成前已归还时置真，先于 first 发布，随后不可修改。
    };

private:
    const std::shared_ptr<SchedulerWake> source; ///< 仅常驻调度启用逐批交接。空值保持单批接口。
    std::shared_ptr<Step> next; ///< 每次整批核实后发布一次新入口，通信线程写，调度线程原子取引用。

public:
    std::shared_ptr<Step> latest; ///< 通信线程保留最后一批已核实结果，控制线程仅在总事务完成后读取。

    explicit ReleaseBatchWindow(const std::shared_ptr<SchedulerWake> &wake, bool extend = false)
        : first(std::make_shared<WorkerReceipt>(wake)), done(std::make_shared<WorkerReceipt>(wake)),
          source(extend ? wake : nullptr) {}

    /** 通信线程在发布本批完成事件前开放下一次交接，尚未启用时不创建描述符。 */
    std::shared_ptr<Step> OpenNext() {
        if (!source) return {};
        auto slot = std::make_shared<Step>(source);
        std::atomic_store(&next, slot);
        return slot;
    }

    /** 控制线程只能向当前入口提交一次，若最终归还已封口，仍按原调度流程重新评估。 */
    std::shared_ptr<Step> Next() const { return std::atomic_load(&next); }

    /** 事务异常时唤醒已提交的追加计划。无回执时必须通过原事务取得异常。 */
    void Interrupt() {
        if (auto slot = Next()) {
            slot->Decline();
            slot->first->Publish();
            slot->done->Publish();
        }
    }

    /**
     * 两个结果的页池证据均经逐卡校验后，按本卡最后完成的操作重建下一轮空闲快照。
     * @param ranks 当前副本的实际参与卡数量。
     * @param perRank 可选输出，保留多卡各自的最终余量，供调度器核对非瓶颈卡。
     * @return 未启用页池反馈时为空。缺卡或两份证据不配套时拒绝更新。
     */
    std::optional<uint32_t> LatestReadyPages(size_t ranks, std::vector<uint32_t> *perRank = nullptr) const {
        const auto &rows = latest ? latest->replies : batch;
        if (!ranks || rows.empty() || batchLast.size() != ranks ||
            released.readyPages.has_value() != rows.back().readyPages.has_value())
            throw std::runtime_error("missing release batch page evidence");
        if (perRank) perRank->clear();
        if (!released.readyPages) return std::nullopt;
        uint32_t available = UINT32_MAX;
        for (size_t rank = 0; rank < ranks; ++rank) {
            const auto &last = batchLast[rank] ? rows.back() : released;
            const auto ready = ranks == 1 ? *last.readyPages : last.rankReadyPages.at(rank);
            if (perRank && ranks > 1) perRank->push_back(ready);
            available = std::min(available, ready);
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
        const auto &rows = latest ? latest->replies : batch;
        if (!ranks || rows.empty() || batchLast.size() != ranks ||
            released.safePages.has_value() != rows.back().safePages.has_value())
            throw std::runtime_error("missing release batch safe capacity");
        perRank.clear();
        if (!released.safePages) return std::nullopt;
        if (ranks == 1) return batchLast[0] ? rows.back().safePages : released.safePages;
        for (size_t rank = 0; rank < ranks; ++rank) {
            const auto &last = batchLast[rank] ? rows.back() : released;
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

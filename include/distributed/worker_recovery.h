#pragma once

#include "distributed/process_group.h"
#include <chrono>
#include <cstdint>
#include <utility>
#include <stdexcept>
#include <string>

namespace weaveinfer::distributed {

/**
 * 存活协调进程对一个独立 TP 组的重建预算。只有控制线程可消耗，成功后不补回，
 * 不参与单条 IPC 重试、预热降档或外层协调器重启。持有原始组配置，不保存请求或设备指针。
 */
class WorkerRebuilds {
    const ProcessGroupOptions options; ///< 首次建组的配置副本，每次尝试均重新创建全部 Rank。
    const uint32_t limit;              ///< 本次协调器会话的累计上限，未配置时为零。
    const std::chrono::milliseconds interval; ///< 确认旧组退出后至下一次创建前的等待时长。
    uint32_t used{};                   ///< 已开始创建的组数，包含创建、握手或加载失败的尝试。

public:
    WorkerRebuilds(const ProcessGroupOptions &original, uint32_t attempts, uint32_t delayMs)
        : options(original), limit(attempts), interval(delayMs) {}

    uint32_t Attempts() const { return used; }

    /** 无在途请求时同步执行每次重建，不创建额外任务。 */
    template<class Wait, class Load, class Failure>
    void Restore(ProcessGroup &group, Wait wait, Load load, Failure failed) {
        Restore(group, std::move(wait), std::move(load), std::move(failed), [](auto start) { start(); });
    }

    /**
     * 回收旧会话并在预算内重新建组。等待可因客户端断开而中止，不把未开始的尝试计入预算。
     * @param group 发生故障的原组，仅在同一协调器内重用对象，内部连接和会话号全新。
     * @param wait 回收后可中断的间隔等待，返回 false 时停止。
     * @param load 按原配置装载并核验所有 Rank，任一失败必须抛异常。
     * @param failed 每次失败且完成清理后的记录回调，接收累计序号及错误信息。
     * @param run 可选的单次启动执行器，返回前必须收回启动任务。控制线程可在这段时间处理取消和时限。
     * @return 只有新组可执行时正常返回。回收安全性不明、尝试耗尽或停止服务时抛异常。
     */
    template<class Wait, class Load, class Failure, class Run>
    void Restore(ProcessGroup &group, Wait wait, Load load, Failure failed, Run run) {
        if (group.State() != ProcessGroupState::Failed)
            throw std::logic_error("worker rebuild requires an isolated group");
        auto reason = group.LastError();
        group.StopForRebuild();
        while (used < limit) {
            if (!wait(interval)) throw std::runtime_error("session closed during worker recovery");
            ++used;
            bool ready = false;
            auto start = [&] {
                try {
                    group.Start(options);
                    load();
                    if (group.State() != ProcessGroupState::Ready)
                        throw std::runtime_error("replacement worker group failed: " + group.LastError());
                    ready = true;
                } catch (const std::exception &error) {
                    reason = error.what();
                }
            };
            // 服务交付异常不能算作模型加载失败，也不能通过重试重新交付。
            run(start);
            if (ready) return;
            // 任何一次强制回收超时都直接传播，不能只消耗一次尝试就再启动。
            group.StopForRebuild();
            failed(used, reason);
        }
        throw std::runtime_error("worker rebuild attempts exhausted: " + reason);
    }
};

} // namespace weaveinfer::distributed

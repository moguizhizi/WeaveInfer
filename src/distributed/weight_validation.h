#pragma once

#include "distributed/executor_command.h"
#include "process_protocol.h"

namespace weaveinfer::distributed {

/**
 * 在加载应答均已通过会话和序号检查后核对本次整组权重。
 * @param cmd 原始加载指令。
 * @param devices 按 Rank 排列的设备号，与连接一一对应。
 * @param messages 各连接已收到的加载应答，仅包含元数据。
 * @param unload 所有卡均回复加载结果但校验失败时发起全组卸载。部分卡未加载时直接隔离。
 * @return 已通过全组校验的根卡回执、逐卡容量、各卡能力及共同能力。容量不足仅在其他结果均合法时抛专用异常。
 *         原始错误优先保留，失败时调用方必须隔离进程组。
 */
ExecutorReply ConfirmWeightLoad(const ExecutorCommand &cmd, const std::vector<int> &devices,
                                const std::vector<protocol::Message> &messages, const std::function<void()> &unload);
} // namespace weaveinfer::distributed

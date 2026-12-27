#pragma once

#include "distributed/executor_command.h"
#include "process_protocol.h"

namespace weaveinfer::distributed {

/**
 * 在加载应答均已通过会话和序号检查后核对本次整组权重。
 * @param cmd 原始加载指令。
 * @param devices 按 Rank 排列的设备号，与连接一一对应。
 * @param messages 各连接已收到的加载应答，仅包含元数据。
 * @param unload 核对失败时由协调器发起一次全组卸载，未确认成功时抛异常。
 * @return 已通过校验的各卡结果。原始错误优先保留，失败时调用方必须隔离进程组。
 */
std::vector<ExecutorReply> ConfirmWeightLoad(const ExecutorCommand &cmd, const std::vector<int> &devices,
                                            const std::vector<protocol::Message> &messages,
                                            const std::function<void()> &unload);
} // namespace weaveinfer::distributed

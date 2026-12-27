#pragma once
#include "distributed/model_executor.h"

namespace weaveinfer::distributed {

/** 公共模型指令。控制帧内固定使用这些编号，模型专有名称不参与分发。 */
enum class ExecutorOp : uint32_t {
    LoadModel = 1, BeginRequest, ExecuteBatch, EndRequest, QueryState, ClearCache, UnloadModel
};

/** TP1 文本命令。线上按操作只发送适用字段，批次输入引用本卡已有 Token。 */
struct ExecutorCommand {
    ExecutorOp op;                      ///< 指令名。
    RequestKey key{};                   ///< 初始化、执行、结束时指定，查询时可选。
    std::string modelDir;               ///< 仅加载时提供本机目录。
    std::string modelType;              ///< 精确注册键。
    std::vector<uint32_t> prompt;       ///< 仅初始化传输一次。
    uint32_t capacity{};                ///< 请求逻辑位置上限。
    uint32_t start{};                   ///< 本次执行的请求内起点。
    uint32_t count{};                   ///< 单项批次执行长度。
    Phase phase{Phase::Prefill};        ///< 本次计算阶段。
    uint64_t step{};                    ///< 零表示中间分块不采样。
    bool trace{};                       ///< 只有显式诊断才回传 FP32 分数。
    FinishReason reason{FinishReason::NONE}; ///< 结束时附带不可变原因。
};

/** 单卡确认。会话和指令序号由控制帧校验，请求键和步号在消息体再次核对。 */
struct ExecutorReply {
    uint32_t vocab{};             ///< 加载后实际词表大小。
    uint32_t computed{};          ///< 已确认位置，结束时归零。
    uint32_t token{};             ///< 有采样任务时的全局 ID。
    ResourceUsage usage{};        ///< 该卡已确认的请求占用。
    std::vector<float> logits;    ///< 仅诊断模式返回的有效词表行。
};
}

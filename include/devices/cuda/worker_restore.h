#pragma once

namespace weaveinfer {
class Data;

/**
 * 为进程 Worker 一次可撤销的前缀恢复操作申请本卡独占线性状态。仅限捕获外的空描述符。
 * @param state 已设置 FP16 形状和设备的卷积历史或递归矩阵。成功后沿用 Data 的池内归还路径。
 * @return 成功时返回 true。明确的显存不足返回 false，调用方须撤销本次已获资源。
 *         布局、设备或 CUDA 状态不明时抛出异常，不能降级为缓存未命中。
 */
bool TryAllocateRestoreState(Data &state);

/** 仅供本卡异常回滚使用，核对本线程及设备无未处理错误，且所有在途访问已结束。 */
bool RestoreDeviceIdle();
} // namespace weaveinfer

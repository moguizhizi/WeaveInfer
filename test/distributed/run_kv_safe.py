#!/usr/bin/env python3
"""同规格 KV 页池的安全回收后容量，覆盖本地计数、传输、预算与正式调度。"""

import sys

from run_process_tp import run_case
from run_qwen35_batch import run_suite

POOLS = {
    # 跨池立即可用、回收后总量，以及两池实际淘汰页数。
    "claim_pages": [20, 1, 20, 20, 23],
    "two_limits": [3, 7, 0, 0], "logical_limit": [3, 4, 0, 0],
    "room_transfer": [2, 3, 0, 0], "room_child": [3, 3, 0, 0], "room_ready": [3, 23, 0, 0],
}
EXPECTED = {
    **POOLS,
    "safe_floor": [0, 385], "safe_growth": [0, 1, 2, 128], "safe_restore": [1, 1, 0],
    "safe_pair": [2, 2, 5], "safe_short": [1], "safe_order": [1], "safe_window": [5, 6, 5],
    "safe_idle": [3, 2, 3],
    "safe_round": [3, 2, 1, 2, 1], "safe_mixed": [1, 0], "safe_over": [1, 0],
}
# 单请求故障通过 C++ 实际调用生成入口，按计算、交付、归还次数和隔离标记验收。
HOST = {
    **EXPECTED,
    "direct_over": [1, 0, 0, 1], "direct_safe_over": [1, 0, 0, 1],
    "direct_usage": [1, 0, 0, 1], "direct_shared": [1, 1, 1, 1],
}
BAD = {
    "other_pool": ("two_limits", [3, 23, 0, 0]),
    "ignored_limit": ("logical_limit", [3, 7, 0, 0]),
    "transfer_ancestor": ("room_transfer", [2, 22, 0, 0]),
    "live_child": ("room_child", [3, 22, 0, 0]),
    "double_free": ("room_ready", [3, 26, 0, 0]),
    "idle_spin": ("safe_idle", [3, 2, 0]),
    "unsafe_root": ("safe_round", [3, 3, 1, 2]),
    "unsafe_minimum": ("safe_floor", [385, 385]),
    "reclaim_twice": ("safe_restore", [0, 0, 0]),
    "late_release": ("safe_window", [0, 0, 5]),
    "inconsistent_peer": ("safe_mixed", [1, 1]),
    "lost_extension": ("safe_short", [2, 2]),
}


def verify(mode, report):
    """/** 按检查器职责核对实际路径、场景标识、逐项容量和调度顺序。 */"""
    worker = mode in POOLS
    values = report.get("pages" if worker else "observed")
    if (report.get("backend") != ("worker/host" if worker else "scheduler/host")
            or report.get("status") != "PASS" or report.get("scenario") != mode
            or values != HOST[mode] or any(type(n) is not int for n in values)):
        raise AssertionError(f"{mode} 预期 {HOST[mode]}，实际 {report}")


def host(args, directory, row, *, peer=False):
    """/** 分别走真实主机池与正式调度协议检查器，不创建 CUDA 上下文。 */"""
    mode = row["case"]
    exe = "weaveinfer_kv_room_check" if mode in POOLS else "weaveinfer_kv_prefill_check"
    row["result"] = run_case(mode, [str(args.build.resolve() / exe), mode], directory, 20)
    verify(mode, row["result"])


def fixture(directory, name, row):
    """/** 依据构造场景生成计数和轮次，使用错误证据检查报告是否会误判通过。 */"""
    mode, override = BAD.get(name, (name, None))
    if mode == "claim_pages":
        owners = [set(range(3)), set(range(3))]
        observed = [23 - len(set.union(*owners)), 1]
        for n in (2, 1, 0):
            observed.append(23 - len(set().union(*owners[:n])))
    elif mode in ("two_limits", "logical_limit"):
        ceiling = 20 if mode == "logical_limit" else 23
        observed = [min(23 - 20, ceiling - 16), min(ceiling, ceiling - 16), 0, 0]
    elif mode.startswith("room_"):
        k = 3 - int(mode == "room_transfer")
        v = 3 + 20 * int(mode == "room_ready")
        observed = [min(k, 3), min(k + 20, v), 0, 0]
    elif mode == "safe_floor":
        observed = [385 if (2 + n) * 128 >= 385 else 0 for n in (1, 2)]
    elif mode == "safe_growth":
        observed = [2 - 1 - 1, 1, 2, 128]
    elif mode == "safe_restore":
        observed = [3 - 2, 1, 3 - 2 - 1]
    elif mode == "safe_window":
        totals = [batch if last else release for batch, release, last in ((6, 0, True), (1, 5, False))]
        observed = [min(totals), *totals]
    elif mode == "safe_idle":
        observed = [3, 2, 3]
    elif mode == "safe_round":
        free_after_reclaim = min(6, 6, 6, 0)
        observed = [1 | 2, 2 | int(free_after_reclaim > 0), 1, 2, 1]
    elif mode == "safe_pair":
        observed = [2, 2, 2 + 3]
    elif mode in ("safe_short", "safe_order"):
        observed = [1]
    elif mode in ("safe_over", "safe_mixed"):
        observed = [1, 0]
    else:
        raise ValueError(mode)
    worker = mode in POOLS
    report = dict(backend="worker/host" if worker else "scheduler/host", status="PASS", scenario=mode)
    report["pages" if worker else "observed"] = override if override is not None else observed
    row["result"] = report
    try:
        verify(mode, row["result"])
    except AssertionError as error:
        if name not in BAD:
            raise
        row["rejected"] = str(error)
    else:
        if name in BAD:
            raise AssertionError("非法调度记录被接受")


if __name__ == "__main__":
    sys.exit(run_suite("回收后页数与跨卡预算", (*EXPECTED, *BAD), tuple(HOST), (), fixture, None, probe=host))

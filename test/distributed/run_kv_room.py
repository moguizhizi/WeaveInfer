#!/usr/bin/env python3
"""进程端追加前的本卡 KV 页预检。主机检查器和合成证据分别验收。"""

import sys

from run_process_tp import run_case
from run_qwen35_batch import run_suite

EXPECTED = {
    # 初始空闲、可回收，在途时空闲、可回收及预选长度，确认后空闲、可回收及淘汰量。
    "capacity": [150, 200, 150, 170, 0, 180, 170, 30],
    # 是否允许、K 领页前两项容量、两池淘汰量、剩余快照数、V 可回收页数。
    "minimal": [1, 4, 19, 1, 1, 0, 19],
    "tail": [1, 3, 20, 0, 0, 1, 20],
    "protected": [0, 3, 20, 0, 0, 1, 0],
    "shared": [0, 3, 20, 0, 0, 1, 0],
    "stale": [1, 0, 0, 1],
    "bad_version": [1, 0, 0],
    "lru": [21, 2, 1],
    "local": [0, 1, 0, 2],
    "ready": [0, 21, 21],
    "mismatch": [1, 23, 23],
    "duplicate": [1, 23, 23],
}
BAD = {
    "in_transit": ("capacity", 2, 180),
    "stale_forecast": ("capacity", 3, 200),
    "short_order": ("capacity", 4, 320),
    "double_credit": ("capacity", 6, 200),
    "over_evict": ("minimal", 3, 13),
    "partial": ("protected", 3, 1),
    "false_release": ("shared", 6, 20),
    "lost_snapshot": ("tail", 5, 0),
    "wrong_rank": ("local", 3, 1),
    "bool_count": ("duplicate", 0, True),
    "old_version": ("bad_version", 0, 0),
    "reused": ("stale", 1, 1),
    "wrong_pool": ("mismatch", 0, 0),
    "missing": ("ready", 1, None),
}


def verify(name, report):
    """/** 校验实际用例身份、检查路径及逐项物理页计数。 */"""
    pages = report.get("pages")
    if (report.get("status") != "PASS" or report.get("backend") != "worker/host" or
            report.get("scenario") != name or pages != EXPECTED[name] or any(type(n) is not int for n in pages)):
        raise AssertionError(f"{name} 预期 {EXPECTED[name]}，实际 {report}")


def host(args, directory, row, *, peer=False):
    """/** 调用真实主机页池检查器，保留逐项计数和执行命令。 */"""
    name = row["case"]
    report = run_case(name, [str(args.build.resolve() / "weaveinfer_kv_room_check"), name], directory, 20)
    row["result"] = report
    verify(name, report)


def fixture(directory, name, row):
    """/** 按物理页守恒计算合成报告，再逐项注入不合法的回收证据。 */"""
    mode, index, value = BAD.get(name, (name, None, None))
    if mode == "capacity":
        ready = 1000 - 600 - 200 - 50
        need = 180 - ready
        counts = [ready, 200, ready, 200 - 30, 0, ready + need, 200 - need, need]
    elif mode in ("minimal", "tail", "protected", "shared"):
        ok = mode in ("minimal", "tail")
        gap = max(0, (4 if mode == "minimal" else 0) - 3)
        counts = [int(ok), 3 + gap, 20 - gap, gap, gap, int(not gap), 20 - gap if ok else 0]
    elif mode == "local":
        counts = [max(0, 4 - free) for free in (4, 3, 6, 2)]
    elif mode in ("ready", "mismatch", "duplicate"):
        free = 23 - (2 if mode == "ready" else 0)
        counts = [int(free == 23), free, free]
    elif mode == "lru":
        counts = [23 - 2, 2, 22 - (23 - 2)]
    elif mode == "stale":
        counts = [1, 0, 0, 1]
    else:
        counts = [1, 0, 0]
    if index is not None:
        if value is None:
            counts.pop(index)
        else:
            counts[index] = value
    row["result"] = dict(scenario=mode, pages=counts, backend="worker/host", status="PASS")
    try:
        verify(mode, row["result"])
    except AssertionError as error:
        if name not in BAD:
            raise
        row["rejected"] = str(error)
    else:
        if name in BAD:
            raise AssertionError("错误的物理页证据被接受")


if __name__ == "__main__":
    sys.exit(run_suite("本卡 KV 页容量与按需回收", (*EXPECTED, *BAD), tuple(EXPECTED), (), fixture, None, probe=host))

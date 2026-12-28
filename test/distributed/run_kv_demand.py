#!/usr/bin/env python3
"""核对进程端追加、前缀恢复与各层独立空闲量，主机路径调用公共页池检查器。"""

import sys

from run_process_tp import run_case
from run_qwen35_batch import run_suite

# 逐池用例依次为新增需求、结论（0 不足、1 成功、2 状态异常）及各池剩余空闲页。
EXPECTED = {
    "tail_exact": [3, 0], "tail_cross": [3, 1], "tail_two": [3, 2], "max_position": [1],
    "partial_shared": [0], "missing_tail": [0], "private_tail": [1],
    "resident": [0, 16, 16, 64], "reload": [32, 16, 48, 64],
    "partial": [20, 16, 36, 64], "shorter": [0, 16, 16, 64],
    "pair": [2, 1, 0, 0, 0, 0], "short_v": [2, 0, 2, 2, 2, 1],
    "order": [2, 2, 2, 2, 2, 2], "in_use": [2, 2, 2, 2, 2, 2],
    "transfer": [2, 0, 2, 2, 2, 2],
}
BAD = {
    "double": ("resident", [32, 16, 48, 64]), "skip_reload": ("reload", [0, 16, 16, 64]),
    "wrong_minimum": ("partial", [20, 16, 36, 32]), "wrap": ("max_position", [0]),
    "merged": ("pair", [1, 1, 1, 1, 1, 1]), "borrowed": ("short_v", [2, 1, 0, 0, 0, 0]),
    "partial_write": ("transfer", [2, 0, 0, 0, 0, 2]), "unconfirmed": ("in_use", []),
    "shared_tail": ("partial_shared", [1]), "invalid_type": ("private_tail", [True]),
}


def verify(name, report):
    """/** 对照逐请求取整后的需求和各个池的实际剩余页数。 */"""
    pages = report.get("pages")
    if (report.get("status") != "PASS" or report.get("backend") != "worker/host"
            or report.get("scenario") != "demand_" + name or not isinstance(pages, list)
            or not all(type(value) is int for value in pages) or pages != EXPECTED[name]):
        raise AssertionError(f"{name} 页需求或物理池状态错误，预期 {EXPECTED[name]}，实际 {report}")


def fixture(directory, case, row):
    """/** 用独占尾页余量及未驻留页数模拟请求，另外注入计数和归属错误。 */"""
    name, bad = BAD.get(case, (case, None))
    if name.startswith("tail_"):
        count = {"tail_exact": 84, "tail_cross": 85, "tail_two": 213}[name]
        pages = [3, (max(0, count - 84) + 127) // 128]
    elif name in ("resident", "reload", "partial", "shorter"):
        target = max(0, 32 - {"resident": 32, "reload": 0, "partial": 12, "shorter": 40}[name])
        pages = [target, 2048 // 128, target + 2048 // 128, 8192 // 128]
    elif name in ("pair", "short_v", "transfer", "order", "in_use"):
        room = [2, 2, 2, 1 if name == "short_v" else 2]
        needed = sum((x + 127) // 128 for x in (1, 1))
        valid = 2 if name in ("order", "in_use") else int(name != "transfer" and min(room) >= needed)
        pages = [needed, valid, *(n - needed if valid == 1 else n for n in room)]
    else:
        pages = [int(name in ("max_position", "private_tail"))]

    row["result"] = dict(scenario="demand_" + name, backend="worker/host", status="PASS",
                         pages=bad if bad is not None else pages)
    try:
        verify(name, row["result"])
    except AssertionError as error:
        if case not in BAD:
            raise
        row["rejected"] = str(error)
    else:
        if case in BAD:
            raise AssertionError("错误的逐池记录被接受")


def host(args, directory, row, *, peer=False):
    """/** 运行已有的主机页池检查器并核验完整回执。 */"""
    name = row["case"]
    command = [str(args.build.resolve() / "weaveinfer_kv_room_check"), "demand_" + name]
    row["result"] = run_case(name, command, directory, 20)
    verify(name, row["result"])


if __name__ == "__main__":
    sys.exit(run_suite("逐请求及逐池 KV 页需求", (*EXPECTED, *BAD), tuple(EXPECTED), (), fixture, None, probe=host))

#!/usr/bin/env python3
"""四卡回执与 Prefill 缩块。合成证据不加载主机检查器。"""

import sys

from run_process_tp import run_case
from run_qwen35_batch import run_suite

CHUNKS = [256, 1, 127, 1, 1]
EXPECTED = {
    "flow": CHUNKS, "direct": CHUNKS, "empty": [1, 127, 1, 127, 1, 127, 1, 1],
    "legacy": [385, 1], "clear": [385, 1], "reload": [128, 1, 127, 1, 1],
    "missing": [0], "over": [0], "lost": [1],
    "short": [1], "duplicate": [1], "shared": [2, 0],
    "fig42": [1024, 3072, 19, 1], "withdraw": [1024, 4096, 28],
    "tail": [1056, 5], "planned": [640, 24], "restore": [1024, 26], "zero": [1, 32, 0, 0],
}
BAD = {
    "root_only": ("flow", [385, 1]),
    "double_debit": ("restore", [768, 26]),
    "reclaim_all": ("zero", [2048, 32, 0, 0]),
    "replay": ("lost", [2]),
    "busy": ("missing", [1]),
    "early_credit": ("planned", [1024, 24]),
    "missing_release": ("withdraw", [1, 4096, 28]),
    "overprotect": ("tail", [1024, 5]),
    "missing_decode": ("empty", [1, 127, 1, 127, 1, 127, 1]),
    "stale_cache": ("clear", CHUNKS),
    "unverified": ("over", [False]),
    "ignored_zero": ("shared", [2]),
    "no_reservation": ("fig42", [1024, 3072, 20, 1]),
    "partial": ("duplicate", []),
}


def verify(mode, report):
    """/** 检查命令身份、真实执行边界及逐轮长度或单轮账目。 */"""
    values = report.get("observed")
    if (report.get("backend") != "scheduler/host" or report.get("status") != "PASS"
            or report.get("scenario") != mode or values != EXPECTED[mode]
            or any(type(n) is not int for n in values)):
        raise AssertionError(f"{mode} 预期 {EXPECTED[mode]}，实际 {report}")


def host(args, directory, row, *, peer=False):
    """/** 主机程序调用正式编码、汇总及调度。不启动 GPU。 */"""
    mode = row["case"]
    row["result"] = run_case(mode, [str(args.build.resolve() / "weaveinfer_kv_prefill_check"), mode], directory, 20)
    verify(mode, row["result"])


def fixture(directory, name, row):
    """/** 按本轮空闲量与独占尾页重建单请求轨迹。非法轨迹必须被拒绝。 */"""
    mode, override = BAD.get(name, (name, None))
    if mode in ("flow", "direct", "empty", "clear", "legacy", "reload"):
        ready = min(7, 7, 0 if mode == "empty" else 2, 7)
        if mode in ("clear", "legacy"):
            ready = 16
        progress = 0
        if mode == "reload":
            progress = 128
            ready = min(7, 7, 1, 7)
        observed = []
        while progress < 385:
            n = min(385 - progress, max(1, (-progress) % 128 + ready * 128))
            observed.append(n)
            progress += n
            ready = 0
        observed.append(1)
    elif mode == "fig42":
        n = 8 * 128
        observed = [n, 4096 - n, 28 - 8 - 1, 1]
    elif mode == "tail":
        observed = [8 * 128 + 32, min(5, 32)]
    elif mode == "planned":
        observed = [(8 - 3) * 128, 28 - 4]
    elif mode == "restore":
        observed = [8 * 128, 28 - 2]
    elif mode == "withdraw":
        observed = [8 * 128, 4096, 28]
    elif mode == "zero":
        observed = [1, 128 - 96, 0, 0]
    elif mode == "shared":
        observed = [2, 0]
    else:
        observed = [int(mode in ("short", "duplicate", "lost"))]
    row["result"] = dict(backend="scheduler/host", status="PASS", scenario=mode,
                         observed=override if override is not None else observed)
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
    sys.exit(run_suite("本轮空闲页与 Prefill 分块", (*EXPECTED, *BAD), tuple(EXPECTED), (), fixture, None, probe=host))

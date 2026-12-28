#!/usr/bin/env python3
"""进程 Worker 加载时的本卡 K/V 页池上限、完整性和副本逐卡检查。"""

import sys

from run_process_tp import run_case
from run_qwen35_batch import run_suite

# 零仅表示检查器已验证该错误布局被拒绝。实际启动不得发布零容量。
HOST = {
    "reserved": 980, "net": 980, "tp4": 960, "temporary": 960,
    "wrong_count": 0, "wrong_order": 0, "duplicate_layer": 0, "duplicate_pool": 0,
    "wrong_layer": 0, "missing_v": 0, "short_v": 0, "truncated_v": 0, "extra_pool": 0,
}
BAD = {
    "twice": ("net", 960), "gross": ("reserved", 1000), "summed": ("tp4", 3940),
    "only_root": ("tp4", 1000), "dynamic": ("temporary", 0),
    "missing_part": ("missing_v", 1000), "overdraw": ("short_v", 16),
    "bytes_ignored": ("truncated_v", 16), "bool": ("wrong_order", False),
}


def verify(mode, report):
    """/** 只对指定用例的主机检查结果判定通过，零容量须来自已验证的拒绝场景。 */"""
    if (report.get("backend") != "worker/host" or report.get("status") != "PASS"
            or report.get("scenario") != mode or type(report.get("usable")) is not int
            or report["usable"] != HOST[mode]):
        raise AssertionError(f"{mode} 页池核对记录不符，预期 {HOST[mode]}，实际 {report}")


def fixture(directory, name, row):
    """/** 从各池物理量及固定页数推导预期证据，损坏版本不得通过结果检查。 */"""
    mode, invalid = BAD.get(name, (name, None))
    if mode in ("tp4", "temporary"):
        pages = min(1024 - fixed for fixed in (24, 44, 64, 24))
    elif mode in ("reserved", "net"):
        pages = min(1024 - 2, 1000, 1000, 1000 - 20 if mode == "reserved" else 980)
    else:
        pages = 0
    row["result"] = dict(backend="worker/host", status="PASS", scenario=mode,
                         usable=pages if invalid is None else invalid)
    try:
        verify(mode, row["result"])
    except AssertionError as error:
        if name not in BAD:
            raise
        row["rejected"] = str(error)
    else:
        if name in BAD:
            raise AssertionError("错误容量未被拒绝")


def host(args, directory, row, *, peer=False):
    """/** 调用已有的主机检查程序核对正式启动预算与调度器，无需启动 CUDA。 */"""
    name = row["case"]
    command = [str(args.build.resolve() / "weaveinfer_qwen35_index_check"), "--startup-inventory", name]
    row["result"] = run_case(name, command, directory, 20)
    verify(name, row["result"])


if __name__ == "__main__":
    sys.exit(run_suite("启动页池容量上限", (*HOST, *BAD), tuple(HOST), (), fixture, None, probe=host))

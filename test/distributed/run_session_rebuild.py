#!/usr/bin/env python3
"""主机模式单独检查空闲 Worker 组的回收与重建。"""

import sys

from run_process_tp import run_case
from run_qwen35_batch import run_suite

# 顺序为创建尝试、间隔等待、加载失败、成功恢复。恢复成功不会重置累计上限。
REBUILD = {"rebuild_missing_exit": (0, 0, 0, 0),
           "rebuild_ok": (1, 1, 0, 1), "rebuild_retry": (2, 2, 1, 1), "rebuild_exhaust": (2, 2, 2, 0),
           "rebuild_repeat": (2, 2, 0, 2), "rebuild_healthy": (0, 0, 0, 0), "rebuild_abort": (0, 1, 0, 0)}


def probe(args, directory, row, *, peer=False):
    """/**
     * 通过已有控制程序复核重建次数、旧进程回收及失败原因。
     * @param args 含现有产物目录的命令行参数。
     * @param directory 本用例独立结果目录。
     * @param row 传入用例名，写回检查器报告。
     * @param peer 公共测试接口保留参数，本组不使用对照设备。
     */"""
    name = row["case"]
    build = args.build.resolve()
    command = [str(build / "weaveinfer_tp_check"), "--control-only", "--case", name,
               "--worker", str(build / "weaveinfer_tp_worker"), "--devices", "0,1"]
    result = run_case(name, command, directory, 20)
    row["result"] = result
    counts = tuple(result.get(key) for key in ("attempts", "waits", "load_failures", "ready_count"))
    if (result.get("backend") != "process/control-only" or result.get("workers_reaped") is not True or
            result.get("status") != "PASS" or any(type(v) is not int for v in counts) or counts != REBUILD[name]):
        raise AssertionError(f"wrong group recovery: {result}")
    if name == "rebuild_missing_exit" and "missing worker exit status" not in result.get("recovery_error", ""):
        raise AssertionError("lost cause of unsafe rebuild")


if __name__ == "__main__":
    sys.exit(run_suite("空闲 Worker 组重建", (), tuple(REBUILD), (), None, None, probe=probe))

#!/usr/bin/env python3
"""分别核验模拟报告和已有主机产物的回收进度、补发与最终核销证据。"""
import json

from run_process_tp import run_case
from run_qwen35_batch import run_suite

WATCH = ("complete", "handle", "failed", "generation")
RETRY = ("mixed", "race", "unsent")
SINGLE = ("plain", "delayed", "silent", "identity", "duplicate", "session", "sequence", "error")
HOST = (*WATCH, *RETRY, *SINGLE)
GOOD = ("plain", "mixed", "race", "complete", "silent", "delayed")
BAD = ("early", "extended", "resent", "no_wait", "wrong_path", "missed_retry", "lost_poll", "no_time",
       "bool", "float", "unknown", "failure")


def verify(mode, data):
    """/** 按场景独立检查句柄轮询次数、实际发送轮数及等待窗口。 */"""
    if (mode not in HOST or not isinstance(data, dict) or data.get("status") != "PASS" or
            data.get("backend") != "process/release-progress"):
        raise ValueError("invalid release progress report")
    if mode in WATCH:
        if type(data.get("polls")) is not int or data["polls"] != 3:
            raise ValueError("invalid poll count")
        return
    count = data.get("sends")
    if type(count) is not int or count != (2 if mode in RETRY else 1):
        raise ValueError("wrong send count")
    elapsed = data.get("elapsed_ms")
    minimum = 700 if mode == "silent" else 350 if mode == "delayed" else 200 if mode in RETRY else 0
    if type(elapsed) is not int or not minimum <= elapsed < 2200:
        raise ValueError("invalid wait window")


def fixture(directory, name, row):
    """/** 验证模拟数据的判定逻辑，不以合成时间作为真实通信证据。 */"""
    mode = {"early": "silent", "extended": "silent", "no_wait": "delayed", "lost_poll": "complete",
            "missed_retry": "mixed", "unknown": "unknown"}.get(name, name if name in GOOD else "plain")
    data = dict(status="PASS", backend="process/release-progress")
    if mode in WATCH:
        data["polls"] = 1 if name == "lost_poll" else 3
    else:
        data["sends"] = {"resent": 2, "missed_retry": 1, "bool": True}.get(name, 2 if mode in RETRY else 1)
        if name != "no_time":
            data["elapsed_ms"] = {"early": 699, "extended": 2200, "no_wait": 349, "float": 1.0}.get(
                name, 700 if mode == "silent" else 350)
    if name == "failure":
        data["status"] = "FAIL"
    if name == "wrong_path":
        data["backend"] = "mock"
    row["evidence"] = data
    (directory / "native.json").write_text(json.dumps(data))
    try:
        verify(mode, data)
    except ValueError as error:
        if name in GOOD:
            raise
        row["detected"] = str(error)
    else:
        if name in BAD:
            raise AssertionError("missed invalid progress evidence")


def probe(args, directory, row, *, peer=False):
    """/** 通过已有的 C++ 检查器驱动完成句柄或两条真实 Unix 流连接。 */"""
    name = row["case"]
    program = args.build.resolve() / "weaveinfer_release_progress_check"
    row["native"] = run_case(name, [str(program), name], directory, 10)
    verify(name, row["native"])


if __name__ == "__main__":
    raise SystemExit(run_suite("回收进行中与最终回执", (*GOOD, *BAD), HOST, (), fixture, None, probe=probe))

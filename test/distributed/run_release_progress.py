#!/usr/bin/env python3
"""分别核验模拟报告和已有主机产物的回收进度、补发与最终核销证据。"""
import json

from run_process_tp import run_case
from run_qwen35_batch import run_suite

WATCH = ("complete", "handle", "failed", "generation")
RETRY = ("mixed", "race", "unsent")
SINGLE = ("plain", "delayed", "silent", "identity", "duplicate", "session", "sequence", "error")
# 归还完成标记、完整负载字节数（-1 表示无完整输入）、预期异常、至少探测次数。
INBOX = {
    "rx_idle": (True, -1, "", 3),
    "rx_ping": (False, 0, "", 1),
    "rx_header": (True, 28, "", 2),
    "rx_boundary": (True, 28, "", 2),
    "rx_body": (True, 28, "", 2),
    "rx_large": (False, 1 << 20, "", 2),
    "rx_oversize": (False, -1, "process TP payload exceeds limit", 1),
    "rx_closed": (False, -1, "release monitor disconnected", 2),
    "rx_fault": (False, -1, "release failed", 2),
}
HOST = (*WATCH, *RETRY, *SINGLE, *INBOX)
GOOD = ("plain", "mixed", "race", "complete", "silent", "delayed", "rx_body", "rx_idle", "rx_large", "rx_closed")
BAD = ("early", "extended", "resent", "no_wait", "wrong_path", "missed_retry", "lost_poll", "no_time",
       "bool", "float", "unknown", "failure", "truncated", "wrong_ack", "no_probe", "no_fault")


def verify(mode, data):
    """/** 按场景独立检查句柄轮询次数、实际发送轮数及等待窗口。 */"""
    if (mode not in HOST or not isinstance(data, dict) or data.get("status") != "PASS" or
            data.get("backend") != "process/release-progress"):
        raise ValueError("invalid release progress report")
    if mode in WATCH:
        if type(data.get("polls")) is not int or data["polls"] != 3:
            raise ValueError("invalid poll count")
        return
    if mode in INBOX:
        confirmed, size, reason, minimum = INBOX[mode]
        if (data.get("confirmed") is not confirmed or type(data.get("payload_bytes")) is not int or
                data["payload_bytes"] != size or data.get("error") != reason or
                type(data.get("probes")) is not int or data["probes"] < minimum):
            raise ValueError("invalid pending release input evidence")
        return
    expected = 0 if mode in {"identity", "session", "sequence"} else 1
    if type(data.get("draining")) is not int or data["draining"] != expected:
        raise ValueError("wrong draining count")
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
            "missed_retry": "mixed", "unknown": "unknown", "truncated": "rx_large", "wrong_ack": "rx_body",
            "no_probe": "rx_idle", "no_fault": "rx_closed"}.get(name, name if name in GOOD else "plain")
    data = dict(status="PASS", backend="process/release-progress")
    if mode in INBOX:
        data.update(confirmed=mode == "rx_idle" or (mode == "rx_body" and name != "wrong_ack"),
                    probes=1 if name == "no_probe" else 3,
                    payload_bytes={"rx_large": 1048575 if name == "truncated" else 1048576, "rx_body": 28}.get(mode, -1),
                    error="release monitor disconnected" if mode == "rx_closed" and name != "no_fault" else "")
    elif mode in WATCH:
        data["polls"] = 1 if name == "lost_poll" else 3
    else:
        data["draining"] = True if name == "bool" else 1
        data["sends"] = {"resent": 2, "missed_retry": 1}.get(name, 2 if mode in RETRY else 1)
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

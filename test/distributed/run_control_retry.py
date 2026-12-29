#!/usr/bin/env python3
"""分别核对模拟报告和已有 C++ 主机产物的真实连接重试路径。"""
import json

from run_process_tp import run_case
from run_qwen35_batch import run_suite

RECEIPTS = {
    1: ("normal", "bad_session", "bad_sequence", "wrong_key", "disconnect"),
    2: ("once", "old_first", "new_first", "split", "split_body", "conflict", "query", "miss"),
    3: ("twice", "timeout", "candidate"),
}
SENDS = {name: count for count, names in RECEIPTS.items() for name in names}
CHECKS = ("load", "begin", "batch", "clear", "unload", "bounds", "expired", "session", "reason",
          "generation", "original", "lookup_deferred", "lookup_conflict", "lookup_stale")
HOST = (*SENDS, *CHECKS)
VALID = ("normal", "query", "timeout", "candidate", "twice", "conflict", "bounds")
BAD = ("extra", "missing", "broadcast", "fraction", "bool", "no_counts", "early", "extended", "backend",
       "failure", "no_time", "unknown", "wrong_target")


def verify(mode, report):
    """/** 核对逐卡收到的次数、实际路径及总等待时限，不用最终成功标记替代证据。 */"""
    if (not isinstance(report, dict) or report.get("status") != "PASS" or
            report.get("backend") != "process/control-retry" or mode not in HOST):
        raise ValueError("wrong control retry result")
    if mode in CHECKS:
        return
    sends = SENDS[mode]
    expected = [0, 0, sends, 0] if mode in ("query", "miss") else [1, 1, sends, 1]
    counts = report.get("received")
    if counts != expected or any(type(n) is not int for n in counts):
        raise ValueError("wrong retry recipients")
    elapsed = report.get("elapsed_ms")
    interval = 10000 if mode == "candidate" else 150
    if type(elapsed) is not int or elapsed < (sends - 1) * interval:
        raise ValueError("invalid retry timing")
    if mode in ("timeout", "candidate") and not 3 * interval <= elapsed < 3 * interval + 1500:
        raise ValueError("wrong retry deadline")


def fixture(directory, name, row):
    """/** 单独构造正常、漏卡、越界及损坏报告。此处不启动进程或模拟 C++ 定时器。 */"""
    mode = name if name in VALID else "candidate"
    data = dict(status="PASS", backend="process/control-retry", received=[1, 1, 3, 1], elapsed_ms=30000)
    if mode == "normal":
        data.update(received=[1, 1, 1, 1], elapsed_ms=0)
    elif mode == "query":
        data.update(received=[0, 0, 2, 0], elapsed_ms=150)
    elif mode == "timeout":
        data.update(elapsed_ms=450)
    elif mode == "twice":
        data.update(elapsed_ms=300)
    elif mode == "conflict":
        data.update(received=[1, 1, 2, 1], elapsed_ms=151)
    elif mode == "bounds":
        data.pop("received")
        data.pop("elapsed_ms")
    if name == "no_counts":
        data.pop("received")
    elif name == "no_time":
        data.pop("elapsed_ms")
    elif name == "unknown":
        mode = "unsupported"
    elif name in ("broadcast", "wrong_target"):
        mode = "query"
        data["received"] = [1, 1, 2, 1] if name == "broadcast" else [0, 2, 0, 0]
    else:
        data.update({"extra": dict(received=[1, 2, 3, 1]), "missing": dict(received=[1, 1, 3]),
                     "fraction": dict(received=[1, 1, 3.0, 1]), "bool": dict(received=[True, 1, 3, 1]),
                     "early": dict(elapsed_ms=29999), "extended": dict(elapsed_ms=31500),
                     "backend": dict(backend="mock"), "failure": dict(status="FAIL")}.get(name, {}))
    (directory / "native.json").write_text(json.dumps(data))
    row["evidence"] = data
    try:
        verify(mode, data)
    except ValueError as error:
        if name in VALID:
            raise
        row["detected"] = str(error)
    else:
        if name in BAD:
            raise AssertionError("missed damaged evidence")


def probe(args, directory, row, *, peer=False):
    """/** 仅调用已构建的主机程序。候选时间用例按真实 30 秒上限执行，其他用例缩短间隔。 */"""
    mode = row["case"]
    binary = args.build.resolve() / "weaveinfer_control_retry_check"
    row["native"] = run_case(mode, [str(binary), mode], directory, 45)
    verify(mode, row["native"])


if __name__ == "__main__":
    raise SystemExit(run_suite("按连接重试与迟到确认核对", (*VALID, *BAD), HOST, (), fixture, None, probe=probe))

#!/usr/bin/env python3
"""启动档位检查。主机模式只调用已有 C++ 产物，实机选档在正式入口脚本中核对。"""

import os
import sys

from run_process_tp import run_case
from run_qwen35_batch import run_suite
from weaveinfer.qwen3_process_chat import QWEN35_BACKEND, check_qwen35_process

GIB = 1 << 30
# 名称、单卡总量、并发数、在线和离线每轮 Token 初值。
PROFILES = {
    "small": ("RTX 4090", 24 * GIB, 256, 2048, 8192),
    "below70": ("NVIDIA H100", 70 * GIB - 1, 256, 2048, 8192),
    "at70": ("NVIDIA H100", 70 * GIB, 1024, 8192, 16384),
    "above70": ("NVIDIA H100", 70 * GIB + 1, 1024, 8192, 16384),
    "below160": ("NVIDIA H200", 160 * GIB - 1, 1024, 8192, 16384),
    "at160": ("NVIDIA B200", 160 * GIB, 1024, 16384, 16384),
    "above160": ("NVIDIA B300", 160 * GIB + 1, 1024, 16384, 16384),
    "a100": ("NVIDIA A100-SXM4-80GB", 80 * GIB, 256, 2048, 8192),
    "h100": ("NVIDIA H100 PCIe", 80 * GIB, 1024, 8192, 16384),
    "gb10": ("NVIDIA GB10", 128 * GIB, 256, 2048, 8192),
    "exact": ("a100", 70 * GIB, 256, 2048, 8192),
    "other": ("NVIDIA GB100", 80 * GIB, 1024, 8192, 16384),
}
HOST = {f"{k}_{mode}": (gpu, total, mode, (batch, online if mode == "online" else offline))
        for k, (gpu, total, batch, online, offline) in PROFILES.items() for mode in ("online", "offline")}
for fault in ("bad_marker", "truncated", "empty", "zero", "embedded_nul"):
    HOST[fault] = ("" if fault == "empty" else "GPU", 0 if fault == "zero" else 24 * GIB, "online", None)
FIXTURES = {
    "online": {}, "offline": {}, "legacy": {}, "missing": {}, "mode": {"mode": "offline"},
    "zero": {"device_total_bytes": "0"}, "bad_type": {"device_total_bytes": 80 * GIB},
    "overflow": {"device_total_bytes": str(1 << 64)}, "unicode": {"device_total_bytes": "一"},
    "batch": {"max_batch": True}, "negative": {"max_batch": -1}, "tokens": {"max_batched_tokens": 0},
    "overflow_tokens": {"max_batched_tokens": 1 << 31},
}


def fixture(directory, name, row):
    """注入独立的启动应答，核对场景、字节数字符串及两个整型候选上限。"""
    online = name not in ("offline", "legacy")
    pid = os.getpid() + 1
    report = dict(backend=QWEN35_BACKEND, model_type="qwen3_5", execution="eager", coordinator_pid=pid,
                  workers=[dict(rank=0, device=0, pid=pid + 1)])
    if name not in ("legacy", "missing"):
        candidate = dict(mode="online" if online else "offline", device_total_bytes=str(24 * GIB),
                         max_batch=256, max_batched_tokens=2048 if online else 8192)
        candidate.update(FIXTURES[name])
        report["startup_candidate"] = candidate
    row["input"] = report
    valid = name in ("online", "offline", "legacy")
    try:
        check_qwen35_process(report, [0], pid, live=False, online=online)
    except RuntimeError as exc:
        if valid or "startup" not in str(exc):
            raise
        row["rejected"] = str(exc)
    else:
        if not valid:
            raise AssertionError(f"accepted invalid startup profile {name}")


def probe(args, directory, row, *, peer=False):
    """传递单卡原始硬件信息给 C++ 并核对两个初值或明确拒绝记录。"""
    name = row["case"]
    gpu, size, mode, limits = HOST[name]
    binary = args.build.resolve() / "weaveinfer_qwen35_index_check"
    cmd = [str(binary), "--schedule-profile", name, gpu, str(size), mode]
    result = run_case(name, cmd, directory, 30, parse_json=False)
    expected = f"QWEN35_PROFILE {name} {limits[0]} {limits[1]}" if limits else f"QWEN35_PROFILE_REJECT {name}"
    row.update(native=result, expected=expected)
    if result["status"] != "PASS" or expected not in (directory / f"{name}.stdout.log").read_text().splitlines():
        raise RuntimeError(f"incorrect device profile {name}, expected {expected}")


if __name__ == "__main__":
    if "--model" in sys.argv or any(a.startswith("--model=") for a in sys.argv):
        raise SystemExit("使用 --entry-only 核对正式设备选档")
    sys.exit(run_suite("在线及离线初始档位", FIXTURES, HOST, (), fixture, None, probe=probe))

#!/usr/bin/env python3
"""稠密 TP1 启动资源约束、预热容量回执与新 Worker 重试。"""

import os
import sys
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from run_process_tp import run_case
from run_qwen35_batch import run_suite
from run_qwen35_entry import RATIOS, run_entry
from run_qwen35_warmup import audit as audit_generation
from weaveinfer.qwen3_process_chat import QWEN35_BACKEND, check_qwen35_process

HOST = ("slot_cap", "token_cap", "joint_cap", "fixed_slots", "fixed_tokens", "no_slots", "chunk_short",
        "ordinary", "missing_reason", "truncated", "suffix", "wrong_chunk", "wrong_op", "wrong_slots", "nul",
        "oversize", "first", "second", "last", "exhaust", "explicit", "ordinary_error", "cleanup")
VALID = ("first", "second", "small", "explicit", "legacy", "adjust_session")
FIXTURES = (*VALID, "empty", "wrong_type", "not_object", "bad_chunk", "bool_batch", "bool_pid", "zero",
            "wrong_first", "wrong_shape", "fixed_retry", "no_reason", "wrong_reason", "two_ready",
            "non_capacity", "no_ready", "same_block", "larger", "wrong_pid", "slots")
DEVICE = ("initial", "pressure")


def fixture(directory, name, row):
    """/** 校验协议语义。会话用例走正式 CLI，其余用例每次仅注入一种应答变化。 */"""
    if name == "adjust_session":
        with (directory / "stdout.log").open("w") as out, (directory / "stderr.log").open("w") as err:
            with redirect_stdout(out), redirect_stderr(err):
                row["result"] = run_entry(SimpleNamespace(fixtures_only=True), directory, "run")
        if len(row["result"]["startup_attempts"]) != 2:
            raise AssertionError("missing simulated retry")
        return

    pid = os.getpid() + 1
    chunk = 7 if name == "small" else 2048
    fixed = name in ("explicit", "fixed_retry")
    initial = 2048 if fixed else 8192
    first = dict(status="capacity", reason="confirmed", max_batch=1, max_batched_tokens=initial,
                 prefill_limit=chunk, worker_pid=pid + 2)
    last = dict(status="ready", max_batch=1, max_batched_tokens=chunk // 2, prefill_limit=chunk // 2, worker_pid=pid + 1)
    attempts = [first, last]
    if name in ("first", "explicit"):
        last.update(max_batched_tokens=initial, prefill_limit=chunk)
        attempts = [last]
    elif name == "empty":
        attempts = []
    elif name == "wrong_type":
        attempts = first
    elif name == "not_object":
        attempts[0] = None
    elif name == "no_reason":
        first.pop("reason")
    first.update({"bool_batch": dict(max_batch=True), "bool_pid": dict(worker_pid=True), "zero": dict(prefill_limit=0),
                  "wrong_first": dict(max_batched_tokens=4096), "wrong_shape": dict(prefill_limit=1000),
                  "wrong_reason": dict(reason=7), "two_ready": dict(status="ready"),
                  "non_capacity": dict(status="device_error")}.get(name, {}))
    last.update({"no_ready": dict(status="capacity"), "wrong_pid": dict(worker_pid=pid + 3),
                 "same_block": dict(max_batched_tokens=2048, prefill_limit=2048),
                 "larger": dict(max_batched_tokens=16384, prefill_limit=2048),
                 "slots": dict(max_batch=2)}.get(name, {}))
    report = dict(backend=QWEN35_BACKEND, model_type="qwen3_5", execution="eager", coordinator_pid=pid,
                  workers=[dict(rank=0, device=0, pid=pid + 1)], chunked_prefill_size=1 if name == "bad_chunk" else chunk,
                  startup_candidate=dict(mode="offline", device_total_bytes=str(24 << 30),
                                         max_batch=256, max_batched_tokens=initial))
    if name != "legacy":
        report["startup_attempts"] = attempts
    row["input"] = report
    try:
        check_qwen35_process(report, [0], pid, live=False, max_batched_tokens=initial if fixed else -1,
                             chunked_prefill_size=chunk)
    except RuntimeError as error:
        if name in VALID or "startup" not in str(error):
            raise
        row["rejected"] = str(error)
    else:
        if name not in VALID:
            raise AssertionError("incorrect startup attempt accepted")


def probe(args, directory, row, *, peer=False):
    """/**
     * 主机模式检查真实的 C++ 选择器及协议。设备模式用引擎显存比例限制工作区，
     * 不占用其他进程显存，不注入模拟 CUDA 失败。没有可验证的预算区间时记录失败。
     */"""
    name = row["case"]
    if not args.model:
        cmd = [str(args.build.resolve() / "weaveinfer_qwen35_index_check"), "--startup-adjustment", name]
        result = row["native"] = run_case(name, cmd, directory, 30, parse_json=False)
        if (result["status"] != "PASS" or f"QWEN35_ADJUST_PASS {name}" not in
                (directory / f"{name}.stdout.log").read_text().splitlines()):
            raise RuntimeError(f"startup adjustment check failed for {name}")
        return

    def launch(root, ratio):
        with patch.dict(RATIOS, run=("run", "--gpu-memory-utilization", ratio)), patch.dict(
                os.environ, WEAVEINFER_GENERATION_PROGRESS_TRACE="1"):
            with (root / "stdout.log").open("w") as out, (root / "stderr.log").open("w") as err:
                with redirect_stdout(out), redirect_stderr(err):
                    # 固定单槽以隔离 Token 预算重试，避免默认并发降档掩盖块长变化。
                    return run_entry(args, root, "run", batch=1, extra=["--max_batch", "1"])

    ratio = 0.9
    if name == "pressure":
        base = directory / "calibration"
        base.mkdir()
        calibration = row["calibration"] = launch(base, ratio)
        if len(calibration["startup_attempts"]) != 1:
            raise ValueError("calibration already reduced the budget")
        root, = base.glob("logs/*/session")
        line, = [s for s in (root / "native.stderr.log").read_text().splitlines()
                 if s.startswith("WORKER_WARMUP_MEMORY ")]
        low = dict(field.split("=") for field in line.split()[1:])
        data = calibration["worker_memory"]
        floor = data["weights"] + int(low["base_kv"]) + int(low["states"]) + data["managed"]
        peak = data["before"] - int(low["min_free"])
        if peak <= floor:
            raise ValueError("no measured workspace above the storage minimum")
        # 留出测量波动空间。比例落在两个整数之间，避免浮点表示影响向下取整。
        ratio = (peak - (peak - floor) // 8 - 0.5) / data["total"]
        row["pressure_ratio"] = ratio
    report = row["result"] = launch(directory, ratio)
    return (min(report["chunked_prefill_size"], report["startup_candidate"]["max_batched_tokens"],
                report["startup_attempts"][0]["context_limit"]),)


def audit(directory, length, row):
    """/** 核对真实预热次数、原进程回收，以及最终新进程的执行和采样结果。 */"""
    report = row["result"]
    attempts = report["startup_attempts"]
    if any(attempt["max_batch"] != 1 for attempt in attempts):
        raise ValueError("single-slot retry changed concurrency")
    if (len(attempts) > 1) != (row["case"] == "pressure"):
        raise ValueError("required startup path not observed")
    if any(Path(f"/proc/{entry['worker_pid']}").exists() for entry in attempts):
        raise ValueError("warmup worker not reaped")
    if row["case"] == "pressure":
        audit_generation(directory / "calibration", length, {"result": row["calibration"]})
    audit_generation(directory, length, row)


if __name__ == "__main__":
    sys.exit(run_suite("单卡启动参数调整与容量重试", FIXTURES, HOST, DEVICE, fixture, audit, probe=probe))

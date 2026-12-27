#!/usr/bin/env python3
"""从正式稠密 TP1 入口核对部分层写入失败后未确认进度、未采样、未重试并完成隔离。"""

import argparse
import json
import os
from pathlib import Path
import re
import shlex
import struct
import sys
import traceback

from run_process_tp import capture, case_process, parse_report, save_report, wait_case
from run_qwen35_counts import TAG

HOST = ("preflight", "kv", "window", "incomplete", "device")
# 固定输入长度、故障段起点、故障段长度。后两项均跨越第一个 128 Token 页边界。
PLANS = {"first": (8, 0, 8), "second": (130, 128, 2), "decode": (128, 128, 1)}
REJECT = {"wrong_exit": "unexpected exit", "wrong_backend": "unexpected path", "no_fault": "fault evidence",
          "wrong_layer": "fault evidence", "old_usable": "fault evidence", "wrong_count": "fault evidence",
          "no_isolation": "isolation", "no_shutdown": "isolation", "false_release": "isolation",
          "partial_result": "output", "extra_sample": "output", "advanced": "event sequence",
          "retry": "event sequence", "missing_submit": "event sequence", "extra_index": "cache records",
          "extra_prefix": "cache records", "missing_prefix": "cache records", "wrong_owner": "prefix identity",
          "truncated": "prefix identity", "wrong_input": "prefix identity", "wrong_request": "unexpected path"}


def audit(directory, scenario, code, report, log):
    """/**
     * 核对上一个成功段的证据和失败段的最后一次提交，拒绝仅凭进程退出判定通过。
     * @param directory 单用例独占的执行器诊断目录。
     * @param scenario 固定的首块、跨页分块或单步解码场景。
     * @param code 正式生成进程退出码，注入成功时须为 1。
     * @param report 协调器最终输出，包含设备、已交付采样步、故障和退出状态。
     * @param log 协调器及 Worker 标准错误日志。
     * @return 失败前最后一次完整确认的输入长度。
     */"""
    length, start, count = PLANS[scenario]
    decode = scenario == "decode"
    if code != 1 or report.get("status") != "FAIL":
        raise ValueError("unexpected exit")
    if (report.get("backend") != "qwen35_process_tp1_eager" or report.get("execution") != "eager" or
            len(report.get("workers", [])) != 1 or report.get("chunked_prefill_size") != 128 or
            report.get("request", {}).get("token_ids") != list(range(100, 100 + length)) or
            report.get("request", {}).get("max_new_tokens") != 2):
        raise ValueError("unexpected path")
    if (report.get("group_failed") is not True or report.get("shutdown_complete") is not True or
            "cache_after_error" in report or "cleanup_error" in report):
        raise ValueError("isolation or shutdown not confirmed")

    plans = re.findall(r"^QWEN35_LAYERS plan=([FL]+)$", log, flags=re.MULTILINE)
    if len(plans) != 1 or "FL" not in plans[0]:
        raise ValueError("fault evidence missing layer plan")
    layer = plans[0].index("FL") + 1
    reason = (f"scope=Worker injected failure after convolution layer={layer} context=1 generation=1 "
              f"start={start} count={count} confirmed={start} usable=0 isolated=1")
    if not report.get("error", "").endswith(reason) or log.count(reason) != 1:
        raise ValueError("fault evidence does not match partially updated layer or input range")
    steps = report.get("steps")
    if (not isinstance(steps, list) or len(steps) != int(decode) or
            any(key in report for key in ("token_ids", "finish_reason", "cache_after_generate"))):
        raise ValueError("output from unconfirmed computation")
    events = [line for line in log.splitlines() if line.startswith(TAG + " ")]
    if not events or len(events[0].split()) != 12 or not re.fullmatch(r"[0-9a-f]{32}", events[0].split()[1]):
        raise ValueError("event sequence missing identity")
    key = events[0].split()[1]
    prefix = f"{TAG} {key} 1 "
    expected = []
    if start:
        step = int(decode)
        expected += [prefix + f"submit prefill 0 128 {step} 128 0 0 -1",
                     prefix + f"forward prefill 0 128 {step} 128 128 0 -1"]
        if decode:
            token = steps[0]["token_id"]
            if type(token) is not int or token < 0:
                raise ValueError("invalid previous output")
            expected.append(prefix + f"sample prefill 0 128 1 128 128 1 {token}")
    phase = "decode" if decode else "prefill"
    expected.append(prefix + f"submit {phase} {start} {count} {1 + int(decode)} {start+count} {start} {int(decode)} -1")
    if events != expected:
        raise ValueError(f"event sequence shows missing, repeated or confirmed work: {events}")

    names = {"index_1_0.txt", "progress_1_1_0_128_prefill.bin"} if start else set()
    actual = {p.name for p in directory.iterdir() if p.name.startswith(("index_", "progress_"))}
    if actual != names:
        raise ValueError(f"cache records {actual} expected {names}")
    if start:
        with (directory / "index_1_0.txt").open() as stream:
            header = stream.readline().strip()
        # 只读取段头与实际消费的输入 ID，三类缓存张量的数值对照在 TP-04D7 中完成。
        expected_data = bytes.fromhex(key) + struct.pack("=4Q128I", 1, 1, 0, 128, *range(100, 228))
        with (directory / "progress_1_1_0_128_prefill.bin").open("rb") as stream:
            data = stream.read(len(expected_data))
        if header != f"{key} 1 1 0 0 128 0" or data != expected_data:
            raise ValueError("prefix identity or position mismatch")
    return start


def fixture(directory, scenario, fault, row):
    """构造首块、分块及解码失败的独立日志，逐个篡改进度、归属或回收证据。"""
    _, start, count = PLANS[scenario]
    key = "a" * 32
    reason = (f"scope=Worker injected failure after convolution layer=4 context=1 generation=1 "
              f"start={start} count={count} confirmed={start} usable=0 isolated=1")
    report = dict(status="FAIL", backend="qwen35_process_tp1_eager", workers=[dict(rank=0)],
                  execution="eager", chunked_prefill_size=128, request=row["input"], group_failed=True,
                  shutdown_complete=True, error="process TP worker: executor error 10 " + reason, steps=[])
    events = {
        "first": ["submit prefill 0 8 1 8 0 0 -1"],
        "second": ["submit prefill 0 128 0 128 0 0 -1", "forward prefill 0 128 0 128 128 0 -1",
                   "submit prefill 128 2 1 130 128 0 -1"],
        "decode": ["submit prefill 0 128 1 128 0 0 -1", "forward prefill 0 128 1 128 128 0 -1",
                   "sample prefill 0 128 1 128 128 1 7", "submit decode 128 1 2 129 128 1 -1"],
    }[scenario]
    if scenario == "decode":
        report["steps"].append(dict(token_id=7))
    if start:
        (directory / "index_1_0.txt").write_text(f"{key} 1 1 0 0 128 0\n")
        owner = "b" * 32 if fault == "wrong_owner" else key
        if fault != "missing_prefix":
            inputs = list(row["input"]["token_ids"][:128])
            if fault == "wrong_input":
                inputs[-1] += 1
            data = bytes.fromhex(owner) + struct.pack("=4Q128I", 1, 1, 0, 128, *inputs)
            if fault == "truncated":
                data = data[:-1]
            (directory / "progress_1_1_0_128_prefill.bin").write_bytes(data)

    if fault == "wrong_backend":
        report["execution"] = "graph"
    elif fault == "wrong_request":
        report["request"] = dict(row["input"], max_new_tokens=1)
    elif fault == "no_fault":
        report["error"] = "load failed"
    elif fault == "wrong_layer":
        report["error"] = report["error"].replace("layer=4", "layer=0")
    elif fault == "old_usable":
        report["error"] = report["error"].replace("usable=0", "usable=1")
    elif fault == "wrong_count":
        report["error"] = report["error"].replace("confirmed=128", "confirmed=129")
    elif fault == "no_isolation":
        report["group_failed"] = False
    elif fault == "no_shutdown":
        report["shutdown_complete"] = False
    elif fault == "false_release":
        report["cache_after_error"] = []
    elif fault == "partial_result":
        report["token_ids"] = [7]
    elif fault == "extra_sample":
        report["steps"].append(dict(token_id=9))
    elif fault == "advanced":
        events.append("forward decode 128 1 2 129 129 1 -1")
    elif fault == "retry":
        events.append(events[-1])
    elif fault == "missing_submit":
        events.pop()
    elif fault == "extra_index":
        (directory / "index_1_128.txt").touch()
    elif fault == "extra_prefix":
        (directory / "progress_1_1_128_1_decode.bin").touch()

    row["exit_code"] = 0 if fault == "wrong_exit" else 1
    (directory / "stdout.log").write_text(json.dumps(report))
    (directory / "stderr.log").write_text("QWEN35_LAYERS plan=LLLFLLLF\n" +
        "".join(f"{TAG} {key} 1 {event}\n" for event in events) + "executor error 10 " + reason + "\n")


def native(args, directory, name, row):
    """主机检查调用已有 C++ 用例，设备检查从正式命令行启动独立进程组并保留失败现场。"""
    build = args.build.resolve()
    env = os.environ.copy()
    if args.host_only:
        cmd = [str(build / "weaveinfer_qwen35_index_check"), "--cache-failure", name]
    else:
        for key in ("WEAVEINFER_TP", "WEAVEINFER_QWEN35_THREAD_TP", "WEAVEINFER_QWEN35_KV_TRACE_DIR",
                    "WEAVEINFER_QWEN35_CONV_TRACE_DIR", "WEAVEINFER_QWEN35_RECURRENT_TRACE_DIR"):
            env.pop(key, None)
        row["environment"] = dict(
            WEAVEINFER_PREFIX_CACHE="0", WEAVEINFER_CUDA_GRAPH="0", WEAVEINFER_QWEN35_ENABLE_MTP="0",
            WEAVEINFER_SKIP_WARMUP="0", WEAVEINFER_QWEN35_LAYER_TRACE="1",
            WEAVEINFER_QWEN35_INDEX_TRACE_DIR=str(directory), WEAVEINFER_GENERATION_PROGRESS_TRACE="1",
            WEAVEINFER_QWEN35_PROGRESS_TRACE_DIR=str(directory), WEAVEINFER_QWEN35_TEST_FAIL_AFTER_CONV=str(PLANS[name][1]))
        env.update(row["environment"])
        cmd = [str(build / "weaveinfer_tp_generate"), "--worker", str(build / "weaveinfer_tp_worker"),
               "--model", str(args.model.resolve()), "--model-type", "qwen3_5", "--devices", "0",
               "--request", str(directory / "request.json"), "--page-size", "128", "--tokens", "2048",
               "--chunked-prefill-size", "128", "--prefix-cache", "0", "--cuda-graph", "0"]
    row["command"] = shlex.join(cmd)
    with (directory / "stdout.log").open("x") as stdout, (directory / "stderr.log").open("x") as stderr:
        with case_process(cmd, stdout=stdout, stderr=stderr, env=env) as proc:
            row["exit_code"] = wait_case(proc, 30 if args.host_only else 600)


def main():
    """每个场景独立判定，任一证据不完整或退出异常均保留报告并返回非零。"""
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--fixtures-only", action="store_true")
    mode.add_argument("--build", type=Path)
    parser.add_argument("--host-only", action="store_true")
    parser.add_argument("--model", type=Path)
    parser.add_argument("--architecture")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    device = bool(args.build and not args.host_only)
    if args.host_only and (not args.build or args.model):
        parser.error("主机检查需要 --build，不能指定模型")
    if device and not (args.model and args.architecture):
        parser.error("设备检查需要 --model 和 --architecture")
    out = args.output.resolve()
    if not out.is_dir() or (out / "summary.json").exists():
        parser.error("需要独立结果目录")
    cases = dict.fromkeys(HOST if args.host_only else PLANS, "")
    if args.fixtures_only:
        cases.update(REJECT)
    backend = "process/TP1" if device else "C++/host" if args.host_only else "python/fixture"
    meta = dict(report_title="部分层写入后的缓存保护", expected_case_count=len(cases),
                report_description=backend + "，故障用例须命中指定写入位置并隔离，保留原始退出码。",
                command=shlex.join([sys.executable, *sys.argv]), git=capture(["git", "rev-parse", "HEAD"]),
                model=str(args.model), architecture=args.architecture or ("主机" if args.host_only else "未编译"),
                gpu=capture(["nvidia-smi", "--query-gpu=name,uuid", "--format=csv,noheader"]) if device else "未使用",
                cuda=capture(["nvidia-smi"]) if device else "未使用", warmup=int(device), iterations=1, repeats=1, seed=0)
    rows = []
    for name, expected in cases.items():
        directory = out / name
        row = dict(case=name, backend=backend, status="FAIL")
        try:
            directory.mkdir(mode=0o700)
            scenario = name if name in PLANS else "decode"
            if not args.host_only:
                row["input"] = dict(token_ids=list(range(100, 100 + PLANS[scenario][0])), max_new_tokens=2,
                                    temperature=0.0, top_k=0, top_p=1.0, seed=0, eos_token_ids=[])
                (directory / "request.json").write_text(json.dumps(row["input"]))
            if args.fixtures_only:
                fixture(directory, scenario, name, row)
            else:
                native(args, directory, name, row)
            output = (directory / "stdout.log").read_text(errors="replace")
            if args.host_only:
                if row["exit_code"] or output.strip() != f"QWEN35_CACHE_FAILURE_PASS {name}":
                    raise RuntimeError("host failure check did not pass")
            else:
                row["report"] = parse_report(output)
                log = (directory / "stderr.log").read_text(errors="replace")
                try:
                    row["confirmed"] = audit(directory, scenario, row["exit_code"], row["report"], log)
                except ValueError as error:
                    if not expected or expected not in str(error):
                        raise
                    row["reason"] = str(error)
                else:
                    if expected:
                        raise AssertionError(f"expected rejection: {expected}")
            row["status"] = "PASS"
        except Exception:
            row["reason"] = traceback.format_exc()
            traceback.print_exc()
        rows.append(row)
        (out / f"{name}.json").write_text(json.dumps(row, indent=2))
        status = save_report(out, rows, meta)
    return int(status != "PASS")


if __name__ == "__main__":
    raise SystemExit(main())

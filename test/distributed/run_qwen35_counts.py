#!/usr/bin/env python3
"""核对普通生成中协调器的计划、前向与采样事件，以及 TP1 Worker 实际消费的输入。"""

import argparse
import json
import os
from pathlib import Path
import re
import shlex
import sys
import traceback

from run_process_tp import capture, run_case, save_report


TAG = "WEAVEINFER_GENERATION_PROGRESS"
CHUNK = 4
# 每个请求给出输入 ID 和固定输出长度，同一会话中检查重新计数。
REQUESTS = ((list(range(100, 109)), 3), (list(range(20, 24)), 1))
HOST = ("counts_ahead", "counts_duplicate", "counts_invalid", "counts_cancel", "counts_restore",
        "counts_range", "generation_chunks")
FIXTURES = {
    "complete": "", "missing": "event count", "duplicate": "event count", "extra": "event count",
    "wrong_uuid": "event mismatch", "wrong_generation": "event mismatch", "wrong_phase": "event mismatch",
    "wrong_step": "event mismatch", "early_forward": "event mismatch", "early_output": "event mismatch",
    "sample_as_input": "event mismatch", "wrong_output": "event mismatch", "stale_output": "event mismatch",
    "wrong_input": "worker mismatch", "wrong_owner": "worker mismatch", "missing_index": "worker files",
    "extra_index": "worker files", "duplicate_uuid": "request identity",
}


def audit(directory, log, results):
    """/**
     * 从固定请求和实际输出独立推导预期事件，逐段核对协调器日志及 Worker 索引首行。
     * @param directory 本次请求的索引目录，索引只在本卡前向与三类缓存检查成功后写出。
     * @param log 协调器标准错误日志，允许包含其他诊断信息。
     * @param results 正式生成入口按顺序交付的请求 UUID 与输出 ID。
     * @return 核对通过的输入段数，缺失、重复或错配时抛出异常。
     */"""
    if len(results) != len(REQUESTS) or len({r["uuid"] for r in results}) != len(results):
        raise ValueError("request identity")
    events = [line.split() for line in log.read_text(errors="replace").splitlines() if TAG in line]
    expected, headers = [], {}
    for ctx, (prompt, outputs) in enumerate(REQUESTS, 1):
        key, ids = results[ctx - 1]["uuid"], results[ctx - 1]["token_ids"]
        if not re.fullmatch("[0-9a-f]{32}", key) or len(ids) != outputs:
            raise ValueError("request identity or output count")
        length = len(prompt)
        for start in [*range(0, length, CHUNK), *range(length, length + outputs - 1)]:
            prefill = start < length
            count = min(CHUNK, length - start) if prefill else 1
            end = start + count
            step = max(0, end - length + 1)
            phase = "prefill" if prefill else "decode"
            previous = 0 if prefill else ids[start - length]
            headers[f"index_{ctx}_{start}.txt"] = [key, 1, ctx, 0, start, count, previous]
            generated = 0 if prefill else step - 1
            segment = [phase, start, count, step, end]
            expected.append([TAG, key, 1, "submit", *segment, start, generated, -1])
            expected.append([TAG, key, 1, "forward", *segment, end, generated, -1])
            if step:
                expected.append([TAG, key, 1, "sample", *segment, end, step, ids[step - 1]])

    if len(events) != len(expected):
        raise ValueError(f"event count {len(events)} expected {len(expected)}")
    for i, (actual, wanted) in enumerate(zip(events, expected)):
        if actual != list(map(str, wanted)):
            raise ValueError(f"event mismatch {i}: {actual} expected {wanted}")
    if {p.name for p in directory.glob("index_*.txt")} != set(headers):
        raise ValueError("worker files missing or extra")
    for name, header in headers.items():
        with (directory / name).open() as stream:
            actual = stream.readline().split()
        if actual != list(map(str, header)):
            raise ValueError(f"worker mismatch {name}: {actual} expected {header}")
    return len(headers)


def fixture(directory, fault, row):
    """固定两条请求的六个实际输入段，按用例仅改动一种证据。"""
    a, b = "a" * 32, "b" * 32
    row["results"] = [dict(uuid=a, token_ids=[0, 7, 2]), dict(uuid=b, token_ids=[8])]
    # 依次为上下文、起点、末位置、采样步、前向前生成数、实际输入、输出。
    segments = ((1, 0, 4, 0, 0, 0, None), (1, 4, 8, 0, 0, 0, None), (1, 8, 9, 1, 0, 0, 0),
                (1, 9, 10, 2, 1, 0, 7), (1, 10, 11, 3, 2, 7, 2), (2, 0, 4, 1, 0, 0, 8))
    events = []
    for ctx, start, end, step, generated, previous, token in segments:
        key = a if ctx == 1 else b
        segment = ["prefill" if step <= 1 else "decode", start, end - start, step, end]
        events.append([TAG, key, 1, "submit", *segment, start, generated, -1])
        events.append([TAG, key, 1, "forward", *segment, end, generated, -1])
        if token is not None:
            events.append([TAG, key, 1, "sample", *segment, end, generated + 1, token])
        header = [key, 1, ctx, 0, start, end - start, previous]
        if start == 10 and fault == "wrong_input":
            header[-1] = 2
        if start == 10 and fault == "wrong_owner":
            header[0] = b
        if start != 10 or fault != "missing_index":
            (directory / f"index_{ctx}_{start}.txt").write_text(" ".join(map(str, header)) + "\n")

    changes = dict(wrong_uuid=(0, 1, b), wrong_generation=(1, 2, 2), wrong_phase=(7, 4, "prefill"),
                   wrong_step=(5, 7, 2), early_forward=(0, 9, 4), early_output=(5, 10, 1),
                   sample_as_input=(6, 9, 10), wrong_output=(9, 11, 0), stale_output=(13, 10, 3))
    if fault in changes:
        i, field, value = changes[fault]
        events[i][field] = value
    elif fault == "missing":
        events.pop()
    elif fault == "duplicate":
        events.insert(2, events[1])
    elif fault == "extra":
        events.append(events[-1])
    elif fault == "extra_index":
        (directory / "index_2_4.txt").touch()
    elif fault == "duplicate_uuid":
        row["results"][1]["uuid"] = a
    log = directory / "native.stderr.log"
    log.write_text("".join(" ".join(map(str, event)) + "\n" for event in events))
    return log


def native(args, directory, row):
    """通过正式服务工厂运行两个请求，读取协调器日志和本卡索引，不切换后端。"""
    from run_qwen35_process import QWEN35_BACKEND, require, start_worker

    config = json.loads((args.model / "config.json").read_text())
    vocab = config.get("text_config", config)["vocab_size"]
    for key in ("WEAVEINFER_TP", "WEAVEINFER_QWEN35_THREAD_TP", "WEAVEINFER_QWEN35_KV_TRACE_DIR",
                "WEAVEINFER_QWEN35_CONV_TRACE_DIR", "WEAVEINFER_QWEN35_RECURRENT_TRACE_DIR",
                "WEAVEINFER_QWEN35_PROGRESS_TRACE_DIR"):
        os.environ.pop(key, None)
    os.environ.update(WEAVEINFER_QWEN35_INDEX_TRACE_DIR=str(directory), WEAVEINFER_GENERATION_PROGRESS_TRACE="1",
                      WEAVEINFER_PREFIX_CACHE="0", WEAVEINFER_CUDA_GRAPH="0", WEAVEINFER_QWEN35_ENABLE_MTP="0",
                      WEAVEINFER_SKIP_WARMUP="0")
    runner = start_worker(args.model.resolve(), args.build.resolve(), directory, CHUNK)
    try:
        ready = runner.ready
        row.update(ready=ready, inputs=[], results=[], backend=runner.backend)
        require(ready["backend"] == runner.backend == QWEN35_BACKEND and ready["execution"] == "eager" and
                ready["chunked_prefill_size"] == CHUNK and len(ready["workers"]) == ready["model_load_count"] == 1,
                "unexpected backend, chunk size or worker count")
        for prompt, outputs in REQUESTS:
            request = dict(token_ids=prompt, max_new_tokens=outputs, temperature=0.0, top_k=0, top_p=1.0,
                           seed=0, eos_token_ids=[])
            row["inputs"].append(request)
            result = runner.generate(request)
            row["results"].append(result)
            require(result["status"] == "PASS" and result["workers"] == ready["workers"] and
                    result["backend"] == QWEN35_BACKEND and result["execution"] == "eager" and
                    result["finish_reason"] == "length" and len(result["token_ids"]) == outputs and
                    all(type(t) is int and 0 <= t < vocab for t in result["token_ids"]), "invalid generation")
    finally:
        runner.close()
    row["shutdown"] = runner.session.shutdown
    require(row["shutdown"]["shutdown_complete"] and runner.state == "closed", "shutdown failed")
    return runner.session.output / "native.stderr.log"


def main():
    """分别执行合成证据、已有主机检查器或正式设备检查，失败时保留逐项记录。"""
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

    cases = FIXTURES if args.fixtures_only else dict.fromkeys(HOST if args.host_only else ("tp1_counts",), "")
    backend = "process/TP1" if device else "C++/host" if args.host_only else "python/fixture"
    meta = dict(report_title="请求计划、计算与生成进度", expected_case_count=len(cases),
                report_description=backend + "，仅核对输入区间与采样结果归属，未评估性能。",
                command=shlex.join([sys.executable, *sys.argv]), git=capture(["git", "rev-parse", "HEAD"]),
                model=str(args.model), architecture=args.architecture or ("主机" if args.host_only else "未编译"),
                gpu=capture(["nvidia-smi", "--query-gpu=name,uuid", "--format=csv,noheader"]) if device else "未使用",
                cuda=capture(["nvidia-smi"]) if device else "未使用", warmup=int(device), iterations=1, repeats=1, seed=0)
    rows = []
    for name, expected in cases.items():
        row = dict(case=name, backend=backend, status="FAIL")
        try:
            if args.host_only:
                row.update(run_case(name, [str(args.build.resolve() / "weaveinfer_executor_check"), name], out, 30))
            else:
                directory = out / name
                directory.mkdir(mode=0o700)
                row.update(chunk_size=CHUNK, requests=len(REQUESTS), plan=REQUESTS)
                log = fixture(directory, name, row) if args.fixtures_only else native(args, directory, row)
                row["log"] = str(log)
                try:
                    row["compared_steps"] = audit(directory, log, row["results"])
                except ValueError as error:
                    if not expected or expected not in str(error):
                        raise
                    row["reason"] = str(error)
                else:
                    if expected:
                        raise AssertionError(f"expected rejection: {expected}")
                row["status"] = "PASS"
        except Exception:
            row.update(status="FAIL", reason=traceback.format_exc())
            traceback.print_exc()
        rows.append(row)
        (out / f"{name}.json").write_text(json.dumps(row, indent=2))
        status = save_report(out, rows, meta)
    return int(status != "PASS")


if __name__ == "__main__":
    raise SystemExit(main())

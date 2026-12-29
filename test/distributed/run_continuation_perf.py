#!/usr/bin/env python3
"""稠密 TP1 的常规续算对照。仅使用已有产物，独立诊断与计时会话，模拟只验证判读。"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import re
import shlex
import statistics
import sys
from threading import Barrier
import time

from generation_alignment import compare_token_ids
from run_generation_ahead import verify as verify_ahead
from run_generation_budget import audit_continuations
from run_process_tp import capture, save_report
from weaveinfer.qwen3_process_chat import QWEN35_BACKEND
from weaveinfer.qwen3_process_session import Qwen3ProcessSession

MODES = ("serial", "prepare", "submit")
WARMUP, REPEATS = 1, 5
LENGTH, OUTPUT, WIDTH = 16, 32, 2
REQUESTS = [dict(token_ids=[3 + i + j for j in range(LENGTH)], max_new_tokens=OUTPUT,
                 temperature=0, top_k=0, top_p=1, seed=0, eos_token_ids=[]) for i in range(WIDTH)]
COUNTS = ("drafted", "adopted", "ahead", "shared_decode")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def measure(session, pool):
    """/** 只对两次并发公开调用和流式返回打点。等待起跑、结果核对和报告写入在计时外。 */"""
    start = Barrier(WIDTH, timeout=30)

    def invoke(request):
        tokens, times = [], []

        def on_token(token):
            times.append(time.monotonic_ns())
            tokens.append(token)

        start.wait()
        begin = time.monotonic_ns()
        result = session.generate(request, on_token=on_token)
        end = time.monotonic_ns()
        return dict(start=begin, end=end, times=times, stream=tokens, result=result)

    futures = [pool.submit(invoke, p) for p in REQUESTS]
    return [job.result() for job in futures]


def inspect_batch(batch, mode, reference):
    """/**
     * 核对双请求生成、计时、累计排队时间及实际调度路径。按输入位置配对，不按先后返回顺序配对。
     * @param reference 串行诊断会话的独立输出。计时中不采集词表，分歧时保留证据并拒绝性能结论。
     * @return 单轮的端到端原始时延和计数，单位为纳秒。
     */"""
    require(len(batch) == WIDTH, "batch width")
    seen = set()
    counts = dict.fromkeys(COUNTS, 0)
    queue, first, gaps = [], [], []
    for i, (request, sample) in enumerate(zip(REQUESTS, batch, strict=True)):
        out, times = sample["result"], sample["times"]
        require(out["request"] == request and out["status"] == "PASS" and out["finish_reason"] == "length" and
                out["backend"] == QWEN35_BACKEND and out["execution"] == "eager" and out["admitted"] is True and
                out["trace_logits"] is False and out["reusable"] is True, "wrong generation path")
        require(out["uuid"] and out["uuid"] not in seen, "duplicate uuid")
        seen.add(out["uuid"])
        require(len(times) == OUTPUT and sample["stream"] == out["token_ids"], "token stream")
        sample["comparison"] = compare_token_ids(out["token_ids"], reference[i], OUTPUT)
        begin, end = sample["start"], sample["end"]
        require(all(type(t) is int for t in (begin, end, *times)) and 0 < begin < times[0] <= times[-1] <= end and
                times == sorted(times), "token timestamps")
        data = out["continuation"]
        require(set(data) == {*COUNTS, "queued_ns"} and
                all(isinstance(v, str) and re.fullmatch(r"0|[1-9][0-9]{0,19}", v) and int(v) < 2**64
                    for v in data.values()), "counter encoding")
        queue.append(int(data["queued_ns"]))
        first.append(times[0] - begin)
        gaps.extend(b - a for a, b in zip(times, times[1:]))
        require(queue[-1] <= first[-1], "queue time")
        require(int(data["ahead"]) <= int(data["adopted"]) <= int(data["drafted"]) < OUTPUT and
                int(data["shared_decode"]) < OUTPUT, "row counts")
        for key in COUNTS:
            counts[key] += int(data[key])

    require(all(s["comparison"]["status"] == "PASS" for s in batch), "output mismatch without candidate evidence")
    require(max(s["start"] for s in batch) < min(s["end"] for s in batch) and counts["shared_decode"] >= WIDTH,
            "missing concurrent decode")
    if mode == "serial":
        require(counts["drafted"] == 0, "serial prepared a candidate")
    elif mode == "prepare":
        require(counts["adopted"] and not counts["ahead"], "prepare did not use only confirmed candidates")
    else:
        require(mode == "submit" and counts["ahead"], "missing confirmed advance")
    elapsed = max(s["end"] for s in batch) - min(s["start"] for s in batch)
    return dict(elapsed=elapsed, ttft=first, itl=gaps, queue=queue, **counts)


def metrics(rounds, baseline):
    """/** 每轮从最早发起到最晚完成，P95 用最近秩，CV 为总体标准差除以均值。 */"""
    require(len(rounds) == REPEATS, "repeat count")
    spans = [item["elapsed"] / 1e6 for item in rounds]
    median = statistics.median(spans)
    require(baseline is not None, "no serial baseline")
    p95 = lambda values: sorted(values)[math.ceil(0.95 * len(values)) - 1]
    result = dict(median_ms=median, p95_ms=p95(spans), cv=statistics.pstdev(spans) / statistics.mean(spans),
                  tokens_per_second=WIDTH * OUTPUT * 1000 / median, baseline_median_ms=baseline,
                  speedup=baseline / median, repeats=len(spans))
    for key in ("ttft", "itl", "queue"):
        values = [v / 1e6 for r in rounds for v in r[key]]
        result[key + "_median_ms"] = statistics.median(values)
        result[key + "_p95_ms"] = p95(values)
    for key in COUNTS:
        result[key] = sum(r[key] for r in rounds)
    return result


def verify_log(log, mode, counts, row):
    """/** 单独核实候选归属及 Worker 提前帧。该证据不能用于推断 GPU 空闲或核函数重叠。 */"""
    frames = row["frames"] = [list(map(int, line.split()[1:])) for line in log.splitlines()
                              if line.startswith("WEAVEINFER_GENERATION_BATCH ")]
    require(frames and all(len(f) == 3 and f[0] == WIDTH and 0 <= f[1] <= WIDTH and
                           WIDTH <= f[2] <= WIDTH * LENGTH for f in frames), "missing batch trace")
    require(sum(n - prefills for n, prefills, _ in frames) == counts["shared_decode"], "shared row count")
    records = row["candidates"] = audit_continuations(log)
    for name, key in (("draft", "drafted"), ("adopt", "adopted")):
        require(sum(r[1] == name for r in records) == counts[key], "candidate count")
    if mode == "submit":
        evidence = row["worker"] = dict(case="continuation_submit")
        verify_ahead(log, evidence)
        require(sum(x["rows"] for x in evidence["ahead"]) == counts["ahead"], "advance count")
    else:
        require("WEAVEINFER_AHEAD " not in log, "unexpected worker advance")


def open_session(args, path, mode, label):
    """/** 三类会话共用同一组输入和预算，仅诊断记录日志，仅时间线开启 NVTX。 */"""
    require(label in ("measurement", "diagnosis", "timeline") and mode in MODES, "unknown profile")
    build = args.build.resolve()
    env = {k: v for k, v in os.environ.items() if not k.startswith("WEAVEINFER_TEST_")}
    for key in ("WEAVEINFER_GENERATION_PROGRESS_TRACE", "WEAVEINFER_EXECUTOR_SAMPLE_TRACE_DIR",
                "WEAVEINFER_QWEN35_VERIFY_SCORES_DIR", "WEAVEINFER_QWEN35_MTP_TRACE",
                "WEAVEINFER_CONTINUATION_TIMELINE"):
        env.pop(key, None)
    env["WEAVEINFER_BENCH_CONTINUATION"] = mode
    if label == "diagnosis":
        env["WEAVEINFER_GENERATION_PROGRESS_TRACE"] = "1"
    elif label == "timeline":
        env["WEAVEINFER_CONTINUATION_TIMELINE"] = "1"
    return Qwen3ProcessSession(build / "weaveinfer_tp_generate", build / "weaveinfer_tp_worker",
                               args.model.resolve(), "0", path, environment=env, online=True,
                               request_log=False, chunked_prefill_size=LENGTH, max_batch=WIDTH,
                               max_batched_tokens=LENGTH * WIDTH, cuda_graph=False, prefix_cache=False, mtp=0)


def check_ready(ready, mode, metadata):
    """/** 核对进程侧的模式和单卡执行条件，同一报告中的硬件必须一致。 */"""
    require(ready.get("continuation_mode") == mode and ready["backend"] == QWEN35_BACKEND and
            ready["execution"] == "eager" and ready["continuous_batching"] == 1 and
            ready["chunked_prefill_size"] == LENGTH and "prefix_cache" not in ready and not ready.get("mtp"),
            "unconfirmed schedule or execution mode")
    worker, = ready["workers"]
    for name, value in (("gpu", worker["gpu"]), ("cuda", worker["cuda_runtime_version"])):
        require(value and metadata.setdefault(name, value) == value, "hardware mismatch")


def run_device(args, directory, mode, row, baseline, metadata):
    """/**
     * 用相同的单卡常驻入口分别取证和测量，保留原始回执、时钟和首组参考输出。
     * @param baseline 仅在串行组全部通过后发布的参考 Token 和中位耗时。
     * @param metadata 从实际 Worker 握手读取 GPU 与运行时信息，多组必须相同。
     */"""
    reference = baseline.get("tokens")
    require(mode == "serial" or reference is not None, "serial group failed")
    for diagnosis in (True, False):
        label = "diagnosis" if diagnosis else "measurement"
        path = directory / label
        session = open_session(args, path, mode, label)
        detail = row[label] = dict(samples=[])
        with session, ThreadPoolExecutor(max_workers=WIDTH) as pool:
            ready = detail["ready"] = session.ready
            check_ready(ready, mode, metadata)
            for _ in range(1 if diagnosis else WARMUP + REPEATS):
                sample = measure(session, pool)
                detail["samples"].append(sample)
        require(session.process_group_reaped, "worker leak")
        log = (path / "native.stderr.log").read_text()
        if diagnosis:
            batch = detail["samples"][0]
            if mode == "serial":
                reference = [s["result"]["token_ids"] for s in batch]
            verify_log(log, mode, inspect_batch(batch, mode, reference), detail)
        else:
            require("WEAVEINFER_CONTINUATION " not in log and "WEAVEINFER_GENERATION_PROGRESS " not in log,
                    "trace active during measurement")
            rounds = detail["durations_ns"] = []
            for sample in detail["samples"]:
                rounds.append(inspect_batch(sample, mode, reference))
            timed = rounds[WARMUP:]
            if mode == "serial":
                baseline.update(tokens=reference, median=statistics.median(r["elapsed"] / 1e6 for r in timed))
            row.update(metrics(timed, baseline["median"]))


FAULTS = {"serial_draft": "serial prepared", "prepare_ahead": "prepare did not", "submit_missing": "missing confirmed",
          "unshared": "missing concurrent", "inverted": "row counts", "malformed": "counter encoding",
          "negative": "counter encoding", "overflow": "counter encoding", "missing": "counter encoding",
          "queue": "queue time", "clock": "token timestamps", "stream": "token stream",
          "duplicate": "duplicate uuid", "input": "wrong generation", "fallback": "wrong generation",
          "tokens": "output mismatch", "count": "batch width", "concurrency": "missing concurrent",
          "trace_absent": "missing batch trace", "trace_shared": "shared row count",
          "trace_drafts": "candidate count", "trace_late": "no early multi-request batch",
          "trace_size": "advance count", "prepare_frame": "unexpected worker advance"}


def fixture(mode, fault, row):
    """/** 合成一组路径证据，分别注入调度、输出与时序错误。报告不发布模拟延迟或吞吐。 */"""
    reference = [[i + 1] * OUTPUT for i in range(WIDTH)]
    batch = row["simulated"] = []
    for i, request in enumerate(REQUESTS):
        used = int(mode != "serial")
        data = dict(queued_ns="500", drafted=str(used), adopted=str(used),
                    ahead=str(int(mode == "submit")), shared_decode="31")
        result = dict(request=request, status="PASS", finish_reason="length", backend=QWEN35_BACKEND,
                      execution="eager", admitted=True, trace_logits=False, reusable=True, uuid=str(i + 1),
                      token_ids=reference[i].copy(), continuation=data)
        batch.append(dict(start=1000, end=40_001_000, stream=reference[i].copy(), result=result,
                          times=[1000 + (j + 1) * 1_000_000 for j in range(OUTPUT)]))
    item = batch[-1]
    out = item["result"]
    data = out["continuation"]
    if fault == "serial_draft":
        data["drafted"] = "1"
    elif fault == "prepare_ahead":
        data["ahead"] = "1"
    elif fault == "submit_missing":
        for sample in batch:
            sample["result"]["continuation"]["ahead"] = "0"
    elif fault == "unshared":
        for sample in batch:
            sample["result"]["continuation"]["shared_decode"] = "0"
    elif fault == "inverted":
        data["adopted"] = "2"
    elif fault in ("malformed", "negative", "overflow"):
        data["drafted"] = {"malformed": True, "negative": "-1", "overflow": str(2**64)}[fault]
    elif fault == "missing":
        del data["ahead"]
    elif fault == "queue":
        data["queued_ns"] = "1000001"
    elif fault == "clock":
        item["times"][3] = 0
    elif fault == "stream":
        item["stream"].pop()
    elif fault == "duplicate":
        out["uuid"] = "1"
    elif fault == "input":
        out["request"] = REQUESTS[0]
    elif fault == "fallback":
        out["execution"] = "graph"
    elif fault == "tokens":
        item["stream"][1] = out["token_ids"][1] = 4
    elif fault == "count":
        batch.pop()
    elif fault == "concurrency":
        item.update(start=50_000_000, end=90_000_000, times=[t + 50_000_000 for t in item["times"]])
    frames = ["WEAVEINFER_GENERATION_BATCH 2 0 2"] * (OUTPUT - 1)
    if fault == "trace_absent":
        frames.clear()
    if fault == "trace_shared":
        frames.pop()
    if mode != "serial" and fault != "trace_drafts":
        frames.append("WEAVEINFER_GENERATION_BUDGET submit 0 0 0 0 0")
        for seq in (1, 2):
            frames.append(f"WEAVEINFER_CONTINUATION draft {seq} 1 decode 16 1 2 110")
        for seq in (1, 2):
            frames.append(f"WEAVEINFER_CONTINUATION adopt {seq} 1 decode 16 1 2 120")
            frames.append(f"WEAVEINFER_GENERATION_BUDGET planned {seq} 0 0 0 0")
    if mode == "submit" or fault == "prepare_frame":
        if fault != "trace_late":
            frames.append("WEAVEINFER_AHEAD queued 8 2")
        frames.append("WEAVEINFER_AHEAD completed 8 2 0")
        if fault == "trace_size":
            frames.append("WEAVEINFER_AHEAD completed 10 2 0")
    try:
        r = inspect_batch(batch, mode, reference)
        verify_log("\n".join(frames), mode, r, row)
    except (ValueError, AssertionError) as error:
        if not fault or FAULTS[fault] not in str(error):
            raise
        row["detected"] = str(error)
        return
    require(not fault, "malformed evidence accepted")
    stats = metrics([dict(r, elapsed=r["elapsed"] + i * 1_000_000) for i in range(REPEATS)], 84)
    require(stats["median_ms"] == 42 and stats["p95_ms"] == 44 and stats["speedup"] == 2 and
            stats["ttft_median_ms"] == stats["itl_median_ms"] == 1 and stats["queue_median_ms"] == 0.0005 and
            math.isclose(stats["tokens_per_second"], 64000 / 42) and math.isclose(stats["cv"], math.sqrt(2) / 42),
            "incorrect timing aggregation")


def main():
    """/** 每个模式一个独立用例。先写单项再刷新总表，缺少路径或失败时退出码非零。 */"""
    parser = argparse.ArgumentParser()
    parser.add_argument("--fixtures-only", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--build", type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--architecture")
    args = parser.parse_args()
    if not args.fixtures_only and not all((args.build, args.model, args.architecture)):
        parser.error("device measurement requires --build, --model and --architecture")
    cases = [(mode, "") for mode in MODES]
    if args.fixtures_only:
        cases += [(name.split("_")[0] if name.split("_")[0] in MODES else "submit", name) for name in FAULTS]
    meta = dict(report_title="TP1 常规续算对照", expected_case_count=len(cases),
                git=capture(["git", "rev-parse", "HEAD"]), command=shlex.join([sys.executable, *sys.argv]),
                architecture=args.architecture or "无", warmup=0 if args.fixtures_only else WARMUP, iterations=1,
                repeats=1 if args.fixtures_only else REPEATS, seed=0, requests=REQUESTS,
                report_description="模拟只核对证据。" if args.fixtures_only else
                "常驻会话从并发发起至全部返回，逐 Token 间隔按流式到达时间统计。与串行组对照，CV 为比值。")
    if args.fixtures_only:
        meta.update(gpu="无", cuda="无")
    rows, baseline = [], {}
    for mode, fault in cases:
        name = "fault_" + fault if fault else f"{mode}_prompt{LENGTH}_output{OUTPUT}_eager_cache_off_concurrency{WIDTH}"
        row = dict(case=name, backend="python/fixture" if args.fixtures_only else QWEN35_BACKEND,
                   continuation_mode=mode, status="FAIL")
        try:
            if args.fixtures_only:
                fixture(mode, fault, row)
            else:
                row.update(prompt_length=LENGTH, output_tokens=OUTPUT, concurrency=WIDTH, cache_state="off",
                           model=str(args.model.resolve()), cuda_graph=False)
                run_device(args, args.output / name, mode, row, baseline, meta)
            row["status"] = "PASS"
        except Exception as error:
            row["reason"] = f"{type(error).__name__}: {error}"
        rows.append(row)
        (args.output / (name + ".json")).write_text(json.dumps(row, ensure_ascii=False, indent=2))
        status = save_report(args.output, rows, meta)
    return int(status != "PASS")


if __name__ == "__main__":
    raise SystemExit(main())

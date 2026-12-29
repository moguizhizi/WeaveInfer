#!/usr/bin/env python3
"""稠密普通生成的 GPU 采样基线。取证和生成计时分别启动常驻进程组。"""
import argparse
import json
import math
from pathlib import Path
import shlex
import statistics
import sys
import time

from generation_alignment import compare_token_ids
from run_process_tp import capture, save_report
from run_sampling_traffic import (MARK, OUTPUT, check_output, check_ready, execute, request, require,
                                  sampling_session)
from weaveinfer.qwen3_process_chat import qwen35_backend

ROLE = "WORKER_SAMPLING_ROLE"
WARMUP, REPEATS = 1, 5
FAULTS = {
    "trace": "diagnostic logging", "proof": "diagnostic logging", "progress": "diagnostic logging",
    "missing": "sampling roles", "duplicate": "sampling roles", "peer": "sampling roles",
    "no_root": "sampling roles", "no_broadcast": "sampling roles", "wrong_world": "sampling roles",
    "wrong_vocab": "sampling roles", "wrong_rank": "sampling roles", "audit": "sampling roles",
    "sample_files": "sampling roles", "vocab_files": "sampling roles", "truncated": "sampling roles",
    "clock": "timestamps", "negative": "timestamps", "zero": "timestamps", "end": "timestamps",
    "stream": "invalid stream", "changed_seed": "invalid stream", "backend": "invalid stream",
    "workers": "invalid stream", "top5": "wrong step", "uuid": "request identity",
    "warmup": "output mismatch", "tokens": "output mismatch", "short": "repeat count",
}


def check_roles(log, world, vocab, row):
    """/** 计时组只在加载时报告每卡实际角色。拒绝多次加载、遗漏、核对模式和诊断日志。 */"""
    require(not any(tag in log for tag in (MARK, "WEAVEINFER_SAMPLE_AGREEMENT", "WEAVEINFER_GENERATION_PROGRESS ")),
            "diagnostic logging")
    observed = row["sampling_roles"] = [s for s in log.splitlines() if ROLE in s]
    expected = [f"{ROLE} {rank} {world} {vocab} {int(rank == 0)} {int(world > 1)} 0 0 0" for rank in range(world)]
    require(sorted(observed) == sorted(expected), "sampling roles")


def measure(session, mode):
    """/** 只记录一次公开生成调用的起止及客户端收到每个 Token 的单调时间，单位为纳秒。 */"""
    req = request(mode)
    times, tokens = [], []

    def receive(token):
        times.append(time.monotonic_ns())
        tokens.append(token)

    begin = time.monotonic_ns()
    result = session.generate(req, on_token=receive)
    end = time.monotonic_ns()
    return dict(begin=begin, times=times, end=end, tokens=tokens, result=result)


def summarize(row, mode):
    """/**
     * 分别检查预热和正式输出，只统计正式样本。首 Token 从发起调用计时，
     * 逐 Token 间隔不计首个 Token，吞吐量覆盖完整调用，P95 使用最近秩。
     * @param row 同一个用例的独立诊断和计时记录。诊断序列只用于复核。
     * @param mode 随机或贪心，所有请求使用同一固定配置和种子。
     */"""
    samples = row["samples"]
    require(len(samples) == WARMUP + REPEATS, "repeat count")
    seen = set()
    for sample in samples:
        out = sample["result"]
        check_output(out, sample["tokens"], row["timing_ready"], row["backend"], mode, row["vocab"])
        require(out["uuid"] and out["uuid"] not in seen and out["reusable"] is True, "request identity")
        seen.add(out["uuid"])
        comparison = sample["comparison"] = compare_token_ids(out["token_ids"], row["streamed"], OUTPUT)
        require(comparison["status"] == "PASS", "output mismatch without candidate evidence")
        start, times, end = sample["begin"], sample["times"], sample["end"]
        require(len(times) == OUTPUT and all(type(t) is int and t > 0 for t in (start, *times, end)) and
                start < times[0] and times == sorted(times) and times[-1] <= end, "timestamps")
        sample.update(elapsed_ns=end - start, first_ns=times[0] - start,
                      gaps_ns=[b - a for a, b in zip(times, times[1:])])

    timed = samples[WARMUP:]
    durations = [s["elapsed_ns"] / 1e6 for s in timed]
    first = [s["first_ns"] / 1e6 for s in timed]
    gaps = [ns / 1e6 for s in timed for ns in s["gaps_ns"]]
    for prefix, values in (("", durations), ("ttft_", first), ("itl_", gaps)):
        row[prefix + "median_ms"] = statistics.median(values)
        row[prefix + "p95_ms"] = sorted(values)[math.ceil(0.95 * len(values)) - 1]
    row.update(cv=statistics.pstdev(durations) / statistics.mean(durations), repeats=REPEATS,
               tokens_per_second=1000 * OUTPUT / row["median_ms"], generated_tokens=OUTPUT * REPEATS,
               requests=REPEATS, concurrency=1)


def benchmark(args, world, mode, row, meta):
    """/** 两个进程组的模型、设备、预算、生成参数相同，前者检查逐卡每步通信，后者不输出逐步日志。 */"""
    execute(args, world, mode, row, meta)
    path = args.output / (row["case"] + "_timed")
    session, expected, vocab = sampling_session(args, world, path, timing=True)
    require(vocab == row["vocab"] and expected == row["backend"], "changed model")
    samples = row["samples"] = []
    with session:
        ready = row["timing_ready"] = session.ready
        check_ready(ready, expected, world, meta)
        require(ready["chunked_prefill_size"] == row["ready"]["chunked_prefill_size"] == 128 and
                ready["kv_capacity"] == row["ready"]["kv_capacity"] and
                ready["model_features"] == row["ready"]["model_features"] and
                all(a["nccl_version"] == b["nccl_version"]
                    for a, b in zip(ready["workers"], row["ready"]["workers"], strict=True)),
                "changed scheduling configuration")
        for _ in range(WARMUP + REPEATS):
            samples.append(measure(session, mode))

    require(session.process_group_reaped, "worker leak")
    check_roles((path / "native.stderr.log").read_text(), world, vocab, row)
    summarize(row, mode)


def fixture(world, mode, fault, row):
    """/** 构造首轮耗时显著偏高、正式五轮为 10 到 14 毫秒的样本，检测计量与角色误判。 */"""
    backend = qwen35_backend(list(range(world)))
    workers = [dict(rank=r) for r in range(world)]
    row.update(timing_ready=dict(workers=workers), vocab=1001, streamed=list(range(OUTPUT)), backend=backend)
    roles = [[ROLE, i, world, 1001, int(not i), int(world > 1), 0, 0, 0] for i in range(world)]
    changes = {"peer": (1, 4, 1), "no_root": (0, 4, 0), "no_broadcast": (0, 5, 0),
               "wrong_world": (0, 2, 5), "wrong_vocab": (0, 3, 1024), "wrong_rank": (0, 1, 1),
               "audit": (0, 6, 1), "sample_files": (0, 7, 1), "vocab_files": (0, 8, 1)}
    if fault in changes:
        rank, field, value = changes[fault]
        roles[rank][field] = value
    elif fault == "missing":
        roles.pop()
    elif fault == "duplicate":
        roles.append(roles[0])
    elif fault == "truncated":
        roles[0].pop()
    log = "\n".join(" ".join(map(str, line)) for line in reversed(roles))
    log += "\n" + {"trace": MARK, "proof": "WEAVEINFER_SAMPLE_AGREEMENT", "progress": "WEAVEINFER_GENERATION_PROGRESS "}.get(fault, "")
    samples = row["samples"] = []
    for i, duration in enumerate((100, 10, 11, 12, 13, 14)):
        start = (1000 + i * 200) * 10**6
        times = [start + (j + 2) * 10**6 for j in range(OUTPUT)]
        ids = row["streamed"].copy()
        if i == (0 if fault == "warmup" else 2 if fault == "tokens" else -1):
            ids[-1] += 1
        result = dict(status="PASS", finish_reason="length", admitted=True, request=request(mode),
                      backend=backend, execution="eager", workers=workers, trace_logits=False, reusable=True,
                      steps=[dict(token_id=t) for t in ids], token_ids=ids, uuid=f"{i + 1:032x}")
        samples.append(dict(begin=start, times=times, end=start + duration * 10**6, result=result, tokens=ids.copy()))
    last = samples[-1]
    if fault == "clock":
        last["times"][3] = last["times"][1]
    elif fault == "negative":
        last["begin"] = -1
    elif fault == "zero":
        last["begin"] = last["times"][0]
    elif fault == "end":
        last["end"] = last["times"][-1] - 1
    elif fault == "stream":
        last["tokens"][-1] += 1
    elif fault == "changed_seed":
        result["request"]["seed"] += 1
    elif fault == "backend":
        result["backend"] = "fallback"
    elif fault == "workers":
        result["workers"] = []
    elif fault == "top5":
        result["steps"][0]["top5"] = {}
    elif fault == "uuid":
        result["uuid"] = samples[0]["result"]["uuid"]
    elif fault == "short":
        samples.pop()
    try:
        check_roles(log, world, 1001, row)
        summarize(row, mode)
    except ValueError as error:
        if not fault or FAULTS[fault] not in str(error):
            raise
        row["detected"] = str(error)
        return
    require(not fault and row["median_ms"] == 12 and row["p95_ms"] == 14 and
            row["cv"] == math.sqrt(2) / 12 and row["tokens_per_second"] == OUTPUT * 1000 / 12 and
            row["ttft_median_ms"] == row["ttft_p95_ms"] == 2 and
            row["itl_median_ms"] == row["itl_p95_ms"] == 1 and row["generated_tokens"] == 40, "metrics")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fixtures-only", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--build", type=Path)
    parser.add_argument("--architecture")
    parser.add_argument("--world", type=int, choices=(1, 2, 4))
    args = parser.parse_args()
    if not args.fixtures_only and not (args.model and args.build and args.architecture):
        parser.error("device checks require --build, --model and --architecture")
    worlds = [args.world] if args.world else [1, 2, 4]
    cases = [(world, mode, "") for world in worlds for mode in ("greedy", "random")]
    if args.fixtures_only:
        cases.extend((4, "random", fault) for fault in FAULTS)
    meta = dict(report_title="稠密单卡与普通 TP 采样基线", expected_case_count=len(cases), gpu={}, cuda={},
                git=capture(["git", "rev-parse", "HEAD"]), command=shlex.join([sys.executable, *sys.argv]),
                architecture=args.architecture or "无", warmup=WARMUP, iterations=1, repeats=REPEATS, seed=7,
                report_description="字节数取自独立诊断会话的单个请求，计时会话只在加载时记录采样角色。")
    if args.fixtures_only:
        meta.update(gpu="无", cuda="无", warmup=0, iterations=1, repeats=1,
                    report_title="采样计时判读模拟", report_description="所有数据为合成输入，不代表设备性能。")
    rows = []
    for world, mode, fault in cases:
        name = "fault_" + fault if fault else f"tp{world}_{mode}_prompt16_output{OUTPUT}_eager_cache_off"
        row = dict(case=name, status="FAIL", backend="fixture" if args.fixtures_only else "pending")
        try:
            if args.fixtures_only:
                fixture(world, mode, fault, row)
            else:
                benchmark(args, world, mode, row, meta)
            row["status"] = "PASS"
        except Exception as error:
            row["reason"] = f"{type(error).__name__}: {error}"
        if args.fixtures_only:
            row["backend"] = "fixture"
        rows.append(row)
        (args.output / (name + ".json")).write_text(json.dumps(row, ensure_ascii=False, indent=2))
        status = save_report(args.output, rows, meta)
    return int(status != "PASS")


if __name__ == "__main__":
    raise SystemExit(main())

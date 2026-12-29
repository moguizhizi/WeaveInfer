#!/usr/bin/env python3
"""限定范围的进程后端 FCFS 准入微基准。模拟只判读证据，不输出任何实测指标。"""
import argparse
import json
import math
from pathlib import Path
import platform
import shlex
import statistics
import sys

from run_process_tp import capture, run_case, save_report

BACKEND = "C++/AdmissionQueue+GenerationBudget"
LIMITS = (0, 8, 16, 32)
WORKLOADS = ("ready", "blocked")
LONG = {1, 2, 3, 4, 5, 6, 10, 11, 12, 13, 14, 15}
WARMUP, ITERATIONS, SAMPLES = 2, 256, 7
REQUESTS = 40
FAULTS = ("backend", "scenario", "lookahead", "warmup", "iterations", "bool", "zero", "short", "extra",
          "unchecked", "skipped", "duplicate", "reorder", "missing", "type", "baseline")


def expected_rounds(scenario, limit):
    """/**
     * 以已知可用的请求集合推导顺序。受阻期只有短输入能进入，解除后任何连续八项都能进入。
     * @param scenario ready 全程可用，blocked 在第 5 轮释放大池。
     * @param limit 第一个被阻挡的长输入之后可访问的位置数。
     * @return 每轮实际试算和准入的序号，包含零准入轮次。
     */"""
    pending = list(range(1, REQUESTS + 1))
    rounds = []
    while pending:
        blocked = LONG if scenario == "blocked" and len(rounds) < 4 else set()
        first = next((i for i, key in enumerate(pending) if key in blocked), len(pending))
        window = pending[:first + 1 + limit]
        accepted = [key for key in window if key not in blocked][:8]
        stop = window.index(accepted[-1]) + 1 if len(accepted) == 8 else len(window)
        rounds.append(dict(checked=window[:stop], admitted=accepted))
        pending = [key for key in pending if key not in accepted]
    return rounds


def inspect(result, scenario, limit):
    """/**
     * 审查完整运行记录后才计算性能。严格类型比较避免布尔值冒充序号或耗时。
     * @param result C++ 运行记录或显式构造的模拟数据。
     * @param scenario 命令行指定的负载。
     * @param limit 命令行指定的搜索上限。
     * @return 逐轮顺序有误、未命中目标路径或缺样本时抛出异常。
     */"""
    expected = dict(status="PASS", backend=BACKEND, scenario=scenario, lookahead=limit, warmup=WARMUP,
                    iterations=ITERATIONS, rounds=expected_rounds(scenario, limit))
    for key, value in expected.items():
        if json.dumps(result.get(key), sort_keys=True) != json.dumps(value, sort_keys=True):
            raise ValueError("unexpected " + key)
    raw = result.get("sums_ns")
    if (not isinstance(raw, list) or len(raw) != SAMPLES or
            any(type(sample) is not int or not 0 < sample < 2**63 for sample in raw)):
        raise ValueError("invalid timing samples")


def metrics(result, baseline):
    """/**
     * 对同负载零搜索基线归一。主机时间为一次排空所有请求的扫描总耗时，排队只按逻辑轮统计。
     * @param result 通过证据核对的原始计时和逐轮结果。
     * @param baseline 当前进程内已经复核的同场景零搜索原始记录。
     * @return 报告数据。没有基线时拒绝给出加速比。
     */"""
    if not baseline or baseline.get("scenario") != result["scenario"] or baseline.get("lookahead") != 0:
        raise ValueError("missing matching baseline")
    inspect(baseline, result["scenario"], 0)
    samples = [ns / ITERATIONS / 1e6 for ns in result["sums_ns"]]
    base_ms = statistics.median(baseline["sums_ns"]) / ITERATIONS / 1e6
    median = statistics.median(samples)
    rounds = result["rounds"]
    waits = {key: i for i, trial in enumerate(rounds) for key in trial["admitted"]}
    return dict(median_ms=median, p95_ms=sorted(samples)[math.ceil(.95 * SAMPLES) - 1],
                cv=statistics.pstdev(samples) / statistics.mean(samples), repeats=SAMPLES,
                baseline_median_ms=base_ms, speedup=base_ms / median, admissions_per_s=REQUESTS * 1000 / median,
                scan_rounds=len(rounds), scan_median_us=median * 1000 / len(rounds),
                checked_per_round=[len(trial["checked"]) for trial in rounds],
                queue_median_rounds=statistics.median(waits.values()),
                queue_p95_rounds=sorted(waits.values())[math.ceil(.95 * REQUESTS) - 1], head_wait_rounds=waits[1],
                wait_rounds=waits, samples_ms=samples)


def fixture(row, scenario, limit, fault):
    """/**
     * 分别检查八个有效组合和单项错误。合成时间只用于检查计算单位和基线方向。
     * @param row 模拟报告行，保留错误原因及输入。
     * @param scenario 目标负载。
     * @param limit 指定上限。
     * @param fault 单项篡改名称，正常用例传空串。
     */"""
    result = row["synthetic"] = dict(status="PASS", backend=BACKEND, scenario=scenario, lookahead=limit,
                                     warmup=WARMUP, iterations=ITERATIONS, rounds=expected_rounds(scenario, limit),
                                     sums_ns=[i * 1000000 * ITERATIONS for i in range(1, 8)])
    base = dict(result, lookahead=0, rounds=expected_rounds(scenario, 0),
                sums_ns=[8000000 * ITERATIONS] * SAMPLES)
    if not limit:
        base = result
    rounds = result["rounds"]
    expected = "unexpected rounds"
    if fault in ("backend", "scenario", "lookahead", "warmup", "iterations"):
        result[fault] = None
        expected = "unexpected " + fault
    elif fault in ("bool", "zero", "short", "extra"):
        expected = "invalid timing samples"
        if fault == "extra":
            result["sums_ns"].append(3)
        elif fault == "short":
            result["sums_ns"].pop()
        else:
            result["sums_ns"][0] = True if fault == "bool" else 0
    elif fault == "unchecked":
        rounds[0]["checked"].pop()
    elif fault == "skipped":
        rounds[0]["admitted"].pop()
    elif fault == "duplicate":
        rounds[0]["admitted"].append(7)
    elif fault == "reorder":
        rounds[0]["admitted"].reverse()
    elif fault == "missing":
        rounds.pop()
    elif fault == "type":
        rounds[0]["checked"][0] = True
    elif fault == "baseline":
        base["scenario"] = "ready"
        expected = "missing matching baseline"

    try:
        inspect(result, scenario, limit)
        values = metrics(result, base)
    except ValueError as error:
        if not fault or str(error) != expected:
            raise
        row["observed_error"] = str(error)
        return
    if fault:
        raise AssertionError("accepted malformed evidence")
    first = {0: [], 8: [7, 8, 9], 16: [7, 8, 9, 16, 17], 32: [7, 8, 9, 16, 17, 18, 19, 20]}
    expected_first = first[limit] if scenario == "blocked" else list(range(1, 9))
    if (rounds[0]["admitted"] != expected_first or values["head_wait_rounds"] != (4 if scenario == "blocked" else 0)
            or values["p95_ms"] != 7 or values["median_ms"] != 4 or values["speedup"] != (2 if limit else 1)
            or values["admissions_per_s"] != 10000):
        raise AssertionError("incorrect metric or scanning boundary")


def main():
    """/**
     * 路径互斥，主机模式只运行已有二进制，逐项保存原始数据和四种汇总。
     * @return 缺少证据、执行错误或策略偏离预期均返回非零。
     */"""
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--fixtures-only", action="store_true")
    mode.add_argument("--build", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    out = args.output.resolve()
    if not out.is_dir() or (out / "summary.json").exists():
        parser.error("需要独立输出目录")
    cases = [(s, k, "") for s in WORKLOADS for k in LIMITS]
    if args.fixtures_only:
        cases.extend(("blocked", 8, f) for f in FAULTS)
    description = ("合成判读用例，无主机实测。" if args.fixtures_only else
                   "主机准入微基准。每个样本取 256 次排空的平均扫描总耗时，按同负载零搜索计算加速比。"
                   "每轮微秒数为总耗时中位数除以轮数。等待以逻辑轮计，吞吐量仅含准入，不含 GPU 或通信。")
    meta = dict(report_title="FCFS 搜索上限", report_description=description, expected_case_count=len(cases),
                git=capture(["git", "rev-parse", "HEAD"]), command=shlex.join([sys.executable, *sys.argv]),
                gpu="无", cuda="无", architecture=platform.machine(), cpu=capture(["lscpu"]),
                warmup=0 if args.fixtures_only else WARMUP, iterations=1 if args.fixtures_only else ITERATIONS,
                repeats=1 if args.fixtures_only else SAMPLES, seed=0, policy="fcfs", protection_ms=5000,
                page_tokens=128, kv_pages=[8, 80], constrained_rounds=4, available_slots=8, token_budget=8200,
                prompt_lengths=[1025 if i in LONG else 4 for i in range(1, REQUESTS + 1)])
    rows, baselines = [], {}
    for scenario, limit, fault in cases:
        name = "fault_" + fault if fault else f"{scenario}_lookahead{limit}"
        row = dict(case=name, backend="python/fixture" if args.fixtures_only else BACKEND,
                   status="FAIL", search_limit=limit)
        try:
            if args.fixtures_only:
                fixture(row, scenario, limit, fault)
            else:
                cmd = [str(args.build.resolve() / "weaveinfer_admission_lookahead_bench"), scenario, str(limit)]
                result = row["native"] = run_case(name, cmd, out, 60)
                if result["status"] != "PASS":
                    raise RuntimeError(result.get("reason") or "benchmark failed")
                inspect(result, scenario, limit)
                if limit == 0:
                    baselines[scenario] = result
                row.update(metrics(result, baselines.get(scenario)))
            row["status"] = "PASS"
        except Exception as error:
            row["reason"] = str(error)
        rows.append(row)
        (out / (name + ".json")).write_text(json.dumps(row, ensure_ascii=False, indent=2), encoding="utf-8")
        status = save_report(out, rows, meta)
    return int(status != "PASS")


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""进程后端 FCFS 搜索上限。区分模拟、主机微基准和单卡常驻会话实测。"""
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
DEVICE = "ProcessGeneration/Qwen3.5/TP1/Eager"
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


def device_metrics(result, scenario, limit, baseline, row):
    """/**
     * 先逐轮核对正式组批的检查范围、实际准入和输出，再汇总五次独立样本。
     * @param result 正式进程组返回的完整记录，含每次的 Token 和原始时间。
     * @param scenario 空闲、仅剩一页或两页同时占满的负载。单页允许长请求分块推进。
     * @param limit 首个受阻位置之后允许搜索的数量。
     * @param baseline 同一场景通过核对的零搜索数据，零档使用自身。
     * @param row 接收逐请求输出验证及统计结果，失败时仍保留原始记录。
     */"""
    if (result["backend"] != DEVICE or result["scenario"] != scenario or result["lookahead"] != limit
            or result["warmup"] != 1 or result["iterations"] != 1 or len(result["samples"]) != 5):
        raise ValueError("wrong device benchmark configuration")
    if not baseline or baseline["scenario"] != scenario or baseline["lookahead"] != 0:
        raise ValueError("missing device baseline")
    reference = baseline["samples"][0]["outputs"]
    pressure = scenario != "ready"
    first_pages = {"ready": 2, "partial": 1, "blocked": 0}[scenario]
    times, plans, heads, waits, counts = [], [], [], [], []
    row["alignment"] = []
    for sample in result["samples"]:
        queue = sample["queue_ns"]
        outputs = sample["outputs"]
        elapsed = sample["elapsed_ns"]
        if (type(elapsed) is not int or elapsed <= 0 or len(queue) != 18 or
                any(type(ns) is not int or ns < 0 or ns > elapsed for ns in queue) or
                len(outputs) != 19 or [len(ids) for ids in outputs] != [2] * 18 + [4 if pressure else 0] or
                any(type(token) is not int or token < 0 for ids in outputs for token in ids)):
            raise ValueError("incomplete timings or output")
        # 计时不打开 logits 跟踪，出现差异必须停止对比，另做非计时复核。
        aligned = []
        row["alignment"].append(aligned)
        for index, ids in enumerate(outputs, 1):
            if not ids:
                continue
            first = next((i for i, token in enumerate(ids, 1) if token != reference[index - 1][i - 1]), None)
            aligned.append(dict(sequence=index, exact="WARNING" if first else "PASS", top5="SKIP",
                                top5_near_tie="SKIP", first_divergence=first))
            if first:
                raise ValueError(f"sequence {index} differs at token {first}, no timed candidate evidence")

        pending = list(range(1, 19))
        rounds = sample["rounds"]
        if (not rounds or rounds[0]["pages"] != first_pages or
                (not first_pages and rounds[0]["admitted"]) or (first_pages and rounds[0]["admitted"][:1] != [1])):
            raise ValueError("initial resource condition not observed")
        for trial in rounds:
            checked, admitted = trial["checked"], trial["admitted"]
            if (type(trial["plan_ns"]) is not int or not 0 < trial["plan_ns"] <= elapsed or
                    checked != pending[:len(checked)] or admitted != checked[:len(admitted)]):
                raise ValueError("unexpected FCFS scan or submission time")
            if checked and not trial["pages"] and (admitted or len(checked) != min(len(pending), limit + 1)):
                raise ValueError("wrong search window when KV exhausted")
            del pending[:len(admitted)]
            plans.append(trial["plan_ns"] / 1000)
        if pending or not rounds[0]["checked"] or sum(t["plan_ns"] for t in rounds) > elapsed:
            raise ValueError("incomplete FCFS evidence")
        counts.append([len(t["checked"]) for t in rounds])
        times.append(elapsed / 1e6)
        heads.append(queue[0] / 1e6)
        waits.extend(ns / 1e6 for ns in queue)

    median = statistics.median
    p95 = lambda values: sorted(values)[math.ceil(.95 * len(values)) - 1]
    base = median(s["elapsed_ns"] for s in baseline["samples"]) / 1e6
    row.update(median_ms=median(times), p95_ms=p95(times), cv=statistics.pstdev(times) / statistics.mean(times),
               samples_ms=times, repeats=len(times), output_tokens=36, tokens_per_second=36000 / median(times),
               baseline_median_ms=base, speedup=base / median(times), plan_median_us=median(plans),
               plan_p95_us=p95(plans), head_median_ms=median(heads), head_p95_ms=p95(heads),
               queue_median_ms=median(waits), queue_p95_ms=p95(waits), checked_per_round=counts,
               bypass_observed=False)


def main():
    """/**
     * 路径互斥，主机模式只运行已有二进制，逐项保存原始数据和四种汇总。
     * @return 缺少证据、执行错误或策略偏离预期均返回非零。
     */"""
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--fixtures-only", action="store_true")
    mode.add_argument("--build", type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--architecture")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if bool(args.model) != bool(args.architecture) or (args.model and not args.build):
        parser.error("设备模式须同时指定构建目录、模型和编译架构")
    out = args.output.resolve()
    if not out.is_dir() or (out / "summary.json").exists():
        parser.error("需要独立输出目录")
    workloads = (*WORKLOADS, "partial") if args.model else WORKLOADS
    cases = [(s, k, "") for s in workloads for k in LIMITS]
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
    if args.model:
        meta = dict(report_title="FCFS 搜索上限单卡实测", expected_case_count=len(cases), git=meta["git"],
                    command=meta["command"], model=str(args.model.resolve()), architecture=args.architecture,
                    cpu=meta["cpu"], cuda=capture(["nvcc", "--version"]),
                    gpu=capture(["nvidia-smi", "--query-gpu=name,uuid,driver_version", "--format=csv,noheader"]),
                    warmup=1, iterations=1, repeats=5, seed=0, policy="fcfs", protection_ms=5000,
                    prefix_cache=False, cuda_graph=False, temperature=0, eos=[], available_slots=2,
                    page_tokens=128, kv_pages=2, token_budget=256, chunk_size=128,
                    prompt_lengths=[129] + [4] * 17, prompt_token="100 + sequence (1..18)", output_per_request=2,
                    background="partial: 4 x 119, blocked: 129 x 119, first of four outputs delivered before foreground arrives",
                    report_description="每批前台 18 请求，统计提交入队至回收的 36 个前台输出。同负载与零搜索比较。"
                    "逐轮计划耗时含请求初始化。partial 仅剩一页时检验队首分块准入，blocked 两页均占满。两者均不预设越过队首的收益。")
    rows, baselines = [], {}
    for scenario, limit, fault in cases:
        name = "fault_" + fault if fault else f"{scenario}_lookahead{limit}"
        if args.model:
            name = "device_" + name
        row = dict(case=name, backend="python/fixture" if args.fixtures_only else DEVICE if args.model else BACKEND,
                   status="FAIL", search_limit=limit)
        try:
            if args.fixtures_only:
                fixture(row, scenario, limit, fault)
            else:
                cmd = [str(args.build.resolve() / "weaveinfer_admission_lookahead_bench"), scenario, str(limit)]
                if args.model:
                    cmd.extend([str(args.build.resolve() / "weaveinfer_tp_worker"), str(args.model.resolve())])
                result = row["native"] = run_case(name, cmd, out, 300 if args.model else 60)
                if result["status"] != "PASS":
                    raise RuntimeError(result.get("reason") or "benchmark failed")
                if args.model:
                    device_metrics(result, scenario, limit, baselines.get(scenario) if limit else result, row)
                else:
                    inspect(result, scenario, limit)
                    row.update(metrics(result, baselines.get(scenario) if limit else result))
                if limit == 0:
                    baselines[scenario] = result
            row["status"] = "PASS"
        except Exception as error:
            row["reason"] = str(error)
        rows.append(row)
        (out / (name + ".json")).write_text(json.dumps(row, ensure_ascii=False, indent=2), encoding="utf-8")
        status = save_report(out, rows, meta)
    return int(status != "PASS")


if __name__ == "__main__":
    sys.exit(main())

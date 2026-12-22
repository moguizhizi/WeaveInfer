"""统一运行已构建的分层缓存检查程序。每个独立入口限制为一组不超过 50 个用例。"""

import argparse
import math
from pathlib import Path
import random
import shlex
import statistics
import subprocess
import sys
import traceback

from run_process_tp import capture, parse_report, save_report


def traces(load):
    """同一负载下四组策略共用页序列。每页标识展开为 128 个 Token。"""
    multiplier = 4 if load == "high" else 1
    cold = [[n] for n in range(100, 100 + 20 * multiplier)]
    churn = [[i, i] for i in range(200, 208)]
    history = [[1] * n for n in range(1, 5)]
    yield "WP01", [[1, 2]] + churn + [[1, 2]]
    yield "WP02A", history
    yield "WP02B", [row for h in history for row in [h, *churn]]
    yield "WP03", cold
    yield "WP04", [[1, 2, i] for i in range(3, 7)] + churn + [[1, 2, 8]]
    yield "WP05", [row for i in range(4 * multiplier) for row in (
        [1] * 6, [1] * 6, [1000 + i * 2] * 6, [1001 + i * 2] * 6)]
    yield "WP06", [[1, 2], [3, 4]] * (10 * multiplier)


def writes(load):
    """使用较多头和更长序列增加高负载下的传输量。"""
    for trace, rows in traces(load):
        group = f"{trace}_{load}"
        for policy in ("off", "write_through", "write_through_selective", "write_back"):
            yield group, policy, [policy, "lru", 8, 128, 16 if load == "high" else 2], rows


def evictions():
    """按请求访问频率构建冷热数据，容量扫描时复用同一随机序列。"""
    rng = random.Random(2026)
    traffic = list(range(100)) + [rng.randrange(20) if i % 5 else rng.randrange(20, 100) for i in range(1000)]
    for name, count, sequence in [
            ("EP01", 8, [v for n in range(80) for v in (1, 2, n+100)]),
            ("EP02", 8, [1, 2] * 8 + list(range(101, 200)) + [1, 2]),
            ("EP03", 8, [rng.randrange(4) if i % 4 else 100+i for i in range(200)]),
            ("EP04", 8, [1, 2, 3, 4] * 12 + [9, 10, 11, 12] * 12),
            ("EP05", 3, [1, 2, 3, 4] * 32),
            *((f"EP06_{n}", n, traffic) for n in (80, 90, 95, 99, 100, 110))]:
        for policy in ("lru", "arc"):
            yield name, policy, ["write_through", policy, 1, count, 2], [[v] for v in sequence]


def transfers():
    """按一对往返检查分别记录两个方向。每种后端覆盖 8 个几何形状。"""
    for size in (4096, 16384, 65536, 262144):
        for scattered in (0, 1):
            for backend in ("direct", "kernel", "auto"):
                yield f"IO_{size}_{scattered}", backend, [backend, size, 16, scattered, 10], None


def page_transfers(shapes):
    """按每页 128 个位置、8 个头、每头 128 维 FP16 构造独立双向搬运微基准。"""
    for pages, count, layout in shapes:
        size = 128 * 8 * 128 * 2 * pages
        for backend in ("direct", "kernel", "auto"):
            yield f"IOP_{pages}_{count}_{layout}", backend, [backend, size, count, layout, 10], None


def stats(samples, base):
    """汇总五次独立测量的延迟、P95、变异系数和基准比值。"""
    if len(samples) < 5 or not all(math.isfinite(x) and x > 0 for x in samples):
        raise ValueError("invalid timing evidence")
    median = statistics.median(samples)
    return dict(median_ms=median, p95_ms=sorted(samples)[math.ceil(len(samples) * .95)-1],
                cv=statistics.pstdev(samples)/statistics.mean(samples), speedup=base/median, samples_ms=samples)


def run(cases, label):
    """逐用例保存输入、实际后端、原始样本和计数器，检测压力未成立、错误路径与程序异常。"""
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--architecture", required=True, help="实际编译架构")
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    cases = list(cases)
    if (output / "summary.json").exists() or not 0 < len(cases) <= 50:
        parser.error("invalid suite size or output already used")
    meta = dict(report_title=label, command=shlex.join(sys.argv), git=capture(["git", "rev-parse", "HEAD"]),
                expected_case_count=len(cases), architecture=args.architecture, gpu="unknown", cuda="unknown",
                warmup=1, repeats=5, iterations=10 if cases[0][-1] is None else 1)
    results, baseline = [], {}
    for group, policy, params, trace in cases:
        name = group + "_" + policy
        cmd = [str(args.binary.resolve()), *map(str, params)]
        payload = "" if trace is None else "".join(f"{len(ids)} " + " ".join(map(str, ids)) + "\n" for ids in trace)
        row = dict(case=name, backend=policy, command=shlex.join(cmd), status="FAIL")
        (output / f"{name}.input").write_text(payload)
        try:
            proc = subprocess.run(cmd, input=payload, timeout=600, capture_output=True, text=True)
            (output / f"{name}.stdout").write_text(proc.stdout)
            (output / f"{name}.stderr").write_text(proc.stderr)
            row["exit_code"] = proc.returncode
            proc.check_returncode()
            data = parse_report(proc.stdout)
            meta.update(gpu=data["gpu"], cuda=data["cuda"])
            row["raw"] = data
            if trace is None:
                if group.startswith("IOP_"):
                    _, size, count, layout, _ = params
                    expected = "direct" if policy == "auto" else policy
                    if (data["d2h"] != expected or data["h2d"] != expected or
                            data["segments"] != count or data["layout"] != layout or
                            data["bytes"] != size*count or data["gpu_stride"] != size + 32*(layout in (1,3))
                            or data["host_stride"] != size + 32*(layout in (1,2))):
                        raise ValueError("区段、布局或实际后端错误")
                    row.update(segment_bytes=size, segment_count=count, layout=layout)
                row.update(verified_bytes=int(data["bytes"]) * 2, max_abs_error=0, mean_abs_error=0,
                           failed_elements=0, backend=f"D2H {data['d2h']} / H2D {data['h2d']}")
                for direction in ("d2h", "h2d"):
                    samples = [x / 1000 for x in data[direction + "_us"]]
                    key = (group, direction)
                    if policy == "direct":
                        baseline[key] = statistics.median(samples)
                    row[direction] = stats(samples, baseline[key])
                    row[direction]["effective_GB_s"] = data["bytes"] / row[direction]["median_ms"] / 1e6
                    row[direction + "_gb_s"] = row[direction]["effective_GB_s"]
                samples = [a + b for a, b in zip(row["d2h"]["samples_ms"], row["h2d"]["samples_ms"])]
            else:
                samples = data["samples"]
                if len(data["metrics"]) != 5:
                    raise ValueError("incomplete counters")
                for metrics in data["metrics"]:
                    resident = group.startswith(("WP06", "WP02A"))
                    if bool(metrics["gpu_evictions"]) == resident:
                        raise ValueError("unexpected GPU eviction pressure")
                    if policy != "off" and not metrics.get("offload_bytes") and policy not in (
                            "write_through_selective", "write_back"):
                        raise ValueError("no CPU backup")
                    if metrics["used_bytes"] > metrics["capacity_bytes"]:
                        raise ValueError("CPU cache exceeded its capacity")
                    if group.startswith("ST") and (metrics.get("reload_failures") or
                            metrics.get("offload_failures") or not metrics.get("evictions") or
                            not metrics.get("reload_bytes")):
                        raise ValueError("transfer failure or missing pressure")
                    for stem, num, den in (("hit_ratio", "matched_tokens", "lookup_tokens"),
                                           ("unused_ratio", "unused_evicted_bytes", "evicted_bytes")):
                        metrics[stem] = metrics.get(num, 0) / metrics[den] if metrics.get(den) else None
                for key in ("gpu_evictions", "offload_bytes", "reload_bytes", "reused_tokens", "peak_used_bytes"):
                    row[key] = statistics.median(x.get(key, 0) for x in data["metrics"])
                row["backend"] = "GPU only" if policy == "off" else f"direct / {policy}"
                row["tokens_per_second"] = sum(map(len, trace))*128000/statistics.median(samples)
            if policy in ("off", "direct", "lru") or group.startswith("ST") and group not in baseline:
                baseline[group] = statistics.median(samples)
            row.update(stats(samples, baseline[group]), status="PASS")
        except Exception:
            row["reason"] = traceback.format_exc()
            print(name, row["reason"], file=sys.stderr)
        results.append(row)
        if group.startswith("IOP_"):
            print(f"[{len(results)}/{len(cases)}] {name} {row['status']}", flush=True)
        save_report(output, results, {**meta, "execution_complete": False})
    return int(save_report(output, results, meta) != "PASS")

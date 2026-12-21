#!/usr/bin/env python3
"""使用正式 Qwen3 进程会话对照 E0、E1、E2、E3 和保留备份时重算。仅使用已构建产物。"""

import argparse
import json
import math
import os
from pathlib import Path
import shlex
import statistics
import sys
import time
import traceback
from types import SimpleNamespace

from generation_alignment import compare_generation_top5
from hicache_bench import stats
from run_process_tp import capture, save_report
from weaveinfer import hicache
from weaveinfer.qwen3_process_session import Qwen3ProcessSession


def counters(path):
    """收集 TP 各 Rank 的物理传输量，只对 Rank 0 统计逻辑 Token 和决策。"""
    values = {}
    for f in path.glob("hicache-*.txt"):
        for line in f.read_text().splitlines():
            key, value = line.split()
            if (key.endswith("_tokens") or key.startswith("decisions_")) and f.stem != "hicache-0":
                continue
            values[key] = values.get(key, 0) + int(value)
    return values


def generate(session, request, tokenizer):
    """Token 回调只记录时间。输出解码和三级判定均在测量之外。"""
    stamps = []
    begin = time.perf_counter_ns()
    result = session.generate(request, on_token=lambda _: stamps.append(time.perf_counter_ns()))
    end = time.perf_counter_ns()
    if len(stamps) != request["max_new_tokens"]:
        raise ValueError("incomplete token events")
    result["text"] = tokenizer.decode(result["token_ids"], skip_special_tokens=True,
                                      clean_up_tokenization_spaces=False)
    return result, (end-begin)/1e6, (stamps[0]-begin)/1e6, [(b-a)/1e6 for a, b in zip(stamps, stamps[1:])]


def latency(samples):
    """按最近秩法汇总端到端时延分布，原始值另存 JSON。"""
    ordered = sorted(samples)
    return {f"p{p}_ms": ordered[math.ceil(len(ordered) * p / 100) - 1] for p in (95, 99)}


def main():
    """固定三条竞争前缀，每次用满四页后保留末 Token 重算。每组冷启动后先验证，再运行五轮。"""
    parser = argparse.ArgumentParser()
    for name in ("model", "binary", "worker", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--devices", default="0")
    parser.add_argument("--architecture", required=True)
    parser.add_argument("--graph", action="store_true")
    parser.add_argument("--ttft-slo-ms", type=float, help="每请求首 Token 时延上限")
    parser.add_argument("--itl-slo-ms", type=float, help="每请求最大 Token 间隔上限")
    parser.add_argument("--iterations", type=int, default=1, help="每轮连续回放次数")
    args = parser.parse_args()
    limits = (args.ttft_slo_ms, args.itl_slo_ms)
    if limits != (None, None) and not all(v is not None and math.isfinite(v) and v > 0 for v in limits):
        parser.error("provide both positive, finite SLOs or omit both")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if args.iterations <= 0 or (output/"summary.json").exists():
        parser.error("positive iterations and fresh output required")
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(str(args.model), local_files_only=True, trust_remote_code=False)
    groups = ("E0", "E1", "E2", "E3", "recompute")
    metadata = dict(report_title="HiCache 正式推理对照", expected_case_count=len(groups),
                    git=capture(["git", "rev-parse", "HEAD"]), command=shlex.join(sys.argv),
                    gpu=capture(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"]),
                    cuda=capture(["nvidia-smi", "--version"]), architecture=args.architecture,
                    warmup=1, repeats=5, iterations=args.iterations, ttft_slo_ms=limits[0], itl_slo_ms=limits[1])
    prompts = [dict(token_ids=[i] * 512 + [3], max_new_tokens=8, top_k=0, top_p=1.0,
                    temperature=0.0, eos_token_ids=[], seed=0) for i in (8, 9, 10, 8)]
    reference, results = [], []
    baseline = None
    for group in groups:
        row = dict(case=group, status="FAIL", backend="process TP", model=str(args.model), cuda_graph=args.graph,
                   requests=len(prompts), prompt_length=513, output_tokens=8, comparisons=[])
        try:
            enabled = group not in ("E0", "E1")
            config = hicache.startup_config(SimpleNamespace(enable_hierarchical_cache=enabled, enable_metrics=True),
                                            len(args.devices.split(",")))
            if group in ("E2", "recompute"):
                config["reload_experiment"] = "longest" if group == "E2" else "recompute"
            path = output / group
            with Qwen3ProcessSession(args.binary, args.worker, args.model, args.devices, path,
                    prefix_cache=group != "E0", cuda_graph=args.graph, page_size=128, cache_tokens=768,
                    environment=hicache.worker_environment(os.environ, config), request_log=False) as session:
                for index, prompt in enumerate(prompts):
                    evidence, *_ = generate(session, dict(prompt, trace_top5=True), tokenizer)
                    (path / f"accuracy_{index}.json").write_text(json.dumps(evidence))
                    if group == "E0":
                        reference.append(evidence)
                    row["comparisons"].append(compare_generation_top5(evidence, reference[index]))
                if any(item["status"] == "FAIL" for item in row["comparisons"]):
                    raise ValueError("generation alignment failed")

                samples, ttft, itl, goodput = [], [], [], []
                for repeat in range(5):
                    if group != "E0":
                        session.clear_prefix_cache()
                    elapsed, tokens, accepted = 0, [], 0
                    for _ in range(args.iterations):
                        for prompt in prompts:
                            result, ms, first, intervals = generate(session, prompt, tokenizer)
                            elapsed += ms
                            ttft.append(first)
                            itl.extend(intervals)
                            tokens.append(result["token_ids"])
                            if limits[0] and first <= limits[0] and max(intervals) <= limits[1]:
                                accepted += 1
                    if limits[0]:
                        goodput.append(1000 * accepted / elapsed)
                    samples.append(elapsed)
                    (path / f"tokens_{repeat}.json").write_text(json.dumps(tokens))
                values = counters(path)
                row.update(counters=values, ttft_samples_ms=ttft, itl_samples_ms=itl)
                for kind, durations in (("ttft", ttft), ("itl", itl)):
                    row.update({kind + "_" + k: v for k, v in latency(durations).items()})
                if goodput:
                    row.update(goodput_requests_s=statistics.median(goodput), goodput_samples=goodput)
                if enabled and not values.get("offload_bytes"):
                    raise ValueError("no actual offload")
                if group == "E2" and not values.get("reused_tokens"):
                    raise ValueError("no actual CPU reuse")
                if group == "recompute" and (values.get("reload_bytes") or not values.get("decisions_recompute")):
                    raise ValueError("recompute path not exercised")
                if group == "E1":
                    baseline = statistics.median(samples)
                if group != "E0" and not baseline:
                    raise ValueError("no E1 baseline")
                row.update(stats(samples, baseline or statistics.median(samples)),
                           itl_median_ms=statistics.median(itl), ttft_median_ms=statistics.median(ttft),
                           tokens_per_second=1000*8*len(prompts)*args.iterations/statistics.median(samples))
            row["status"] = "PASS"
        except Exception:
            row["reason"] = traceback.format_exc()
            print(group, row["reason"], file=sys.stderr)
        results.append(row)
        save_report(output, results, {**metadata, "execution_complete": False})
    return int(save_report(output, results, metadata) != "PASS")


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""KV-19D。单卡 Qwen3-1.7B，对照整批等待和逐层等待。计时与 CUPTI 采样分开。"""

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import shlex
import statistics
import subprocess
import sys
import traceback
from types import SimpleNamespace

from generation_alignment import compare_generation_top5
from run_hicache_dp import require, verify_process
from run_hicache_e2e import Qwen3ProcessSession, capture, counters, generate, hicache, save_report, stats

PREFIX, LENGTH, POOL = 1792, 1920, 2048
PARTS, PAGE_BYTES, REPEATS = 56, 262144, 5
MODES = ("serial", "layer")


def build_worker(args, meta, profile=False):
    """/** 由当前构建的未解析符号确定链接点，仅新建测试 worker。 */"""
    target = args.build / "CMakeFiles/weaveinfer_tp_worker.dir"
    flags = dict(line.split(" = ", 1) for line in (target/"flags.make").read_text().splitlines() if " = " in line)
    link = shlex.split((target/"link.txt").read_text())
    layer = next(args.build / name for name in link if name.endswith("libweaveinfer_tp_layer.a"))
    refs = subprocess.check_output(["nm", "-u", target/"tools/src/tp_worker.cpp.o", layer], text=True)
    symbols = {x.split()[-1] for x in refs.splitlines() if x.strip().startswith("U ")}
    opts = sum((shlex.split(flags["CXX_"+k]) for k in ("DEFINES", "INCLUDES", "FLAGS")), [])
    for key, marker in (("BEGIN", "Qwen3LayerExecutor12BeginRequestE"),
                        ("END", "Qwen3LayerExecutor10EndRequestE"), ("BIND", "Reload4BindE")):
        found = [x for x in symbols if marker in x and "weaveinfer" in x]
        require(len(found) == 1, f"缺少唯一链接点 {marker}")
        opts.append(f'-D{key}_SYMBOL="{found[0]}"')
        link.insert(1, "-Wl,--wrap=" + found[0])

    name = "trace_worker" if profile else "worker"
    if profile:
        root = Path(os.environ["CUPTI_HOME"]).resolve()
        require((root/"include/cupti.h").is_file(), f"缺少 CUPTI 头文件 {root}")
        opts.extend(["-DKV_CUPTI", "-I"+str(root/"include")])
        link.extend(["-L"+str(root/"lib"), "-Wl,-rpath,"+str(root/"lib"), "-lcupti"])
    obj = args.output/(name+".o")
    link[link.index("-o")+1] = str(args.output/name)
    link.insert(1, str(obj))
    source = Path(__file__).resolve().with_name("hicache_overlap.cpp")
    compile_cmd = [link[0], *opts, "-std=c++17", "-c", str(source), "-o", str(obj)]
    env = os.environ.copy()
    env.pop("LD_PRELOAD", None)
    meta.setdefault("build_commands", []).extend(shlex.join(cmd) for cmd in (compile_cmd, link))
    for cmd in (compile_cmd, link):
        subprocess.run(cmd, check=True, cwd=args.build, env=env, timeout=180)


def prompt(ids):
    return dict(token_ids=ids, max_new_tokens=1, top_k=0, top_p=1.0, temperature=0.0, eos_token_ids=[], seed=0)


def trial(args, mode, path, profile=False):
    """/** 相同前缀、不同末页。前两个请求登记 CPU 副本并挤出 GPU，第三个请求测首 Token。 */"""
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(str(args.model), local_files_only=True, trust_remote_code=False)
    ref = mode == "ref"
    worker = args.build/"weaveinfer_tp_worker" if ref else args.output/("trace_worker" if profile else "worker")
    config = hicache.startup_config(SimpleNamespace(enable_hierarchical_cache=True, enable_metrics=True,
                                                   hicache_io_backend="direct"), 1)
    config["reload_experiment"] = "longest"
    env = hicache.worker_environment(os.environ, None if ref else config)
    env["KV_OVERLAP_MODE"] = mode
    env.pop("KV_OVERLAP_PROFILE", None)
    if profile:
        env["KV_OVERLAP_PROFILE"] = "1"

    queries = [prompt([8]*PREFIX + [9]*(LENGTH-PREFIX)), prompt([41]*POOL),
               prompt([8]*PREFIX + [10]*(LENGTH-PREFIX))]
    result = dict(mode=mode, path=path.name, profile=profile, config=None if ref else config, outputs=[],
                  queries=queries)
    with Qwen3ProcessSession(args.build/"weaveinfer_tp_generate", worker, args.model, "0", path, timeout=120,
            environment=env, page_size=128, cache_tokens=POOL, prefix_cache=not ref, request_log=False) as session:
        w, = session.ready["workers"]
        result["nccl"] = verify_process(w["pid"], w["nccl_version"])
        for i, q in enumerate(queries):
            if i == 2:
                before = Counter(counters(path))
            out, *_ = generate(session, dict(q, trace_top5=True), tokenizer)
            result["outputs"].append(out)
        if not ref:
            result["check"] = inspect_hit(path, out, before, mode, 3)
            if not profile:
                session.clear_prefix_cache()
                result["measured"] = []
                for i, q in enumerate(queries):
                    if i == 2:
                        before = Counter(counters(path))
                    out, _, first, _ = generate(session, q, tokenizer)
                    result["measured"].append(out)
                result["ttft_ms"] = first
                result["hit"] = inspect_hit(path, out, before, mode, 6)
        else:
            require(not any(x["graph"][0]["prefix_cache"]["enabled"] for x in result["outputs"]),
                    "基准意外开启缓存")
    require(session.process_group_reaped, "进程未回收")
    return result


def inspect_hit(path, out, before, mode, ordinal):
    """/** 用物理字节、分量数、预等待次数和真实命中位置确认实际对照路径。 */"""
    after = Counter(counters(path))
    delta = {k: after[k] - before[k] for k in set(after) | set(before)}
    prefix = out["graph"][0]["prefix_cache"]
    record = list(map(int, (path/"sync.txt").read_text().splitlines()[-1].split()))
    require(record == [ordinal, PARTS, PARTS if mode == "serial" else 0], f"等待边界异常 {record}")
    require(out["execution"] == "eager" and prefix["last_reused_tokens"] == PREFIX and
            prefix["last_computed_tokens"] == LENGTH-PREFIX and prefix["evictions"] > 0,
            f"运行模式或复用范围异常 {prefix}")
    require(delta.get("reload_bytes") == PARTS*PAGE_BYTES*(PREFIX//128) and
            delta.get("reload_batches") == PARTS and delta.get("reused_tokens") == PREFIX and
            delta.get("matched_tokens") == PREFIX and not delta.get("reload_retries") and
            not delta.get("reload_failures"), f"实际搬运异常 {delta}")
    return dict(delta=delta, binding=record, prefix=prefix)


def merge(intervals):
    """/** 合并重叠时间段，防止多流并行时重复累计。单位纳秒。 */"""
    out = []
    for start, end in sorted(intervals):
        require(end >= start, "负区间")
        if out and out[-1][1] >= start:
            out[-1][1] = max(out[-1][1], end)
        else:
            out.append([start, end])
    return out


def timeline(db):
    """/** 同一上下文内只统计等于 KV 分量页长的 H2D，以及实际 GPU 计算核的时间并集。 */"""
    copies, observed = [], []
    for line in db.read_text().splitlines():
        tag, begin, end, stream, context, device, info = line.split(maxsplit=6)
        entry = tuple(map(int, (begin, end, stream, context, device)))
        require(entry[1] >= entry[0] > 0, f"设备时间无效 {entry}")
        if tag == "H" and int(info) == PAGE_BYTES:
            copies.append(entry)
        elif tag == "K":
            observed.append((*entry, info))
    require(len(copies) == PARTS*(PREFIX//128), f"回载区段数 {len(copies)}")
    contexts = {r[3:] for r in copies}
    require(len(contexts) == 1, "多设备或多上下文")
    kernels = [(a,b,s,k) for a,b,s,c,d,k in observed if (c,d) in contexts]
    require(kernels and any("Rope" in k[3] for k in kernels), "缺少目标前向计算核")
    transfer = merge(c[:2] for c in copies)
    compute = merge(k[:2] for k in kernels)
    overlap = []
    i = j = 0
    while i < len(transfer) and j < len(compute):
        a, b = transfer[i]
        c, d = compute[j]
        if max(a, c) < min(b, d):
            overlap.append((max(a, c), min(b, d)))
        if b <= d:
            i += 1
        else:
            j += 1
    total = sum(b-a for a, b in transfer)
    common = sum(b-a for a, b in overlap)
    require(total > 0 and compute[-1][1] > transfer[-1][1], "时间线不完整")
    return dict(h2d_ms=total/1e6, compute_ms=sum(b-a for a,b in compute)/1e6, overlap_ms=common/1e6,
                overlap_fraction=common/total, h2d_streams=sorted({x[2] for x in copies}),
                compute_streams=sorted({x[2] for x in kernels}), copies_ns=copies, kernels_ns=kernels)


def trace(args, mode, row):
    """/** 每组只采集一次目标 Prefill，原始 CUPTI 事件保留在本次目录。 */"""
    stem = args.output/("trace_"+mode)
    sample = trial(args, mode, stem, profile=True)
    row["samples"].append(sample)
    row["timeline"] = t = timeline(stem/"gpu.txt")
    print(mode, "H2D/计算/交集 ms", *(f"{t[k]:.3f}" for k in ("h2d_ms", "compute_ms", "overlap_ms")),
          flush=True)
    if mode == "serial":
        require(t["overlap_ms"] == 0, "串行组仍有计算与拷贝重叠")


def compare(row, ref):
    """/** 对每个请求执行逐级判定，另核计时输出能否用相同输入的候选证据复核。 */"""
    grades = Counter()
    warnings = 0
    for sample in row["samples"]:
        pairs = sample["comparisons"] = []
        for actual, baseline in zip(sample["outputs"], ref["outputs"], strict=True):
            check = compare_generation_top5(actual, baseline)
            pairs.append(check)
            require(check["status"] == "PASS", f"生成不一致 {check}")
            grades[check["accepted_by"]] += 1
            warnings += check["warning_count"]
        for i, measured in enumerate(sample.get("measured", [])):
            evidence = sample["outputs"][i]
            require(measured["token_ids"] == evidence["token_ids"] and measured["text"] == evidence["text"],
                    "计时输出与同输入候选采样不同，缺少对应证据")
    row.update(warning_count=warnings, accepted_by=dict(grades))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("model", "output", "build"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--group", choices=("trace", "timing", "both"), default="both")
    args = parser.parse_args()
    args.model, args.build, args.output = (x.resolve() for x in (args.model, args.build, args.output))
    d = args.output
    require(d.is_dir() and not any((d/f).exists() for f in ("summary.json","worker","trace_worker")),
            "需要独立运行目录")
    groups = ["ref"]
    if args.group != "timing":
        groups.extend("trace_"+m for m in MODES)
    if args.group != "trace":
        groups.extend("timing_"+m for m in MODES)
    meta = dict(report_title="KV-19D 回载同步边界", expected_case_count=len(groups), architecture="sm_70",
                warmup=1, iterations=1, repeats=REPEATS if args.group != "trace" else 1,
                git=capture(["git","rev-parse","HEAD"]), command=shlex.join([sys.executable, *sys.argv]),
                gpu=capture(["nvidia-smi","--query-gpu=name,uuid,driver_version","--format=csv,noheader"]),
                cuda=capture([os.environ["CUDA_HOME"]+"/bin/nvcc","--version"]),
                report_description="无缓存基准和 GPU 时间线各一次，首 Token 延迟仅取关闭采集的独立轮次。",
                source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                               for p in [Path(__file__),Path(__file__).with_name("hicache_overlap.cpp")]})
    rows = {name: dict(case=name, backend="TP1 Eager FP16" + (" Direct" if name != "ref" else ""),
                       model=str(args.model), prompt_length=LENGTH, output_tokens=1,
                       status="SKIP", samples=[]) for name in groups}

    def save():
        return save_report(d, list(rows.values()), meta)

    save()
    try:
        print("采集无缓存基准", flush=True)
        ref = trial(args, "ref", d/"ref")
        rows["ref"]["samples"].append(ref)
        compare(rows["ref"], ref)
        rows["ref"]["status"] = "PASS"
    except Exception:
        rows["ref"].update(status="FAIL", reason=traceback.format_exc())
        traceback.print_exc()
        save()
        return 1
    save()
    if args.group != "timing":
        try:
            build_worker(args, meta, profile=True)
        except Exception:
            meta["trace_build_error"] = traceback.format_exc()
            traceback.print_exc()
            rows["trace_serial"].update(status="FAIL", reason=meta["trace_build_error"])
        for mode in (MODES if "trace_build_error" not in meta else ()):
            row = rows["trace_"+mode]
            try:
                print("GPU 时间线", mode, flush=True)
                trace(args, mode, row)
                compare(row, ref)
                row["status"] = "PASS"
            except Exception:
                row.update(status="FAIL", reason=traceback.format_exc())
                traceback.print_exc()
            save()
    if args.group != "trace":
        try:
            build_worker(args, meta)
        except Exception:
            rows["timing_serial"].update(status="FAIL", reason=traceback.format_exc())
            traceback.print_exc()
            save()
            return 1
        for i in range(REPEATS):
            for mode in (MODES if i % 2 == 0 else MODES[::-1]):
                row = rows["timing_"+mode]
                if row["status"] == "FAIL":
                    continue
                try:
                    sample = trial(args, mode, d/f"round{i+1}_{mode}")
                    row["samples"].append(sample)
                    compare(row, ref)
                    print(f"[{i+1}/{REPEATS}] {mode} TTFT {sample['ttft_ms']:.3f} ms", flush=True)
                except Exception:
                    row.update(status="FAIL", reason=traceback.format_exc())
                    traceback.print_exc()
                save()
        base = None
        for mode in MODES:
            row = rows["timing_"+mode]
            if row["status"] == "FAIL":
                continue
            times = [s["ttft_ms"] for s in row["samples"]]
            if mode == "serial":
                base = statistics.median(times)
            row.update(stats(times, base or statistics.median(times)), status="PASS", repeats=len(times),
                       tokens_per_second=1000/statistics.median(times), reused_tokens=PREFIX,
                       reload_bytes=PARTS*PAGE_BYTES*(PREFIX//128))
            if base is None:
                row.pop("speedup")
            print(mode, "中位数/P95 ms", f"{row['median_ms']:.3f} {row['p95_ms']:.3f}", flush=True)
    status = save()
    print("KV-19D", Counter(r["status"] for r in rows.values()), status)
    return int(status != "PASS")


if __name__ == "__main__":
    sys.exit(main())

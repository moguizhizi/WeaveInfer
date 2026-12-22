#!/usr/bin/env python3
"""在 GPU 服务器上构建独立 TP1 测试 worker，测量两种决策相对最长回载的首 Token 时延。

串行组沿用原生决策。部分回载组模拟调度次序，实际执行独立 Qwen3 Prefill。
两个场景分别对照三种策略。每次重新加载，避免上一轮的决策改变下一轮标定。
只用原始计数确认路径，不注入速率、回载量或延时。
"""
import argparse
import array
from collections import Counter
import json
import math
import os
from pathlib import Path
import re
import shlex
import statistics
import subprocess
import sys
import time
import traceback
from types import SimpleNamespace

from generation_alignment import compare_generation_all
from run_hicache_e2e import Qwen3ProcessSession, capture, counters, hicache, save_report, stats

PAGE, PREFIX, LENGTH, POOL = 128, 512, 1920, 2048
SCENARIOS = {"recompute": 0, "partial": 640}
POLICIES = ("longest", "dynamic", "recompute")
REPEATS = 5


def require(condition, reason):
    """/** 证据不完整或参数不符时停止当前用例，不能用默认值冒充实测结果。 */"""
    if not condition:
        raise RuntimeError(reason)


def build_worker(build, out):
    """/** 复用 CMake 的同一批对象、编译选项和链接库，单独链接测试程序，保留生产 worker。 */"""
    target = build / "CMakeFiles/weaveinfer_tp_worker.dir"
    flags = (target / "flags.make").read_text()
    link = shlex.split((target / "link.txt").read_text())
    obj = target / "tools/src/tp_worker.cpp.o"
    layer = next(build / arg for arg in link if arg.endswith("libweaveinfer_tp_layer.a"))
    refs = subprocess.check_output(["nm", "-u", str(obj), str(layer)], text=True)
    symbols = {line.split()[-1] for line in refs.splitlines() if line.strip().startswith("U ")}
    definitions, wrap = [], []
    for name, marker in (("BEGIN", "Qwen3LayerExecutor12BeginRequestE"),
                         ("END", "Qwen3LayerExecutor10EndRequestE"),
                         ("PLAN", "Reload4PlanE"), ("BIND", "Reload4BindE")):
        matches = [sym for sym in symbols if marker in sym and "weaveinfer" in sym]
        require(len(matches) == 1, f"unexpected {marker} references {matches}")
        definitions.append(f'-D{name}_SYMBOL="{matches[0]}"')
        wrap.append("-Wl,--wrap=" + matches[0])

    options = []
    for key in ("CXX_DEFINES", "CXX_INCLUDES", "CXX_FLAGS"):
        options += shlex.split(re.search(r"^" + key + r" = *(.*)$", flags, re.M)[1])
    source = Path(__file__).resolve().with_name("hicache_benefit.cpp")
    adapter, worker = out / "benefit.o", out / "worker"
    require(not worker.exists() and not adapter.exists(), "target exists")
    compile_cmd = [link[0], *options, "-std=c++17", *definitions, "-c", str(source), "-o", str(adapter)]
    require(link.count("-o") == 1 and any(arg.endswith("tp_worker.cpp.o") for arg in link),
            "expected CMake Makefiles worker link command")
    link[link.index("-o") + 1] = str(worker)
    link[1:1] = [str(adapter), *wrap]
    (out / "build.txt").write_text("cd " + shlex.quote(str(build)) + "\n" +
                                   shlex.join(compile_cmd) + "\n" + shlex.join(link) + "\n")
    subprocess.run(compile_cmd, cwd=build, check=True)
    subprocess.run(link, cwd=build, check=True)
    deps = subprocess.check_output(["ldd", str(worker)], text=True)
    (out / "libraries.txt").write_text(deps)
    require("not found" not in deps, "worker dependency missing")
    print(*[x.strip() for x in deps.splitlines() if "libnccl" in x or "libcudart" in x], sep="\n")
    return worker


def request(ids):
    """/** 只生成一个 Token，固定采样选项，不把后续解码或收尾混入首 Token 用时。 */"""
    return dict(token_ids=ids, max_new_tokens=1, top_k=0, top_p=1.0, temperature=0.0,
                eos_token_ids=[], seed=0)


def prompts():
    """/** 相同前四页、不同后缀。用占满物理池的冷请求逐次逐出 GPU 前缀，保留 CPU 备份。 */"""
    for index in range(7):
        if index:
            yield request([40 + index] * POOL)
        yield request([8] * PREFIX + [100 + index] * (LENGTH - PREFIX))


def decode(tokenizer, ids):
    """/** 只在计时之外用同一分词器解码。 */"""
    return tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)


def reference(args, tokenizer, prompt):
    """/** 用未加测试适配的正式 worker 在无前缀缓存下独立生成主请求和伴随输入的首 Token。 */"""
    result = {}
    with Qwen3ProcessSession(args.build / "weaveinfer_tp_generate", args.build / "weaveinfer_tp_worker",
            args.model, "0", args.output / "reference", trace=True, page_size=PAGE, cache_tokens=POOL,
            environment=hicache.worker_environment(os.environ, None), request_log=False) as session:
        for name, query in (("primary", prompt), ("companion", request([23] * SCENARIOS["partial"]))):
            item = session.generate(query)
            item["text"] = decode(tokenizer, item["token_ids"])
            (session.output / f"{name}.json").write_text(json.dumps(item))
            result[name] = item
    return result


def read_evidence(path, sample, tokenizer, ref, primary, tokens):
    """/** 在计时区外核对规划位置及真实 FP32 词表，并逐请求执行三级生成比对。 */"""
    with (path / "prefill.bin").open("rb") as stream:
        planned, actual, elapsed, extra, size = map(int, stream.readline().split())
        bandwidth, rate, pending = stream.readline().split()
        sample.update(estimated_bytes_ms=float(bandwidth), estimated_tokens_ms=float(rate), pending_bytes=int(pending))
        require(actual == tokens and elapsed > extra >= 0 and bool(extra) == bool(tokens), "invalid pair evidence")
        require(size == len(ref["primary"]["steps"][0]["logits"]), "vocabulary mismatch")
        sample.update(planned=planned, begin_ms=elapsed / 1e6, companion_ms=extra / 1e6, comparisons={})
        for name in (("primary", "companion") if tokens else ("primary",)):
            logits = array.array("f")
            logits.fromfile(stream, size)
            token = primary["token_ids"][0] if name == "primary" else logits.index(max(logits))
            ids = [token]
            actual = dict(request=primary["request"] if name == "primary" else request([23] * tokens),
                          status="PASS", token_ids=ids, finish_reason="length", text=decode(tokenizer, ids),
                          steps=[dict(token_id=token, logits=logits.tolist())])
            check = compare_generation_all(actual, ref[name])
            sample["comparisons"][name] = dict(check, token_ids=ids, reference_ids=ref[name]["token_ids"])
            require(check["status"] == "PASS", f"{name} Token comparison failed")
        require(not stream.read(1), "unexpected trailing evidence")


def check_path(sample, policy, scenario):
    """/** 校验单次决策、实际绑定和传输。默认选择、GPU 命中或不完整回载均不能算作目标命中。 */"""
    delta = Counter(sample["delta"])
    prefix = sample["prefix"]
    reused = delta["reused_tokens"]
    require(prefix["page_len"] == PAGE and prefix["max_pages"] == POOL // PAGE, "page geometry mismatch")
    require(delta["matched_tokens"] == PREFIX and prefix["last_reused_tokens"] == reused == sample["planned"]
            and prefix["last_computed_tokens"] == LENGTH - reused and 0 <= reused <= PREFIX and reused % PAGE == 0,
            "CPU hit, plan or actual reuse mismatch")
    require(sample["bytes_per_token"] > 0 and delta["reload_bytes"] == reused * sample["bytes_per_token"] and
            (delta["reload_batches"] > 0 if reused else delta["reload_batches"] == 0), "physical H2D mismatch")
    require(delta["calibrated_choices"] == int(policy == "dynamic") and not delta["fallback_choices"],
            "missing calibrated decision or unexpected fallback")
    if policy == "dynamic":
        rates = (sample["estimated_bytes_ms"], sample["estimated_tokens_ms"])
        require(all(math.isfinite(x) and x > 0 for x in rates), "invalid measured rates")
    choices = ("full", "partial", "recompute")
    actual = "full" if reused == PREFIX else "partial" if reused else "recompute"
    sample["decision"] = actual
    require(all(delta["decisions_" + key] == int(key == actual) for key in choices), "decision counter mismatch")
    expected = dict(longest="full", dynamic=scenario, recompute="recompute")[policy]
    require(actual == expected, f"未触发目标分支，期望 {expected}，实际 {actual}，复用 {reused}/{PREFIX}")
    # 零回载可能从未创建该计数器。保留原始稀疏 delta，只在物理字节和决策核对后取值。
    return delta["reload_bytes"]


def run_trial(args, worker, tokenizer, queries, ref, row, sample):
    """/** 每个样本都从新 worker 和相同的预热序列开始。原始证据和计时分别留存。 */"""
    tokens, policy = row["concurrent_tokens"], row["policy"]
    config = dict(args.config)
    if policy != "dynamic":
        config["reload_experiment"] = policy
    env = hicache.worker_environment(os.environ, config)
    env.update(KV_BENEFIT_TARGET=str(len(queries)), KV_BENEFIT_COMPANION=str(tokens))
    path = args.output / sample["directory"]
    with Qwen3ProcessSession(args.build / "weaveinfer_tp_generate", worker, args.model, "0", path,
            prefix_cache=True, page_size=PAGE, cache_tokens=POOL, environment=env, request_log=False) as session:
        warmup = []
        for q in queries[:-1]:
            r = session.generate(q)
            warmup.append(dict(token_ids=r["token_ids"], prefix=r["graph"][0]["prefix_cache"]))
        before = Counter(counters(path))
        sample.update(before=dict(before), warmup=warmup, config=config)
        require(before["prefill_samples"] >= 5 and before["offload_bytes"] > 0 and
                before["matched_tokens"] == 5 * PREFIX, "unexpected calibration inputs")
        if policy != "recompute":
            require(before["reload_samples"] >= 5 and before["reused_tokens"] == 5 * PREFIX,
                    "missing five real H2D calibration samples")

        stamps = []
        start = time.perf_counter_ns()
        result = session.generate(queries[-1], on_token=lambda _: stamps.append(time.perf_counter_ns()))
        require(len(stamps) == 1 and stamps[0] > start, "missing token timestamp")
        elapsed = (stamps[0] - start) / 1e6
        after = Counter(counters(path))
        delta = {k: after[k] - before[k] for k in set(after) | set(before)}
        prefix = result["graph"][0]["prefix_cache"]
        sample.update(ttft_ms=elapsed, prefix=prefix, delta=delta, backend=prefix["attention_backend"])
        (path / "target.json").write_text(json.dumps(result))
        read_evidence(path, sample, tokenizer, ref, result, tokens)
        check_path(sample, policy, row["scenario"])


def conclude(rows):
    """/** 严格按同负载、同轮次比较两条基线。路径通过与收益正负分别记录。 */"""
    for row in rows:
        samples = row["samples"]
        if len(samples) != REPEATS or any(s["status"] != "PASS" for s in samples):
            row["status"] = "FAIL"
            print(row["case"], "FAIL", row.get("reason", "样本不完整"))
            continue
        transferred = sum(check_path(s, row["policy"], row["scenario"]) for s in samples)
        times = [s["ttft_ms"] for s in samples]
        backend = {s["backend"] for s in samples}
        if len(backend) != 1:
            row["reason"] = "inconsistent attention backend"
            continue
        row.update(status="PASS", backend="TP1 Eager " + next(iter(backend)), decision=samples[0]["decision"],
                   ttft_median_ms=statistics.median(times), ttft_p95_ms=max(times),
                   matched_tokens=PREFIX * REPEATS, reused_tokens=sum(s["planned"] for s in samples),
                   reload_bytes=transferred,
                   calibrated_choices=sum(s["delta"].get("calibrated_choices", 0) for s in samples),
                   fallback_choices=0, tokens_per_second=1000 / statistics.median(times))
        timing = stats(times, row["ttft_median_ms"])
        row.update({k: v for k, v in timing.items() if k != "speedup"})

    for scenario in SCENARIOS:
        group = {r["policy"]: r for r in rows if r["scenario"] == scenario}
        if not all(r["status"] == "PASS" for r in group.values()):
            print(scenario, "证据不足，不能判定收益")
            continue
        dynamic = group["dynamic"]
        if len({r["backend"] for r in group.values()}) != 1:
            dynamic.update(status="FAIL", reason="backend mismatch")
            continue
        base = group["longest"]["median_ms"]
        for row in group.values():
            row.update(baseline_median_ms=base, speedup=base / row["median_ms"], comparison_eligible=True)
            print(row["case"], "TTFT Median/P95 %.3f/%.3f ms CV %.3f%% %.3f tok/s" %
                  (row["median_ms"], row["p95_ms"], row["cv"] * 100, row["tokens_per_second"]))

        for policy in ("longest", "recompute"):
            control = group[policy]
            diffs = [a - b for a, b in zip(control["samples_ms"], dynamic["samples_ms"])]
            wins = sum(d > 0 for d in diffs)
            speedup = control["median_ms"] / dynamic["median_ms"]
            verdict = "五轮均更快" if wins == REPEATS else "五轮均未更快" if wins == 0 else "各轮有波动"
            dynamic[policy + "_comparison"] = dict(speedup=speedup, wins=wins, verdict=verdict,
                                                   paired_saving_ms=diffs, median_saving_ms=statistics.median(diffs))
            dynamic["reason"] = (dynamic.get("reason", "") + f" vs {policy} {speedup:.3f}x {wins}/{REPEATS} 胜").strip()
            print(scenario, "动态 vs", policy, "加速比 %.3fx，配对节省中位数 %.3f ms，%d/%d 胜" %
                  (speedup, statistics.median(diffs), wins, REPEATS), verdict)


def recover(source, out):
    """/** 从汇总异常前已保存的样本重建报告，保留原始失败记录，不调用编译器、模型或 GPU。
     * @param source 原始专项运行目录，只读。
     * @param out 本次恢复的独立目录。
     * @return 两组各三种策略均有五次有效记录时返回零，否则返回非零。
     */"""
    original = json.loads((source / "summary.json").read_text())
    rows, meta = original["cases"], original["metadata"]
    error = meta.get("error", "")
    require(error.rstrip().endswith("KeyError: 'reload_bytes'") and "in conclude" in error,
            "原报告并非零回载汇总异常，保留原失败状态")
    meta.update(source_run=str(source), source_exit_code=(source / "exit_code").read_text().strip(),
                source_error=meta.pop("error"), recovery_git=os.getenv("KV_BENEFIT_REV"),
                recovery_command=shlex.join([sys.executable, *sys.argv]), execution_complete=False)
    expected = {(s, p) for s in SCENARIOS for p in POLICIES}
    try:
        require(len(rows) == len(expected) == meta["expected_case_count"] and
                {(r["scenario"], r["policy"]) for r in rows} == expected, "用例不完整或重复")
        for row in rows:
            scenario, policy = row["scenario"], row["policy"]
            name = f"{scenario}_{policy}"
            require(row["case"] == name and row["concurrent_tokens"] == SCENARIOS[scenario],
                    f"{name} 配置不匹配")
            row["status"] = "FAIL"
            for i, sample in enumerate(row["samples"], 1):
                key = f"{name}_{i}"
                require(sample["directory"] == key, f"{key} 样本位置不匹配")
                if sample["status"] != "PASS":
                    continue
                checks = sample["comparisons"]
                names = {"primary", "companion"} if SCENARIOS[scenario] else {"primary"}
                require(set(checks) == names and all(c["status"] == "PASS" and c["accepted_by"] in
                        ("exact", "top5", "top5_near_tie") for c in checks.values()), f"{key} 输出未通过")
                require(sample["backend"] == sample["prefix"]["attention_backend"] and
                        math.isfinite(sample["ttft_ms"]) and sample["ttft_ms"] > 0, f"{key} 计时或后端异常")
        conclude(rows)
        meta["execution_complete"] = all(len(r["samples"]) == REPEATS for r in rows)
    except Exception:
        meta["error"] = traceback.format_exc()
        print(meta["error"], file=sys.stderr)
    status = save_report(out, rows, meta)
    print("恢复汇总", sum(row["status"] == "PASS" for row in rows), "/6", status)
    return int(status != "PASS")


def main():
    """/** 同一命令完成六个用例，独立失败保留证据，失败或缺测一律非零退出。 */"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--recover", type=Path, help="只重建既有零回载汇总异常的报告")
    parser.add_argument("--build", type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--architecture")
    args = parser.parse_args()
    out = args.output = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    require(not any((out / name).exists() for name in ("worker", "benefit.o", "summary.json", "reference")),
            "fresh run directory required")
    if args.recover:
        return recover(args.recover.resolve(), out)
    if not (args.build and args.model and args.architecture):
        parser.error("measurement requires --build, --model and --architecture")
    args.build, args.model = args.build.resolve(), args.model.resolve()
    queries = list(prompts())
    meta = dict(report_title="动态回载首 Token 收益专项", expected_case_count=6,
                report_description="PASS 仅表示实测路径和输出通过。首 Token 加速比为同场景最长回载中位数除以当前中位数。"
                "部分回载使用独立测试调度，包含伴随 Prefill。吞吐仅计算每次目标首 Token，未覆盖连续解码。",
                git=capture(["git", "rev-parse", "HEAD"]), test_git=os.getenv("KV_BENEFIT_REV"),
                command=shlex.join([sys.executable, *sys.argv]), launcher=str(out / "command.sh"),
                gpu=capture(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"]),
                cuda=capture(["nvcc", "--version"]), architecture=args.architecture,
                warmup=len(queries)-1, companion_warmup="partial 1, recompute 0", iterations=1, repeats=REPEATS, seed=0,
                session="TP1 Eager, FP16, one target token, new worker per repeat", page_size=PAGE,
                timing="请求提交前至首 Token 回调，含伴随计算，不含请求结束和证据写盘")
    rows = [dict(case=f"{scenario}_{policy}", scenario=scenario, policy=policy, samples=[],
                 status="FAIL", backend="TP1 Eager", dtype="FP16", cuda_graph=False, model=str(args.model),
                 configuration_scope="独立调度实验" if count else "串行", concurrent_tokens=count,
                 prompt_length=LENGTH, output_tokens=1, repeats=REPEATS)
            for scenario, count in SCENARIOS.items() for policy in POLICIES]
    try:
        print("========== 构建独立测试 worker ==========")
        worker = build_worker(args.build, out)
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(str(args.model), local_files_only=True, trust_remote_code=False)
        args.config = hicache.startup_config(SimpleNamespace(enable_hierarchical_cache=True, enable_metrics=True))
        model = json.loads((args.model / "config.json").read_text())
        head_dim = model.get("head_dim") or model["hidden_size"] // model["num_attention_heads"]
        stride = 2 * 2 * model["num_hidden_layers"] * model["num_key_value_heads"] * head_dim
        (out / "prompts.json").write_text(json.dumps(queries))
        print("========== 原版无缓存输出对照 ==========")
        ref = reference(args, tokenizer, queries[-1])
        for repeat in range(REPEATS):
            for scenario in SCENARIOS:
                group = [row for row in rows if row["scenario"] == scenario]
                shift = repeat % len(group)
                for row in group[shift:] + group[:shift]:
                    n = repeat + 1
                    print(f"[{n}/{REPEATS}]", row["case"], "预热与测量")
                    sample = dict(directory=f"{row['case']}_{n}", status="FAIL", bytes_per_token=stride)
                    row["samples"].append(sample)
                    try:
                        run_trial(args, worker, tokenizer, queries, ref, row, sample)
                        print(sample["decision"], "实际复用", sample["planned"], "/", PREFIX,
                              "TTFT %.3f ms 伴随计算 %.3f ms" % (sample["ttft_ms"], sample["companion_ms"]))
                        sample["status"] = "PASS"
                    except Exception as exc:
                        sample["error"] = traceback.format_exc()
                        row["reason"] = str(exc)
                        print(sample["directory"], sample["error"], file=sys.stderr)
                    save_report(out, rows, dict(meta, execution_complete=False))
        conclude(rows)
    except Exception:
        meta["error"] = traceback.format_exc()
        print(meta["error"], file=sys.stderr)
        save_report(out, rows, dict(meta, execution_complete=False))
        return 1
    status = save_report(out, rows, meta)
    print("路径和输出", sum(row["status"] == "PASS" for row in rows), "/6", status)
    return int(status != "PASS")


if __name__ == "__main__":
    sys.exit(main())

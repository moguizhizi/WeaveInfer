#!/usr/bin/env python3
"""KV-20H 普通进程 DP，在正式模型工厂验证副本隔离、TP 共同回载和整机预算。"""

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import shlex
import sys
import traceback

from run_hicache_e2e import capture, compare_generation_top5, generate, hicache, save_report
from weaveinfer.tp_graph import validate_allreduce
from weaveinfer.util import make_normal_llm_model, make_normal_parser

if os.environ.get("KV_DP_REV"):
    from v100_nccl import NCCL_SHA256, verify_process
else:
    from weaveinfer.v100_nccl import NCCL_SHA256, verify_process


PAGE, POOL, PREFIX, OUTPUT = 128, 768, 512, 8
# 串行轮询保证请求归属。每对字符依次交给 DP0、DP1，最后一对在整池清理后执行。
STEPS = (("cold", "AB"), ("gpu", "AB"), ("evict1", "CC"), ("evict2", "DD"),
         ("cross", "BA"), ("cpu", "AB"), ("cleared", "AB"))
KEYS = ("matched_tokens", "reused_tokens", "reload_bytes", "offload_bytes", "used_bytes", "capacity_bytes")


def require(ok, reason):
    """/** 检查失败时保留具体阶段，禁止以 Python 优化选项跳过验收。 */"""
    if not ok:
        raise RuntimeError(reason)


def matrix():
    """/** 同一 TP 和执行模式共用独立的无缓存基线，额外两组只改变主机预算占比。 */"""
    for tp in (1, 2):
        for graph in (False, True):
            name = f"tp{tp}_{'graph' if graph else 'eager'}"
            yield "reference_" + name, tp, graph, None
            yield "dp2_" + name, tp, graph, "default"
            if tp == 2 and not graph:
                for fraction in ("0.5", "1"):
                    yield f"dp2_{name}_fraction{fraction}", tp, graph, fraction


def flags(args, row):
    """/** 仅设置正式参数。基准使用同一 TP、执行模式、页长和模型，关闭两级缓存。 */"""
    options = [str(args.model), "--tp-backend", "process", "--tp", str(row["tp"]),
               "--tp-binary", str(args.build / "weaveinfer_tp_generate"),
               "--tp-worker", str(args.build / "weaveinfer_tp_worker"),
               "--tp-output", str(args.output / row["case"]), "--page_size", str(PAGE), "--tokens", str(POOL)]
    if row["cuda_graph"]:
        options.append("--cuda-graph")
    if row["dp"] == 2:
        options += ["--dp", "2", "--dp-routing", "round_robin", "--prefix-cache", "true",
                    "--enable-hicache", "--enable-metrics"]
        if row["fraction"] != "default":
            options += ["--hicache-host-memory-fraction", row["fraction"]]
    return options


def request(key):
    """/** 不同前缀从首 Token 区分。保留末 Token 重算，固定贪心输出并记录每步候选。 */"""
    return dict(token_ids=[8 + "ABCD".index(key)] * PREFIX + [3], max_new_tokens=OUTPUT,
                top_k=0, top_p=1.0, temperature=0.0, eos_token_ids=[], seed=0, trace_top5=True)


def budget(replicas, row):
    """/** 核对各副本传递的同一份主机快照。独立用整数算出每进程可用上限，避免浮点舍入。 */"""
    configs = [json.loads(r.session.environment[hicache.WORKER_CONFIG]) for r in replicas]
    row["startup"] = configs
    config = configs[0]
    workers = row["dp"] * row["tp"]
    num, den = {"default": (4, 5), "0.5": (1, 2), "1": (1, 1)}[row["fraction"]]
    require(all(c == config for c in configs) and config["local_processes"] == workers and
            config["hicache_host_memory_fraction"] == num / den and config["enable_hierarchical_cache"] and
            config["enable_metrics"] and "reload_experiment" not in config, f"启动预算或回载策略异常 {configs}")
    total = max(0, int(config["available_bytes"]) - (10 << 30)) * num // den
    require(total >= workers, "扣除 10 GiB 后没有可用的 CPU 缓存预算")
    row.update(instance_budget_bytes=total, rank_budget_bytes=total // workers)
    print("主机预算", total, "每 Rank", total // workers, "字节")


def snapshot(model, row, stage, *, empty=False):
    """/** 逐 Rank 读取 worker 在请求结束时发布的指标，对照实际服务汇总并保存原始计数。 */"""
    ranks = []
    event = dict(stage=stage, ranks=ranks)
    row["snapshots"].append(event)
    for dp, replica in enumerate(model.replicas):
        part = []
        ranks.append(part)
        for rank in range(row["tp"]):
            path = replica.session.output / f"hicache-{rank}.txt"
            values = {k: int(v) for k, v in (line.split() for line in path.read_text().splitlines())}
            part.append(values)
            tag = f"{stage} DP{dp} Rank{rank}"
            require(values["capacity_bytes"] == row["rank_budget_bytes"] and
                    0 <= values["used_bytes"] <= values["capacity_bytes"], f"{tag} 预算异常 {values}")
            require((values["used_bytes"] > 0) == (values["objects"] > 0), f"{tag} 对象数和占用不符")
            require(not any(values.get(k) for k in ("offload_failures", "reload_failures", "skipped_no_space")),
                    f"{tag} 写入或回载异常 {values}")
            if empty:
                require(values["objects"] == values["used_bytes"] == 0, f"{tag} CPU 未清空 {values}")

    totals = event["totals"] = model.hierarchical_cache_stats()
    for key in KEYS:
        physical = not key.endswith("_tokens")
        expected = sum(c.get(key, 0) for part in ranks for c in (part if physical else part[:1]))
        require(totals.get(key, 0) == expected, f"{stage} 汇总 {key} 预期 {expected} 实际 {totals.get(key)}")
    require(totals["used_bytes"] <= totals["capacity_bytes"] <= row["instance_budget_bytes"],
            f"{stage} 本机合计超过预算")
    row["peak_used_bytes"] = max(row.get("peak_used_bytes", 0), totals["used_bytes"])
    return ranks


def clear(model, row, stage):
    """/** 经 DP 入口清理所有副本，检查 GPU 索引、活动引用以及 CPU 槽位均已释放。 */"""
    results = model.clear_prefix_cache()
    require(len(results) == row["dp"], f"{stage} 缺少清理响应")
    for result in results:
        for state in result["graph"]:
            prefix = state["prefix_cache"]
            require(not any(prefix[k] for k in ("entries", "active_pages", "cached_pages", "device_bytes")),
                    f"{stage} GPU 未清空")
    return snapshot(model, row, stage, empty=True)


def run_request(model, row, key, dp, stage, log, reference=None):
    """/** 按真实调度路径生成并保存原始输出。基准只核对证据完整性，不计入独立比对次数。 */"""
    evidence = dict(stage=stage, dp=dp, prompt=key)
    row["current"] = f"{stage} DP{dp} {key}"
    try:
        out, *_ = generate(model, request(key), model.hf_tokenizer)
        evidence["result"] = out
        require(out["execution"] == row["execution"], "执行模式错误")
        if reference is None:
            require(not any(s["prefix_cache"]["enabled"] for s in out["graph"]), "基准开启了前缀缓存")
            compare_generation_top5(out, out)
        else:
            require(out["dp_rank"] == dp and out["dp_routing"]["policy"] == "round_robin", "副本路由错误")
            check = evidence["comparison"] = compare_generation_top5(out, reference)
            row["warning_count"] += check["warning_count"]
            require(check["status"] == "PASS", f"生成差异 {check}")
            row["acceptance"][check["accepted_by"]] += 1
        calls = validate_allreduce(out["graph"], row["tp"], False)[0]["nccl_calls"]
        require(calls > row["calls"][dp], "NCCL 调用未增长")
        row["calls"][dp] = calls
        row["requests"] += 1
        return out
    finally:
        log.write(json.dumps(evidence, ensure_ascii=False) + "\n")
        log.flush()


def check_hit(out, stage, dp, before, after, shard_bytes):
    """/** 分开核对 GPU 命中、跨副本冷查和 CPU 回载。逐分片检查实际回载量与共同恢复位置。 */"""
    require(before[1 - dp] == after[1 - dp], "空闲副本的已发布指标发生变化")
    if stage == "cross":
        require(all(c.get("offload_bytes", 0) >= shard_bytes and c["used_bytes"] >= shard_bytes
                    for c in before[1 - dp]), "另一副本缺少已备份的前缀")
    expected = PREFIX if stage in ("gpu", "cpu") else 0
    cpu = PREFIX if stage == "cpu" else 0
    for rank, state in enumerate(out["graph"]):
        p = state["prefix_cache"]
        tag = f"{stage} DP{dp} Rank{rank}"
        require(p["enabled"] and p["page_len"] == PAGE and p["max_pages"] == POOL // PAGE and
                p["active_pages"] == 0 and p["last_reused_tokens"] == expected and
                p["last_computed_tokens"] == PREFIX + 1 - expected,
                f"{tag} 预期复用 {expected} 实际 {p['last_reused_tokens']}，活动页 {p['active_pages']}")
        prev, cur = before[dp][rank], after[dp][rank]
        require(cur["used_bytes"] >= shard_bytes, f"{tag} 未观测到本地 CPU 缓存占用")
        delta = {k: cur.get(k, 0) - prev.get(k, 0) for k in ("matched_tokens", "reused_tokens", "reload_bytes")}
        require(delta == dict(matched_tokens=cpu, reused_tokens=cpu, reload_bytes=shard_bytes if cpu else 0),
                f"{tag} 预期 CPU 复用 {cpu} 实际 {delta}")
        if cpu:
            require(p["evictions"] > 0 and cur.get("offload_bytes", 0) >= shard_bytes,
                    f"{tag} 缺少 GPU 淘汰或 CPU 备份证据")


def run_case(args, row, reference, log):
    """/** 每个配置启动独立进程池，基准和副本按相同 TP 与 Graph 模式配对，退出时核对进程回收。 */"""
    options = row["options"] = flags(args, row)
    refs = {}
    if row["dp"] == 2:
        require(reference is not None, "本配置无有效基准")
    with make_normal_llm_model(make_normal_parser("HiCache DP").parse_args(options)) as model:
        replicas = model.replicas if row["dp"] == 2 else [model]
        tp = row["tp"]
        row["workers"] = model.ready["workers"]
        row["native_logs"] = str(model.output)
        devices = [list(range(i * tp, (i + 1) * tp)) for i in range(row["dp"])]
        require([r.session.devices for r in replicas] == devices, "副本设备分配错误")
        require(len(row["workers"]) == row["dp"] * tp, "缺少 worker 记录")
        row["libraries"] = [verify_process(w["pid"], w["nccl_version"]) for w in row["workers"]]
        print("Rank", len(row["workers"]), "NCCL 2.29.7 cu12 已校验")
        if row["dp"] == 1:
            for key in "ABCD":
                refs[key] = run_request(model, row, key, 0, "reference", log)
        else:
            budget(replicas, row)
            config = model.config
            head = config.get("head_dim") or config["hidden_size"] // config["num_attention_heads"]
            require(config["num_key_value_heads"] % tp == 0, "需要等长 KV 分片")
            # FP16 每个元素 2 字节，每层各有 K 和 V，每个 Rank 持有本地 KV 头。
            shard_bytes = 4 * PREFIX * head * config["num_hidden_layers"] * (config["num_key_value_heads"] // tp)
            before = clear(model, row, "start")
            for stage, pair in STEPS:
                if stage == "cleared":
                    before = clear(model, row, "clear")
                for dp, key in enumerate(pair):
                    out = run_request(model, row, key, dp, stage, log, reference[key])
                    after = snapshot(model, row, row["current"])
                    check_hit(out, stage, dp, before, after, shard_bytes)
                    before = after
                print(stage, pair, "两个副本通过")
            clear(model, row, "end")
            totals = row["snapshots"][-1]["totals"]
            row.update({k: totals.get(k, 0) for k in KEYS})
            require(row["reused_tokens"] == 2 * PREFIX and row["reload_bytes"] == 2 * tp * shard_bytes,
                    "累计复用或物理回载量异常")
            row["accepted_by"] = json.dumps(row["acceptance"])
            row["detail_report"] = f'主机合计上限 {row["capacity_bytes"]} 字节，副本各回载 {PREFIX} Token'
    row["workers_reaped"] = all(r.session.process_group_reaped for r in replicas)
    require(row["workers_reaped"], "原生进程未回收")
    return refs


def main():
    """/** 逐项保存四种报告。基准失败、执行异常或证据不全均返回非零。 */"""
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("build", "model", "output"):
        parser.add_argument("--" + arg, type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / "summary.json").exists():
        parser.error("须使用新结果目录")
    plans = list(matrix())
    meta = dict(report_title="KV-20H DP 副本隔离与预算", expected_case_count=len(plans),
                report_description="同 TP、同执行模式的无缓存基准。分片指标及三级判定见原始证据。",
                command=shlex.join([sys.executable, *sys.argv]), git=capture(["git", "rev-parse", "HEAD"]),
                test_revision=os.environ.get("KV_DP_REV"), architecture="sm_70",
                gpu=capture(["nvidia-smi", "--query-gpu=name,uuid,driver_version", "--format=csv,noheader"]),
                cuda=capture([str(Path(os.environ["CUDA_HOME"]) / "bin/nvcc"), "--version"]),
                warmup=0, iterations=1, repeats=1, seed=0, page_tokens=PAGE, pool_tokens=POOL)
    os.environ["WEAVEINFER_V100_NCCL_CHECK"] = "1"
    if os.environ.get("KV_DP_LIB"):
        try:
            lib = Path(os.environ["KV_DP_LIB"]).resolve()
            digest = hashlib.sha256()
            with lib.open("rb") as f:
                for block in iter(lambda: f.read(8 << 20), b""):
                    digest.update(block)
            require(digest.hexdigest() == NCCL_SHA256, "预加载 NCCL SHA256 错误")
            os.environ["LD_PRELOAD"] = str(lib)
            meta.update(nccl_library=str(lib), nccl_sha256=digest.hexdigest())
        except Exception:
            save_report(args.output, [], dict(meta, startup_error=traceback.format_exc()))
            raise

    refs, rows = {}, []
    for name, tp, graph, fraction in plans:
        dp = 2 if fraction else 1
        mode = "decode_cuda_graph" if graph else "eager"
        row = dict(case=name, backend=f"process DP{dp} TP{tp} {mode}", dp=dp, tp=tp, fraction=fraction,
                   model=str(args.model), cuda_graph=graph, execution=mode, status="FAIL", requests=0,
                   prompt_length=PREFIX + 1, output_tokens=OUTPUT, calls=[0] * dp, warning_count=0,
                   snapshots=[], acceptance=Counter(), evidence=f"{name}.jsonl")
        rows.append(row)
        print(f"========== {len(rows)}/{len(plans)} {name} ==========")
        try:
            with (args.output / row["evidence"]).open("x") as log:
                result = run_case(args, row, refs.get((tp, graph)), log)
            if dp == 1:
                refs[tp, graph] = result
            row["status"] = "PASS"
            print(name, "PASS", row["requests"], "请求", dict(row["acceptance"]),
                  "CPU 复用", row.get("reused_tokens", 0), "峰值占用", row.get("peak_used_bytes", 0),
                  "预算", row.get("capacity_bytes", 0), "字节")
        except Exception:
            row["reason"] = f'{row.get("current", "启动")} {traceback.format_exc()}'
            print(name, "FAIL", row["reason"], file=sys.stderr)
        status = save_report(args.output, rows, meta)
    print("KV-20H DT-03/04", sum(r["status"] == "PASS" for r in rows), "/", len(plans), status)
    return int(status != "PASS")


if __name__ == "__main__":
    sys.exit(main())

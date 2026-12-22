#!/usr/bin/env python3
"""第二批 Dense TP2 功能验证。128 个输入 Token 后分别采样 128、129 次，检查纯 Decode 页。"""

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import shlex
import sys
import traceback

from run_hicache_batch import (compare_generation_top5, generate, hicache, make_normal_llm_model,
                               make_normal_parser, request, require, stats, validate_allreduce, verify_process)
from run_process_tp import capture, save_report


def plans():
    """/** 每种执行模式和生成长度独立取基准，同一基准内固定所有请求的输入。 */"""
    for graph in (False, True):
        for length, profiles in ((128, ("ref", "hot_all")), (129, ("ref", "hot_all", "cold_all",
                "cold_prompt", "cold_default", "hot_changed_all", "cold_changed_all"))):
            for profile in profiles:
                name = f"{'graph' if graph else 'eager'}_decode{length}_{profile}"
                yield name, graph, length, profile


def replay(args, row, reference):
    """/** 通过正式进程模型生成并复访。逐 Rank 核对共同恢复位置、物理字节、传输来源和生成结果。 */"""
    profile = row["profile"]
    enabled = profile != "ref"
    hot = profile.startswith("hot")
    changed = "_changed_" in profile
    scope = "all" if profile.endswith("_all") else "prompt"
    mode = row["backend"]
    opts = [str(args.model), "--tp-backend", "process", "--tp", "2", "--page_size", "128", "--tokens", "768",
            "--tp-binary", str(args.build / "weaveinfer_tp_generate"),
            "--tp-worker", str(args.build / "weaveinfer_tp_worker"),
            "--tp-output", str(args.output / row["case"]), "--enable-metrics"]
    if row["cuda_graph"]:
        opts.append("--cuda-graph")
    if enabled:
        opts.append("--enable-hicache")
        if profile != "cold_default":
            opts.extend(["--hicache-write-scope", scope])
    row.update(options=opts, steps=[], warning_count=0, accepted_by=Counter(), model=str(args.model),
               dtype="FP16", prompt_length=128, requests=0, generated_tokens=0)
    records = {}
    seed = [8] * 128
    if not enabled:
        stages = ["seed", "hot", "evict1", "evict2", "cold"]
        if row["output_tokens"] == 129:
            stages.append("changed")
    else:
        stages = (["seed"] if hot else ["seed", "evict1", "evict2"])
        stages.append("changed" if changed else ("hot" if hot else "cold"))
    with make_normal_llm_model(make_normal_parser("纯 Decode 页").parse_args(opts)) as model:
        workers = row["workers"] = model.ready["workers"]
        require(len(workers) == 2 and list(model.session.devices) == [0, 1], "TP2 设备不符")
        row["libraries"] = [verify_process(w["pid"], w["nccl_version"]) for w in workers]
        startup = row["startup"] = json.loads(model.session.environment[hicache.WORKER_CONFIG])
        require(startup["enable_hierarchical_cache"] == enabled and startup["hicache_write_scope"] == scope,
                "启动快照与输入不一致")
        cfg = model.config
        width = cfg.get("head_dim") or cfg["hidden_size"] // cfg["num_attention_heads"]
        require(cfg["num_key_value_heads"] % 2 == 0, "分片不等长")
        shard = 128 * 4 * width * cfg["num_hidden_layers"] * (cfg["num_key_value_heads"] // 2)
        prior = [Counter(), Counter()]
        calls = 0
        for stage in stages:
            if enabled:
                req = reference[stage]["request"]
            else:
                ids = {"seed": seed, "evict1": [10]*640+[3], "evict2": [11]*512+[3]}.get(stage)
                if ids is None:
                    answer = records["seed"]["output"]["token_ids"]
                    if stage == "changed":
                        ids = seed + answer + [3]
                        ids[191] = 9 if ids[191] != 9 else 10
                    else:
                        ids = seed + answer[:128] + [3]
                req = dict(request("A"), token_ids=ids, max_new_tokens=row["output_tokens"] if stage == "seed" else 8)
            step = dict(stage=stage, request=req)
            row["steps"].append(step)
            result = step["output"] = generate(model, req, model.hf_tokenizer)[0]
            row["requests"] += 1
            row["generated_tokens"] += len(result["token_ids"])
            require(len(result["token_ids"]) == req["max_new_tokens"] and result["execution"] == mode and
                    len(result["graph"]) == 2, f"{stage} 输出长度或模式不符")
            nc = validate_allreduce(result["graph"], 2, False)[0]["nccl_calls"]
            require(nc > calls, "未使用 NCCL")
            calls = nc
            current = step["stats"] = stats(model.session.output)
            if not enabled:
                require(not any(p["prefix_cache"]["enabled"] for p in result["graph"]) and
                        all(s["capacity_bytes"] == s["used_bytes"] == 0 for s in current), "基准意外命中缓存")
                require(compare_generation_top5(result, result)["status"] == "PASS", "基准证据缺失")
                records[stage] = step
                continue

            comp = step["comparison"] = compare_generation_top5(result, reference[stage]["output"])
            row["warning_count"] += comp["warning_count"]
            require(comp["status"] == "PASS", f"{stage} 生成差异")
            row["accepted_by"][comp["accepted_by"]] += 1
            # 候选级接受允许输出不同。前缀身份以实际写入的 Token 为准。
            if stage == "seed":
                computed = seed + result["token_ids"][:-1]
                pages = (len(computed) if scope == "all" else len(seed)) // 128
            if stage in ("hot", "cold"):
                require(computed[:256] == req["token_ids"][:len(computed)], "实际生成前缀与复访输入不同，无法判定页复用")
            gpu = len(computed)//128*128 if stage == "hot" else 0
            cpu = pages*128 if stage == "cold" else 0
            if stage == "changed":
                diff = [i for i, (a, b) in enumerate(zip(computed, req["token_ids"])) if a != b]
                require(diff == [191], f"修改历史后实际差异位置异常 {diff}")
                step["first_changed_token_index"] = diff[0]
                gpu, cpu = (128, 0) if hot else (0, 128)
            for rank, state in enumerate(result["graph"]):
                p = state["prefix_cache"]
                a, b = prior[rank], current[rank]
                require(p["enabled"] and p["active_pages"] == 0 and p["page_len"] == 128 and p["max_pages"] == 6,
                        f"{stage} Rank{rank} 页池异常")
                require((p["last_reused_tokens"], p["last_computed_tokens"]) ==
                        (gpu+cpu, len(req["token_ids"])-gpu-cpu), f"{stage} Rank{rank} 预期复用 {gpu+cpu}，实际 {p}")
                require(b["capacity_bytes"] > 0 and 0 < b["used_bytes"] <= b["capacity_bytes"] and
                        not any(b[k] for k in ("offload_failures", "reload_failures", "skipped_no_space")), "CPU 缓存异常")
                if stage == "seed":
                    require(b["objects"] == pages and b["offload_bytes"] == pages*shard,
                            f"Rank{rank} 写入应为 {pages} 页，实际 {b}")
                delta = tuple(b[k]-a[k] for k in ("matched_tokens", "reused_tokens", "reload_bytes"))
                require(delta == (cpu, cpu, cpu//128*shard), f"{stage} Rank{rank} CPU 回载异常 {delta}")
                if cpu:
                    require(p["evictions"] > 0, "未观察到 GPU 淘汰")
            prior = current
            if stage in ("hot", "cold", "changed"):
                row.update(reused_tokens=gpu+cpu, reload_bytes=cpu//128*shard*2, cache_state="hot" if hot else "cold")
                print("  已计算", len(computed), "备份页数", pages, "GPU/CPU 复用", gpu, cpu, flush=True)
        if enabled:
            cleared = model.clear_prefix_cache()
            require(len(cleared["graph"]) == 2 and all(not s["prefix_cache"][k] for s in cleared["graph"]
                    for k in ("entries", "cached_pages", "active_pages", "device_bytes")), "GPU 清理失败")
            require(all(s.get("objects") == s.get("used_bytes") == 0 for s in stats(model.session.output)),
                    "CPU 清理失败")
    row["workers_reaped"] = model.session.process_group_reaped
    require(row["workers_reaped"], "进程未回收")
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("output", "model", "build"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--only", nargs="+", help="按名称补跑，自动加入相同模式和长度的基准")
    args = parser.parse_args()
    cases = list(plans())
    if args.only:
        require(set(args.only) <= {c[0] for c in cases}, "未知用例")
        groups = {c[1:3] for c in cases if c[0] in args.only}
        cases = [c for c in cases if c[0] in args.only or c[1:3] in groups and c[3] == "ref"]
    require(0 < len(cases) <= 50 and not (args.output/"summary.json").exists(), "用例数或输出目录异常")
    meta = dict(report_title="第二批 TP2 纯 Decode 页", architecture="sm_70", warmup=0, iterations=1,
                repeats=1, command=shlex.join([sys.executable, *sys.argv]), expected_case_count=len(cases),
                gpu=capture(["nvidia-smi", "--query-gpu=name,uuid,driver_version", "--format=csv,noheader"]),
                cuda=capture([os.environ["CUDA_HOME"]+"/bin/nvcc", "--version"]),
                git=capture(["git","rev-parse","HEAD"]), seed=0)
    rows, refs = [], {}
    save_report(args.output, rows, meta)
    for name, graph, length, profile in cases:
        row = dict(case=name, status="FAIL", profile=profile, cuda_graph=graph, output_tokens=length,
                   backend="decode_cuda_graph" if graph else "eager")
        rows.append(row)
        print(f"[{len(rows)}/{len(cases)}] {name}", flush=True)
        if profile != "ref" and (graph, length) not in refs:
            row.update(status="SKIP", reason="缺少同模式同长度基准")
        else:
            try:
                records = replay(args, row, refs.get((graph,length)))
                if profile == "ref":
                    refs[graph,length] = records
                row["status"] = "PASS"
            except Exception:
                row["reason"] = traceback.format_exc()
                print(name, row["reason"], file=sys.stderr)
        (args.output/(name+".json")).write_text(json.dumps(row, ensure_ascii=False, indent=2))
        status = save_report(args.output, rows, meta)
        print(name, row["status"], row.get("accepted_by", ""), flush=True)
    print("纯 Decode 页", Counter(r["status"] for r in rows), status)
    return int(status != "PASS")


if __name__ == "__main__":
    sys.exit(main())

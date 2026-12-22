#!/usr/bin/env python3
"""第一批分层缓存功能检查。构建和用例均在已加锁的独立结果目录内记录。"""

import argparse
from collections import Counter
import ctypes
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import traceback

from run_process_tp import capture, parse_report, save_report
from run_hicache_dp import (generate, compare_generation_top5, make_normal_llm_model, make_normal_parser,
                            hicache, request, require, validate_allreduce, verify_process, NCCL_SHA256)
from run_hicache_cancel import stats

# 展开后共 50 个独立用例。覆盖编号指向每条用例的检查范围，项目验收另核。
QUEUE = {
    "evict": {
        "lru": "12", "arc_promote": "12 12A", "arc_ghost": "12B 12C",
        "arc_atomic": "12C", "arc_suffix": "12D", "arc_retry": "12B",
    },
    "directory": {
        "identity": "16", "dedup": "16 16A", "invalidate": "16B",
        "write_submit": "16B", "write_done": "16B",
    },
    "dispatch": {
        "queue_full": "15B", "promotion": "15A 15D", "write_items": "15 15C",
        "write_bytes": "15 15C", "write_both": "15 15C",
    },
    "read": {
        "read_full": "18", "read_bytes": "18B", "cancel_split": "19C",
        "cancel_before": "19C", "shared": "18A 19C", "private": "18A",
        "shared_retry": "19A", "shared_failure": "19B", "pending": "19F",
    },
}
PAGES = {
    "kernel_one": "07 07A 11", "kernel_scatter": "07 07A 11", "auto8": "07 11",
    "direct_repeat": "08 11 18C1 19", "prompt": "10", "reserve": "17 17B 19E",
    "cancel": "19C", "stale": "17B 19C", "retry": "19 19A", "abort": "19B",
    "prefetch": "19F", "hole": "17",
}
POLICIES = {"main": "write_through", "alias": "write_through_selective", "back": "write_back"}
BUILDS = {
    "queue": ("weaveinfer_hicache_queue_check",),
    "pages": ("weaveinfer_hicache_pages_check",),
    "model": ("weaveinfer_tp_worker", "weaveinfer_tp_generate"),
    "thread": ("weaveinfer_tools",),
}


def matrix():
    """/** 每个模式有独立的无缓存基准。线程库单独构建，避免影响其他组。 */"""
    for suite, tests in QUEUE.items():
        for name, scope in tests.items():
            yield "queue", name, scope, dict(suite=suite)
    for name, scope in PAGES.items():
        yield "pages", name, scope, {}
    for graph in (False, True):
        mode = "graph" if graph else "eager"
        for profile in ("reference", "main", "dp") + (() if graph else ("alias", "back")):
            scope = {"reference": "03", "dp": "03 13B"}.get(profile, "03 05 10 13A")
            yield "model", f"{mode}_{profile}", scope, dict(profile=profile, cuda_graph=graph)
    for profile in ("off", "main", "alias", "back", "reject"):
        yield "thread", f"thread_{profile}", "20A 03 05 08", dict(profile=profile)


def switches(profile):
    opts = ["--enable-metrics"]
    if profile not in ("off", "reference"):
        opts += ["--enable-hicache" if profile in ("dp", "alias") else "--enable-hierarchical-cache",
                 "--hicache-write-policy", POLICIES.get(profile, "write_through"), "--hicache-write-scope", "all"]
    return opts


def thread_check(args):
    """/** 单独进程加载线程共享库，以正式解析器构造启动快照，检查原生模型预算和非法模式拒绝。 */"""
    lib = ctypes.CDLL(str(args.build / "tools/weaveinfer/libweaveinfer_tools.so"))
    create = lib.create_empty_llm_model
    create.argtypes, create.restype = [ctypes.c_char_p], ctypes.c_int
    configure = lib.configure_hierarchical_cache
    configure.argtypes, configure.restype = [ctypes.c_int, ctypes.c_char_p], ctypes.c_char_p
    read = lib.hierarchical_cache_stats
    read.argtypes, read.restype = [ctypes.c_int], ctypes.c_char_p
    profile = args.thread
    opts = [str(args.model), "--tp-backend", "thread", *switches(profile)]
    config = hicache.startup_config(make_normal_parser("KV").parse_args(opts))
    handle = create(b"qwen3")
    require(handle >= 0, "无法创建线程模型")
    if profile == "reject":
        config["hicache_host_memory_mode"] = "buffer_only"
    error = configure(handle, json.dumps(config).encode())
    counters = {k: int(v) for k, v in json.loads(read(handle)).items()}
    if profile == "reject":
        require(error and b"hicache_host_memory_mode" in error and not counters, "原生拒绝路径错误")
    else:
        enabled = profile != "off"
        require(not error and config["enable_hierarchical_cache"] == enabled and
                config["hicache_write_policy"] == POLICIES.get(profile, "write_through"), str(error))
        expected = max(0, int(config.get("available_bytes", 0)) - (10 << 30)) * 4 // 5
        require(counters["capacity_bytes"] == expected and (expected > 0) == enabled and
                counters["objects"] == counters["used_bytes"] == 0, f"线程预算错误 {counters}")
    print(json.dumps(dict(profile=profile, startup=config, stats=counters, options=opts,
                          error=error.decode() if error else None, status="PASS")))


def native_case(args, row):
    """/** 原生进程独立运行并保留两路日志，异常或证据不全都判失败。 */"""
    group, name = row["group"], row["case"]
    if group == "thread":
        cmd = [sys.executable, "-u", "-B", __file__, *sys.argv[1:], "--thread", row["profile"]]
    else:
        cmd = [str(args.build / BUILDS[group][0])]
        if group == "queue":
            cmd.append(row["suite"])
        cmd.append(name)
    row["command"] = shlex.join(cmd)
    stdout, stderr = (args.output / f"{name}.{s}" for s in ("stdout", "stderr"))
    with stdout.open("x") as out, stderr.open("x") as err:
        result = subprocess.run(cmd, stdout=out, stderr=err, timeout=120)
    row["exit_code"] = result.returncode
    text = stdout.read_text()
    if group == "pages" and "verified_bytes" in text:
        data = parse_report(text)
        require(data.pop("case") == name, "页用例不匹配")
        row.update(data)
        row["backend"] = " ".join(dict.fromkeys(data["paths"]))
        row["numeric_status"] = "WARNING" if data["failed_elements"] else "PASS"
    if group == "queue":
        lines = text.splitlines()
        if len(lines) >= 3 and lines[-3].startswith("bytes "):
            checked, maximum, total, bad = map(int, lines[-3].split()[1:])
            row.update(verified_bytes=checked, batches=lines[:-3], order=list(map(int, lines[-2].split()[1:])))
            if checked:
                row.update(max_abs_error=maximum, mean_abs_error=total / checked,
                           failed_elements=bad, numeric_status="WARNING" if bad else "PASS")
    require(not result.returncode, f"退出码 {result.returncode} {stderr.read_text()[-600:]}")
    if group == "queue":
        require("batches" in row and lines[-1] == "PASS" and lines[-2].split()[:1] == ["order"] and
                all(line.startswith("batch ") for line in row["batches"]), "缺少批次证据")
        if name == "cancel_before":
            require(not row["batches"] and not row["order"] and not checked, "取消前不应提交")
        else:
            require(row["batches"] and row["order"] and checked > 0 and not bad, "缺少有效主机拷贝证据")
    elif group == "pages":
        require(row["verified_bytes"] > 0 and row["paths"] and not row["failed_elements"], "页内容不完整")
    else:
        data = parse_report(text)
        require(data["status"] == "PASS" and data["profile"] == row["profile"], "线程结果缺失")
        row["native"] = data


def check_step(stage, result, previous, current, policy, prompt_length, shard):
    """/** 分别检查 GPU 恢复位置和每个 TP 分片新增的 CPU 命中、复用与搬运量。 */"""
    gpu = 128 if stage in ("hot", "reload") else 0
    cpu = 128 if stage == "reload" else 0
    for rank, state in enumerate(result["graph"]):
        p = state["prefix_cache"]
        a, b = previous[rank], current[rank]
        require(p["enabled"] and p["active_pages"] == 0 and p["page_len"] == 128 and p["max_pages"] == 6 and
                (p["last_reused_tokens"], p["last_computed_tokens"]) == (gpu, prompt_length - gpu),
                f"{stage} Rank{rank} 前缀错误 {p}")
        require(b["capacity_bytes"] > 0 and b["used_bytes"] <= b["capacity_bytes"] and
                not any(b[k] for k in ("offload_failures", "reload_failures", "skipped_no_space")),
                f"{stage} Rank{rank} 容量或传输错误 {b}")
        delta = tuple(b[k]-a[k] for k in ("matched_tokens", "reused_tokens", "reload_bytes"))
        require(delta == (cpu, cpu, shard if cpu else 0), f"{stage} Rank{rank} 匹配/复用/字节 {delta}")
        if stage in ("seed", "hot"):
            expect = int(policy == "write_through" or (policy == "write_through_selective" and stage == "hot"))
            require(b["objects"] == expect, f"{stage} Rank{rank} 写入时机不符 {b}")
        if cpu:
            require(p["evictions"] > 0 and a["offload_bytes"] >= shard, "没有淘汰和 CPU 写入证据")


def model_case(args, row, reference):
    """/** 固定 125 Token Prompt，用已算过的三个生成 Token 补成 128 Token 页，再淘汰后复访。 */"""
    profile, graph = row["profile"], row["cuda_graph"]
    enabled, dp = profile != "reference", 2 if profile == "dp" else 1
    policy = POLICIES.get(profile, "write_through")
    mode = "decode_cuda_graph" if graph else "eager"
    row.update(backend=f"DP{dp} TP2 {mode}", model=str(args.model), requests=0, output_tokens=8,
               warning_count=0, accepted_by=Counter(), steps=[], dtype="FP16", reused_tokens=0, reload_bytes=0)
    opts = [str(args.model), "--tp-backend", "process", "--tp", "2", "--page_size", "128", "--tokens", "768",
            "--tp-binary", str(args.build / "weaveinfer_tp_generate"),
            "--tp-worker", str(args.build / "weaveinfer_tp_worker"),
            "--tp-output", str(args.output / row["case"]), *switches(profile)]
    if graph:
        opts.append("--cuda-graph")
    if dp == 2:
        opts += ["--dp", "2", "--dp-routing", "round_robin"]
    row["options"] = opts
    prompts = {"A": [8]*125, "B": [9]*125, "C": [10]*640+[3], "D": [11]*512+[3]}
    records = {}
    if enabled:
        require(reference, "缺少同模式 TP2 基准")
        records = reference
        for key in "AB":
            prompts[key.lower()] = prompts[key] + records[key]["token_ids"][:3] + [3]
    visits = [("seed", "AB"), ("hot", "ab"), ("evict1", "CC"), ("evict2", "DD"),
              ("cross", "ba"), ("reload", "ab")] if enabled else [("reference", "ABabCD")]
    calls = [0] * dp

    with make_normal_llm_model(make_normal_parser("HiCache Batch").parse_args(opts)) as model:
        replicas = model.replicas if dp == 2 else [model]
        workers = row["workers"] = model.ready["workers"]
        require(len(workers) == dp * 2 and [x.session.devices for x in replicas] ==
                [list(range(i*2, i*2+2)) for i in range(dp)], "设备分配异常")
        row["libs"] = [verify_process(w["pid"], w["nccl_version"]) for w in workers]
        configs = row["startup"] = [json.loads(r.session.environment[hicache.WORKER_CONFIG]) for r in replicas]
        require(all(c["enable_hierarchical_cache"] == enabled and c["hicache_write_policy"] == policy and
                    (not enabled or c["hicache_write_scope"] == "all") for c in configs), "启动快照不符")
        cfg = model.config
        head = cfg.get("head_dim") or cfg["hidden_size"] // cfg["num_attention_heads"]
        require(cfg["num_key_value_heads"] % 2 == 0, "不等长 KV 分片")
        shard = 128 * 4 * head * cfg["num_hidden_layers"] * (cfg["num_key_value_heads"] // 2)
        snapshots = [[Counter(), Counter()] for _ in replicas]
        for stage, keys in visits:
            if stage == "cross" and dp == 1:
                continue
            for rank, key in enumerate(keys[:dp] if enabled else keys):
                target = rank if enabled else 0
                if not enabled and key in "ab":
                    prompts[key] = prompts[key.upper()] + records[key.upper()]["token_ids"][:3] + [3]
                req = dict(request("A"), token_ids=prompts[key])
                step = dict(stage=stage, key=key, dp=target, request=req)
                row["steps"].append(step)
                result = step["output"] = generate(model, req, model.hf_tokenizer)[0]
                row["requests"] += 1
                require(result["execution"] == mode and len(result["graph"]) == 2, "执行模式或 Rank 数不符")
                if dp == 2:
                    require(result["dp_rank"] == target and result["dp_routing"]["policy"] == "round_robin",
                            "路由错误")
                nc = validate_allreduce(result["graph"], 2, False)[0]["nccl_calls"]
                require(nc > calls[target], "未执行 NCCL 通信")
                calls[target] = nc
                current = step["stats"] = stats(replicas[target].session.output)
                require(all({"capacity_bytes", "used_bytes", "objects"} <= set(c) for c in current),
                        "缺少原生缓存指标")
                if not enabled:
                    require(not any(p["prefix_cache"]["enabled"] for p in result["graph"]) and
                            all(not c["capacity_bytes"] and not c["used_bytes"] for c in current), "基准开启缓存")
                    compare_generation_top5(result, result)
                    records[key] = result
                    continue
                comp = step["comparison"] = compare_generation_top5(result, records[key])
                row["warning_count"] += comp["warning_count"]
                require(comp["status"] == "PASS", f"{stage} DP{target} 生成差异")
                row["accepted_by"][comp["accepted_by"]] += 1
                check_step(stage, result, snapshots[target], current, policy, len(prompts[key]), shard)
                snapshots[target] = current
                if stage == "reload":
                    row["reused_tokens"] += 128
                    row["reload_bytes"] += 2 * shard

        if enabled:
            clear = model.clear_prefix_cache()
            responses = clear if dp == 2 else [clear]
            require(len(responses) == dp, "缺少清理响应")
            for response in responses:
                require(len(response["graph"]) == 2 and all(not s["prefix_cache"][k] for s in response["graph"]
                        for k in ("entries", "cached_pages", "active_pages", "device_bytes")), "GPU 清理残留")
            require(all(c.get("used_bytes") == c.get("objects") == 0 for r in replicas for c in stats(r.session.output)),
                    "CPU 清理残留")
    row["workers_reaped"] = all(r.session.process_group_reaped for r in replicas)
    require(row["workers_reaped"], "进程未回收")
    return records


def build(args, group):
    """/** 只构建当前组依赖。即使某一组构建失败，仍可检查其他独立目标。 */"""
    cmd = ["cmake", "--build", str(args.build), "-j4", "--target", *BUILDS[group]]
    print("构建", group, *BUILDS[group], flush=True)
    env = os.environ.copy()
    env.pop("LD_PRELOAD", None)
    subprocess.run(cmd, check=True, env=env)
    return shlex.join(cmd)


def batch(args, meta):
    """/** 逐例落盘。构建或基准失败时只阻塞有依赖的用例，保留整批非零退出状态。 */"""
    plans = [p for p in matrix() if not args.pages_only or p[0] == "pages"]
    title = "GPU 页补测" if args.pages_only else "KV 第一批"
    if args.pages_only:
        require(len(plans) == 12 and {p[1] for p in plans} == set(PAGES), "GPU 页用例集不完整")
    require(0 < len(plans) <= 50 and len({p[1] for p in plans}) == len(plans), "用例数或名称错误")
    meta.update(expected_case_count=len(plans), builds={}, coverage={})
    rows, references = [], {}
    for group, name, scope, detail in plans:
        for code in scope.split():
            meta["coverage"].setdefault("KV-" + code, []).append(name)
    save_report(args.output, rows, meta)
    for group, name, scope, detail in plans:
        if group not in meta["builds"]:
            try:
                meta["builds"][group] = dict(command=build(args, group))
            except Exception:
                meta["builds"][group] = dict(error=traceback.format_exc())
                print(meta["builds"][group]["error"], file=sys.stderr)
        row = dict(case=name, group=group, backend=group, status="FAIL", detail_report="KV " + scope, **detail)
        rows.append(row)
        print(f"[{len(rows)}/{len(plans)}] {group} {name}", flush=True)
        blocked = "error" in meta["builds"][group]
        if group == "model" and detail["profile"] != "reference" and detail["cuda_graph"] not in references:
            blocked = True
        if blocked:
            row.update(status="SKIP", reason="依赖构建或同模式无缓存基准失败")
        else:
            try:
                if group == "model":
                    graph = detail["cuda_graph"]
                    result = model_case(args, row, references.get(graph))
                    if detail["profile"] == "reference":
                        references[graph] = result
                else:
                    native_case(args, row)
                row["status"] = "PASS"
            except Exception:
                row["reason"] = traceback.format_exc()
                print(name, row["reason"], file=sys.stderr)
        (args.output / (name + ".json")).write_text(json.dumps(row, ensure_ascii=False, indent=2))
        print(name, row["status"], row.get("accepted_by", ""), flush=True)
        meta["execution_complete"] = not any(item["status"] == "SKIP" for item in rows)
        status = save_report(args.output, rows, meta)

    print(f"========== {title}汇总 ==========")
    for group in meta["builds"]:
        counts = Counter(r["status"] for r in rows if r["group"] == group)
        print(group, "通过", counts["PASS"], "失败", counts["FAIL"], "未执行", counts["SKIP"])
    for level in ("FAIL", "SKIP"):
        print(level, [r["case"] for r in rows if r["status"] == level])
    print("证据目录", args.output)
    print(title, sum(r["status"] == "PASS" for r in rows), "/", len(plans), status)
    return int(status != "PASS")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("build", "output", "model", "nccl"):
        parser.add_argument("--"+key, type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--thread", choices=["off", "main", "alias", "back", "reject"])
    mode.add_argument("--pages-only", action="store_true", help="仅构建并复验第一批中的 12 项 GPU 页用例")
    args = parser.parse_args()
    if args.thread:
        thread_check(args)
        return 0
    require(not (args.output / "summary.json").exists(), "结果目录必须为空")
    meta = dict(report_title="KV 第一批 GPU 页补测" if args.pages_only else "KV 第一批功能验证",
                architecture="sm_70", warmup=0, repeats=1,
                iterations=1, seed=0, command=shlex.join([sys.executable, *sys.argv]),
                gpu=capture(["nvidia-smi", "--query-gpu=name,uuid,driver_version", "--format=csv,noheader"]),
                cuda=capture([os.environ["CUDA_HOME"]+"/bin/nvcc", "--version"]),
                git=capture(["git", "rev-parse", "HEAD"]), nccl=str(args.nccl), nccl_sha256=NCCL_SHA256)
    with args.nccl.open("rb") as handle:
        digest = hashlib.sha256()
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
        require(digest.hexdigest() == NCCL_SHA256, "NCCL 校验错误")
    os.environ.update(LD_PRELOAD=str(args.nccl), WEAVEINFER_V100_NCCL_CHECK="1")
    return batch(args, meta)


if __name__ == "__main__":
    sys.exit(main())

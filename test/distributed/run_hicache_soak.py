#!/usr/bin/env python3
"""KV-20G 长稳首轮。每卡单独 TP1，混合冷热复访，检查真实输出、资源释放和同负载漂移。"""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import gzip
import json
import os
from pathlib import Path
import re
import shlex
from statistics import median
import subprocess
import sys
import time
import traceback
from types import SimpleNamespace

from run_hicache_e2e import (Qwen3ProcessSession, capture, compare_generation_top5, counters,
                             generate, hicache, save_report, stats)

# 独立启动脚本可在旧推理工作树上运行，使用随测试版本一起提取的校验器。
if os.environ.get("KV_SOAK_REV"):
    from v100_nccl import verify_local, verify_process
else:
    from weaveinfer.v100_nccl import verify_local, verify_process

PAGE, POOL, HOST_PAGES = 128, 1024, 24
LENGTHS = dict(A=513, B=897, C=257, D=769, E=385, F=641, G=897)
TRACE = "AABACDEFGA"
OUTPUT, WARMUP = 4, 2
LANES = (("lru", False), ("arc", False), ("lru", True), ("arc", True))
LIMITS = dict(rss_mib=128, gpu_mib=256, slowdown_percent=20)
TRAFFIC = ("offload_bytes", "reload_bytes", "reused_tokens", "evictions", "soak_events_created",
           "soak_streams_created")
ERRORS = ("offload_failures", "reload_failures", "reload_retries", "skipped_no_space")


def require(ok, reason):
    """/** 证据缺失和检查不通过均保留失败原因。 */"""
    if not ok:
        raise RuntimeError(reason)


def build_worker(build, out):
    """/** 只在本次结果目录生成探针副本，沿用当前构建的选项、传输对象和链接顺序。 */"""
    target = build / "CMakeFiles/weaveinfer_tp_worker.dir"
    core = build / "CMakeFiles/weaveinfer.dir"
    link = shlex.split((target / "link.txt").read_text())
    flags = (core / "flags.make").read_text()
    options = []
    for key in ("CXX_DEFINES", "CXX_INCLUDES", "CXX_FLAGS"):
        options += shlex.split(re.search(r"^" + key + r" = *(.*)$", flags, re.M)[1])

    # QueueRead 的锁顺序是 readLock -> mutex。快照复用原 Stats 的轮询，不额外排空队列。
    source = Path("src/hicache_store.cpp").read_text()
    begin = "std::map<std::string, uint64_t> Cache::Stats() {"
    end = '    result["arc_b2"] = state->b2.size();'
    require(source.count(begin) == source.count(end) == 1, "不支持的存储实现版本")
    source = source.replace(begin, begin + "\n    std::lock_guard<std::mutex> readsGuard(state->readLock);")
    source = source.replace(end, end + "\n    soak::Snapshot(*state, result);")
    copy = out / "store.cpp"
    copy.write_text('#include "hicache_soak_probe.h"\n' + source)
    store, transfer, worker = out / "store.o", out / "transfer.o", out / "worker"
    require(link.count("-o") == 1 and not worker.exists(), "worker 链接命令不匹配")
    compile_cmd = [link[0], *options, "-std=c++17", "-I" + os.environ["CUDA_HOME"] + "/include",
                   "-c", str(copy), "-o", str(store)]

    # 只重定向 HiCache 传输对象的四个外部引用。图捕获和其他模块的事件不参与计数。
    original = core / "src/devices/cuda/hicache_transfer.cu.o"
    undefined = subprocess.check_output(["nm", "-u", str(original)], text=True).split()
    redirect = ["objcopy"]
    for kind in ("Stream", "Event"):
        for action in ("Create", "Destroy"):
            symbol = "cuda" + kind + action + ("WithFlags" if action == "Create" else "")
            require(symbol in undefined, f"缺少传输符号 {symbol}")
            redirect += ["--redefine-sym", f"{symbol}=Soak{kind}{action}"]
    redirect += [str(original), str(transfer)]

    # CMake 可能直接列出对象，或将其收进静态库。后者先链接完整替换对象。
    link[link.index("-o") + 1] = str(worker)
    for obj, replacement in ((core / "src/hicache_store.cpp.o", store), (original, transfer)):
        direct = [x for x in link if x.endswith(obj.name)]
        require(len(direct) <= 1, f"重复链接 {obj}")
        if direct:
            link[link.index(direct[0])] = str(replacement)
        else:
            link.insert(1, str(replacement))

    commands = (compile_cmd, redirect, link)
    (out / "build.txt").write_text("cd " + shlex.quote(str(build)) + "\n" +
                                   "".join(shlex.join(cmd) + "\n" for cmd in commands))
    for cmd in commands:
        subprocess.run(cmd, cwd=build, check=True)
    deps = subprocess.check_output(["ldd", str(worker)], text=True)
    (out / "libraries.txt").write_text(deps)
    require("not found" not in deps, "缺少 worker 动态库")
    return worker


def configuration(model, policy):
    """/** 依实际 FP16 KV 布局给四个 worker 各分配 24 页容量，限制物理池以持续触发淘汰。 */"""
    head = model.get("head_dim") or model["hidden_size"] // model["num_attention_heads"]
    page_bytes = PAGE * 2 * 2 * model["num_hidden_layers"] * model["num_key_value_heads"] * head
    cfg = hicache.startup_config(SimpleNamespace(enable_hierarchical_cache=True, enable_metrics=True,
        hicache_eviction_policy=policy, hicache_write_policy="write_through", hicache_io_backend="direct"),
        local_processes=len(LANES))
    needed = len(LANES) * (HOST_PAGES * page_bytes + 1024)
    available = int(cfg["available_bytes"]) - (10 << 30)
    require(available >= needed, "主机可用内存不足")
    cfg.update(hicache_host_memory_fraction=needed / available, reload_experiment="longest")
    return cfg, page_bytes


def open_session(args, worker, gpu, name, config=None, graph=False):
    """/** 每张卡一个独占进程会话，基准会话关闭前缀缓存。 */"""
    return Qwen3ProcessSession(args.build / "weaveinfer_tp_generate", worker, args.model, str(gpu),
        args.output / name, timeout=180, prefix_cache=config is not None, cuda_graph=graph,
        page_size=PAGE, cache_tokens=POOL, request_log=False, environment=hicache.worker_environment(os.environ, config))


def reference(args, tokenizer):
    """/** 用原版无缓存 worker 保存七种完整输入和独立自由生成的逐步 Top5。 */"""
    ref = {}
    with open_session(args, args.build / "weaveinfer_tp_worker", 0, "reference") as session:
        worker, = session.ready["workers"]
        print("基准 NCCL", verify_process(worker["pid"], worker["nccl_version"]))
        for i, (name, length) in enumerate(LENGTHS.items()):
            query = dict(token_ids=[8 + i] * (length - 1) + [3], max_new_tokens=OUTPUT, seed=0,
                         eos_token_ids=[], top_k=0, top_p=1.0, temperature=0.0, trace_top5=True)
            ref[name], *_ = generate(session, query, tokenizer)
            (session.output / (name + ".json")).write_text(json.dumps(ref[name]))
            compare_generation_top5(ref[name], ref[name])
    require(session.process_group_reaped, "基准会话未回收")
    return ref


def check_snapshot(p, c, page_bytes, clear=False):
    """/** 请求结束允许异步写出未完成。清空后要求任务、持有者、CUDA 资源和缓存页全部归零。 */"""
    require(p["page_len"] == PAGE and p["max_pages"] == POOL // PAGE and p["active_pages"] == 0,
            "GPU 页池或活动页引用异常")
    require(0 <= c["used_bytes"] <= c["capacity_bytes"] and c["capacity_bytes"] // page_bytes == HOST_PAGES
            and 0 <= c["objects"] <= HOST_PAGES, "CPU 缓存容量异常")
    for key in ("soak_readers", "soak_held_slots", "soak_active", "soak_reads", "soak_pending_bytes", "soak_cuda_errors"):
        require(c[key] == 0, f"{key}={c[key]}")
    for key in ERRORS:
        require(not c.get(key, 0), f"{key}={c.get(key)}")
    streams = c["soak_streams_created"] - c["soak_streams_destroyed"]
    events = c["soak_events_created"] - c["soak_events_destroyed"]
    require(c["soak_gpu_bytes"] > 0 and 0 <= streams == c["soak_writes"] <= HOST_PAGES and
            events == 2 * streams and 0 <= c["soak_queued"] <= 128, "传输任务与 CUDA 流或事件不匹配")
    if clear:
        require(not any(p[k] for k in ("entries", "cached_pages", "device_bytes")), "GPU 缓存未清空")
        require(not any(c[k] for k in ("used_bytes", "objects", "soak_queued", "soak_writes", "arc_b1", "arc_b2")),
                "CPU 缓存或传输队列未清空")


def replay(lane, phase, tokenizer, ref):
    """/** 重放固定冷热序列，记录每请求原始证据。计时截止末 Token，排除核对、存档和采样。 */"""
    session, row, log = lane
    elapsed, first, before = 0.0, [], 0
    try:
        for pos, key in enumerate(TRACE):
            item, _, ttft, intervals = generate(session, ref[key]["request"], tokenizer)
            elapsed += ttft + sum(intervals)
            first.append(ttft)
            raw = dict(phase=phase, index=row["requests"], prompt=key, first_ms=ttft, intervals_ms=intervals,
                       output={k: item.get(k) for k in ("token_ids", "text", "steps", "finish_reason", "graph", "execution")})
            try:
                p = item["graph"][0]["prefix_cache"]
                c = raw["counters"] = counters(session.output)
                require(c["soak_sample"] > row.get("last_sample", 0), "未发布本请求资源快照")
                row["last_sample"] = c["soak_sample"]
                check = raw["comparison"] = compare_generation_top5(item, ref[key])
                require(check["status"] == "PASS", "输出比对失败")
                row["warning_count"] += check["warning_count"]
                row["acceptance"][check["accepted_by"]] += 1
                check_snapshot(p, c, row["page_bytes"])
                require(p["attention_backend"] in ("native_paged", "flashinfer_paged"), "未进入分页注意力")
                if pos == 1:
                    require(p["last_reused_tokens"] == 512 and c.get("reused_tokens", 0) == before,
                            "立即复访未命中 GPU 前缀")
                before = c.get("reused_tokens", 0)
                row["backend"] = f'TP1 {item["execution"]} {p["attention_backend"]}'
                row["requests"] += 1
            finally:
                log.write(json.dumps(raw) + "\n")

        pid = session.ready["workers"][0]["pid"]
        rss = int(re.search(r"^VmRSS:\s+(\d+) kB", Path(f"/proc/{pid}/status").read_text(), re.M)[1])
        point = dict(phase=phase, ms=elapsed, ttft=first, rss_mib=rss/1024, gpu_mib=c["soak_gpu_bytes"]/(1 << 20),
                     events=c["soak_events_created"]-c["soak_events_destroyed"], writes=c["soak_writes"],
                     cpu_bytes=c["used_bytes"], gpu_evictions=p["evictions"], traffic={k: c.get(k, 0) for k in TRAFFIC})
        row["points"].append(point)
        log.flush()
    except Exception as error:
        raise RuntimeError(f'{row["case"]} {phase} 请求 {row["requests"]+1} {key}/{LENGTHS[key]} {error}') from error


def check_traffic(prev, now):
    """/** 以累计计数的增量确认双向传输、回载复用、两级淘汰和采样探针均持续工作。 */"""
    for key in TRAFFIC:
        require(now["traffic"][key] > prev["traffic"][key], f"{key} 未增长")
    require(now["gpu_evictions"] > prev["gpu_evictions"], "未观察到 GPU 淘汰")


def summarize(row):
    """/** 仅用四卡同时回放的相同序列比较首尾。末两段均越界才判为持续漂移。 */"""
    samples = [p for p in row["points"] if p["phase"] == "parallel"]
    n = len(samples)
    require(n >= 25, f"同负载样本不足 {n}/25")
    windows = [samples[i*n//5:(i+1)*n//5] for i in range(5)]
    prev = row["points"][WARMUP-1]
    segments = []
    for window in windows:
        last = window[-1]
        check_traffic(prev, last)
        prev = last
        segments.append({k: median(p[k] for p in window) for k in ("ms", "rss_mib", "gpu_mib")})

    start, end = segments[0], segments[-1]
    base = start["ms"]
    initial = stats([p["ms"] for p in windows[0]], base)
    final = stats([p["ms"] for p in windows[-1]], base)
    first = stats([x for p in windows[-1] for x in p["ttft"]], 1)
    tokens = OUTPUT * len(TRACE)
    traffic = Counter(row["points"][-1]["traffic"])
    traffic.subtract(row["points"][WARMUP-1]["traffic"])
    row.update(final, **traffic, repeats=n, segments=segments, baseline_median_ms=base,
               baseline_p95_ms=initial["p95_ms"], baseline_cv=initial["cv"],
               baseline_tokens_per_second=tokens*1000/base, tokens_per_second=tokens*1000/end["ms"],
               ttft_median_ms=first["median_ms"], ttft_p95_ms=first["p95_ms"],
               elapsed_change_percent=100*(end["ms"]/base-1),
               gpu_evictions=row["points"][-1]["gpu_evictions"]-row["points"][WARMUP-1]["gpu_evictions"],
               peak_used_bytes=max(p["cpu_bytes"] for p in row["points"]),
               detail_report="首末段中位数 " + " / ".join(
                   f'{k} {start[k]:.3f} → {end[k]:.3f}' for k in ("rss_mib", "gpu_mib", "ms")))

    limits = dict(ms=base * (1 + LIMITS["slowdown_percent"]/100),
                  rss_mib=start["rss_mib"] + LIMITS["rss_mib"], gpu_mib=start["gpu_mib"] + LIMITS["gpu_mib"])
    issues = [k for k, limit in limits.items() if all(w[k] > limit for w in segments[-2:])]
    require(not issues, f"末两段持续越界 {issues}")


def run(args, meta, rows):
    """/** 测量前完成加载、独立基准和预热。四个会话贯穿整个阶段，退出后检查进程回收。 */"""
    verify_local()
    print("========== 构建独立采样 worker ==========")
    worker = build_worker(args.build, args.output)
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(str(args.model), local_files_only=True, trust_remote_code=False)
    model = json.loads((args.model / "config.json").read_text())
    print("========== 无缓存生成对照 ==========")
    ref = reference(args, tokenizer)
    lanes = []
    with ExitStack() as stack:
        for gpu, (policy, graph) in enumerate(LANES):
            name = f'gpu{gpu}_{policy}_{"graph" if graph else "eager"}'
            cfg, page_bytes = configuration(model, policy)
            row = dict(case=name, status="FAIL", backend="TP1", cuda_graph=graph, model=str(args.model),
                       config=cfg, page_bytes=page_bytes, dtype="FP16 KV", requests=0, warning_count=0,
                       acceptance=Counter(), points=[], reason="尚未完成")
            rows.append(row)
            print("加载", name)
            session = stack.enter_context(open_session(args, worker, gpu, name, cfg, graph))
            process, = session.ready["workers"]
            row["nccl_library"] = verify_process(process["pid"], process["nccl_version"])
            print(name, "NCCL", row["nccl_library"])
            log = stack.enter_context(gzip.open(session.output / "requests.jsonl.gz", "wt", compresslevel=1))
            lanes.append((session, row, log))

        pool = stack.enter_context(ThreadPoolExecutor(max_workers=len(lanes)))

        def parallel(phase):
            """/** 每张卡独立串行生成，四路完成后再推进下一轮。 */"""
            list(pool.map(lambda lane: replay(lane, phase, tokenizer, ref), lanes))

        for i in range(WARMUP):
            print(f"四卡预热 {i+1}/{WARMUP}")
            parallel("warmup")
        for row in rows:
            try:
                check_traffic(*row["points"])
            except Exception as error:
                raise RuntimeError(f'{row["case"]} 预热未覆盖目标路径 {error}') from error

        duration = args.minutes * 60
        start = time.monotonic()
        next_print, cycle = 0, 0
        print(f"========== KV-20G 正式计时 {duration} 秒 ==========")
        while time.monotonic() - start < duration:
            parallel("parallel")
            cycle += 1
            if cycle % 4 == 0 and time.monotonic() - start < duration:
                replay(lanes[(cycle//4-1) % len(lanes)], "solo", tokenizer, ref)
            elapsed = time.monotonic() - start
            if elapsed >= next_print or elapsed >= duration:
                print(f"[{elapsed:.0f}/{duration}s] 四卡回放 {cycle} 轮，含预热共 {sum(r['requests'] for r in rows)} 请求")
                for row in rows:
                    p = row["points"][-1]
                    print(f'  {row["case"]} RSS/显存 {p["rss_mib"]:.1f}/{p["gpu_mib"]:.1f} MiB '
                          f'在途写/事件 {p["writes"]}/{p["events"]} 累计复用 {p["traffic"]["reused_tokens"]}')
                next_print = elapsed + 60

        meta.update(elapsed_s=round(time.monotonic()-start, 3), repeats=cycle)
        print("========== 清理、校验、关闭会话 ==========")
        for session, row, _ in lanes:
            try:
                p = session.clear_prefix_cache()["graph"][0]["prefix_cache"]
                c = counters(session.output)
                row.update(cleared=p, after_clear=c)
                require(c["soak_sample"] > row["last_sample"], "未发布清理快照")
                check_snapshot(p, c, row["page_bytes"], clear=True)
                summarize(row)
                row["reason"] = ""
            except Exception:
                row["reason"] = traceback.format_exc()
                print(row["case"], row["reason"], file=sys.stderr)

    for session, row, _ in lanes:
        row["workers_reaped"] = session.process_group_reaped
        if not session.process_group_reaped:
            row["reason"] += " 会话未回收"
        if not row["reason"]:
            row["status"] = "PASS"
        print(row["case"], row["status"], row.get("detail_report", ""), "进程回收", row["workers_reaped"])


def main():
    """/** 保存配置、样本和未完成的失败现场。只在四个会话均完成且通过时返回零。 */"""
    parser = argparse.ArgumentParser()
    for key in ("build", "output", "model"):
        parser.add_argument("--" + key, required=True, type=lambda x: Path(x).resolve())
    parser.add_argument("--minutes", type=int, default=30)
    args = parser.parse_args()
    if args.minutes <= 0 or (args.output / "summary.json").exists():
        parser.error("需正整数分钟和全新目录")

    rows = []
    meta = dict(report_title="KV-20G 四卡独立 TP1 长稳",
        report_description="含逐步 Top5。四卡同负载回放分五段，延迟为每轮各请求至末 Token 的耗时之和。"
                           "baseline 为首段，性能列为末段，加速比为首段中位数除以末段中位数。"
                           "请求数含预热和单卡轮转，流量不含预热。原始输出见各会话 requests.jsonl.gz。",
        expected_case_count=len(LANES), test_revision=os.environ.get("KV_SOAK_REV"),
        git=capture(["git", "rev-parse", "HEAD"]), command=shlex.join(sys.argv),
        gpu=capture(["nvidia-smi", "--query-gpu=index,name,uuid", "--format=csv,noheader"]),
        cuda=capture([os.environ["CUDA_HOME"] + "/bin/nvcc", "--version"]), architecture="sm_70",
        warmup=WARMUP, iterations=len(TRACE), repeats=0, trace=TRACE, lengths=LENGTHS, output_tokens=OUTPUT,
        seed=0, minutes=args.minutes, limits=LIMITS, concurrency="每四轮并发后轮换一张卡单独运行一轮")
    try:
        run(args, meta, rows)
    except Exception:
        meta.update(execution_complete=False, error=traceback.format_exc())
        print(meta["error"], file=sys.stderr)
        for row in rows:
            row.update(status="FAIL", reason=row["reason"] + "\n" + meta["error"])
    status = save_report(args.output, rows, meta)
    print("KV-20G", sum(x["status"] == "PASS" for x in rows), "/", len(LANES), status)
    return int(status != "PASS")


if __name__ == "__main__":
    sys.exit(main())

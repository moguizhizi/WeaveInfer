#!/usr/bin/env python3
"""第七、八批。TP1 实际生成，检查 CPU 在途写入可见性、逐层读取、发布及单分量重试。"""

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import traceback
from types import SimpleNamespace

from generation_alignment import compare_generation_top5
from run_hicache_dp import request, require, verify_process
from run_hicache_e2e import Qwen3ProcessSession, capture, counters, generate, hicache, save_report

CASES = ("reference", "ready", "pending", "serial", "layer",
         "submit_0", "submit_5", "submit_55", "done_0", "done_5", "done_55")
PARTS = list(range(56))
SOURCE = Path(__file__).with_name("hicache_visibility.cpp").resolve()


def build(args, meta):
    """/** 利用原构建参数链接独立 worker。只拦截测试进程跨目标文件的调用，所有正式产物不变。 */"""
    base = args.build / "CMakeFiles"
    target = base / "weaveinfer_tp_worker.dir"
    flags = dict(line.split(" = ", 1) for line in (target/"flags.make").read_text().splitlines() if " = " in line)
    opts = sum((shlex.split(flags["CXX_"+k]) for k in ("DEFINES", "INCLUDES", "FLAGS")), [])
    link = shlex.split((target/"link.txt").read_text())
    inputs = [target/"tools/src/tp_worker.cpp.o", args.build/"libweaveinfer_tp_layer.a",
              base/"weaveinfer.dir/src/hicache_store.cpp.o", base/"weaveinfer.dir/src/hicache_paged.cpp.o"]
    refs = subprocess.check_output(["nm", "-u", *inputs], text=True)
    symbols = {line.split()[-1] for line in refs.splitlines() if line.strip().startswith("U ")}
    for key, marker in (("BEGIN", "hicache5Cache5BeginEv"), ("LOOKUP", "hicache5Cache6LookupE"),
                        ("WAIT", "hicache6Reload4WaitE"), ("BIND", "hicache6Reload4BindE"),
                        ("PUBLISH", "hicache6Reload7PublishE"), ("TRANSFER", "hicache8TransferE"),
                        ("END", "Qwen3LayerExecutor10EndRequestE")):
        found = [x for x in symbols if marker in x and "weaveinfer" in x]
        require(len(found) == 1, f"缺少唯一链接点 {marker}")
        opts.append(f'-D{key}_SYMBOL="{found[0]}"')
        link.insert(1, "-Wl,--wrap=" + found[0])

    obj = str(args.output/"visibility.o")
    link[link.index("-o")+1] = str(args.output/"worker")
    link.insert(1, obj)
    env = os.environ.copy()
    env.pop("LD_PRELOAD", None)
    cmd = [link[0], *opts, "-std=c++17", "-I"+os.environ["CUDA_HOME"]+"/include",
           "-c", str(SOURCE), "-o", obj]
    for command in (cmd, link):
        meta["build_commands"].append(shlex.join(command))
        subprocess.run(command, cwd=args.build, check=True, timeout=180, env=env)


def validate(row, mode):
    """/** 逐次核实复用范围、确认顺序、故障位置与实际物理流量。最后一个请求检验干净重访。 */"""
    v = row["trace"]
    require(v["mode"] == mode, "注入模式不匹配")
    pending = mode == "pending"
    retry = mode.startswith(("submit_", "done_"))
    for index in (2, 4):
        delta = row["steps"][index]["delta"]
        reused = 0 if pending and index == 2 else 128
        prefix = row["steps"][index]["output"]["graph"][0]["prefix_cache"]
        require(prefix["last_reused_tokens"] == reused and prefix["last_computed_tokens"] == 129-reused,
                f"请求 {index+1} 实际恢复长度异常 {prefix}")
        expected = dict(lookup_tokens=128, matched_tokens=reused, reused_tokens=reused,
                        reload_batches=56 if reused else 0, reload_bytes=56*262144 if reused else 0,
                        reload_failures=0, reload_retries=int(retry and index == 2), offload_failures=0)
        require(all(delta.get(k, 0) == x for k, x in expected.items()), f"请求 {index+1} 计数异常 {delta}")

    require(v["pending_miss"] == int(pending) and (v["held_polls"] > 0) == pending, "在途窗口未命中")
    attempts = [] if pending else PARTS.copy()
    at = -1
    if retry:
        target = int(mode.split("_")[1])
        at = 0 if mode.startswith("submit") else target
        attempts.insert(target+1 if mode.startswith("submit") else 56, target)
    require(v["injected"] == int(retry) and v["waited_before_error"] == at, f"故障时序异常 {v}")
    require(v["attempts"] == attempts and v["completed"] == v["waits"] == ([] if pending else PARTS),
            f"重试范围或逐层等待顺序异常 {v}")
    observed = tuple(v[k] for k in ("during", "before", "after", "published"))
    require(observed == ((-1, -1, -1, 0) if pending else (0, 0, 56, 1)), f"索引发布异常 {observed}")


def run_case(args, row, refs, tokenizer):
    mode = row["scenario"]
    ref = mode == "reference"
    path = args.output/row["case"]
    worker = args.build/"weaveinfer_tp_worker" if ref else args.output/"worker"
    env = hicache.worker_environment(os.environ, None if ref else hicache.startup_config(
        SimpleNamespace(enable_hierarchical_cache=True, enable_metrics=True, hicache_io_backend="direct"), 1))
    env["KV_VISIBILITY"] = mode
    with Qwen3ProcessSession(args.build/"weaveinfer_tp_generate", worker, args.model, "0", path, timeout=120,
                             environment=env, page_size=128, cache_tokens=768, prefix_cache=not ref,
                             cuda_graph=row["cuda_graph"], request_log=False) as session:
        w, = session.ready["workers"]
        row["nccl"] = verify_process(w["pid"], w["nccl_version"])
        for index, key in enumerate("ABACA"):
            q = request(key)
            q["token_ids"] = q["token_ids"][:1]*(128 if key == "A" else 640) + [3]
            step = dict(index=index+1, prompt=q)
            row["steps"].append(step)
            before = Counter(counters(path))
            out = step["output"] = generate(session, q, tokenizer)[0]
            require(out["execution"] == row["backend"], "执行路径不匹配")
            if ref:
                require(not out["graph"][0]["prefix_cache"]["enabled"], "基准开启缓存")
                require(compare_generation_top5(out, out)["status"] == "PASS", "基准证据缺失")
                refs.append(out)
            else:
                now = Counter(counters(path))
                step["delta"] = {k: now[k] - before[k] for k in now.keys() | before.keys()}
                check = step["comparison"] = compare_generation_top5(out, refs[index])
                row["warning_count"] += check["warning_count"]
                require(check["status"] == "PASS", f"请求 {index+1} 生成不一致")
                row["accepted_by"][check["accepted_by"]] += 1
            row["requests"] += 1
        if not ref:
            row["trace"] = json.loads((path/"visibility.json").read_text())
            validate(row, mode)
            session.clear_prefix_cache()
            clean = counters(path)
            require(clean.get("used_bytes") == clean.get("objects") == 0, "清理后槽位或对象仍占用")
    require(session.process_group_reaped, "进程未回收")
    row["workers_reaped"] = True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("build", "model", "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--only", nargs="+", choices=CASES)
    parser.add_argument("--backend", choices=("eager", "decode_cuda_graph"))
    args = parser.parse_args()
    args.output, args.build, args.model = args.output.resolve(), args.build.resolve(), args.model.resolve()
    require(args.output.is_dir() and all(not (args.output/x).exists() for x in ("worker", "summary.json")),
            "需要独立结果目录")
    selected = [x for x in CASES if not args.only or x in args.only or x == "reference"]
    rows = [dict(case=f"{backend}_{x}", scenario=x, model=str(args.model), backend=backend,
                 cuda_graph=backend != "eager", requests=0, steps=[], accepted_by=Counter(),
                 warning_count=0, status="SKIP")
            for backend in ("eager", "decode_cuda_graph") if not args.backend or args.backend == backend
            for x in selected]
    require(0 < len(rows) == len({r["case"] for r in rows}) <= 50, "用例数量或名称错误")
    meta = dict(report_title="KV 在途写入与逐层回载", expected_case_count=len(rows),
                command=shlex.join([sys.executable, *sys.argv]), git=capture(["git","rev-parse","HEAD"]),
                gpu=capture(["nvidia-smi","-i","0","--query-gpu=name,uuid,driver_version","--format=csv,noheader"]),
                cuda=capture([os.environ["CUDA_HOME"]+"/bin/nvcc","--version"]), architecture="sm_70",
                warmup=0, iterations=1, repeats=1, page_tokens=128, pool_tokens=768, seed=0, build_commands=[],
                source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (SOURCE, Path(__file__))})
    save_report(args.output, rows, meta)
    try:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(str(args.model), local_files_only=True)
        print("编译独立观测 worker")
        build(args, meta)
    except Exception:
        traceback.print_exc()
        save_report(args.output, rows, dict(meta, startup_error=traceback.format_exc(), execution_complete=False))
        return 1

    refs = None
    for i, row in enumerate(rows, 1):
        reference = row["scenario"] == "reference"
        if reference:
            refs = []
        print(f"[{i}/{len(rows)}]", row["case"], flush=True)
        try:
            if not reference and refs is None:
                row["reason"] = "当前后端的无缓存基准未通过"
            else:
                run_case(args, row, refs, tokenizer)
                row["status"] = "PASS"
        except Exception:
            if reference:
                refs = None
            row.update(status="FAIL", reason=traceback.format_exc())
            traceback.print_exc()
        print(row["case"], row["status"], dict(row["accepted_by"]), flush=True)
        (args.output/(row["case"]+".json")).write_text(json.dumps(row, ensure_ascii=False, indent=2))
        status = save_report(args.output, rows, meta)
    print("KV 在途写入与逐层回载", sum(r["status"] == "PASS" for r in rows), "/", len(rows), status)
    return int(status != "PASS")


if __name__ == "__main__":
    sys.exit(main())

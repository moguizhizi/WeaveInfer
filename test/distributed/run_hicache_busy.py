#!/usr/bin/env python3
"""第十九批。正式单卡 Qwen3 首 Token 与同进程 D2H 卸载竞争，固定每轮 1 GiB。"""

import argparse
from array import array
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

from generation_alignment import compare_generation_all
from hicache_bench import stats
from run_hicache_edges import build, capture, require, save_report


def execute(args, row, tokenizer, refs, bases):
    policy, n = row["policy"], row["count"]
    path = args.output/row["case"]
    path.mkdir()
    cmd = [str(args.output/"edges"), str(path), str(args.model), policy, str(n)]
    row["command"] = shlex.join(cmd)
    with (path/"stdout.log").open("x") as out, (path/"stderr.log").open("x") as err:
        proc = subprocess.run(cmd, stdout=out, stderr=err, timeout=240)
    row["exit_code"] = proc.returncode
    require(not proc.returncode, (path/"stderr.log").read_text()[-500:])
    records = row["records"] = [json.loads(x) for x in (path/"samples.jsonl").read_text().splitlines()]
    require(len(records) == 6, "轮次不全")
    for i, rec in enumerate(records):
        require(rec["id"] == 100+i and rec["round"] == i and rec["policy"] == policy
                and rec["count"] == n and rec["path"] == ("direct" if policy == "auto" else policy),
                "输入或实际路径不符")
        require(rec["bytes"] == (1 << 30 if n else 0) == n*262144*rec["iterations"], "搬运量异常")
        require(not n or 0 < rec["intersection"] <= min(rec["ttft"],rec["d2h"]), "无并发时间窗")
        logits = array("f", (path/f"{i}.fp32").read_bytes())
        token = rec["token"]
        query = dict(token_ids=[100+i]*1024, max_new_tokens=1, temperature=0.0, top_p=1.0,
                     top_k=0, seed=0, eos_token_ids=[])
        data = dict(request=query, status="PASS", finish_reason="length", token_ids=[token],
                    text=tokenizer.decode([token], skip_special_tokens=False), steps=[dict(token_id=token, logits=logits)])
        if not n:
            require(compare_generation_all(data, data)["status"] == "PASS", "无效基准")
            refs.append(data)
        else:
            check = rec["comparison"] = compare_generation_all(data, refs[i])
            row["warning_count"] += check["warning_count"]
            require(check["status"] == "PASS", f"第 {i} 轮输出不同")
            row["accepted_by"][check["accepted_by"]] += 1
    row.update(backend="Qwen3 FP16 / D2H "+records[0]["path"])
    times = [rec["ttft"] for rec in records[1:]]
    if policy in ("off","direct"):
        bases[n] = statistics.median(times), statistics.median(x["d2h"] for x in records[1:])
    row.update(stats(times, bases[n][0]))
    row.update(ttft_median_ms=row["median_ms"], ttft_p95_ms=row["p95_ms"],
               tokens_per_second=1000/row["median_ms"], ttft_samples_ms=times,
               change_from_idle=row["median_ms"]/bases[0][0]-1)
    if n:
        row["d2h"] = stats([x["d2h"] for x in records[1:]], bases[n][1])
        row["estimated_GB_s"] = (1 << 30)/row["d2h"]["median_ms"]/1e6
        row["intersection_ms"] = statistics.median(x["intersection"] for x in records[1:])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("build","model","output"):
        parser.add_argument("--"+k, type=lambda p: Path(p).resolve(), required=True)
    args = parser.parse_args()
    require(args.output.is_dir() and not (args.output/"summary.json").exists(), "需要独立目录")
    rows = [dict(case=f"{k}_{n}", status="SKIP", policy=k, count=n, accepted_by=Counter(),
                 warning_count=0, prompt_length=1024, output_tokens=1)
            for n in (0,16,64,256) for k in (("direct","kernel","auto") if n else ("off",))]
    here = Path(__file__).resolve()
    meta = dict(report_title="KV 第十九批 同卡并发卸载与推理", expected_case_count=len(rows),
                command=shlex.join([sys.executable,*sys.argv]), git=capture(["git","rev-parse","HEAD"]),
                gpu=capture(["nvidia-smi","--query-gpu=name,uuid,driver_version","--format=csv,noheader"]),
                cuda=capture([os.environ["CUDA_HOME"]+"/bin/nvcc","--version"]), model=str(args.model),
                seed=0, warmup=1, iterations=1, repeats=5, architecture="sm_70", build_commands=[],
                source_sha256={x.name:hashlib.sha256(x.read_bytes()).hexdigest()
                               for x in (here, here.with_name("hicache_busy.cpp"), args.model/"config.json")},
                report_description="每组新进程。一次预热、五轮首 Token 含 logits。每轮卸载前预热一批，正式总量 1 GiB，按同批量 Direct 对照。")
    save_report(args.output, rows, meta)
    try:
        from tokenizers import Tokenizer
        tokenizer = Tokenizer.from_file(str(args.model/"tokenizer.json"))
        build(args, meta, False, "hicache_busy.cpp")
    except Exception:
        traceback.print_exc()
        save_report(args.output, rows, dict(meta, build_error=traceback.format_exc(), execution_complete=False))
        return 1

    refs, bases = [], {}
    for i, row in enumerate(rows):
        print(f"[{i+1}/10]", row["case"], flush=True)
        try:
            if i and rows[0]["status"] != "PASS":
                row["reason"] = "缺少无缓存基准"
            else:
                execute(args, row, tokenizer, refs, bases)
                row["status"] = "PASS"
        except Exception:
            traceback.print_exc()
            row.update(status="FAIL", reason=traceback.format_exc())
        print(row["case"], row["status"], dict(row["accepted_by"]), row.get("median_ms"), flush=True)
        (args.output/(row["case"]+".json")).write_text(json.dumps(row, ensure_ascii=False, indent=2))
        status = save_report(args.output, rows, meta)
    print(meta["report_title"], sum(x["status"] == "PASS" for x in rows), "/", len(rows), status)
    return int(status != "PASS")


if __name__ == "__main__":
    sys.exit(main())

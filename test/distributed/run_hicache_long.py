#!/usr/bin/env python3
"""第十六批。线程版 Qwen3-1.7B 对照单卡 8192 Token 请求的 8064 Token CPU 命中。"""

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

PREFIX = 8064
PER_TOKEN = 56*2048


def report(path, record, tokenizer, n):
    r, i = divmod(n, 3)
    base = 100+4*r
    head = base+3 if i == 1 else base
    tail = base+(1,3,2)[i]
    require((record["first_id"], record["tail_id"]) == (head,tail), "输入不符")
    require(record["file"] == f"{r}_{i}.fp32", "输出位置不符")
    token = record["token"]
    logits = array("f", (path/record["file"]).read_bytes())
    query = dict(token_ids=[head]*PREFIX + [tail]*128, max_new_tokens=1, temperature=0.0,
                 top_p=1.0, top_k=0, seed=0, eos_token_ids=[])
    return dict(request=query, status="PASS", finish_reason="length", token_ids=[token],
                text=tokenizer.decode([token], skip_special_tokens=False), steps=[dict(token_id=token, logits=logits)])


def check_hit(name, record):
    d = Counter(record["delta"])
    reused = d["reused_tokens"]
    require(d["matched_tokens"] == PREFIX and reused % 128 == 0 and 0 <= reused <= PREFIX,
            f"实际命中范围不符 {d}")
    require(reused == record["cached"] and record["computed"] == 8192-reused, "复用或计算长度错误")
    require(d["reload_bytes"] == PER_TOKEN*reused and record["read_segments"] == 56*reused//128
            and not any(d[k] for k in ("reload_retries","reload_failures","offload_failures","reload_aborted")),
            f"回载物理量或路径异常 {record}")
    choice = "full" if reused == PREFIX else "partial" if reused else "recompute"
    require(d["decisions_"+choice] == 1 and sum(d["decisions_"+k] for k in
            ("full", "partial", "recompute")) == 1, "决策次数异常")
    if name == "dynamic":
        require(d["calibrated_choices"]+d["fallback_choices"] == 1, "缺少动态决策")
    else:
        require(reused == (PREFIX if name == "longest" else 0), "未走指定策略")
    record["decision"] = choice
    if record["bytes_ms"] > 0 and record["prefill_tokens_ms"] > 0:
        record.update(estimated_reload_ms=PER_TOKEN*PREFIX/record["bytes_ms"],
                      estimated_recompute_ms=PREFIX/record["prefill_tokens_ms"])


def execute(args, row, tokenizer, refs):
    name = row["case"]
    path = args.output/name
    path.mkdir()
    cmd = [str(args.output/"edges"), name, str(args.model), str(path)]
    row["command"] = shlex.join(cmd)
    with (path/"stdout.log").open("x") as out, (path/"stderr.log").open("x") as err:
        proc = subprocess.run(cmd, stdout=out, stderr=err, timeout=360)
    row["exit_code"] = proc.returncode
    require(not proc.returncode, f"{name} 退出码 {proc.returncode}，{(path/'stderr.log').read_text()[-300:]}")
    records = row["records"] = [json.loads(line) for line in (path/"requests.jsonl").read_text().splitlines()]
    require(len(records) == 18, "请求数不符")
    for n, rec in enumerate(records):
        data = report(path, rec, tokenizer, n)
        if name == "reference":
            require(not rec["cached"] and not rec["read_segments"] and not rec["write_segments"], "基准意外复用")
            require(compare_generation_all(data, data)["status"] == "PASS", "基准错误")
            refs.append(data)
        else:
            check = rec["comparison"] = compare_generation_all(data, refs[n])
            row["warning_count"] += check["warning_count"]
            require(check["status"] == "PASS", f"请求 {n} 输出不同")
            row["accepted_by"][check["accepted_by"]] += 1
            if n % 3 == 2:
                check_hit(name, rec)
            else:
                require(rec["cached"] == 0 and rec["write_segments"] > 0, "未重建缓存")
    if name != "reference":
        times = [x["ttft_ms"] for x in records[5::3]]
        require(len(times) == 5, "正式采样数量不符")
        row.update(stats(times, statistics.median(times)))
        row.pop("speedup")
        row.update(tokens_per_second=1000/row["median_ms"], ttft_median_ms=row["median_ms"],
                   ttft_p95_ms=row["p95_ms"], ttft_samples_ms=times)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("build","model","output"):
        parser.add_argument("--"+k, type=lambda p: Path(p).resolve(), required=True)
    args = parser.parse_args()
    require(args.output.is_dir() and not (args.output/"summary.json").exists(), "需要独立目录")
    rows = [dict(case=k, status="SKIP", backend="Qwen3 FP16 线程"+(" Direct" if k != "reference" else ""),
                 accepted_by=Counter(), warning_count=0, prompt_length=8192, output_tokens=1)
            for k in ("reference","recompute","longest","dynamic")]
    here = Path(__file__).resolve()
    meta = dict(report_title="KV 第十六批 长前缀 CPU 命中", expected_case_count=len(rows),
                command=shlex.join([sys.executable,*sys.argv]), git=capture(["git","rev-parse","HEAD"]),
                gpu=capture(["nvidia-smi","--query-gpu=name,uuid,driver_version","--format=csv,noheader"]),
                cuda=capture([os.environ["CUDA_HOME"]+"/bin/nvcc","--version"]), model=str(args.model),
                seed=0, warmup=1, iterations=1, repeats=5, architecture="sm_70", build_commands=[],
                source_sha256={x.name:hashlib.sha256(x.read_bytes()).hexdigest()
                               for x in (here, here.with_name("hicache_long.cpp"), args.model/"config.json")},
                report_description="每组新进程，预热一次，每轮新前缀。计重访至首 Token 含 logits，重算为基准。")
    save_report(args.output, rows, meta)
    try:
        from tokenizers import Tokenizer
        tokenizer = Tokenizer.from_file(str(args.model/"tokenizer.json"))
        build(args, meta, False, "hicache_long.cpp", trace_transfer=True)
    except Exception:
        traceback.print_exc()
        save_report(args.output, rows, dict(meta, build_error=traceback.format_exc(), execution_complete=False))
        return 1

    refs = []
    for i, row in enumerate(rows):
        print(f"[{i+1}/4]", row["case"], flush=True)
        try:
            if i and rows[0]["status"] != "PASS":
                row["reason"] = "缺少无缓存基准"
            else:
                execute(args, row, tokenizer, refs)
                if i and "median_ms" in rows[1]:
                    row["speedup"] = rows[1]["median_ms"]/row["median_ms"]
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

#!/usr/bin/env python3
"""第十一批 Qwen3.5-4B 权重生成。固定三次请求，核对快照边界、写入范围和再次生成。"""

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

from generation_alignment import compare_generation_top5
from run_hicache_edges import build, capture, require, save_report

CASES = ("reference", "prompt", "all")


def run_case(args, row, tokenizer, references):
    mode = row["case"]
    path = args.output/mode
    path.mkdir()
    command = [str(args.output/"edges"), mode, str(args.model), str(path)]
    row["command"] = shlex.join(command)
    with (path/"stdout.log").open("x") as out, (path/"stderr.log").open("x") as err:
        proc = subprocess.run(command, stdout=out, stderr=err, timeout=360)
    row["exit_code"] = proc.returncode
    require(proc.returncode == 0, f"{mode} 推理退出码 {proc.returncode}，详见独立进程日志")

    for name, start, size, length in (("first", 1010, 600, 201), ("evict", 2010, 897, 2), ("return", 1010, 600, 8)):
        data = json.loads((path/f"{name}.json").read_text())
        ids = list(range(start, start+size))
        require(data.pop("input") == ids and data["page_len"] == 128, f"{name} 输入或页长错误")
        data["request"] = dict(token_ids=ids, max_new_tokens=length, top_k=0, top_p=1.0,
                               temperature=0.0, eos_token_ids=[], seed=0)
        data["text"] = tokenizer.decode(data["token_ids"], skip_special_tokens=False)
        row["steps"][name] = data
        if mode == "reference":
            require(compare_generation_top5(data, data)["status"] == "PASS", "基准输出不完整")
            require(not data["positions"] and not data["host_positions"], "基准意外生成快照")
            references[name] = data
        else:
            check = data["comparison"] = compare_generation_top5(data, references[name])
            row["warning_count"] += check["warning_count"]
            require(check["status"] == "PASS", f"{name} 生成不一致")
            row["accepted_by"][check["accepted_by"]] += 1
        row["requests"] += 1

    if mode != "reference":
        first, evict, revisit = (row["steps"][name] for name in ("first", "evict", "return"))
        expected = [256,512] if mode == "prompt" else [256,512,768]
        require(first["positions"] == [256,512,768], f"GPU 快照位置 {first['positions']}")
        require(first["host_positions"] == expected, f"CPU 快照位置 {first['host_positions']}")
        require(evict["positions"] == [256,512,768], f"替换输入快照位置 {evict['positions']}")
        delta = row["delta"] = {k: revisit["counters"].get(k, 0) - evict["counters"].get(k, 0)
                                for k in evict["counters"].keys() | revisit["counters"].keys()}
        require(delta.get("reused_tokens", 0) > 0 and delta.get("reload_bytes", 0) > 0,
                f"第三次请求未实际回载 {delta}")
        require(not any(revisit["counters"].get(k, 0) for k in
                        ("reload_failures", "offload_failures", "reload_aborted", "offload_aborted")),
                "发生缓存故障")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("build", "output", "model"):
        parser.add_argument("--"+name, required=True, type=Path)
    args = parser.parse_args()
    args.build, args.output, args.model = args.build.resolve(), args.output.resolve(), args.model.resolve()
    require(args.output.is_dir() and not any((args.output/x).exists() for x in ("summary.json", "edges")),
            "需要独立结果目录")
    rows = [dict(case=x, status="SKIP", steps={}, backend="Qwen3.5 thread FP16", requests=0,
                 accepted_by=Counter(), warning_count=0) for x in CASES]
    src = Path(__file__).resolve()
    meta = dict(report_title="KV 第十一批 Qwen3.5-4B 整模", expected_case_count=len(rows),
                command=shlex.join([sys.executable,*sys.argv]), git=capture(["git","rev-parse","HEAD"]),
                gpu=capture(["nvidia-smi","--query-gpu=name,uuid,driver_version","--format=csv,noheader"]),
                cuda=capture([os.environ["CUDA_HOME"]+"/bin/nvcc","--version"]), model=str(args.model),
                seed=0, warmup=1, iterations=1, repeats=1, architecture="sm_70", build_commands=[],
                source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                               for p in (src, src.with_name("hicache_qwen35.cpp"), args.model/"config.json")},
                report_description="FP16，单卡，Prompt 600，生成 201 Token，换前缀后重访。禁用 MTP。")
    save_report(args.output, rows, meta)
    try:
        from tokenizers import Tokenizer
        tokenizer = Tokenizer.from_file(str(args.model/"tokenizer.json"))
        build(args, meta, False, "hicache_qwen35.cpp")
    except Exception:
        traceback.print_exc()
        save_report(args.output, rows, dict(meta, startup_error=traceback.format_exc(), execution_complete=False))
        return 1

    refs = {}
    for i, row in enumerate(rows, 1):
        print(f"[{i}/{len(rows)}]", row["case"], flush=True)
        try:
            if i > 1 and rows[0]["status"] != "PASS":
                row["reason"] = "无缓存基准未完成"
            else:
                run_case(args, row, tokenizer, refs)
                row["status"] = "PASS"
        except Exception:
            row.update(status="FAIL", reason=traceback.format_exc())
            traceback.print_exc()
        print(row["case"], row["status"], dict(row["accepted_by"]), flush=True)
        (args.output/(row["case"]+".json")).write_text(json.dumps(row, ensure_ascii=False, indent=2))
        status = save_report(args.output, rows, meta)
    print("KV 第十一批", sum(row["status"] == "PASS" for row in rows), "/", len(rows), status)
    return int(status != "PASS")


if __name__ == "__main__":
    sys.exit(main())

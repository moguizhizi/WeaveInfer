#!/usr/bin/env python3
"""第九批 Qwen3.5 快照接口测试。输入为指定 GPU 状态，无模型权重或生成。"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import sys
import traceback

from run_hicache_edges import ROOT, build, capture, execute, require, save_report

POLICIES = ("write_through", "write_through_selective", "write_back")
BACKENDS = ("direct", "kernel", "auto")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--build", required=True, type=Path)
    parser.add_argument("--only", nargs="+")
    args = parser.parse_args()
    args.output = args.output.resolve()
    args.build = args.build.resolve()
    cases = [f"{p}_{scope}_{io}" for p in POLICIES for scope in ("prompt", "all") for io in BACKENDS]
    cases += ["alignment", "legacy", "submit", "done"]
    require(len(set(cases)) == len(cases) <= 50, "用例数量或名称错误")
    if args.only:
        require(set(args.only) <= set(cases), "未知场景")
        cases = [x for x in cases if x in args.only]
    require(args.output.is_dir() and not any((args.output/x).exists() for x in ("summary.json","edges")),
            "需要独立结果目录")

    sources = [Path(__file__), Path(__file__).with_name("hicache_snapshots.cpp"),
               Path(__file__).with_name("run_hicache_edges.py"), ROOT/"src/hicache.cpp"]
    meta = dict(report_title="KV 第九批 Qwen3.5 快照接口", expected_case_count=len(cases),
                command=shlex.join([sys.executable,*sys.argv]), git=capture(["git","rev-parse","HEAD"]),
                gpu=capture(["nvidia-smi","--query-gpu=name,uuid,driver_version","--format=csv,noheader"]),
                cuda=capture([os.environ["CUDA_HOME"]+"/bin/nvcc","--version"]),
                source_sha256={x.name:hashlib.sha256(x.read_bytes()).hexdigest() for x in sources},
                seed=0, warmup=0, iterations=1, repeats=1, architecture="sm_70", build_commands=[],
                report_description="4 层 FP32 GPU 状态，1 层提供长度，页长 128，快照间隔 256 或按页。")
    rows = [dict(case=name, group="snapshots", backend="未执行", status="SKIP") for name in cases]
    save_report(args.output, rows, meta)
    try:
        build(args, meta, False, "hicache_snapshots.cpp", trace_transfer=True)
    except Exception:
        meta.update(build_error=traceback.format_exc(), execution_complete=False)
        traceback.print_exc()
        save_report(args.output, rows, meta)
        return 1

    for i, row in enumerate(rows, 1):
        try:
            execute(args, row, None)
            require(row["paths"] and row["compared_elements"] > 0, "缺少实际路径或张量")
            row["backend"] = " ".join(dict.fromkeys(row["paths"]))
            row["status"] = "PASS"
        except Exception:
            row.update(status="FAIL", reason=traceback.format_exc())
            traceback.print_exc()
        print(f"[{i}/{len(rows)}]", row["case"], row["status"], row.get("backend"), flush=True)
        (args.output/(row["case"]+".json")).write_text(json.dumps(row, ensure_ascii=False, indent=2))
        status = save_report(args.output, rows, meta)
    print("KV 第九批", sum(r["status"] == "PASS" for r in rows), "/", len(rows), status)
    return int(status != "PASS")


if __name__ == "__main__":
    sys.exit(main())

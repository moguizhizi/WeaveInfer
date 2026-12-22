#!/usr/bin/env python3
"""第十批。两卡分页 KV 与线性状态的共同恢复位置，构造状态，未加载权重。"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import sys
import traceback

from run_hicache_edges import ROOT, build, capture, execute, require, save_report

SCENES = ("common", "no_state", "state_hole", "page_1", "page_2", "page_3", "page_4",
          "page_5", "page_6", "shard_0", "shard_1", "shard_2", "shard_3")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--build", required=True, type=Path)
    parser.add_argument("--only", nargs="+")
    args = parser.parse_args()
    args.output = args.output.resolve()
    args.build = args.build.resolve()
    cases = list(SCENES)
    require(len(set(cases)) == len(cases) <= 50, "用例数量或名称错误")
    if args.only:
        require(set(args.only) <= set(cases), "未知场景")
        cases = [x for x in cases if x in args.only]
    require(args.output.is_dir() and not any((args.output/x).exists() for x in ("summary.json","edges")),
            "需要独立结果目录")

    sources = [Path(__file__), Path(__file__).with_name("hicache_joint.cpp"),
               Path(__file__).with_name("run_hicache_edges.py"), ROOT/"src/hicache.cpp"]
    meta = dict(report_title="KV 第十批混合模型共同前缀", expected_case_count=len(cases),
                command=shlex.join([sys.executable,*sys.argv]), git=capture(["git","rev-parse","HEAD"]),
                gpu=capture(["nvidia-smi","--query-gpu=name,uuid,driver_version","--format=csv,noheader"]),
                cuda=capture([os.environ["CUDA_HOME"]+"/bin/nvcc","--version"]),
                source_sha256={x.name:hashlib.sha256(x.read_bytes()).hexdigest() for x in sources},
                seed=0, warmup=0, iterations=1, repeats=1, architecture="sm_70", build_commands=[],
                report_description="两张 V100 各 K、V 池，6 页，每页 128 Token，另有两个线性层。")
    rows = [dict(case=name, group="joint", backend="Qwen3.5 线程准入", status="SKIP") for name in cases]
    save_report(args.output, rows, meta)
    try:
        build(args, meta, False, "hicache_joint.cpp")
    except Exception:
        meta.update(build_error=traceback.format_exc(), execution_complete=False)
        traceback.print_exc()
        save_report(args.output, rows, meta)
        return 1

    for i, row in enumerate(rows, 1):
        try:
            execute(args, row, None)
            row["status"] = "PASS"
        except Exception:
            row.update(status="FAIL", reason=traceback.format_exc())
            traceback.print_exc()
        print(f"[{i}/{len(rows)}]", row["case"], row["status"], row.get("reused_tokens"), flush=True)
        (args.output/(row["case"]+".json")).write_text(json.dumps(row, ensure_ascii=False, indent=2))
        status = save_report(args.output, rows, meta)
    print("KV 第十批", sum(r["status"] == "PASS" for r in rows), "/", len(rows), status)
    return int(status != "PASS")


if __name__ == "__main__":
    sys.exit(main())

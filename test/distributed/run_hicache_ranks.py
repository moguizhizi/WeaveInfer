#!/usr/bin/env python3
"""第五、六批 KV 双卡队列。每项交换领先设备，卸载和回载逐项留证。"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import sys
import traceback

from run_hicache_edges import ROOT, build, capture, execute, require, save_report

SCENES = {
    "offload": ("reserve", "spill", "promote", "fair", "saturate", "before_limit"),
    "reload": ("capacity", "source_gap", "target_gap", "contiguous"),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--build", required=True, type=Path)
    parser.add_argument("--only", nargs="+")
    args = parser.parse_args()
    args.output = args.output.resolve()
    args.build = args.build.resolve()
    cases = [f"{scene}_{rank}" for group in SCENES for scene in SCENES[group]
             for rank in ([0] if scene == "reserve" else [0, 1])]
    require(len(set(cases)) == len(cases) <= 50, "用例数量或名称错误")
    if args.only:
        require(set(args.only) <= set(cases), "未知场景")
        cases = [x for x in cases if x in args.only]
    require(args.output.is_dir() and not any((args.output/x).exists() for x in ("summary.json","edges")),
            "需要独立结果目录")

    sources = [Path(__file__), Path(__file__).with_name("hicache_ranks.cpp"),
               Path(__file__).with_name("run_hicache_edges.py"), ROOT/"src/hicache.cpp"]
    meta = dict(report_title="KV 第五、六批双卡队列", expected_case_count=len(cases),
                command=shlex.join([sys.executable,*sys.argv]), git=capture(["git","rev-parse","HEAD"]),
                gpu=capture(["nvidia-smi","--query-gpu=name,uuid,driver_version","--format=csv,noheader"]),
                cuda=capture([os.environ["CUDA_HOME"]+"/bin/nvcc","--version"]),
                source_sha256={x.name:hashlib.sha256(x.read_bytes()).hexdigest() for x in sources},
                seed=0, warmup=0, iterations=1, repeats=1, architecture="sm_70", build_commands=[],
                report_description="双卡各一套独立队列，每个分量 4096 字节。回载含目标间隙及保护区校验。")
    rows = []
    for name in cases:
        group = next(g for g in SCENES if name.rsplit("_", 1)[0] in SCENES[g])
        rows.append(dict(case=name, group=group, status="SKIP"))
    save_report(args.output, rows, meta)
    try:
        build(args, meta, False, "hicache_ranks.cpp")
    except Exception:
        meta.update(build_error=traceback.format_exc(), execution_complete=False)
        traceback.print_exc()
        save_report(args.output, rows, meta)
        return 1

    for i, row in enumerate(rows, 1):
        try:
            execute(args, row, None)
            path = "D2H/direct" if row["group"] == "offload" else "H2D/direct"
            require(set(row["paths"]) == {path} and all(row[k]["batches"] for k in ("gpu0", "gpu1")),
                    "双卡轨迹或实际后端不符")
            row["backend"] = path
            row["status"] = "PASS"
        except Exception:
            row.update(status="FAIL", reason=traceback.format_exc())
            traceback.print_exc()
        print(f"[{i}/{len(rows)}]", row["case"], row["status"], row.get("verified_bytes"), flush=True)
        (args.output/(row["case"]+".json")).write_text(json.dumps(row, ensure_ascii=False, indent=2))
        status = save_report(args.output, rows, meta)
    print("KV 双卡队列", sum(r["status"] == "PASS" for r in rows), "/", len(rows), status)
    return int(status != "PASS")


if __name__ == "__main__":
    sys.exit(main())

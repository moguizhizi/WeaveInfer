#!/usr/bin/env python3
"""第四批 KV 目录与写入。三种策略各五个独立场景，传输走真实 V100 D2H。"""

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
SCENES = ("rebind", "parallel", "priority", "allocation", "clear")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--build", required=True, type=Path)
    parser.add_argument("--only", nargs="+")
    select = parser.add_mutually_exclusive_group()
    select.add_argument("--order", action="store_true")
    select.add_argument("--append", action="store_true")
    args = parser.parse_args()
    args.output = args.output.resolve()
    args.build = args.build.resolve()
    scenes = ("fifo", "gap2", "snapshot") if args.order else SCENES
    cases = [s+"_"+p for s in scenes for p in POLICIES]
    if args.append:
        cases = [d+"_"+s for d in ("cpu","cuda") for s in ("mixed","lru","chain","tie")]
    require(len(set(cases)) == len(cases) <= 50, "用例数量或名称错误")
    if args.only:
        require(set(args.only) <= set(cases), "未知场景")
        cases = [x for x in cases if x in args.only]
    require(args.output.is_dir() and not any((args.output/x).exists() for x in ("summary.json","edges")),
            "需要独立结果目录")

    sources = [Path(__file__), Path(__file__).with_name("hicache_writes.cpp"),
               Path(__file__).with_name("run_hicache_edges.py"), ROOT/"src/hicache.cpp"]
    meta = dict(report_title="KV 第四批 CPU 副本识别与写入", expected_case_count=len(cases),
                command=shlex.join([sys.executable,*sys.argv]), git=capture(["git","rev-parse","HEAD"]),
                gpu=capture(["nvidia-smi","--query-gpu=name,uuid,driver_version","--format=csv,noheader"]),
                cuda=capture([os.environ["CUDA_HOME"]+"/bin/nvcc","--version"]),
                source_sha256={x.name:hashlib.sha256(x.read_bytes()).hexdigest() for x in sources},
                seed=0, warmup=0, iterations=1, repeats=1, architecture="sm_70", build_commands=[],
                report_description="每页 128 Token，单层 K/V 各 32 KiB，三槽。并发场景八个请求。")
    if args.order:
        meta.update(report_title="KV 第二十九批 三种策略的写入顺序",
                    report_description="同卡无缺口、先回收两页、同前缀页与等形状快照。每个对象有两个 32 KiB 分量。")
    if args.append:
        meta.update(report_title="KV 第三十批 追加写入页号与实际领页一致性",
                    report_description="混合页池、独立叶子、父子链及同龄页。每批追加到一个半满页并新领三页。")
    rows = [dict(case=name, group="writes", backend=name.split("_")[0] if args.append else "CUDA D2H direct",
                 status="SKIP") for name in cases]
    save_report(args.output, rows, meta)
    try:
        build(args, meta, False, "hicache_writes.cpp")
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
        print(f"[{i}/{len(rows)}]", row["case"], row["status"], row.get("submitted_slots"), flush=True)
        (args.output/(row["case"]+".json")).write_text(json.dumps(row, ensure_ascii=False, indent=2))
        status = save_report(args.output, rows, meta)
    print(meta["report_title"], sum(r["status"] == "PASS" for r in rows), "/", len(rows), status)
    return int(status != "PASS")


if __name__ == "__main__":
    sys.exit(main())

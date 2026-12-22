#!/usr/bin/env python3
"""第十四批。在正式缓存目录上核验卸载失败、过期保护、满载与独立引用。"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import traceback

from run_hicache_batch import BUILDS, capture, native_case, require, save_report

CASES = {"interrupt": ("submit", "done", "stale", "empty"),
         "saturated": ("saturated_release", "saturated_submit", "saturated_promote")}


def build(args, source, meta):
    target = BUILDS["queue"][0]
    files = args.build / "CMakeFiles" / (target+".dir")
    link = shlex.split((files/"link.txt").read_text())
    flags = dict(x.split(" = ", 1) for x in (files/"flags.make").read_text().splitlines() if " = " in x)
    options = sum((shlex.split(flags["CXX_"+k]) for k in ("DEFINES", "INCLUDES", "FLAGS")), [])
    matches = [i for i, x in enumerate(link) if x.endswith("/"+source.name+".o")]
    require(len(matches) == 1, "测试目标与构建不匹配")
    obj = str(args.output/(source.name+".o"))
    link[matches[0]] = obj
    link[link.index("-o")+1] = str(args.output/target)
    env = os.environ.copy()
    env.pop("LD_PRELOAD", None)
    for cmd in ([link[0], *options, "-c", str(source), "-o", obj], link):
        meta["build_commands"].append(shlex.join(cmd))
        subprocess.run(cmd, cwd=args.build, timeout=180, env=env, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("build", "output"):
        parser.add_argument("--"+key, required=True, type=lambda v: Path(v).resolve())
    parser.add_argument("--only", nargs="+", choices=sum(CASES.values(), ()))
    args = parser.parse_args()
    require(args.output.is_dir() and not (args.output/"summary.json").exists(), "需要独立目录")
    rows = [dict(case=name, group="queue", suite=suite, status="SKIP", backend="主机事件 / Direct")
            for suite, names in CASES.items() for name in names if not args.only or name in args.only]
    here = Path(__file__).resolve()
    source = here.with_name("hicache_queue_check.cpp")
    meta = dict(report_title="KV 第十四批 队列中断与满载", expected_case_count=len(rows),
                command=shlex.join([sys.executable, *sys.argv]), git=capture(["git","rev-parse","HEAD"]),
                gpu=capture(["nvidia-smi","--query-gpu=name,uuid,driver_version","--format=csv,noheader"]),
                cuda=capture([os.environ["CUDA_HOME"]+"/bin/nvcc","--version"]),
                seed=0, warmup=0, iterations=1, repeats=1, architecture="CPU", build_commands=[],
                source_sha256={x.name:hashlib.sha256(x.read_bytes()).hexdigest() for x in (here, source)},
                report_description="正式 C++ 目录和队列，主机完成事件，每个标号对应一个单字节任务。")
    save_report(args.output, rows, meta)
    try:
        build(args, source, meta)
    except Exception:
        traceback.print_exc()
        save_report(args.output, rows, dict(meta, build_error=traceback.format_exc(), execution_complete=False))
        return 1

    for num, row in enumerate(rows, 1):
        try:
            native_case(argparse.Namespace(build=args.output, output=args.output), row)
            row["status"] = "PASS"
        except Exception:
            row.update(status="FAIL", reason=traceback.format_exc())
            traceback.print_exc()
        print(f"[{num}/{len(rows)}]", row["case"], row["status"], row.get("verified_bytes"), flush=True)
        (args.output/(row["case"]+".json")).write_text(json.dumps(row, ensure_ascii=False, indent=2))
        status = save_report(args.output, rows, meta)
    print(meta["report_title"], sum(x["status"] == "PASS" for x in rows), "/", len(rows), status)
    return int(status != "PASS")


if __name__ == "__main__":
    sys.exit(main())

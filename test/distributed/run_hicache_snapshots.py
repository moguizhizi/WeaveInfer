#!/usr/bin/env python3
"""第九批构造状态，或第十五批用第十三批的真实 Qwen3.5 快照测试地址布局。"""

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
    parser.add_argument("--states-from", type=Path, help="第十三批通过的报告目录")
    args = parser.parse_args()
    args.output = args.output.resolve()
    args.build = args.build.resolve()
    cases = [f"{p}_{scope}_{io}" for p in POLICIES for scope in ("prompt", "all") for io in BACKENDS]
    cases += ["alignment", "legacy", "submit", "done"]
    if args.states_from:
        cases = [f"layout_{h}{d}_{io}" for h in (0,1) for d in (0,1) for io in BACKENDS]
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
        if args.states_from:
            origin = args.states_from.resolve()
            meta.update(report_title="KV 第十五批 真实状态地址布局",
                        report_description="卷积历史和递归状态共 48 个分量，逐字节检查源、目标与保护区。")
            report = json.loads((origin/"summary.json").read_text())
            require(report["complete"] and report["status"] == "PASS" and
                    (origin/"exit_code").read_text().strip() == "0", "独立停算未通过")
            row = next(x for x in report["cases"] if x["case"] == "stop_800_256")
            state = next(x for x in row["state_checks"] if x["position"] == 768)
            file = origin/row["case"]/"state_768.bin"
            digest = hashlib.sha256(file.read_bytes()).hexdigest()
            require(row["status"] == state["comparison"] == "PASS" and digest == state["sha256"]
                    and [x["bytes"] for x in state["layout"]] == [65536,1048576]*24, "输入校验失败")
            meta.update(state_file=str(file), state_sha256=digest, layout=state["layout"])
            os.environ["WEAVEINFER_TEST_STATE"] = str(file)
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
            if args.states_from:
                host, device = (int(x)*4096 for x in row["case"].split("_")[1])
                require(row["host_gap"] == host and row["device_gap"] == device
                        and row["verified_bytes"] == 2*state["bytes"] + 4*4096 + 47*(host+device),
                        "地址间隙或保护区校验量错误")
                row["command"] = f"WEAVEINFER_TEST_STATE={shlex.quote(str(file))} " + row["command"]
            row["backend"] = " ".join(dict.fromkeys(row["paths"]))
            row["status"] = "PASS"
        except Exception:
            row.update(status="FAIL", reason=traceback.format_exc())
            traceback.print_exc()
        print(f"[{i}/{len(rows)}]", row["case"], row["status"], row.get("backend"), flush=True)
        (args.output/(row["case"]+".json")).write_text(json.dumps(row, ensure_ascii=False, indent=2))
        status = save_report(args.output, rows, meta)
    print(meta["report_title"], sum(r["status"] == "PASS" for r in rows), "/", len(rows), status)
    return int(status != "PASS")


if __name__ == "__main__":
    sys.exit(main())

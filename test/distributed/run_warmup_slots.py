#!/usr/bin/env python3
"""联合预热前的并发槽位裁决。合成证据和已有 GPU 检查器分别运行。"""

import argparse
import json
import shlex
import sys
import traceback
from pathlib import Path

from run_process_tp import capture, run_case, save_report

SIZES = (1, 2, 4)
CASES = [(world, mask, "") for world in SIZES for mask in range(1 << world)]
FAULTS = ("missing", "rank", "first", "continued", "mask", "failed")


def fixture(world, mask, fault):
    """构造每卡的本地裁决及后续归约结果，按场景单独破坏一项证据。"""
    first = (mask & -mask).bit_length() - 1 if mask else world
    value = 0 if mask else sum(range(1, world + 1))
    ranks = [[rank, first, value] for rank in range(world)]
    if fault == "missing":
        ranks.pop()
    elif fault == "rank":
        ranks[-1][0] = 0
    elif fault == "first":
        ranks[-1][1] = world
    elif fault == "continued":
        ranks[-1][2] = 10
    elif fault == "mask":
        mask = 0
    return dict(backend="fixture", status="FAIL" if fault == "failed" else "PASS",
                world=world, mask=mask, ranks=ranks)


def verify(world, mask, data, native):
    """逐卡核对最小失败编号，并验证只有全部满足时才继续集合通信。"""
    if (data.get("status") != "PASS" or data.get("world") != world or data.get("mask") != mask
            or data.get("backend") != ("process/warmup-slots" if native else "fixture")
            or (native and not data.get("cuda_runtime"))):
        raise ValueError("invalid execution evidence")
    denied = [rank for rank in range(world) if mask & (1 << rank)]
    first = min(denied, default=world)
    total = 0 if denied else world * (world + 1) // 2
    if data.get("ranks") != [[rank, first, total] for rank in range(world)]:
        raise ValueError("invalid per-rank decision")


def main():
    """仅从后台入口接收独立目录，不编译检查器，异常时保留已完成部分的证据。"""
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--fixtures-only", action="store_true")
    mode.add_argument("--build", type=Path)
    parser.add_argument("--devices")
    parser.add_argument("--architecture")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    devices = [int(s) for s in args.devices.split(",")] if args.devices else []
    if args.build and (not args.architecture or len(devices) not in SIZES or
                       min(devices) < 0 or len(set(devices)) != len(devices)):
        parser.error("请提供编译架构和 1、2 或 4 个不同设备编号")
    if args.fixtures_only and (devices or args.architecture):
        parser.error("合成记录不使用设备")
    out = args.output.resolve()
    if not out.is_dir() or (out / "summary.json").exists():
        parser.error("需要新的独立目录")

    cases = [case for case in CASES if not devices or case[0] <= len(devices)]
    if not devices:
        cases.extend((4, 10, fault) for fault in FAULTS)
    meta = dict(report_title="多卡预热槽位确认", expected_case_count=len(cases),
                report_description="逐卡核对 NCCL 结果" if devices else "仅验证合成记录",
                git=capture(["git", "rev-parse", "HEAD"]), command=shlex.join([sys.executable, *sys.argv]),
                gpu=capture(["nvidia-smi", "--query-gpu=name,uuid", "--format=csv,noheader"]) if devices else "未使用",
                cuda=capture(["nvidia-smi"]) if devices else "未使用", architecture=args.architecture or "未编译",
                warmup=0, iterations=1, repeats=1)
    rows = []
    for world, mask, fault in cases:
        name = "detect_" + fault if fault else f"slots_tp{world}_mask{mask}"
        row = dict(case=name, world=world, mask=mask, status="FAIL",
                   backend="process/warmup-slots" if devices else "fixture")
        try:
            if devices:
                cmd = [str(args.build.resolve() / "weaveinfer_warmup_slots_check"),
                       str(mask), *map(str, devices[:world])]
                data = run_case(name, cmd, out, 90)
                row["command"] = data["command"]
            else:
                data = fixture(world, mask, fault)
            row["evidence"] = data
            try:
                verify(world, mask, data, bool(devices))
            except ValueError as error:
                if not fault:
                    raise
                row["detected"] = str(error)
            else:
                if fault:
                    raise AssertionError("accepted invalid evidence: " + fault)
            row["status"] = "PASS"
        except Exception:
            row["reason"] = traceback.format_exc()
        rows.append(row)
        (out / (name + ".json")).write_text(json.dumps(row, indent=2))
        status = save_report(out, rows, meta)
    return int(status != "PASS")


if __name__ == "__main__":
    sys.exit(main())

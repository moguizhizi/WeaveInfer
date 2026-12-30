#!/usr/bin/env python3
"""通过独立的 Qwen3.5 稠密进程组验证混排、指定卡只读查询及归还。"""

import argparse
import json
import shlex
import sys
import traceback
from pathlib import Path

from run_process_tp import capture, run_case, save_report

FAULTS = ("devices", "capacity", "missing", "rank", "computed", "pages", "slots", "out_of_range",
          "sample_count", "sample_bool", "shutdown", "status", "backend", "vocab", "rank_bool", "device_bool")


def verify(data, devices):
    """核对实际参与设备顺序、容量、逐卡快照和整组退出证据。"""
    if (data.get("status") != "PASS" or data.get("backend") != "process/qwen35-group"
            or data.get("shutdown") is not True or data.get("devices") != devices
            or any(type(device) is not int for device in data["devices"])):
        raise ValueError("wrong backend, devices or shutdown")
    pages = data.get("capacity")
    if (not isinstance(pages, list) or len(pages) != len(devices)
            or any(type(p) is not int or p < 16 for p in pages)):
        raise ValueError("invalid worker capacity")
    if (data.get("states") != [[rank, 3, 2, 2] for rank in range(len(devices))]
            or any(type(v) is not int for row in data["states"] for v in row)):
        raise ValueError("incorrect rank, progress or active allocations")
    vocab, samples = data.get("vocab"), data.get("samples")
    if (type(vocab) is not int or not 1003 < vocab <= 250000 or not isinstance(samples, list) or len(samples) != 4
            or any(type(s) is not int or not 0 <= s < vocab for s in samples)):
        raise ValueError("incomplete sampling evidence")


def fixture(devices, fault):
    """模拟根卡回传的四步采样及各卡快照，单独注入某一处证据缺陷。"""
    data = dict(status="PASS", backend="process/qwen35-group", devices=devices, shutdown=True,
                capacity=[16 + r for r in range(len(devices))], vocab=5000, samples=[1, 2, 0, 4999],
                states=[[r, 3, 2, 2] for r in range(len(devices))])
    if fault in ("rank", "computed", "pages", "slots"):
        data["states"][-1][("rank", "computed", "pages", "slots").index(fault)] = 0
    elif fault == "rank_bool":
        data["states"][0][0] = False
    elif fault == "device_bool":
        data["devices"] = [False if device == 0 else device for device in devices]
    elif fault == "missing":
        data["states"].pop()
    elif fault == "capacity":
        data["capacity"][-1] = 15
    elif fault == "out_of_range":
        data["samples"][-1] = 5000
    elif fault == "sample_count":
        data["samples"].pop()
    elif fault == "sample_bool":
        data["samples"][0] = True
    else:
        data.update({"devices": dict(devices=devices[::-1]), "shutdown": dict(shutdown=False),
                     "backend": dict(backend="process/control-only"), "vocab": dict(vocab=0),
                     "status": dict(status="FAIL")}.get(fault, {}))
    return data


def main():
    """从后台入口分别运行合成证据或已有设备产物，不触发编译。"""
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--fixtures-only", action="store_true")
    mode.add_argument("--build", type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--architecture")
    parser.add_argument("--devices")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    devices = [int(v) for v in args.devices.split(",")] if args.devices else []
    if args.build and (not args.model or not args.architecture or len(devices) not in (2, 4)
                       or len(set(devices)) != len(devices) or min(devices) < 0):
        parser.error("指定已有产物、模型、编译架构及 2 或 4 个可见设备")
    if args.fixtures_only and (devices or args.model or args.architecture):
        parser.error("合成模式不使用模型或设备")
    out = args.output.resolve()
    if not out.is_dir() or (out / "summary.json").exists():
        parser.error("需要新的独立目录")

    cases = [(size, "") for size in (2, 4) if not devices or size <= len(devices)]
    if not devices:
        cases.extend((4, fault) for fault in FAULTS)
    meta = dict(report_title="Qwen3.5 稠密进程组控制", expected_case_count=len(cases),
                report_description="只核对跨卡进度、采样与释放，不对比 TP1 生成精度。" if devices else "仅合成记录。",
                git=capture(["git", "rev-parse", "HEAD"]), command=shlex.join([sys.executable, *sys.argv]),
                model=str(args.model), seed=0, gpu=capture(["nvidia-smi", "--query-gpu=name,uuid",
                "--format=csv,noheader"]) if devices else "未使用", cuda=capture(["nvidia-smi"]) if devices else "未使用",
                architecture=args.architecture or "未编译", warmup=int(bool(devices)), iterations=1, repeats=1)
    rows = []
    for world, fault in cases:
        name = "detect_" + fault if fault else f"qwen35_tp{world}_mixed_query"
        selected = devices[:world] if devices else list(reversed(range(world)))
        row = dict(case=name, status="FAIL", world=world, shape=[2, 3], devices=selected,
                   backend="process/qwen35-group" if devices else "fixture")
        try:
            if devices:
                build = args.build.resolve()
                command = [str(build / "weaveinfer_qwen35_group_check"), str(build / "weaveinfer_tp_worker"),
                           str(args.model.resolve()), *map(str, selected), "--long-mixed"]
                row["chunk_shape"] = [1, 512]
                data = run_case(name, command, out, 600)
                row["command"] = data["command"]
            else:
                data = fixture(selected, fault)
            row["evidence"] = data
            try:
                verify(data, selected)
                if devices:
                    samples = data.get("chunk_samples")
                    if (data.get("chunk_progress") != [[i, 3, 1, 512, 4] for i in range(world)]
                            or data.get("cleared") is not True or not isinstance(samples, list) or len(samples) != 2
                            or any(type(token) is not int or not 0 <= token < data["vocab"] for token in samples)):
                        raise ValueError("wrong mixed progress, sampling or cache clear")
            except ValueError as error:
                if not fault:
                    raise
                row["detected"] = str(error)
            else:
                if fault:
                    raise AssertionError("accepted " + fault)
            row["status"] = "PASS"
        except Exception:
            row["reason"] = traceback.format_exc()
        rows.append(row)
        (out / (name + ".json")).write_text(json.dumps(row, indent=2))
        status = save_report(out, rows, meta)
    return int(status != "PASS")


if __name__ == "__main__":
    sys.exit(main())

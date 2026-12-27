#!/usr/bin/env python3
"""独立核对分片查表、非本卡清零及各卡 FP16 SUM。仅使用已有检查器。"""
import argparse
import json
import math
from pathlib import Path
import shlex
import struct
import sys
import traceback

from run_process_tp import capture, run_case, save_report

# 逐卡明确给出有效行数，避免核对时重复调用实际的划分算法。
CASES = {
    "single_decode": ((15,), 0, 2048, (14,)),
    "single_prefill": ((16,), 0, 8, (0, 1, 15, 0, 8)),
    "single_narrow": ((7,), 0, 3, (6, 3, 0)),
    "single_oob": ((7,), 8, 7, (0, 7, 6)),
    "single_negative": ((7,), 0, 8, (-1,)),
    "single_fraction": ((7,), 0, 8, (1.5,)),
    "single_nan": ((7,), 0, 8, (float("nan"),)),
    "single_infinity": ((7,), 0, 8, (float("inf"),)),
    "tp2_equal": ((8, 8), 0, 8, (0, 7, 8, 15)),
    "tp2_uneven": ((8, 7), 0, 11, (14, 0, 8, 7, 8)),
    "tp2_aligned": ((4, 3), 4, 2048, (0, 3, 4, 6)),
    "tp2_idle_rank": ((4, 3), 4, 8, (4, 5, 6, 4)),
    "tp2_padding_oob": ((4, 3), 4, 8, (6, 7, 0)),
    "tp4_equal": ((3, 3, 3, 3), 0, 8, (7,)),
    "tp4_uneven": ((251, 250, 250, 250), 0, 5, (0, 250, 251, 500, 501, 750, 751, 1000)),
    "tp4_aligned": ((251, 250, 250, 250), 251, 8, (1000, 0, 501, 750, 751, 251, 500, 250)),
    "tp4_multiple_extra": ((3, 3, 2, 2), 3, 9, (0, 2, 3, 5, 6, 7, 8, 9)),
    "tp4_one_each": ((1, 1, 1, 1), 1, 8, (3, 0, 2, 1)),
}
FAULTS = {"wrong_owner": "nonowner or invalid ID contributed to embedding", "truncated": "invalid output shape",
          "missing": "sum_0.bin", "bad_sum": "WARNING", "stale_error": "incorrect rejection count",
          "lost_error": "incorrect rejection count", "nonfinite": "nonfinite embedding"}


def vector(token, hidden):
    """/** 返回确定性的完整 FP16 行。每个通道都非零，行首唯一标识小型夹具中的 Token。 */"""
    return struct.pack(f"<{hidden}e", *(1 + (token + i) % 1536 for i in range(hidden)))


def prepare(directory, spec):
    """/** 单独保存全局 ID 与分片权重。填充行填入负值，不能作为合法向量出现。 */"""
    counts, rows, hidden, ids = spec
    (directory / "ids.bin").write_bytes(struct.pack(f"<{len(ids)}f", *ids))
    start = 0
    for rank, count in enumerate(counts):
        table = b"".join(vector(index, hidden) for index in range(start, start + count))
        table += struct.pack("<e", -5) * (hidden * ((rows or count) - count))
        (directory / f"weight_{rank}.bin").write_bytes(table)
        start += count


def simulate(directory, spec, fault):
    """/** 从本地权重文件取值并模拟求和，负向用例只破坏指定输出或拒绝标记。 */"""
    counts, _, hidden, ids = spec
    stride = hidden * 2
    merged = [0.0] * (len(ids) * hidden)
    rejected = False
    for rank, count in enumerate(counts):
        table = (directory / f"weight_{rank}.bin").read_bytes()
        result = bytearray()
        for index in ids:
            if not (0 <= index < sum(counts) and int(index) == index):
                rejected = True
                result.extend(bytes(stride))
                continue
            local = int(index) - sum(counts[:rank])
            result.extend(table[local * stride:(local + 1) * stride] if 0 <= local < count else bytes(stride))
        for i, (value,) in enumerate(struct.iter_unpack("<e", result)):
            merged[i] += value
        (directory / f"local_{rank}.bin").write_bytes(result)
    for rank in range(len(counts)):
        (directory / f"sum_{rank}.bin").write_bytes(struct.pack(f"<{len(merged)}e", *merged))

    path = directory / "sum_0.bin"
    if fault == "truncated":
        path.write_bytes(path.read_bytes()[:-2])
    elif fault == "missing":
        path.unlink()
    elif fault in ("bad_sum", "nonfinite"):
        path.write_bytes(struct.pack("<e", math.nan if fault == "nonfinite" else 9) + path.read_bytes()[2:])
    elif fault == "wrong_owner":
        path = directory / "local_1.bin"
        path.write_bytes(vector(0, hidden) + path.read_bytes()[stride:])
    return len(counts) if rejected != (fault in ("stale_error", "lost_error")) else 0


def verify(directory, spec, rejected, row):
    """/** 逐卡按全局表独立核对每个位置。精度差异单列告警，归属、拒绝或证据错误按功能故障处理。 */"""
    counts, _, hidden, ids = spec
    owners = [rank for rank, count in enumerate(counts) for _ in range(count)]
    valid = [0 <= token < len(owners) and token == int(token) for token in ids]
    if rejected != (0 if all(valid) else len(counts)):
        raise ValueError("incorrect rejection count")
    errors = []
    for rank in range(len(counts)):
        for phase in ("local", "sum"):
            actual = (directory / f"{phase}_{rank}.bin").read_bytes()
            if len(actual) != len(ids) * hidden * 2:
                raise ValueError("invalid output shape")
            for i, (token, ok) in enumerate(zip(ids, valid)):
                data = actual[i * hidden * 2:(i + 1) * hidden * 2]
                active = ok and (phase == "sum" or owners[int(token)] == rank)
                if not active and data != bytes(hidden * 2):
                    raise ValueError("nonowner or invalid ID contributed to embedding")
                if active and data == bytes(hidden * 2):
                    raise ValueError("missing owner embedding")
                want = vector(int(token), hidden) if active else bytes(hidden * 2)
                for column, ((x,), (y,)) in enumerate(zip(struct.iter_unpack("<e", data), struct.iter_unpack("<e", want))):
                    if not math.isfinite(x):
                        raise ValueError("nonfinite embedding")
                    if x != y and "first_difference" not in row:
                        row["first_difference"] = [rank, phase, i, column, x, y]
                    errors.append(abs(x - y))
    row.update(compared_elements=len(errors), max_abs_error=max(errors), mean_abs_error=math.fsum(errors) / len(errors),
               failed_elements=sum(e != 0 for e in errors), threshold=0,
               numeric_status="WARNING" if any(errors) else "PASS")


def main():
    """/** 后台分别执行参考夹具和设备验收，任何用例执行失败均保留部分报告并返回非零。 */"""
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--fixtures-only", action="store_true")
    mode.add_argument("--build", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--architecture")
    parser.add_argument("--devices", help="可见设备编号，例如 0,1,2,3")
    args = parser.parse_args()
    devices = [int(i) for i in args.devices.split(",")] if args.devices else []
    if args.build and (not args.architecture or len(devices) not in (1, 2, 4) or min(devices) < 0 or
                       len(devices) != len(set(devices))):
        parser.error("设备验收须指定编译架构和 1、2 或 4 个不同的设备编号")
    if args.fixtures_only and (devices or args.architecture):
        parser.error("夹具不使用设备")
    out = args.output.resolve()
    if not out.is_dir() or (out / "summary.json").exists():
        parser.error("需要新的独立目录")

    cases = {name: (spec, None) for name, spec in CASES.items() if not devices or len(spec[0]) <= len(devices)}
    if not devices:
        for fault in FAULTS:
            cases["detect_" + fault] = (CASES["tp2_padding_oob" if fault == "lost_error" else "tp2_equal"], fault)
    if len(cases) > 50:
        parser.error("用例超过 50 项")
    meta = dict(report_title="词表分片 FP16 查表和 SUM", expected_case_count=len(cases),
                report_description="核对局部结果及合并张量，夹具不执行设备算子。" if not devices else
                                   "使用正式查表算子和 NCCL SUM，不执行模型生成。",
                git=capture(["git", "rev-parse", "HEAD"]), command=shlex.join([sys.executable, *sys.argv]),
                gpu=capture(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"]) if devices else "未使用",
                cuda=capture(["nvidia-smi"]) if devices else "未使用", architecture=args.architecture or "未编译",
                warmup=0, iterations=1, repeats=1)
    results = []
    for name, (spec, fault) in cases.items():
        counts, rows, hidden, ids = spec
        world = len(counts)
        directory = out / name
        row = dict(case=name, backend="fixtures" if not devices else "process/fp16-embedding",
                   dtype="FP16", shape=[len(ids), hidden], world=world, rows=rows, counts=counts, status="FAIL")
        try:
            directory.mkdir()
            prepare(directory, spec)
            if devices:
                command = [str(args.build.resolve() / "weaveinfer_vocabulary_check"), str(directory),
                           str(sum(counts)), str(hidden), str(rows), *map(str, devices[:world])]
                actual = run_case(name, command, out, 90)
                row["command"] = actual["command"]
                if (actual["status"] != "PASS" or actual.get("backend") != row["backend"] or
                        actual.get("world") != world or not actual.get("cuda_runtime")):
                    raise RuntimeError(actual.get("reason", "missing device evidence"))
                row["cuda_runtime"] = actual["cuda_runtime"]
                rejected = actual["rejected_ranks"]
            else:
                rejected = simulate(directory, spec, fault)
            row["rejected_ranks"] = rejected
            try:
                verify(directory, spec, rejected, row)
            except (ValueError, FileNotFoundError) as error:
                if not fault or fault == "bad_sum" or FAULTS[fault] not in str(error):
                    raise
                row["observed_error"] = str(error)
            else:
                if fault == "bad_sum":
                    if row["numeric_status"] != "WARNING" or row["failed_elements"] != 1:
                        raise AssertionError("missing numeric warning")
                elif fault:
                    raise AssertionError("undetected " + fault)
            row["status"] = "PASS"
        except Exception:
            row["reason"] = traceback.format_exc()
        results.append(row)
        (out / (name + ".json")).write_text(json.dumps(row, indent=2, ensure_ascii=False))
        save_report(out, results, meta)
    return int(save_report(out, results, meta) != "PASS")


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""从完整矩阵构造 Qwen3.5 输出列分片，分别核对 FP16 SUM 和残差输出。"""
import argparse
import json
import math
from pathlib import Path
import shlex
import struct
import sys
import traceback

from run_process_tp import capture, run_case, save_report

# 每个投影用例都覆盖单步和多个位置。宽度按 Q、线性 V 或激活后的 MLP 通道数给出。
WIDTHS = {
    "full_tp2": (16, 8), "full_tp2_copy": (8, 4), "full_tp4_copy": (4, 4, 8, 8),
    "linear_tp2": (8, 4), "linear_tp4": (8, 4, 4, 4),
    "mlp_tp2": (7, 6), "mlp_tp4": (4, 3, 3, 3),
}
FAULTS = {"truncated": "invalid shape", "missing": "sum_1.bin", "nonfinite": "nonfinite",
          "different_rank": "inconsistent ranks", "double_residual": "residual applied incorrectly",
          "missing_residual": "residual applied incorrectly", "wrong_sum": "WARNING"}


def pack(values):
    return struct.pack(f"<{len(values)}e", *values)


def read(path, count):
    raw = path.read_bytes()
    if len(raw) != count * 2:
        raise ValueError(f"invalid shape for {path.name}")
    result = struct.unpack(f"<{count}e", raw)
    if not all(map(math.isfinite, result)):
        raise ValueError("nonfinite " + path.name)
    return result


def prepare(directory, widths, tokens, hidden):
    """生成小整数的二进制分数，任意顺序的部分和与非零残差均能由 FP16 精确表示。"""
    width = sum(widths)
    inputs = [[((i * 13 + j * 3 + i * j) % 9 - 4) / 8 for j in range(width)] for i in range(tokens)]
    weights = [[((j * 7 + h * 3 + j * h) % 11 - 5) / 8 for j in range(width)] for h in range(hidden)]
    residual = [((i % 7) + 1) / 8 for i in range(tokens * hidden)]
    expected = [sum(a * b for a, b in zip(x, w)) for x in inputs for w in weights]
    (directory / "residual.bin").write_bytes(pack(residual))
    (directory / "reference.bin").write_bytes(pack(expected))
    start = 0
    for rank, size in enumerate(widths):
        for name, matrix in (("input", inputs), ("weight", weights)):
            part = [value for row in matrix for value in row[start:start + size]]
            (directory / f"{name}_{rank}.bin").write_bytes(pack(part))
        start += size
    return expected, residual


def simulate(directory, widths, tokens, hidden, residual, fault):
    """从逐卡文件独立计算局部乘积，检查证据损坏、重复残差和数值偏差能否被识别。"""
    merged = [0.] * len(residual)
    for rank, width in enumerate(widths):
        x = read(directory / f"input_{rank}.bin", tokens * width)
        w = read(directory / f"weight_{rank}.bin", hidden * width)
        for i in range(tokens):
            for h in range(hidden):
                merged[i * hidden + h] += math.fsum(x[i * width + j] * w[h * width + j] for j in range(width))

    if fault == "wrong_sum":
        merged[0] += 1
    copies = {"double_residual": 2, "missing_residual": 0}.get(fault, 1)
    result = [x + copies * y for x, y in zip(merged, residual)]
    for rank in range(len(widths)):
        (directory / f"sum_{rank}.bin").write_bytes(pack(merged))
        (directory / f"output_{rank}.bin").write_bytes(pack(result))
    path = directory / "sum_1.bin"
    if fault == "missing":
        path.unlink()
    elif fault == "truncated":
        path.write_bytes(path.read_bytes()[:-2])
    elif fault in ("nonfinite", "different_rank"):
        merged[-1] = math.inf if fault == "nonfinite" else merged[-1] + 1
        path.write_bytes(pack(merged))


def verify(directory, world, expected, residual, row):
    """以完整单卡数学结果为参考。残差次数与各卡一致性属于功能要求，投影值偏差单列告警。"""
    errors = []
    first = None
    for rank in range(world):
        merged, output = [read(directory / f"{phase}_{rank}.bin", len(expected)) for phase in ("sum", "output")]
        if rank and first != (merged, output):
            raise ValueError(f"inconsistent ranks 0 and {rank}")
        first = merged, output
        if pack([x + y for x, y in zip(merged, residual)]) != pack(output):
            raise ValueError(f"residual applied incorrectly on rank {rank}")
        for i, (x, y, want, skip) in enumerate(zip(merged, output, expected, residual)):
            for phase, actual, ref in (("sum", x, want), ("output", y, want + skip)):
                if actual != ref and "first_difference" not in row:
                    row["first_difference"] = [rank, phase, i, actual, ref]
                errors.append(abs(actual - ref))
    row.update(max_abs_error=max(errors), mean_abs_error=math.fsum(errors) / len(errors),
               failed_elements=sum(e != 0 for e in errors), threshold=0, compared_elements=len(errors),
               numeric_status="WARNING" if any(errors) else "PASS")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--fixtures-only", action="store_true")
    mode.add_argument("--build", type=Path, help="已有检查器目录")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--architecture")
    parser.add_argument("--devices")
    args = parser.parse_args()
    devices = [int(v) for v in args.devices.split(",")] if args.devices else []
    if args.build and (not args.architecture or len(devices) not in (2, 4) or
                       len(set(devices)) != len(devices) or min(devices) < 0):
        parser.error("请指定编译架构和两张或四张不同的设备")
    if args.fixtures_only and (devices or args.architecture):
        parser.error("夹具不使用设备")
    out = args.output.resolve()
    if not out.is_dir() or (out / "summary.json").exists():
        parser.error("需要新的独立目录")

    cases = [(f"{name}_t{t}", widths, t, None) for name, widths in WIDTHS.items()
             if not devices or len(widths) <= len(devices) for t in (1, 5)]
    if not devices:
        cases.extend(("detect_" + key, WIDTHS["full_tp2_copy"], 5, key) for key in FAULTS)
    meta = dict(report_title="稠密输出投影与残差", expected_case_count=len(cases),
                report_description="检查分片参考和证据校验。" if not devices else "检查本卡投影、组内求和与残差。",
                git=capture(["git", "rev-parse", "HEAD"]), command=shlex.join([sys.executable, *sys.argv]),
                gpu=capture(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"]) if devices else "未使用",
                cuda=capture(["nvidia-smi"]) if devices else "未使用", architecture=args.architecture or "未编译",
                warmup=0, iterations=1, repeats=1)
    results = []
    for name, widths, tokens, fault in cases:
        world, hidden = len(widths), 16
        directory = out / name
        row = dict(case=name, backend="fixtures" if not devices else "process/fp16-projection",
                   world=world, dtype="FP16", widths=widths, shape=[tokens, hidden], status="FAIL")
        try:
            directory.mkdir()
            expected, residual = prepare(directory, widths, tokens, hidden)
            if devices:
                command = [str(args.build.resolve() / "weaveinfer_qwen35_projection_check"), str(directory),
                           str(tokens), str(hidden), *(str(v) for pair in zip(devices, widths) for v in pair)]
                actual = run_case(name, command, out, 90)
                row["command"] = actual["command"]
                if (actual["status"] != "PASS" or actual.get("backend") != row["backend"] or
                        actual.get("world") != world or not actual.get("cuda_runtime")):
                    raise RuntimeError(actual.get("reason", "missing device evidence"))
                row["cuda_runtime"] = actual["cuda_runtime"]
            else:
                simulate(directory, widths, tokens, hidden, residual, fault)
            try:
                verify(directory, world, expected, residual, row)
            except (ValueError, FileNotFoundError) as exc:
                if not fault or FAULTS[fault] not in str(exc):
                    raise
                row["observed_error"] = str(exc)
            else:
                if fault == "wrong_sum":
                    if row["numeric_status"] != "WARNING" or row["failed_elements"] != 2 * world:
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

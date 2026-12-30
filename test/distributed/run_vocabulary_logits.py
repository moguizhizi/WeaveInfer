#!/usr/bin/env python3
"""逐位核对 TP 分数搬运顺序和固定抽样结果。夹具模式仅验证文件、参考和异常判定。"""
import argparse
import json
import math
from pathlib import Path
import shlex
import struct
import sys
import traceback

from run_process_tp import capture, run_case, save_report

# TP 规模、有效词表、本地额外填充、连续采样行数。覆盖全部 TP4 余数和最短分片。
SHAPES = [(1, 8, 0, 1), (1, 17, 3, 3), (2, 16, 2, 3), (2, 17, 0, 3),
          (4, 4, 0, 1), (4, 5, 2, 3), (4, 1001, 0, 3), (4, 258, 5, 3), (4, 1031, 1, 3)]
FAULTS = {"missing": "result_1.bin", "short": "result length", "padding": "score layout",
          "swapped": "score layout", "wrong_id": "sample ID", "stale": "score layout",
          "nonfinite": "nonfinite", "negative_zero": "score layout"}


def pack(values):
    return struct.pack(f"={len(values)}f", *values)


def prepare(directory, world, vocab, pad, rows):
    """先写完整参考，再按全局 ID 切片。分片尾填入比所有有效分数更高的值。"""
    expected = []
    for row in range(rows):
        scores = [-32.0 - j - row for j in range(vocab)]
        # 并列时按全局编号取前两项，首行中间项位于首尾两个分片之一以外（TP4）。
        for j in [0, vocab // 2, vocab - 1]:
            scores[j] = 0.0
        scores[0] = -0.0
        if row == 1:
            scores[-1] = 1.0
        if row == 2:
            scores[vocab // 2] = 2.0
        # 负分乘以系数、正分除以系数，两行都会改变末列的排名。
        if row == 3:
            scores[0], scores[vocab // 2], scores[-1] = -3.0, -0.5, -0.375
        if row == 4:
            scores[0], scores[vocab // 2], scores[-1] = 3.0, 1.0, 4.0
        expected.append(scores)
    (directory / "reference.bin").write_bytes(b"".join(map(pack, expected)))
    width, extra = divmod(vocab, world)
    start = 0
    for rank in range(world):
        stop = start + width + (rank < extra)
        (directory / f"input_{rank}.bin").write_bytes(b"".join(
            pack(scores[start:stop] + [10000.] * pad) for scores in expected))
        start = stop
    return expected


def choose(scores, mode):
    """用完整分数计算独立的贪心或固定 Top-K、Top-P 抽样参考。"""
    if mode == "penalty":
        scores = scores.copy()
        scores[-1] *= 2.0 if scores[-1] < 0 else 0.5
    order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
    if mode == "greedy":
        return order[0]
    weights = [math.exp(scores[i] - scores[order[0]]) for i in order[:3]]
    total = math.fsum(weights)
    end = next(i for i in range(1, 4) if math.fsum(weights[:i]) >= 0.61 * total)
    target = 0.78 * math.fsum(weights[:end])
    return next(order[i] for i in range(end) if math.fsum(weights[:i + 1]) > target)


def simulate(directory, world, vocab, pad, rows, mode, fault):
    """只从各卡输入文件重建通信矩阵。零填充与有效零分数同时存在，不能按值过滤。"""
    width = (vocab + world - 1) // world
    matrix = [[0.] * (width * world) for _ in range(rows)]
    for rank in range(world):
        content = (directory / f"input_{rank}.bin").read_bytes()
        (stride, remainder) = divmod(len(content), 4 * rows)
        count = stride - pad
        if remainder or not 0 < count <= width:
            raise ValueError("bad input stride")
        for i, row in enumerate(matrix):
            row[rank * width:rank * width + count] = struct.unpack_from(f"={count}f", content, 4 * stride * i)
    compact = [[row[r * width + j] for r in range(world)
                for j in range(vocab // world + (r < vocab % world))] for row in matrix]
    for rank in range(world):
        records = []
        for i, scores in enumerate(compact):
            token = choose(scores, mode)
            values = scores.copy()
            if rank and i == 0:
                if fault == "padding":
                    values[-1] = 10000.
                elif fault == "nonfinite":
                    values[-1] = math.inf
                elif fault == "negative_zero":
                    values[0] = 0.
                elif fault == "swapped":
                    values[1], values[2] = values[2], values[1]
                elif fault == "wrong_id":
                    token ^= 1
            records.append(struct.pack("=I", token) + pack(values))
        if rank and fault == "stale":
            records[-1] = records[0]
        (directory / f"result_{rank}.bin").write_bytes(b"".join(records))
    path = directory / "result_1.bin"
    if fault == "missing":
        path.unlink()
    elif fault == "short":
        path.write_bytes(path.read_bytes()[:-1])


def verify(directory, world, reference, mode, row, expected=None):
    """AllGather 只搬运字节。列错位、位模式变化和不同步的 ID 属于功能故障。"""
    vocab = len(reference[0])
    record = struct.Struct(f"=I{vocab}f")
    errors, ids = [], []
    if mode == "mtp":
        # 同分布、概率比接受、支持集分离、拒绝后仅 16 有正残差、截断到单项。
        expected = [0, 0, 8, 16, 16]
    if expected is None:
        expected = [choose(values, mode) for values in reference]
    # 固定 17 列的人工对照，避免模拟结果和参考同时遗漏重复惩罚时仍判通过。
    if mode == "penalty" and expected != [8, 0, 8, 16, 0]:
        raise ValueError(f"unexpected penalty reference IDs: {expected}")
    for rank in range(world):
        data = (directory / f"result_{rank}.bin").read_bytes()
        if len(data) != record.size * len(reference):
            raise ValueError(f"result length rank={rank}")
        actual = []
        for i, values in enumerate(reference):
            token, *scores = record.unpack_from(data, record.size * i)
            actual.append(token)
            if not all(map(math.isfinite, scores)):
                raise ValueError(f"nonfinite score rank={rank} row={i}")
            errors.extend(abs(a - b) for a, b in zip(scores, values))
            if pack(scores) != pack(values) and "first_difference" not in row:
                col = next(j for j, (x, y) in enumerate(zip(scores, values)) if pack([x]) != pack([y]))
                row["first_difference"] = [rank, i, col, scores[col], values[col]]
        ids.append(actual)
    row.update(expected_ids=expected, actual_ids=ids, max_abs_error=max(errors),
               mean_abs_error=math.fsum(errors) / len(errors), threshold=0, failed_elements=sum(e != 0 for e in errors),
               compared_elements=len(errors), numeric_status="WARNING" if any(errors) else "PASS")
    if "first_difference" in row:
        raise ValueError(f"score layout mismatch {row['first_difference']}")
    if any(tokens != expected for tokens in ids):
        raise ValueError(f"sample ID mismatch {ids} vs {expected}")


def matrix(devices):
    cases = [(s, m, None) for s in SHAPES if not devices or s[0] <= len(devices) for m in ("greedy", "top_p")]
    cases.extend(((world, 17, 3, 5), "penalty", None) for world in (1, 2, 4)
                 if not devices or world <= len(devices))
    if not devices:
        cases.extend((SHAPES[3], "top_p", fault) for fault in FAULTS)
    else:
        cases.extend(((world, 17, 3, 5), "mtp", None) for world in (1, 2, 4) if world <= len(devices))
        cases.append((SHAPES[0], "short_stride", None))
        if len(devices) >= 2:
            cases.append((SHAPES[3], "short_workspace", None))
    return cases


def run_suite(title, matrix, faults, simulate, verify, sizes=(1, 2, 4), *, prepare_inputs=prepare):
    """两类检查复用分片输入、原生入口、后台输出及失败报告。各自提供用例和证据规则。"""
    parser = argparse.ArgumentParser(description=title)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--fixtures-only", action="store_true")
    mode.add_argument("--build", type=Path, help="已有检查器目录")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--architecture")
    parser.add_argument("--devices")
    args = parser.parse_args()
    devices = [int(v) for v in args.devices.split(",")] if args.devices else []
    if args.build and (not args.architecture or len(devices) not in sizes or
                       len(set(devices)) != len(devices) or min(devices) < 0):
        parser.error(f"请指定编译架构和不同的设备，支持卡数 {sizes}")
    if args.fixtures_only and (devices or args.architecture):
        parser.error("夹具不使用设备")
    out = args.output.resolve()
    if not out.is_dir() or (out / "summary.json").exists():
        parser.error("需要新的独立目录")

    cases = matrix(devices)
    meta = dict(report_title=title, expected_case_count=len(cases),
                report_description="分片参考与证据检查。" if not devices else "逐卡核对实际分数和抽样结果。",
                git=capture(["git", "rev-parse", "HEAD"]), command=shlex.join([sys.executable, *sys.argv]),
                gpu=capture(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"]) if devices else "未使用",
                cuda=capture(["nvidia-smi"]) if devices else "未使用", architecture=args.architecture or "未编译",
                warmup=0, iterations=1, repeats=1)
    results = []
    for (world, vocab, pad, rows), mode, fault in cases:
        name = "detect_" + fault if fault else f"tp{world}_v{vocab}_r{rows}_pad{pad}_{mode}"
        directory = out / name
        row = dict(case=name, backend="fixtures" if not devices else "process/vocabulary-logits",
                   world=world, dtype="FP32", shape=[rows, vocab], mode=mode, pad=pad, status="FAIL")
        try:
            directory.mkdir()
            reference = prepare_inputs(directory, world, vocab, pad, rows)
            if devices:
                command = [str(args.build.resolve() / "weaveinfer_vocabulary_logits_check"), str(directory),
                           str(vocab), str(rows), str(pad), mode, *map(str, devices[:world])]
                actual = run_case(name, command, out, 90)
                row["command"] = actual["command"]
                if (actual["status"] != "PASS" or actual.get("backend") != row["backend"] or
                        actual.get("world") != world or actual.get("mode") != mode or not actual.get("cuda_runtime")):
                    raise RuntimeError(actual.get("reason", "missing device evidence"))
                row["cuda_runtime"] = actual["cuda_runtime"]
            else:
                simulate(directory, world, vocab, pad, rows, mode, fault)
            if not mode.startswith("short_"):
                try:
                    verify(directory, world, reference, mode, row)
                except (ValueError, FileNotFoundError) as exc:
                    if not fault or faults[fault] not in str(exc):
                        raise
                    row["observed_error"] = str(exc)
                else:
                    if fault:
                        raise AssertionError("undetected " + fault)
            row["status"] = "PASS"
        except Exception:
            row["reason"] = traceback.format_exc()
        results.append(row)
        (out / (name + ".json")).write_text(json.dumps(row, indent=2, ensure_ascii=False))
        save_report(out, results, meta)
    return int(save_report(out, results, meta) != "PASS")


if __name__ == "__main__":
    sys.exit(run_suite("全词表分数汇总与采样", matrix, FAULTS, simulate, verify))

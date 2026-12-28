#!/usr/bin/env python3
"""按原始文件位置核对 Qwen3.5 小型权重夹具、本卡读取或预热前设备权重，不运行生成。"""
import argparse
from collections import Counter, defaultdict
import json
import math
import os
from pathlib import Path
import re
import shlex
import struct
import sys
import traceback

from run_executor_contract import write_checkpoint
from run_process_tp import capture, run_case, save_report
from run_qwen35_config import adapt_checkpoint

ROOT = "model.language_model."
OPTIONS = {-1: 2, 1: 1, 32: 32, 99: 32, 0: None, -2: None}
CASES = (("flat", 1, 0), ("reverse", 1, 0), ("untied", 1, 0),
         ("tp2_groups", 2, 0), ("tp2_groups", 2, 1),
         ("tp2_rank1", 2, 0), ("tp2_rank1", 2, 1))


def fixture(directory, variant, world, *, adapt=None):
    """每个源元素取唯一非零值。混合精度用例让不同投影跨文件、跨源精度拼接。"""
    kind = "weights_sharded" if world > 1 else "weights_single"
    if adapt is None:
        def adapt(root, shapes):
            adapt_checkpoint("cfg_" + variant, root, shapes)
    write_checkpoint(directory, kind, adapt=adapt)
    serial = 0
    for path in sorted(directory.glob("*.safetensors")):
        source = path.read_bytes()
        header = json.loads(source[8:8 + struct.unpack_from("<Q", source)[0]])
        data = bytearray()
        for key, info in header.items():
            dtype = "BF16"
            if key.endswith(("up_proj.weight", "k_proj.weight", "in_proj_z.weight", "A_log")):
                dtype = "F32"
            elif key.endswith(("down_proj.weight", "conv1d.weight", "v_proj.weight", "in_proj_b.weight")):
                dtype = "F16"
            start = len(data)
            for _ in range(math.prod(info["shape"])):
                # BF16 格点均可用 FP16 精确表示，便于把位置错误和舍入误差区分开。
                bits = (0x3800 + serial) | (0x8000 if serial % 2 else 0)
                value = struct.unpack("<f", struct.pack("<I", bits << 16))[0]
                data.extend(struct.pack("<H", bits) if dtype == "BF16" else
                            struct.pack("<f" if dtype == "F32" else "<e", value))
                serial += 1
            info.update(dtype=dtype, data_offsets=[start, len(data)])
        encoded = json.dumps(header).encode()
        encoded += b" " * (-len(encoded) % 8)
        path.write_bytes(struct.pack("<Q", len(encoded)) + encoded + data)


def selected(key, shape, world, rank):
    """按两层夹具的独立参考布局枚举行列。TP2 的线性 Q、K、V 各自按半切分。"""
    rows, cols = shape[0], math.prod(shape[1:])
    if world == 1 or key.endswith("norm.weight"):
        return range(rows), range(cols)
    if key.endswith(("down_proj.weight", "o_proj.weight", "out_proj.weight")):
        return range(rows), range(rank * cols // 2, (rank + 1) * cols // 2)
    if key.endswith(("conv1d.weight", "in_proj_qkv.weight")):
        return [start + rank * half + i for start, half in ((0, 2), (4, 2), (8, 4))
                for i in range(half)], range(cols)
    if key.endswith(("k_proj.weight", "v_proj.weight")) and rows == 4:
        return range(rows), range(cols)
    half = (rows + 1) // 2
    return range(rank * half, min(rows, (rank + 1) * half)), range(cols)


def destination(key):
    """返回前向目标名及行拼接次序，扁平文本前缀统一到执行器使用的名称。"""
    if key.startswith("model.") and not key.startswith(ROOT):
        key = ROOT + key[len("model."):]
    for suffix, sources in (("self_attn.mergeqkv", ("q", "k", "v")),
                            ("linear_attn.in_proj_qkvzba", ("qkv", "z", "b", "a")),
                            ("mlp.gateup_proj", ("gate", "up"))):
        for i, source in enumerate(sources):
            group = suffix.split(".")[0]
            part = "in_proj_" + source if group == "linear_attn" else source + "_proj"
            field = f"{group}.{part}.weight"
            if key.endswith(field):
                return key[:-len(field)] + suffix + ".weight", i
    return key, 0


def reference(directory, world, rank, device, *, select=selected, extra_targets=0):
    """从磁盘独立解码每个预期元素，保留文件内字节位置及融合后形状。"""
    groups, positions = defaultdict(list), Counter()
    for path in directory.glob("*.safetensors"):
        source = path.read_bytes()
        start = 8 + struct.unpack_from("<Q", source)[0]
        cursor = start
        for key, info in json.loads(source[8:start]).items():
            begin, end = (start + n for n in info["data_offsets"])
            shape, dtype = info["shape"], info["dtype"]
            size = 4 if dtype == "F32" else 2
            if begin != cursor or end - begin != math.prod(shape) * size or end > len(source):
                raise AssertionError(f"invalid source interval {key} {shape}")
            cursor = end
            if key.startswith("model.visual."):
                continue
            target, order = destination(key)
            rows, columns = select(key, shape, world, rank)
            data = bytearray()
            for row in rows:
                offset = begin + (row * math.prod(shape[1:]) + columns[0]) * size
                positions[(key, offset, len(columns) * size)] += 1
                for column in columns:
                    at = begin + (row * math.prod(shape[1:]) + column) * size
                    raw = source[at:at + size]
                    if device:
                        if dtype == "BF16":
                            raw = b"\x00\x00" + raw
                        value = struct.unpack("<f" if len(raw) == 4 else "<e", raw)[0]
                        raw = struct.pack("<e" if len(shape) == 2 else "<f", value)
                    data.extend(raw)
            dims = [len(rows), len(columns)] if len(shape) == 2 else [len(rows), *shape[1:]]
            groups[target].append((order, dims, data))
        if cursor != len(source):
            raise AssertionError(f"unexpected tail in {path}")
    result = {}
    for key, parts in groups.items():
        dims = [sum(d[0] for _, d, _ in parts), *parts[0][1][1:]]
        result[key] = (dims, b"".join(data for _, _, data in sorted(parts)))
    if len(result) != 20 + extra_targets + int("lm_head.weight" in groups) or max(positions.values()) != 1:
        raise AssertionError("incomplete or overlapping reference")
    return result, positions


def verify(out, name, dump, expected, positions, rank, readers):
    """按实际读取记录检查源区间和并发线程，再核对每个目标的形状和完整内容。"""
    log = (out / (name + ".stderr.log")).read_text()
    threads = set(re.findall(rf"\[weight-read\] rank={rank} thread=(\d+)", log))
    observed = Counter()
    pattern = rf"\[weight-slice\] rank={rank} name=(\S+) offset=(\d+) rows=(\d+) stride=(\d+) width=(\d+)"
    for key, offset, rows, stride, width in re.findall(pattern, log):
        for i in range(int(rows)):
            observed[(key, int(offset) + i * int(stride), int(width))] += 1
    if observed != positions or len(threads) != readers:
        raise AssertionError(f"readers={threads}, missing={positions - observed}, unexpected={observed - positions}")
    if {f.stem for f in dump.glob("*.bin")} != set(expected):
        raise AssertionError("incorrect output tensor list")
    for key, (dims, data) in expected.items():
        actual = (dump / (key + ".bin")).read_bytes()
        shape = list(map(int, (dump / (key + ".dims")).read_text().split()))
        if dims != shape or data != actual:
            first = next((i for i, (a, b) in enumerate(zip(data, actual)) if a != b), min(len(data), len(actual)))
            raise AssertionError(f"{key} {shape} expected {dims}, first differing byte {first}")
    return dict(verified_bytes=sum(len(data) for _, data in expected.values()), readers=len(threads))


def check_options(out, threads, expected):
    """走真实入口的参数检查，使用本地配置，不创建推理会话。"""
    from weaveinfer.process_tp import validate_options
    from weaveinfer.util import make_normal_parser
    from weaveinfer.weight_offload import weight_reader_count

    directory = out / f"options_{threads}"
    write_checkpoint(directory, "weights_single")
    parser = make_normal_parser("weight reader options")
    args = parser.parse_args([str(directory), "--tp-backend", "process", "--tp", "1", "--threads", str(threads)])
    try:
        validate_options(args)
    except ValueError as exc:
        if expected is None and "--threads must be" in str(exc):
            return dict(observed_error=str(exc))
        raise
    if expected is None or weight_reader_count(args) != expected:
        raise AssertionError(f"invalid reader count for --threads {threads}")
    return dict(readers=expected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--fixtures-only", action="store_true")
    mode.add_argument("--build", type=Path)
    parser.add_argument("--devices", help="用已有 CUDA 检查器按 Rank 回读。单卡 0 覆盖 TP1，0,1 追加 TP2")
    parser.add_argument("--architecture", help="设备检查器实际编译的 CUDA 架构")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    out = args.output.resolve()
    devices = [] if args.devices is None else [int(d) for d in args.devices.split(",")]
    if devices and (args.fixtures_only or len(set(devices)) != len(devices) or len(devices) > 2 or min(devices) < 0):
        parser.error("设备核对需要 --build 和一到两个不重复的非负设备号")
    if devices and not args.architecture:
        parser.error("设备核对需要 --architecture 标明编译架构")
    if not out.is_dir() or (out / "summary.json").exists():
        parser.error("需要全新的结果目录")
    counts = (0,) if args.fixtures_only else (1, 3)
    cases = [case for case in CASES if not devices or case[1] <= len(devices)]
    backend = "fixtures" if args.fixtures_only else ("device" if devices else "host")
    options = OPTIONS if args.fixtures_only else {}
    faults = ("source_limit", "source_size", "slice_range", "partial_kernel", "writer_failure",
              "vocabulary_rank", "vocabulary_storage", "vocabulary_columns", "vocabulary_head") if backend == "host" else ()
    meta = dict(report_title="Qwen3.5 本卡权重 " + backend,
                expected_case_count=len(cases) * len(counts) + len(options) + len(faults),
                report_description=("仅验证夹具、参考数据与 Python 参数，不执行 C++。" if args.fixtures_only else
                                    "核对实际读取区间、线程数、目标形状和字节布局，不运行前向。"),
                git=capture(["git", "rev-parse", "HEAD"]), command=shlex.join([sys.executable, *sys.argv]),
                gpu=capture(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"]) if devices else "未使用",
                cuda=capture(["nvidia-smi"]) if devices else "未使用", architecture="未编译" if not args.build else "CPU",
                warmup=0, iterations=1, repeats=1)
    if devices:
        meta["architecture"] = args.architecture
    rows = []
    for mode in faults:
        name = "reject_" + mode
        try:
            directory = out / (name + "_fixture")
            fixture(directory, "tp2_rank1" if mode == "vocabulary_head" else "tp2_groups", 2)
            binary = args.build.resolve() / "weaveinfer_qwen35_weight_check"
            row = run_case(name, [str(binary), str(directory), str(out), "2", "0", "3", "0", mode], out, 30)
            if row["status"] == "PASS" and not row.get("observed_error"):
                raise AssertionError("missing rejection diagnostic")
        except Exception:
            row = dict(case=name, backend=backend, status="FAIL", reason=traceback.format_exc())
        rows.append(row)
        (out / (name + ".json")).write_text(json.dumps(row, indent=2, ensure_ascii=False))

    for threads, expected in options.items():
        name = f"options_threads_{threads}"
        row = dict(case=name, backend="process/options", status="FAIL")
        try:
            row.update(check_options(out, threads, expected), status="PASS")
        except Exception:
            row.update(reason=traceback.format_exc())
        rows.append(row)
        (out / (name + ".json")).write_text(json.dumps(row, indent=2, ensure_ascii=False))

    for variant, world, rank in cases:
        for readers in counts:
            name = f"{variant}_r{rank}_{backend}_readers{readers}"
            directory, dump = out / (name + "_fixture"), out / (name + "_actual")
            row = dict(case=name, backend=backend, status="FAIL")
            try:
                fixture(directory, variant, world)
                expected, positions = reference(directory, world, rank, bool(devices))
                # 夹具 TP1 有 16 行，TP2 有 15 行。直接枚举区间，避免沿用实现中的划分公式。
                total = 16 if world == 1 else 15
                ids = list(range(total) if world == 1 else (range(8) if rank == 0 else range(8, 15)))
                mapping = dict(total=total, begin=ids[0], count=len(ids), rows=len(ids), ids=ids)
                for key in (ROOT + "embed_tokens.weight", "lm_head.weight"):
                    if key in expected and expected[key][0] != [len(ids), 8]:
                        raise AssertionError(f"incorrect local vocabulary shape for {key}")
                size = sum(width for _, _, width in positions)
                if args.fixtures_only:
                    converted, other = reference(directory, world, rank, True)
                    if positions != other or sum(len(data) for _, data in expected.values()) != size:
                        raise AssertionError("independent source byte count mismatch")
                    row.update(status="PASS", source_bytes=size, tensors=len(converted), vocabulary=mapping)
                else:
                    dump.mkdir()
                    binary = "weaveinfer_qwen35_device_check" if devices else "weaveinfer_qwen35_weight_check"
                    command = [str(args.build.resolve() / binary), str(directory),
                               str(dump), str(world), str(rank), str(readers), str(devices[rank] if devices else 0)]
                    row = run_case(name, command, out, 60, environment=dict(os.environ, WEAVEINFER_WEIGHT_OFFLOAD_TRACE="1"))
                    if row["status"] == "PASS":
                        actual = json.loads((dump / "vocabulary.json").read_text())
                        if actual != mapping:
                            raise AssertionError(f"vocabulary mismatch: expected {mapping}, got {actual}")
                        row.update(vocabulary=actual)
                        if devices:
                            meta["cuda_runtime"] = row["cuda_runtime"]
                            expected_order = "FL" if variant == "reverse" else "LF"
                            if row.get("layer_order") != expected_order:
                                raise AssertionError(f"expected bound order {expected_order}, got {row.get('layer_order')}")
                        if not devices and row["source_bytes"] != size:
                            raise AssertionError("incorrect source byte count")
                        row.update(verify(out, name, dump, expected, positions, rank, readers))
            except Exception:
                row.update(status="FAIL", reason=traceback.format_exc())
            rows.append(row)
            (out / (name + ".json")).write_text(json.dumps(row, indent=2, ensure_ascii=False))
    return int(save_report(out, rows, meta) != "PASS")


if __name__ == "__main__":
    sys.exit(main())

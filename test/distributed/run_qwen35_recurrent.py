#!/usr/bin/env python3
"""检查 Qwen3.5 稠密 TP1 递归矩阵读写与转置。仅使用已有产物，由后台启动器调用。"""

import argparse
import json
import math
from pathlib import Path
import shlex
import struct
import sys
import traceback

import numpy as np

from run_process_tp import capture, save_report
from run_qwen35_conv import collect, steps

REQUESTS = ((1010, 4, 3),)
CHUNK_SIZE = 2
PLAN = tuple(steps(CHUNK_SIZE, REQUESTS))
HEADER = struct.Struct("=7Q")
REFERENCE = struct.Struct("=6Q")
# 与模型诊断事件对应。仅验证实际执行过的路径，不允许用普通单步替代预期的融合算子。
BEFORE, CONVERTED, CHUNK, SINGLE, FUSED, UNCHANGED = range(1, 7)


def filename(step):
    """首代请求的执行记录按上下文、起始位置、长度及阶段定位。"""
    ctx, start, count, phase = step
    return f"recurrent_{ctx}_1_{start}_{count}_{phase}.bin"


def read_matrix(stream, header, expected, shape, vk, where):
    """按物理布局读取一帧，将 FP16 位模式映射到统一的 [V头数,K,V] 逻辑坐标。"""
    data = stream.read(header.size)
    if len(data) != header.size or header.unpack(data) != expected:
        raise ValueError(f"invalid header {where}, expected {expected}, got {data.hex()}")
    size = 2 * math.prod(shape)
    data = stream.read(size)
    if len(data) != size:
        raise ValueError(f"truncated matrix {where}")
    bits = np.frombuffer(data, dtype=np.uint16)
    if not np.isfinite(bits.view(np.float16)).all():
        raise ValueError(f"non-finite matrix {where}")
    heads, key, value = shape
    return bits.reshape(heads, value, key).transpose(0, 2, 1) if vk else bits.reshape(shape)


def audit(directory, layers, shape, paths):
    """/**
     * 按真实前缀逐层核对转置时机、物理顺序与递归状态。
     * @param directory 进程记录目录，reference 子目录保存同前缀线程整段前向结果。
     * @param layers 配置给出的线性层号，按执行顺序排列。
     * @param shape 本卡 V 头数、K 维度、V 维度。
     * @param paths 每步预期的更新算子。合成用例可模拟可选转置不可用。
     * @return 布局和转置错误抛出异常。不同前向方式的数值差异按零阈值单独记录。
     */"""
    if not layers or len(shape) != 3 or min(shape) <= 0 or len(paths) != len(PLAN):
        raise ValueError("invalid recurrent plan")
    ref = directory / "reference"
    if {p.name for p in directory.glob("recurrent_*.bin")} != {filename(step) for step in PLAN}:
        raise ValueError("missing or extra steps")
    if {p.name for p in ref.glob("prefix_*.bin")} != {f"prefix_{i}.bin" for i in range(len(PLAN))}:
        raise ValueError("missing or extra references")

    size = 2 * math.prod(shape)
    previous = {}
    conversions = compared = failed = 0
    total = maximum = 0.0
    first = None
    for index, (step, path) in enumerate(zip(PLAN, paths)):
        end = step[1] + step[2]
        with (directory / filename(step)).open("rb") as proc, (ref / f"prefix_{index}.bin").open("rb") as thread:
            for layer in layers:
                where = f"step={index} layer={layer} shape={shape} path={path}"

                def frame(event, vk):
                    return read_matrix(proc, HEADER, (layer, event, *shape, vk, size), shape, vk,
                                       f"{where} event={event}")

                vk = path == FUSED
                if layer in previous:
                    old_vk, last = previous[layer]
                    if old_vk != vk or path == UNCHANGED:
                        before = frame(BEFORE, old_vk)
                        if not np.array_equal(before, last):
                            raise ValueError(f"stale state before conversion {where}")
                        after = frame(UNCHANGED if path == UNCHANGED else CONVERTED, vk)
                        if not np.array_equal(before, after):
                            raise ValueError(f"matrix bits changed during conversion {where}")
                        conversions += int(old_vk != vk)

                current = frame(SINGLE if path == UNCHANGED else path, vk)
                previous[layer] = vk, current
                reference = read_matrix(thread, REFERENCE, (layer, end, *shape, 0), shape, False, f"reference {where}")
                diff = np.abs(current.view(np.float16).astype(np.float32) -
                              reference.view(np.float16).astype(np.float32))
                compared += diff.size
                maximum = max(maximum, float(diff.max()))
                total += float(diff.sum(dtype=np.float64))
                failed += int(np.count_nonzero(diff))
                if failed and first is None:
                    coord = tuple(map(int, np.unravel_index((diff != 0).argmax(), shape)))
                    first = dict(prefix=end, layer=layer, head_k_v=coord,
                                 process=float(current.view(np.float16)[coord]),
                                 thread=float(reference.view(np.float16)[coord]))
            if proc.read(1) or thread.read(1):
                raise ValueError(f"extra data step={index}")

    return dict(slot_bytes=size, conversions=conversions, compared_elements=compared,
                max_abs_error=maximum, mean_abs_error=total / compared, failed_elements=failed,
                threshold=0.0, numeric_status="WARNING" if failed else "PASS", first_diff=first)


def fixture(directory, name):
    """构造可区分头号和矩阵行列的 FP16 样本，逐个注入结构、转置和数值故障。"""
    layers = (0, 2)
    shape = (2, 3, 3 if name in ("square", "square_no_transpose") else 4)
    size = math.prod(shape)
    ref = directory / "reference"
    ref.mkdir()
    paths = (CHUNK, CHUNK, FUSED, FUSED)
    if name == "plain":
        paths = (CHUNK, CHUNK, SINGLE, SINGLE)
    elif name == "unavailable":
        paths = (CHUNK, CHUNK, UNCHANGED, FUSED)
    elif name in ("reverse", "bad_reverse"):
        paths = (CHUNK, CHUNK, FUSED, SINGLE)

    def matrix(layer, step):
        return (np.arange(size) + layer * 128 + step * 32).astype(np.float16).reshape(shape)

    for i, step in enumerate(PLAN):
        with (directory / filename(step)).open("xb") as proc, (ref / f"prefix_{i}.bin").open("xb") as thread:
            for layer in layers:
                target = i == 2 and layer == 2

                def write(event, vk, data):
                    stored = data.swapaxes(1, 2) if vk else data
                    head = [layer, event, *shape, int(vk), size * 2]
                    if target and event == CONVERTED:
                        if name in ("no_transpose", "square_no_transpose"):
                            stored = data
                        if name == "signed_zero":
                            stored = stored.copy()
                            stored.flat[0] = -0.0
                        if name == "wrong_flag":
                            head[5] = 0
                    if target and event == FUSED:
                        if name == "layer":
                            head[0] += 1
                        if name == "shape":
                            head[3], head[4] = head[4], head[3]
                        if name == "bytes":
                            head[6] += 2
                        if name == "wrong_path":
                            head[1] = SINGLE
                        if name == "nonfinite":
                            stored = stored.copy()
                            stored.flat[0] = np.inf
                    proc.write(HEADER.pack(*head))
                    proc.write(stored.tobytes())

                data = matrix(layer, i)
                if layer == 2 and name == "signed_zero" and i == 1:
                    data.flat[0] = 0.0
                if i == 2 and name != "plain":
                    old = matrix(layer, 1)
                    if target and name == "signed_zero":
                        old.flat[0] = 0.0
                    if target and name == "stale":
                        old.flat[-1] += 1
                    write(BEFORE, False, old)
                    if name == "unavailable":
                        write(UNCHANGED, False, old)
                    elif not (target and name == "missing_conversion"):
                        write(CONVERTED, True, old)
                if i == 3 and name in ("reverse", "bad_reverse", "unavailable", "redundant"):
                    old = matrix(layer, 2)
                    write(BEFORE, name != "unavailable", old)
                    if name == "bad_reverse":
                        old.flat[-1] += 1
                    write(CONVERTED, name == "unavailable", old)
                write(SINGLE if paths[i] == UNCHANGED else paths[i], paths[i] == FUSED, data)

                end = step[1] + step[2] + int(target and name == "prefix")
                thread.write(REFERENCE.pack(layer, end, *shape, 0))
                if target and name == "rounding":
                    data[1, 0, 2] += 1
                if target and name == "bad_reference":
                    data.flat[0] = np.nan
                thread.write(data.tobytes())

    last = directory / filename(PLAN[-1])
    if name == "missing":
        last.unlink()
    if name == "missing_thread":
        (ref / "prefix_0.bin").unlink()
    if name == "truncated":
        last.write_bytes(last.read_bytes()[:-1])
    if name == "extra":
        last.write_bytes(last.read_bytes() + b"x")
    return layers, shape, paths


def main():
    """运行独立合成记录检查或正式进程与线程对照，保留所有失败证据。"""
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--fixtures-only", action="store_true")
    mode.add_argument("--build", type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--architecture")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    out = args.output.resolve()
    if not out.is_dir() or (out / "summary.json").exists():
        parser.error("需要独立结果目录")
    if args.build and not (args.model and args.architecture):
        parser.error("设备对照需要 --model 和 --architecture")

    cases = {"fused" if args.fixtures_only else "tp1_recurrent": ""}
    if args.fixtures_only:
        cases.update(square="", plain="", unavailable="", reverse="", rounding="",
                     missing="missing or extra steps", missing_thread="missing or extra references",
                     truncated="truncated matrix", extra="extra data", prefix="invalid header reference",
                     bad_reference="non-finite matrix reference", nonfinite="non-finite matrix step",
                     shape="invalid header", layer="invalid header", bytes="invalid header",
                     wrong_flag="invalid header", wrong_path="invalid header", stale="stale state",
                     no_transpose="matrix bits changed", square_no_transpose="matrix bits changed",
                     bad_reverse="matrix bits changed",
                     signed_zero="matrix bits changed", missing_conversion="invalid header", redundant="invalid header")
    meta = dict(report_title="Qwen3.5 线性注意力递归矩阵布局", expected_case_count=len(cases),
                report_description="合成记录核对。" if args.fixtures_only else "稠密 TP1 FP16 Eager 递归矩阵与线程前向对照。",
                git=capture(["git", "rev-parse", "HEAD"]), command=shlex.join([sys.executable, *sys.argv]),
                gpu=capture(["nvidia-smi", "--query-gpu=name,uuid", "--format=csv,noheader"]) if args.build else "未使用",
                cuda=capture(["nvidia-smi"]) if args.build else "未使用", architecture=args.architecture or "未编译",
                model=str(args.model), warmup=int(bool(args.build)), iterations=1, repeats=1, seed=0)
    rows = []
    for name, expected in cases.items():
        directory = out / name
        row = dict(case=name, backend="process/TP1" if args.build else "python/fixture", status="FAIL",
                   chunk_size=CHUNK_SIZE, dtype="FP16", cuda_graph=False)
        try:
            directory.mkdir(mode=0o700)
            if args.fixtures_only:
                layers, shape, paths = fixture(directory, name)
            else:
                layers, shape = collect(args, directory, row, CHUNK_SIZE, True, recurrent=True, requests=REQUESTS)
                decode = FUSED if shape[1] == 128 else SINGLE
                paths = (CHUNK, CHUNK, decode, decode)
            row.update(layers=layers, shape=shape, expected_events=paths)
            try:
                stats = audit(directory, layers, shape, paths)
            except ValueError as error:
                if not expected or expected not in str(error):
                    raise
                row.update(status="PASS", reason=str(error))
            else:
                if expected:
                    raise AssertionError(f"expected rejection: {expected}")
                if args.fixtures_only:
                    warning = int(name == "rounding")
                    compared = len(PLAN) * len(layers) * math.prod(shape)
                    conversions = {"plain": 0, "reverse": 4}.get(name, 2)
                    if (stats["slot_bytes"] != 2 * math.prod(shape) or stats["conversions"] != conversions or
                            stats["compared_elements"] != compared or stats["failed_elements"] != warning or
                            stats["max_abs_error"] != warning or stats["mean_abs_error"] != warning / compared or
                            stats["numeric_status"] != ("WARNING" if warning else "PASS") or
                            (warning and stats["first_diff"]["head_k_v"] != (1, 0, 2))):
                        raise AssertionError(f"unexpected statistics: {stats}")
                row.update(status="PASS", **stats)
        except Exception:
            row.update(reason=traceback.format_exc())
            traceback.print_exc()
        rows.append(row)
        (out / f"{name}.json").write_text(json.dumps(row, indent=2))
        status = save_report(out, rows, meta)
    return int(status != "PASS")


if __name__ == "__main__":
    raise SystemExit(main())

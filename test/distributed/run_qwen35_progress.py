#!/usr/bin/env python3
"""逐段对照 Qwen3.5 稠密进程的有效 KV 前缀、卷积窗口和递归矩阵，仅运行已有产物。"""

import argparse
import json
import math
from pathlib import Path
import shlex
import struct
import subprocess
import sys
import traceback

import numpy as np

from run_process_tp import capture, save_report
from run_qwen35_conv import collect, steps

# 第一条整段 Prefill，第二条分为 65、63，随后各执行两个 Decode，第二条跨过第 128 个位置。
REQUESTS = ((1000, 5, 3), (2000, 128, 3))
CHUNK = 65
PLAN = tuple(steps(CHUNK, REQUESTS))
RANGE = struct.Struct("=16s4Q")
KV = struct.Struct("=5Q")
CONV = struct.Struct("=4Q")
MATRIX = struct.Struct("=6Q")


def filename(step):
    ctx, start, count, phase = step
    return f"progress_{ctx}_1_{start}_{count}_{phase}.bin"


def tensor(stream, fmt, expected, shape, where, *, allow_vk=False):
    """/**
     * 检查段末张量的层号、有效位置和形状，按逻辑坐标返回 FP16 数组。
     * @param stream 单次执行或参考记录的二进制输入流。
     * @param fmt 当前分量的固定头格式。
     * @param expected 当前层和有效位置对应的预期头部。
     * @param shape 按配置及有效长度计算的逻辑形状。
     * @param where 出错时显示的区间、层号和分量。
     * @param allow_vk 是否允许把物理 [头,V,K] 矩阵还原到 [头,K,V]。
     * @return 完整有限的 FP16 张量。记录损坏时抛出异常。
     */"""
    data = stream.read(fmt.size)
    if len(data) != fmt.size:
        raise ValueError(f"short header {where}")
    fields = fmt.unpack(data)
    transposed = allow_vk and fields[-1] == 1
    if fields != expected and not (transposed and fields[:-1] == expected[:-1]):
        raise ValueError(f"wrong header {where}: got {fields}, expected {expected}")
    size = math.prod(shape) * 2
    data = stream.read(size)
    if len(data) != size:
        raise ValueError(f"short tensor {where}")
    values = np.frombuffer(data, dtype=np.float16)
    if not np.isfinite(values).all():
        raise ValueError(f"non-finite tensor {where}")
    if transposed:
        h, k, v = shape
        return values.reshape(h, v, k).transpose(0, 2, 1)
    return values.reshape(shape)


def cache_parts(kind, layer, end, kv, channels, matrix):
    """/**
     * 按模型层类型列出当前有效缓存的文件头和 FP16 逻辑形状。
     * @param kind 全注意力 F 或线性注意力 L。
     * @param layer 从零开始的模型层号。
     * @param end 已计算的前缀长度，单位为 Token。
     * @param kv 本卡 KV 头数和头维度。
     * @param channels 卷积通道数，窗口长度为四。
     * @param matrix 递归状态的逻辑形状 [头,K,V]。
     * @return 按设备记录顺序排列的各分量描述。
     */"""
    if kind == "F":
        return [(label, KV, (layer, end, n, *kv), (end, *kv)) for n, label in enumerate(("K", "V"))]
    return [("conv", CONV, (layer, end, channels, 4), (channels, 4)),
            ("state", MATRIX, (layer, end, *matrix, 0), matrix)]


def audit(directory, layout, results):
    """/**
     * 按实际执行输入核对每段的三类缓存，参考端从零开始整段前向。
     * @param directory 单次采集目录，reference 子目录保存线程模型的独立结果。
     * @param layout 模型层序、KV 头布局、卷积通道数、递归状态的逻辑布局。
     * @param results 正式进程返回的逐请求 UUID 和生成 Token，末次采样不参与本轮前向。
     * @return 各段各类张量的误差与首次差异。错位、历史被覆盖或证据缺失直接失败。
     */"""
    layers, kv, channels, matrix = layout
    if set(layers) != {"F", "L"} or len(kv) != 2 or len(matrix) != 3 or min(*kv, channels, *matrix) <= 0:
        raise ValueError("invalid hybrid layout")
    ref = directory / "reference"
    if {p.name for p in directory.glob("progress_*.bin")} != {filename(step) for step in PLAN}:
        raise ValueError("missing or extra progress traces")
    if {p.name for p in ref.glob("prefix_*.bin")} != {f"prefix_{i}.bin" for i in range(len(PLAN))}:
        raise ValueError("missing or extra prefix references")
    prefixes = (ref / "prefixes.ids").read_text().splitlines()
    if len(prefixes) != len(PLAN) + 1 or prefixes[0] != str(len(PLAN)):
        raise ValueError("incomplete reference inputs")
    if len(results) != len(REQUESTS) or len({r["uuid"] for r in results}) != len(results):
        raise ValueError("missing or duplicate request identities")

    old = {}
    details = []
    total = failed = 0
    first = None
    peak = error_sum = 0.0
    for index, step in enumerate(PLAN):
        ctx, start, count, phase = step
        end = start + count
        request = results[ctx - 1]
        initial, prompt, outputs = REQUESTS[ctx - 1]
        uid = bytes.fromhex(request["uuid"])
        if len(uid) != 16 or not any(uid) or len(request["token_ids"]) != outputs:
            raise ValueError(f"invalid request evidence ctx={ctx}")
        inputs = list(range(initial, initial + prompt)) + request["token_ids"][:-1]
        name = filename(step)
        if list(map(int, prefixes[index + 1].split())) != [end, *inputs[:end]]:
            raise ValueError(f"wrong reference input {name}")
        if not start:
            old.clear()
        with (directory / name).open("rb") as proc, (ref / f"prefix_{index}.bin").open("rb") as thread:
            if proc.read(RANGE.size) != RANGE.pack(uid, ctx, 1, start, end):
                raise ValueError(f"wrong UUID, generation or range {name}")
            if proc.read(4 * count) != struct.pack(f"={count}I", *inputs[start:end]):
                raise ValueError(f"wrong input tokens {name}")

            for layer, kind in enumerate(layers):
                for label, fmt, header, shape in cache_parts(kind, layer, end, kv, channels, matrix):
                    where = f"{name} layer={layer} {label} shape={shape}"
                    actual = tensor(proc, fmt, header, shape, where, allow_vk=label == "state")
                    target = tensor(thread, fmt, header, shape, "reference " + where)
                    if kind == "F":
                        key = layer, label
                        if start and not np.array_equal(actual[:start].view(np.uint16), old[key]):
                            raise ValueError(f"modified prior KV {where}")
                        old[key] = actual.view(np.uint16)

                    diff = np.abs(actual.astype(np.float32) - target.astype(np.float32))
                    num = int(np.count_nonzero(diff))
                    maximum = float(diff.max())
                    subtotal = float(diff.sum(dtype=np.float64))
                    detail = dict(ctx=ctx, phase=phase, start=start, end=end, layer=layer, part=label, shape=shape,
                                  compared_elements=diff.size, failed_elements=num, max_abs_error=maximum,
                                  mean_abs_error=subtotal / diff.size, numeric_status="WARNING" if num else "PASS")
                    if num:
                        pos = tuple(map(int, np.unravel_index((diff != 0).argmax(), shape)))
                        detail.update(position=pos, process=float(actual[pos]), reference=float(target[pos]))
                        if first is None:
                            first = detail
                    details.append(detail)
                    peak = max(peak, maximum)
                    failed += num
                    total += diff.size
                    error_sum += subtotal
            if proc.read(1) or thread.read(1):
                raise ValueError(f"trailing tensor data {name}")
    return dict(compared_steps=len(PLAN), compared_elements=total, failed_elements=failed,
                max_abs_error=peak, mean_abs_error=error_sum / total, numeric_status="WARNING" if failed else "PASS",
                threshold=0.0, first_diff=first, comparisons=details)


def fixture(directory, fault):
    """/**
     * 用两个请求和非方阵检查顺序、缓存归属、历史内容及数值告警。
     * @param directory 独立的用例输出目录。
     * @param fault 选定的故障名称，complete 表示完整记录。
     * @return 模拟模型布局和各请求的回执。
     */"""
    layout = ("LFFL", (2, 3), 6, (2, 3, 4))
    results = [dict(uuid=f"{i:032x}", token_ids=[i + 4, i + 5, i + 6]) for i in (1, 2)]
    ref = directory / "reference"
    ref.mkdir()
    prefixes = [str(len(PLAN))]
    for index, step in enumerate(PLAN):
        ctx, start, count, phase = step
        end = start + count
        change = ctx == 2 and start == 128
        base, prompt, _ = REQUESTS[ctx - 1]
        request = results[ctx - 1]
        ids = (list(range(base, base + prompt)) + request["token_ids"][:-1])[:end]
        prefixes.append(" ".join(map(str, [end, *ids])))
        if change and fault == "wrong_prefix":
            prefixes[-1] += " 42"
        with (directory / filename(step)).open("xb") as proc, (ref / f"prefix_{index}.bin").open("xb") as thread:
            uid = bytes.fromhex(request["uuid"])
            if change and fault == "wrong_token":
                ids[-1] += 1
            proc.write(RANGE.pack(bytes(16) if change and fault == "wrong_uuid" else uid,
                                  ctx, 1 + int(change and fault == "generation"), start,
                                  end + int(change and fault == "sample_counted")))
            proc.write(struct.pack(f"={count}I", *ids[start:]))
            for layer, kind in enumerate(layout[0]):
                for label in (("K", "V") if kind == "F" else ("conv", "state")):
                    if kind == "F":
                        header = KV.pack(layer, end, int(label == "V"), 2, 3)
                        data = np.arange(end * 6).reshape(end, 2, 3) + (label == "V") * 40
                    elif label == "conv":
                        header = CONV.pack(layer, end, 6, 4)
                        data = np.arange(24).reshape(6, 4) + end
                    else:
                        header = MATRIX.pack(layer, end, 2, 3, 4, 0)
                        data = np.arange(24).reshape(2, 3, 4) + end
                    data = (data + layer * 10 + ctx).astype(np.float16)
                    target = change and layer in (1, 3)
                    if target and fault == "bad_reference" and label == "V":
                        thread.write(header + np.full_like(data, np.nan).tobytes())
                    else:
                        thread.write(header + data.tobytes())
                    if label == "state" and phase == "decode":
                        header = MATRIX.pack(layer, end, 2, 3, 4, 1)
                        data = data.swapaxes(1, 2)
                    if target:
                        if fault == "old_" + label:
                            data.flat[0] += 1
                        if fault == "wrong_" + label:
                            header = header[:8] + struct.pack("=Q", end - 1) + header[16:]
                        if fault == "bad_flag" and label == "state":
                            header = MATRIX.pack(layer, end, 2, 3, 4, 2)
                        if fault == "nonfinite" and label == "conv":
                            data.flat[0] = np.inf
                        if fault == "layer" and label == "K":
                            header = KV.pack(layer + 1, end, 0, 2, 3)
                    if fault == "rounding" and ctx == 2 and start == 129 and layer == 1 and label == "V":
                        data[-1, 0, 0] += 1
                    proc.write(header + data.tobytes())
    (ref / "prefixes.ids").write_text("\n".join(prefixes) + "\n")
    last = directory / filename(PLAN[-1])
    if fault == "missing":
        last.unlink()
    if fault == "missing_ref":
        (ref / "prefix_1.bin").unlink()
    if fault == "truncated":
        last.write_bytes(last.read_bytes()[:-1])
    if fault == "trailing":
        last.write_bytes(last.read_bytes() + b"x")
    if fault == "duplicate":
        results[1]["uuid"] = results[0]["uuid"]
    return layout, results


def main():
    """/**
     * 分别运行合成证据检查、已有 C++ 主机检查器或正式 TP1 前向，并逐项保存报告。
     * @return 功能及证据完整性检查通过时返回 0，执行故障或证据不完整时返回 1。
     */"""
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--fixtures-only", action="store_true")
    group.add_argument("--build", type=Path)
    parser.add_argument("--host-only", action="store_true")
    parser.add_argument("--model", type=Path)
    parser.add_argument("--architecture")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    device = bool(args.build and not args.host_only)
    if args.host_only and (not args.build or args.model):
        parser.error("主机检查需要 --build，不能指定模型")
    if device and not (args.model and args.architecture):
        parser.error("设备检查需要 --model 和 --architecture")
    out = args.output.resolve()
    if not out.is_dir() or (out / "summary.json").exists():
        parser.error("需要独立结果目录")

    cases = {"tp1_progress" if device else "host_progress": ""}
    if args.fixtures_only:
        cases = dict(complete="", rounding="", old_conv="", old_state="",
                     missing="missing or extra progress", missing_ref="missing or extra prefix",
                     wrong_uuid="wrong UUID", generation="wrong UUID", duplicate="duplicate request",
                     sample_counted="wrong UUID", wrong_prefix="wrong reference input", wrong_token="wrong input tokens",
                     layer="wrong header", wrong_K="wrong header", wrong_V="wrong header", wrong_state="wrong header",
                     wrong_conv="wrong header", bad_flag="wrong header", old_K="modified prior KV", old_V="modified prior KV",
                     nonfinite="non-finite tensor", bad_reference="non-finite tensor reference",
                     truncated="short tensor", trailing="trailing tensor")
    backend = "process/TP1" if device else "C++/host" if args.host_only else "python/fixture"
    meta = dict(report_title="Qwen3.5 请求级三类缓存进度", expected_case_count=len(cases),
                report_description=backend + "，仅核对缓存写入与有效前缀。张量误差按零阈值单独告警。",
                command=shlex.join([sys.executable, *sys.argv]), git=capture(["git", "rev-parse", "HEAD"]),
                model=str(args.model), architecture=args.architecture or ("主机" if args.host_only else "未编译"),
                gpu=capture(["nvidia-smi", "--query-gpu=name,uuid", "--format=csv,noheader"]) if device else "未使用",
                cuda=capture(["nvidia-smi"]) if device else "未使用", warmup=int(device), iterations=1, repeats=1, seed=0)
    rows = []
    for name, expected in cases.items():
        directory = out / name
        row = dict(case=name, status="FAIL", backend=backend)
        try:
            directory.mkdir(mode=0o700)
            if args.host_only:
                cmd = [str(args.build.resolve() / "weaveinfer_qwen35_index_check"), "--progress"]
                row["command"] = shlex.join(cmd)
                with (directory / "stdout.log").open("x") as stdout, (directory / "stderr.log").open("x") as stderr:
                    row["exit_code"] = subprocess.run(cmd, stdout=stdout, stderr=stderr, timeout=30).returncode
                if row["exit_code"] or (directory / "stdout.log").read_text().strip() != "QWEN35_PROGRESS_PASS":
                    raise RuntimeError("C++ cache update check failed")
                row["status"] = "PASS"
            else:
                row.update(chunk_size=CHUNK, dtype="FP16", cuda_graph=False, plan=PLAN)
                if args.fixtures_only:
                    layout, row["results"] = fixture(directory, name)
                else:
                    layout = collect(args, directory, row, CHUNK, True, progress=True, requests=REQUESTS)
                row["layout"] = layout
                try:
                    stats = audit(directory, layout, row["results"])
                except ValueError as error:
                    if not expected or expected not in str(error):
                        raise
                    row.update(status="PASS", reason=str(error))
                else:
                    if expected:
                        raise AssertionError(f"expected rejection: {expected}")
                    if args.fixtures_only:
                        elements = sum(24 * (start + n) + 96 for _, start, n, _ in PLAN)
                        warning = int(name != "complete")
                        if (stats["compared_elements"] != elements or stats["failed_elements"] != warning or
                                stats["max_abs_error"] != warning or stats["mean_abs_error"] != warning / elements or
                                stats["numeric_status"] != ("WARNING" if warning else "PASS") or
                                (warning and stats["first_diff"]["part"] !=
                                 {"rounding": "V", "old_conv": "conv", "old_state": "state"}[name])):
                            raise AssertionError(f"unexpected statistics: {stats['first_diff']}")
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

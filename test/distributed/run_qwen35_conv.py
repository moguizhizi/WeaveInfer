#!/usr/bin/env python3
"""核对 Qwen3.5 稠密 TP1 的卷积活动窗口。仅使用已有产物，供后台启动器调用。"""

import argparse
from array import array
import json
import math
import os
from pathlib import Path
import shlex
import struct
import subprocess
import sys
import traceback

from run_process_tp import capture, save_report

# 每项依次为初始 Token、输入长度、生成长度。首个采样结果由最后一个 Prefill 分块产生。
REQUESTS = ((1010, 1, 5), (2020, 6, 3))
WINDOW = 4
HEADER = struct.Struct("=6Q")
REFERENCE = struct.Struct("=4Q")


def steps(chunk, requests=REQUESTS):
    """每个独立上下文从位置零开始，依次枚举分块和单步 Decode。"""
    for ctx, (_, prompt, outputs) in enumerate(requests, 1):
        for start in range(0, prompt, chunk):
            yield ctx, start, min(prompt - start, chunk), "prefill"
        for start in range(prompt, prompt + outputs - 1):
            yield ctx, start, 1, "decode"


def filename(ctx, start, count, phase):
    """首代请求的诊断文件名，包含 Worker 上下文、代次、逻辑范围和阶段。"""
    return f"conv_{ctx}_1_{start}_{count}_{phase}.bin"


def audit(directory, layers, channels, chunk, fused):
    """/**
     * 从 Token 优先的原始 QKV 逐通道重建固定窗口，逐位核对进程路径的真实存储。
     * @param directory 进程采集目录，reference 子目录保存同前缀的单次线程前向结果。
     * @param layers 配置给出的线性层号，按执行顺序排列。
     * @param channels TP1 本卡 Q、K、V 通道总数。
     * @param chunk 进程模型每个 Prefill 分块的上限。
     * @param fused 多 Token Prefill 预期是否启用融合卷积。
     * @return 活动窗口占用、逐位核对字节数和线程对照数值统计。结构或滚动错误抛出异常。
     */"""
    if not layers or channels <= 0 or chunk < 1:
        raise ValueError("invalid convolution layout")
    plan = list(steps(chunk))
    if {p.name for p in directory.glob("conv_*.bin")} != {filename(*s) for s in plan}:
        raise ValueError("missing or extra steps")
    ref = directory / "reference"
    # 线程对照以多 Token 整段 Prefill 独立重算。首个单 Token 直接检查三列零和一列真实投影。
    nref = sum(start + count >= 2 for _, start, count, _ in plan)
    if {p.name for p in ref.glob("prefix_*.bin")} != {f"prefix_{i}.bin" for i in range(nref)}:
        raise ValueError("missing or extra references")

    size = 2 * channels * WINDOW
    compared = failures = index = 0
    maximum = absolute = 0.0
    first = None
    for ctx, start, count, phase in plan:
        if start == 0:
            history = {layer: array("H", [0]) * (channels * WINDOW) for layer in layers}
        name = filename(ctx, start, count, phase)
        raw = (directory / name).read_bytes()
        rows = min(count, WINDOW)
        stride = HEADER.size + 2 * channels * rows + size
        if len(raw) != len(layers) * stride:
            raise ValueError(f"{name}: invalid process record size")
        end = start + count
        baseline = None
        if end >= 2:
            baseline = (ref / f"prefix_{index}.bin").read_bytes()
            index += 1
            if len(baseline) != len(layers) * (REFERENCE.size + size):
                raise ValueError(f"{name}: invalid thread record size")

        for i, layer in enumerate(layers):
            cursor = i * stride
            expected = layer, channels, WINDOW, rows, size, int(fused and count > 1)
            if HEADER.unpack_from(raw, cursor) != expected:
                raise ValueError(f"{name}: invalid layer, layout, allocation or path at layer {layer}")
            cursor += HEADER.size
            split = cursor + 2 * channels * rows
            projection = array("H", raw[cursor:split])
            actual = raw[split:split + size]
            if any((x & 0x7c00) == 0x7c00 for x in projection):
                raise ValueError(f"{name}: non-finite projection at layer {layer}")

            # 先保留没有被挤出的旧列，再按原始 QKV 的通道顺序从左到右填入本轮新列。
            window = history[layer]
            for slot in range(WINDOW - rows):
                window[slot::WINDOW] = window[slot + rows::WINDOW]
            for j in range(rows):
                window[WINDOW - rows + j::WINDOW] = projection[j * channels:(j + 1) * channels]
            if window.tobytes() != actual:
                offset = next(j for j, pair in enumerate(zip(window, array("H", actual))) if pair[0] != pair[1])
                raise ValueError(f"{name}: history mismatch layer={layer} channel={offset // WINDOW} slot={offset % WINDOW}")

            if baseline is None:
                continue
            offset = i * (REFERENCE.size + size)
            if REFERENCE.unpack_from(baseline, offset) != (layer, end, channels, WINDOW):
                raise ValueError(f"{name}: invalid thread prefix or layout at layer {layer}")
            offset += REFERENCE.size
            pairs = zip(struct.iter_unpack("=e", actual), struct.iter_unpack("=e", baseline[offset:offset + size]))
            for j, ((value,), (target,)) in enumerate(pairs):
                if not math.isfinite(target):
                    raise ValueError(f"{name}: non-finite thread reference at layer {layer}")
                delta = abs(value - target)
                absolute += delta
                maximum = max(maximum, delta)
                compared += 1
                if delta:
                    failures += 1
                    if first is None:
                        first = dict(context=ctx, end=end, layer=layer, channel=j // WINDOW,
                                     slot=j % WINDOW, actual=value, reference=target)

    return dict(compared_steps=index, compared_elements=compared, failed_elements=failures, threshold=0,
                max_abs_error=maximum, mean_abs_error=absolute / compared, first_difference=first,
                numeric_status="WARNING" if failures else "PASS", slot_bytes=size * len(layers),
                verified_bytes=size * len(layers) * len(plan))


def collect(args, directory, row, chunk, fused, *, recurrent=False, requests=REQUESTS, progress=False):
    """/**
     * 在正式常驻进程中顺序执行指定请求。卸载后再用线程后端逐段重算，避免同卡同时加载两份模型。
     * @param args 已有原生产物和模型路径。
     * @param directory 本用例独占目录。
     * @param row 保存真实请求、输出、设备和进程退出证据的报告行。
     * @param chunk Prefill 分块上限。
     * @param fused 多 Token Prefill 是否使用融合卷积。
     * @param recurrent 只采集递归矩阵时为真，默认只采集卷积窗口。
     * @param requests 依次提供起始 Token、输入长度和输出长度。
     * @param progress 采集段末三类缓存的有效前缀，参考进程使用各段的真实输入重新计算。
     * @return 线性层号列表和递归布局或卷积通道数。联合检查时返回层计划、KV、卷积和递归形状。
     */"""
    from run_qwen35_process import QWEN35_BACKEND, require, start_worker

    config = json.loads((args.model / "config.json").read_text())
    text = config.get("text_config", config)
    kinds = text.get("layer_types")
    layers = [i for i in range(text["num_hidden_layers"])
              if (kinds[i] == "linear_attention" if kinds else (i + 1) % text["full_attention_interval"] != 0)]
    channels = (2 * text["linear_num_key_heads"] * text["linear_key_head_dim"] +
                text["linear_num_value_heads"] * text["linear_value_head_dim"])
    require(text["linear_conv_kernel_dim"] == WINDOW, "unexpected convolution kernel")
    shape = (text["linear_num_value_heads"], text["linear_key_head_dim"], text["linear_value_head_dim"])
    for key in ("WEAVEINFER_TP", "WEAVEINFER_QWEN35_THREAD_TP", "WEAVEINFER_QWEN35_KV_TRACE_DIR",
                "WEAVEINFER_QWEN35_CONV_TRACE_DIR", "WEAVEINFER_QWEN35_RECURRENT_TRACE_DIR",
                "WEAVEINFER_QWEN35_INDEX_TRACE_DIR", "WEAVEINFER_QWEN35_PROGRESS_TRACE_DIR"):
        os.environ.pop(key, None)
    require(not (progress and recurrent), "conflicting cache probes")
    mode = "progress" if progress else "recurrent" if recurrent else "conv"
    trace_key = f"WEAVEINFER_QWEN35_{mode.upper()}_TRACE_DIR"
    os.environ[trace_key] = str(directory)
    os.environ.update(WEAVEINFER_PREFIX_CACHE="0", WEAVEINFER_CUDA_GRAPH="0", WEAVEINFER_QWEN35_ENABLE_MTP="0",
                      WEAVEINFER_SKIP_WARMUP="0",
                      WEAVEINFER_QWEN35_DISABLE_SINGLE_PREFILL_FUSED_CONV="0" if fused else "1")
    runner = start_worker(args.model.resolve(), args.build.resolve(), directory, chunk)
    streams = []
    try:
        ready = runner.ready
        row.update(ready=ready, inputs=[], results=[], layers=layers, channels=channels)
        require(ready["backend"] == runner.backend == QWEN35_BACKEND and ready["execution"] == "eager"
                and ready["chunked_prefill_size"] == chunk and len(ready["workers"]) == ready["model_load_count"] == 1,
                "unexpected Worker or chunk size")
        for token, prompt, outputs in requests:
            ids = list(range(token, token + prompt))
            request = dict(token_ids=ids, max_new_tokens=outputs, temperature=0.0, top_k=0, top_p=1.0,
                           seed=0, eos_token_ids=[])
            row["inputs"].append(request)
            result = runner.generate(request)
            row["results"].append(result)
            require(result["status"] == "PASS" and result["backend"] == QWEN35_BACKEND and
                    result["execution"] == "eager" and result["workers"] == ready["workers"] and
                    result["finish_reason"] == "length" and len(result["token_ids"]) == outputs and
                    all(0 <= t < text["vocab_size"] for t in result["token_ids"]), "invalid generation")
            streams.append(ids + result["token_ids"][:-1])
    finally:
        runner.close()
    row["shutdown"] = runner.session.shutdown
    require(row["shutdown"]["shutdown_complete"] and runner.state == "closed", "shutdown failed")

    ref = directory / "reference"
    ref.mkdir()
    prefixes = [streams[ctx - 1][:start + count] for ctx, start, count, _ in steps(chunk, requests) if start + count >= 2]
    with (ref / "prefixes.ids").open("x") as output:
        print(len(prefixes), file=output)
        for prefix in prefixes:
            print(len(prefix), *prefix, file=output)
    env = os.environ.copy()
    env.pop(trace_key)
    env.pop("WEAVEINFER_QWEN35_DISABLE_SINGLE_PREFILL_FUSED_CONV")
    command = [str(args.build.resolve() / "weaveinfer_qwen35_reference"), "reference",
               str(args.model.resolve()), str(ref), f"{mode}_tp1"]
    row["reference_command"] = shlex.join(command)
    with (ref / "stdout.log").open("x") as stdout, (ref / "stderr.log").open("x") as stderr:
        row["reference_exit_code"] = subprocess.run(command, env=env, stdout=stdout, stderr=stderr, timeout=600).returncode
    require(row["reference_exit_code"] == 0, "thread reference failed")
    if progress:
        order = "".join("L" if i in layers else "F" for i in range(text["num_hidden_layers"]))
        return order, (text["num_key_value_heads"], text["head_dim"]), channels, shape
    return layers, (shape if recurrent else channels)


def fixture(directory, fault, chunk, fused):
    """/**
     * 用两个非相邻层、六个通道构造逐步记录，按绝对位置直接生成参考值。
     * @param directory 本次用例目录。
     * @param fault 只在指定位置注入一种故障。
     * @param chunk 模拟的分块上限。
     * @param fused 多 Token 分块预期的执行路径。
     * @return 合成层号和通道数。
     */"""
    ref = directory / "reference"
    ref.mkdir()
    layers, channels = (0, 3), 6
    index = 0
    for ctx, start, count, phase in steps(chunk):
        result, baseline = bytearray(), bytearray()
        end = start + count
        rows = min(count, WINDOW)
        for layer in layers:
            def value(pos, channel):
                return 0 if pos < 0 else ctx * 500 + layer * 100 + pos * 10 + channel

            inputs = [value(pos, c) for pos in range(end - rows, end) for c in range(channels)]
            data = [value(pos, c) for c in range(channels) for pos in range(end - WINDOW, end)]
            size = len(data) * 2
            header = [layer, channels, WINDOW, rows, size, int(fused and count > 1)]
            target = data.copy()
            reference = [layer, end, channels, WINDOW]
            if ctx == 1 and end == 1 and layer == 0 and fault == "padding":
                data[0] = 1
            if ctx == 2 and end == 2 and layer == 0 and fault == "stale":
                data[1] = 999
            if ctx == 2 and end == 4 and layer == 3:
                if fault == "channels":
                    data[:8] = data[4:8] + data[:4]
                elif fault == "lost":
                    data[:2] = [0, 0]
                elif fault == "wrong_path":
                    header[5] ^= 1
                elif fault == "nonfinite":
                    inputs[0] = math.inf
            if ctx == 1 and end == 5 and layer == 3:
                if fault == "reverse":
                    data[:4] = data[:4][::-1]
                elif fault == "count":
                    header[3] += 1
                elif fault == "growth":
                    header[4] += 12
                elif fault == "layer":
                    header[0] = 0
                elif fault == "prefix":
                    reference[1] += 1
                elif fault == "rounding":
                    target[-1] += 1
                elif fault == "bad_reference":
                    target[0] = math.nan
            result += HEADER.pack(*header)
            result += struct.pack(f"={len(inputs) + len(data)}e", *inputs, *data)
            baseline += REFERENCE.pack(*reference) + struct.pack(f"={len(target)}e", *target)
        if not (fault == "missing" and ctx == 1 and end == 1):
            if fault == "truncated" and ctx == 1 and end == 4:
                result.pop()
            (directory / filename(ctx, start, count, phase)).write_bytes(result)
        if end >= 2:
            if not (fault == "missing_thread" and index == 2):
                (ref / f"prefix_{index}.bin").write_bytes(baseline)
            index += 1
    return layers, channels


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

    cases = {"fused": "", "unfused": "", "wide": ""}
    if args.fixtures_only:
        cases.update(rounding="", missing="missing or extra steps", truncated="process record size",
                     missing_thread="missing or extra references", prefix="invalid thread prefix",
                     bad_reference="non-finite thread", nonfinite="non-finite projection",
                     padding="history mismatch", stale="history mismatch", lost="history mismatch",
                     channels="history mismatch", reverse="history mismatch", count="invalid layer",
                     layer="invalid layer", growth="invalid layer", wrong_path="invalid layer")
    meta = dict(report_title="Qwen3.5 线性注意力卷积历史", expected_case_count=len(cases),
                report_description="合成记录核对。" if args.fixtures_only else "稠密 TP1 FP16 Eager 卷积历史与线程前向对照。",
                git=capture(["git", "rev-parse", "HEAD"]), command=shlex.join([sys.executable, *sys.argv]),
                gpu=capture(["nvidia-smi", "--query-gpu=name,uuid", "--format=csv,noheader"]) if args.build else "未使用",
                cuda=capture(["nvidia-smi"]) if args.build else "未使用", architecture=args.architecture or "未编译",
                model=str(args.model), warmup=int(bool(args.build)), iterations=1, repeats=1, seed=0)
    rows = []
    for name, expected in cases.items():
        directory = out / name
        chunk, fused = (5 if name == "wide" else 2), name != "unfused"
        row = dict(case=name, backend="process/TP1" if args.build else "python/fixture", status="FAIL",
                   chunk_size=chunk, fused_prefill=fused, window=WINDOW, dtype="FP16", cuda_graph=False)
        try:
            directory.mkdir(mode=0o700)
            layout = (fixture(directory, name, chunk, fused) if args.fixtures_only else
                      collect(args, directory, row, chunk, fused))
            try:
                stats = audit(directory, *layout, chunk, fused)
            except ValueError as error:
                if not expected or expected not in str(error):
                    raise
                row.update(status="PASS", reason=str(error))
            else:
                if expected:
                    raise AssertionError(f"expected rejection: {expected}")
                if args.fixtures_only:
                    warning = int(name == "rounding")
                    comparisons = 8 if name == "wide" else 9
                    if (stats["slot_bytes"] != 96 or stats["verified_bytes"] != (comparisons + 1) * 96 or
                            stats["compared_elements"] != comparisons * 48 or stats["failed_elements"] != warning or
                            stats["max_abs_error"] != warning or stats["mean_abs_error"] != warning / (comparisons * 48) or
                            stats["numeric_status"] != ("WARNING" if warning else "PASS")):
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

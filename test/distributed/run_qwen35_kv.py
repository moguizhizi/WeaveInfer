#!/usr/bin/env python3
"""在正式 TP1 进程中分别用 Decode 和分块 Prefill 写入同一前缀，核对首个 KV 页边界。"""

import argparse
import json
import math
import os
from pathlib import Path
import shlex
import struct
import sys
import traceback

from run_process_tp import capture, save_report

# 真正的推理顺序。请求 2 的输入等于请求 1 的原始输入加前两个实际输出。
STEPS = ((1, 0, 127, "prefill"), (1, 127, 1, "decode"), (1, 128, 1, "decode"),
         (2, 0, 127, "prefill"), (2, 127, 2, "prefill"))
HEADER = struct.Struct("=8i")


def file_name(context, start, count, phase):
    """本用例不开启抢占，所有请求使用第一代资源。"""
    return f"kv_{context}_1_{start}_{count}_{phase}.bin"


def audit(directory, layers, heads, width):
    """/**
     * 独立检验页表和页内存储。Prefill 写页属于同类型复制，必须逐位一致。
     * 融合 Decode 与重新 Prefill 的算子可能不同，两者的数值差异单独记录。
     * @param directory 当前会话独占的二进制记录目录。
     * @param layers 从模型配置取得的全注意力层号。
     * @param heads 本卡 KV 头数。
     * @param width 每头的通道数。
     * @return 完整比较结果。布局错误、写入损坏、数据缺失或非有限值均抛出异常。
     */"""
    if not layers or heads <= 0 or width <= 0:
        raise ValueError("invalid model layout")
    if {p.name for p in directory.glob("kv_*.bin")} != {file_name(*step) for step in STEPS}:
        raise ValueError("missing or extra KV steps")

    row_bytes = 2 * heads * width
    saved, pages, references = {}, {}, {}
    for context, start, count, phase in STEPS:
        name = file_name(context, start, count, phase)
        data = (directory / name).read_bytes()
        size = HEADER.size + row_bytes
        end = start + count
        expected = {(layer, value, pos, source) for layer in layers for value in (0, 1)
                    for pos in range(126, end) for source in (True, False)
                    if not source or (phase == "prefill" and pos >= start)}
        if len(data) != size * len(expected):
            raise ValueError(f"{name}: incorrect record size")

        for cursor in range(0, len(data), size):
            layer, value, pos, page, offset, capacity, h, d = HEADER.unpack_from(data, cursor)
            source = page == -1
            identity = layer, value, pos, source
            if identity not in expected or (h, d) != (heads, width):
                raise ValueError(f"{name}: unexpected row {identity} or head layout {(h, d)}")
            expected.remove(identity)
            raw = data[cursor + HEADER.size:cursor + size]
            if any(not math.isfinite(v) for v, in struct.iter_unpack("=e", raw)):
                raise ValueError(f"{name}: non-finite value at {identity}")
            key = context, layer, value, pos
            if source:
                if (offset, capacity) != (pos - start, count):
                    raise ValueError(f"{name}: invalid input position at {identity}")
                references[key] = raw
                continue

            logical, within = divmod(pos, 128)
            mapping = pages.setdefault(context, {})
            if not 0 <= page < capacity or offset != within:
                raise ValueError(f"{name}: invalid physical mapping at {identity}")
            if mapping.setdefault(logical, page) != page:
                raise ValueError(f"{name}: inconsistent page table at {identity}")
            if len(set(mapping.values())) != len(mapping):
                raise ValueError(f"{name}: aliased logical pages")
            if saved.setdefault(key, raw) != raw:
                raise ValueError(f"{name}: changed earlier KV at {identity}")
        if expected:
            raise ValueError(f"{name}: missing rows {expected}")

    for key, raw in references.items():
        if saved[key] != raw:
            raise ValueError(f"FP16 copy corrupted at {key}")

    # 以请求 2 的写页前 K/V 为参考，对照请求 1 的实际页。跨算子误差不改变生成判定。
    total = failures = 0
    maximum = absolute = 0.0
    first = None
    for layer in layers:
        for part in (0, 1):
            for pos in (126, 127, 128):
                a = saved[1, layer, part, pos]
                b = references[2, layer, part, pos]
                for channel, ((actual,), (reference,)) in enumerate(zip(struct.iter_unpack("=e", a),
                                                                         struct.iter_unpack("=e", b))):
                    error = abs(actual - reference)
                    total += 1
                    absolute += error
                    maximum = max(maximum, error)
                    if error > 0:
                        failures += 1
                        if first is None:
                            first = dict(layer=layer, part="KV"[part], position=pos, head=channel // width,
                                         channel=channel % width, actual=actual, reference=reference)
    return dict(pages=pages, compared_elements=total, verified_bytes=len(references) * row_bytes,
                max_abs_error=maximum, mean_abs_error=absolute / total, threshold=0,
                failed_elements=failures, numeric_status="WARNING" if failures else "PASS", first_difference=first)


def collect(args, directory, row):
    """/**
     * 两个请求通过同一个正式常驻 Worker 分别完成解码和同输入回放。
     * @param args 指定已有产物、模型及运行目录的命令行参数。
     * @param directory 本次运行专有的采样目录。
     * @param row 保存原始输入、输出、执行后端和关闭证据。
     * @return 配置确定的全注意力层和 TP1 头布局。
     */"""
    from run_qwen35_process import QWEN35_BACKEND, require, start_worker

    config = json.loads((args.model / "config.json").read_text())
    text = config.get("text_config", config)
    types = text.get("layer_types")
    layers = [i for i in range(text["num_hidden_layers"])
              if (types[i] == "full_attention" if types else (i + 1) % text["full_attention_interval"] == 0)]
    for name in ("WEAVEINFER_TP", "WEAVEINFER_QWEN35_THREAD_TP"):
        os.environ.pop(name, None)
    os.environ.update(WEAVEINFER_PREFIX_CACHE="0", WEAVEINFER_CUDA_GRAPH="0", WEAVEINFER_QWEN35_ENABLE_MTP="0",
                      WEAVEINFER_SKIP_WARMUP="0", WEAVEINFER_QWEN35_KV_TRACE_DIR=str(directory))
    runner = start_worker(args.model.resolve(), args.build.resolve(), directory.parent, 127)
    try:
        ready = runner.ready
        row.update(ready=ready, requests=[], results=[])
        require(ready["backend"] == runner.backend == QWEN35_BACKEND and ready["execution"] == "eager"
                and ready["chunked_prefill_size"] == 127 and len(ready["workers"]) == ready["model_load_count"] == 1,
                "unexpected backend or chunk size")
        ids = list(range(1010, 1137))
        for limit in (3, 1):
            request = dict(token_ids=ids, max_new_tokens=limit, temperature=0.0, top_k=0, top_p=1.0,
                           seed=0, eos_token_ids=[])
            row["requests"].append(request)
            result = runner.generate(request)
            row["results"].append(result)
            require(result["status"] == "PASS" and result["backend"] == QWEN35_BACKEND and
                    result["execution"] == "eager" and result["workers"] == ready["workers"] and
                    result["finish_reason"] == "length" and len(result["token_ids"]) == limit and
                    all(0 <= token < text["vocab_size"] for token in result["token_ids"]), "invalid generation")
            ids = ids + result["token_ids"][:-1]
    finally:
        runner.close()
    require(runner.session.shutdown["shutdown_complete"] and runner.state == "closed", "shutdown failed")
    row["shutdown"] = runner.session.shutdown
    return layers, text["num_key_value_heads"], text["head_dim"]


def fixture(directory, fault):
    """/**
     * 构造两层、两头、非连续物理页，固定每个通道的值并注入单一故障。
     * @param directory 本用例的独立采样目录。
     * @param fault 用例名称，正常路径为 valid。
     */"""
    for context, start, count, phase in STEPS:
        raw = bytearray()
        for layer in (0, 3):
            for part in (0, 1):
                for pos in (126, 127, 128):
                    if pos >= start + count:
                        continue
                    values = [layer * 100 + part * 40 + (pos - 126) * 10 + i for i in range(8)]
                    if phase == "prefill" and pos >= start:
                        raw += HEADER.pack(layer, part, pos, -1, pos - start, count, 2, 4)
                        raw += struct.pack("=8e", *values)
                    page, offset = ((7, pos) if pos < 128 else (2, 0))
                    heads = 2
                    if fault == "alias" and context == 2 and pos == 128:
                        page = 7
                    if (context, layer, part, pos) == (2, 3, 1, 128):
                        if fault == "mapping":
                            page = 5
                        elif fault == "out_of_bounds":
                            page = 8
                        elif fault == "offset":
                            offset = 1
                        elif fault == "heads":
                            heads = 1
                        elif fault == "head_swap":
                            values = values[4:] + values[:4]
                        elif fault == "nonfinite":
                            values[0] = math.nan
                    if fault == "overwrite" and context == 1 and start == 128 and pos == 126:
                        values[0] += 1
                    if fault == "rounding" and (context, layer, part, pos) == (1, 3, 1, 128):
                        values[-1] += 0.25
                    raw += HEADER.pack(layer, part, pos, page, offset, 8, heads, 4)
                    raw += struct.pack("=8e", *values)
        if context == 2 and start == 127:
            if fault == "missing":
                continue
            if fault == "truncated":
                raw.pop()
            if fault == "duplicate":
                raw[-48:] = raw[-96:-48]
        (directory / file_name(context, start, count, phase)).write_bytes(raw)


def main():
    """后台运行独立的日志检查或真实设备核对。任一功能故障返回非零。"""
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
        parser.error("设备核对需要 --model 和 --architecture")

    cases = {"valid": "", "rounding": "", "missing": "missing or extra", "truncated": "incorrect record size",
             "duplicate": "unexpected row", "heads": "head layout", "offset": "invalid physical mapping",
             "out_of_bounds": "invalid physical mapping", "alias": "aliased logical pages",
             "mapping": "inconsistent page table",
             "head_swap": "copy corrupted", "nonfinite": "non-finite", "overwrite": "changed earlier"}
    if args.build:
        cases = {"decode_and_prefill_126_127_128": ""}
    meta = dict(report_title="Qwen3.5 FP16 分页 KV 边界", expected_case_count=len(cases),
                report_description="仅检查合成记录。" if args.fixtures_only else "TP1 Eager 全注意力层 K/V 写入与读回。",
                git=capture(["git", "rev-parse", "HEAD"]), command=shlex.join([sys.executable, *sys.argv]),
                gpu=capture(["nvidia-smi", "--query-gpu=name,uuid", "--format=csv,noheader"]) if args.build else "未使用",
                cuda=capture(["nvidia-smi"]) if args.build else "未使用", architecture=args.architecture or "未编译",
                model=str(args.model), warmup=int(bool(args.build)), iterations=1, repeats=1, seed=0)
    rows = []
    for name, expected in cases.items():
        directory = out / name
        row = dict(case=name, backend="process/TP1" if args.build else "python/fixture", status="FAIL")
        try:
            directory.mkdir(mode=0o700)
            if args.build:
                layout = collect(args, directory, row)
            else:
                fixture(directory, name)
                layout = ([0, 3], 2, 4)
            try:
                stats = audit(directory, *layout)
            except ValueError as error:
                if not expected or expected not in str(error):
                    raise
                row.update(status="PASS", reason=str(error))
            else:
                if expected:
                    raise AssertionError(f"expected rejection: {expected}")
                if args.fixtures_only:
                    warning = name == "rounding"
                    if (stats["compared_elements"] != 96 or stats["failed_elements"] != int(warning) or
                            stats["numeric_status"] != ("WARNING" if warning else "PASS") or
                            stats["mean_abs_error"] != (0.25 / 96 if warning else 0) or
                            stats["max_abs_error"] != (0.25 if warning else 0)):
                        raise AssertionError(f"unexpected metrics: {stats}")
                row.update(status="PASS", **stats)
        except Exception:
            row.update(reason=traceback.format_exc())
            traceback.print_exc()
        rows.append(row)
        (out / f"{name}.json").write_text(json.dumps(row, indent=2))
    return int(save_report(out, rows, meta) != "PASS")


if __name__ == "__main__":
    raise SystemExit(main())

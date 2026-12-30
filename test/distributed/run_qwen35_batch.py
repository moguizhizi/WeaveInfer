#!/usr/bin/env python3
"""验证批次换序、扩缩、请求替换与原代次迟到结果。仅使用已有产物。"""

import argparse
import json
import os
from pathlib import Path
import shlex
import struct
import sys
import traceback

import numpy as np

from qwen35_batch import MIXED, OWNERS, SAMPLE, SOLO, audit, batch_sampling, progress_file, prompt
from run_process_tp import capture, run_case, save_report
from run_qwen35_progress import RANGE, cache_parts

HOST = ("reorder", "compact", "no_sample", "bad_key", "bad_start", "missing_token", "late_generation", "late_context",
        "advanced", "removed", "wrong_key", "wrong_position", "wrong_row", "wrong_step", "wrong_owner",
        "truncated", "short_scores", "executor_error", "sample_error", "bad_id", "replace_during_sample")
FIXTURES = {
    "complete": "", "top5": "", "top5_near_tie": "", "divergent": "generation failed ctx=[3]",
    "kv_warning": "", "conv_warning": "", "state_warning": "", "alias": "shared writable",
    "late_generation": "wrong request", "reply": "wrong reply identity", "wrong_offset": "wrong request",
    "input": "wrong forward input", "early_sample": "intermediate prefill", "progress": "wrong progress mapping",
    "sample_owner": "wrong sample identity", "sample_output": "wrong sample identity",
    "sample_missing": "missing or truncated sample", "score": "invalid greedy", "nan_score": "invalid greedy",
    "extra_sample": "extra sample", "missing_cache": "missing or extra cache", "extra_cache": "missing or extra cache",
    "history": "modified prior KV", "nonfinite": "non-finite tensor", "layout": "wrong header",
    "short": "short tensor", "trailing": "trailing tensor", "solo_generation": "wrong progress mapping",
}
LAYOUT = ("LF", (1, 2), 3, (1, 2, 3))


def fixture(directory, fault):
    """/**
     * 合成一次混排与独立对照，在单一位置注入错误。每个上下文独立推进采样。
     * @param directory 用例独占的空目录。
     * @param fault 场景名，包含合法的三级接受、单类缓存告警与故障。
     */"""
    order, kv, channels, matrix = LAYOUT
    results, last = [], {}
    for filename, data in batch_sampling():
        (directory / filename).write_bytes(data)
    for batch in MIXED + SOLO:
        offset = 0
        for ctx, start, count in batch:
            tag, gen, length = OWNERS[ctx]
            identity = bytes([tag]) + bytes(15)
            end = start + count
            step = end - length + 1
            source = (ctx - 1) % 3 + 1
            target = ctx == 3 and start == 0
            before = last.get(ctx, 0)
            token = source * 10 + step if step > 0 else 0
            if target and fault in ("top5", "top5_near_tie", "divergent"):
                token = 55

            if step > 0:
                last[ctx] = token
                scores = np.full(4096, -40, dtype=np.float32)
                scores[token] = 1
                if target and fault == "top5":
                    scores[31] = 0
                if ctx == 6 and step == 1 and fault == "top5":
                    scores[55] = 0
                if ctx in (3, 6) and step == 1 and fault == "divergent":
                    # 两侧候选各不相同，混排侧有更多接近最高分的候选，归一化后低于对侧第五名。
                    scores[1:5] = 0.99
                    if ctx == 3:
                        scores[100:200] = 0.99
                if target and fault == "score":
                    scores[0] = 2
                if target and fault == "nan_score":
                    scores[0] = np.nan
                path = directory / f"sample_{ctx}_{gen}_{step}.bin"
                if not (target and fault == "sample_missing"):
                    path.write_bytes(SAMPLE.pack(bytes(16) if target and fault == "sample_owner" else identity,
                                                 token + int(target and fault == "sample_output")) + scores.tobytes())

            results.append(f"{tag} {1 if target and fault == 'reply' else gen} {end} "
                           f"{7 if step < 0 and fault == 'early_sample' else token}")
            header = [identity.hex(), 1 if target and fault == "late_generation" else gen, ctx,
                      offset + int(target and fault == "wrong_offset"), start, count, before if start >= length else 0]
            pages = [1 if ctx == 2 else 0]
            if end > 128:
                pages.append(2 if ctx != 2 else 3)
            if target and fault == "alias":
                pages[0] = 1
            lines = [" ".join(map(str, header)), "0 L 0 1", "1 F " + " ".join(map(str, pages * 2))]
            (directory / f"index_{ctx}_{start}.txt").write_text("\n".join(lines) + "\n")
            offset += count
            if target and fault == "missing_cache":
                continue

            with (directory / progress_file(ctx, start, count)).open("xb") as stream:
                wrong = (target and fault == "progress") or (ctx == 6 and fault == "solo_generation")
                stream.write(RANGE.pack(identity, ctx, gen + int(wrong), start, end))
                ids = prompt(ctx)[start:end] if start < length else [before]
                if ctx == 3 and start and fault == "input":
                    ids[0] += 1
                stream.write(struct.pack(f"={count}I", *ids))
                for layer, kind in enumerate(order):
                    for label, fmt, fields, shape in cache_parts(kind, layer, end, kv, channels, matrix):
                        data = np.arange(np.prod(shape), dtype=np.float16).reshape(shape) + source
                        final = ctx == 3 and start == 127
                        if final and fault == "history" and label == "K":
                            data.flat[0] += 1
                        if final and fault == "nonfinite" and label == "conv":
                            data.flat[0] = np.inf
                        if final and fault == "layout" and label == "state":
                            fields = (*fields[:-1], 2)
                        if final and fault == {"K": "kv_warning", "conv": "conv_warning",
                                               "state": "state_warning"}.get(label):
                            data.flat[-1] += 1
                        if label == "state" and ctx <= 3 and fault != "layout":
                            fields = (*fields[:-1], 1)
                            data = data.swapaxes(1, 2)
                        stream.write(fmt.pack(*fields))
                        payload = data.tobytes()
                        stream.write(payload[:-1] if final and label == "V" and fault == "short" else payload)
                if target and fault == "trailing":
                    stream.write(b"x")
    if fault in ("extra_sample", "extra_cache"):
        (directory / ("sample_extra.bin" if fault == "extra_sample" else "progress_extra.bin")).touch()
    (directory / "results.txt").write_text("\n".join(results) + "\n")


def check_fixture(directory, name, row):
    """/**
     * 核对故障位置与预期接受等级，防止误拒、漏检或把张量告警升级为生成失败。
     * @param directory 用例独占目录。
     * @param name 合成场景名称。
     * @param row 本次报告，异常时保留已经取得的逐请求证据。
     */"""
    fixture(directory, name)
    expected = FIXTURES[name]
    try:
        audit(directory, LAYOUT, 4096, str, row)
    except ValueError as error:
        if not expected or expected not in str(error):
            raise
        if name == "divergent":
            rejected = row["per_request"][3]["generation"]
            if rejected["accepted_by"] is not None or any(
                    level["status"] != "WARNING" for level in rejected["comparisons"].values()):
                raise AssertionError("expected three generation warnings") from error
        row["reason"] = str(error)
        return

    warn = int(name.endswith("_warning"))
    if expected or row["failed_elements"] != warn or row["max_abs_error"] != warn:
        raise AssertionError(f"unexpected tensor or evidence verdict {name}")
    for ctx, check in row["per_request"].items():
        levels = ("exact", "top5", "top5_near_tie")
        accepted = name if ctx == 3 and name in levels else "exact"
        result = check["generation"]
        statuses = ["WARNING"] * levels.index(accepted) + ["PASS"] + ["SKIP"] * (2 - levels.index(accepted))
        if result["accepted_by"] != accepted or [result[level + "_status"] for level in levels] != statuses:
            raise AssertionError(f"unexpected acceptance level {ctx}")
        if len(check["cache"]["skipped_segments"]) != int(accepted != "exact"):
            raise AssertionError(f"history mismatch {ctx}")


def workspace_evidence(text, vocab, row):
    """/** 核对单卡混排中两次多行拼接的首行身份、实际行宽和复用，其余单行或无采样批次不得借用。 */"""
    lines = row["workspace"] = [line for line in text.splitlines() if line.startswith("QWEN35_WORKSPACE")]
    expected = [f"QWEN35_WORKSPACE 0 1 128 2 {vocab} 0", f"QWEN35_WORKSPACE 0 2 129 2 {vocab} 1"]
    if lines != expected:
        raise ValueError("unexpected multi-row workspace usage")


def cache_layout(text):
    """/** 由稠密模型配置确定单卡层顺序及 KV、卷积、递归缓存的逻辑形状。 */"""
    kinds = text.get("layer_types")
    layers = "".join("L" if (kinds[i] == "linear_attention" if kinds else
                              (i + 1) % text["full_attention_interval"] != 0) else "F"
                     for i in range(text["num_hidden_layers"]))
    matrix = (text["linear_num_value_heads"], text["linear_key_head_dim"], text["linear_value_head_dim"])
    channels = 2 * text["linear_num_key_heads"] * matrix[1] + matrix[0] * matrix[2]
    return layers, (text["num_key_value_heads"], text["head_dim"]), channels, matrix


def native(args, directory, row, *, peer=False, shared=False):
    """/**
     * 通过已有 C++ 检查器运行单项主机用例或完整的单卡正式进程组对照。
     * @param args 包含已有构建目录和可选模型路径。
     * @param directory 一次检查的私有目录。
     * @param row 逐项保存命令、实际退出状态和诊断证据。
     * @param peer 启用同批退出用例及前向、回收顺序诊断。
     * @param shared 同批退出时从同一个已发布的 GPU 前缀恢复。
     * @return 设备用例返回缓存布局、词表大小及解码函数，主机用例无需设备证据。
     */"""
    name = row["case"]
    build = args.build.resolve()
    cmd = [str(build / "weaveinfer_qwen35_index_check")]
    env = os.environ.copy()
    marker = f"QWEN35_PLAN_PASS {name}" if peer else f"QWEN35_MAPPING_PASS {name}"
    if args.model:
        marker = f"QWEN35_PEER_PASS {name}" if peer else "QWEN35_BATCH_PASS"
        cmd.extend(["--shared-exit" if shared else "--peer-exit", name] if peer else ["--batch-isolation"])
        cmd.extend([str(build / "weaveinfer_tp_worker"), str(args.model.resolve()),
                    str(directory / "results.txt")])
        for key in ("WEAVEINFER_TP", "WEAVEINFER_QWEN35_THREAD_TP", "WEAVEINFER_QWEN35_TEST_FAIL_AFTER_CONV",
                    "WEAVEINFER_QWEN35_KV_TRACE_DIR", "WEAVEINFER_QWEN35_RELEASE_TRACE_DIR",
                    "WEAVEINFER_QWEN35_CONV_TRACE_DIR", "WEAVEINFER_QWEN35_RECURRENT_TRACE_DIR"):
            env.pop(key, None)
        env.update(WEAVEINFER_QWEN35_INDEX_TRACE_DIR=str(directory), WEAVEINFER_SKIP_WARMUP="0",
                   WEAVEINFER_QWEN35_PROGRESS_TRACE_DIR=str(directory), WEAVEINFER_EXECUTOR_SAMPLE_TRACE_DIR=str(directory),
                   WEAVEINFER_PREFIX_CACHE="0", WEAVEINFER_CUDA_GRAPH="0", WEAVEINFER_QWEN35_ENABLE_MTP="0")
        if peer:
            env.update(WEAVEINFER_QWEN35_RELEASE_TRACE_DIR=str(directory), WEAVEINFER_QWEN35_LAYER_TRACE="1")
    elif peer and name.startswith("query_"):
        marker = f"QWEN35_QUERY_PASS {name}"
        cmd.extend(["--query-snapshot", name])
    else:
        cmd.extend(["--rejected-plan" if peer else "--mapping", name])
    result = run_case(name, cmd, directory, 900 if args.model else 30, parse_json=False, environment=env)
    result["backend"] = row["backend"]
    row["native"] = result
    if result["status"] != "PASS" or marker not in (directory / f"{name}.stdout.log").read_text().splitlines():
        raise RuntimeError(result.get("reason", "native verdict missing"))
    if args.model:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(str(args.model), trust_remote_code=False, local_files_only=True)
        config = json.loads((args.model / "config.json").read_text())
        text = config.get("text_config", config)
        layout = cache_layout(text)
        if not peer and name == "tp1_batch":
            workspace_evidence((directory / f"{name}.stderr.log").read_text(), text["vocab_size"], row)
        row["layout"] = layout
        return layout, text["vocab_size"], lambda ids: tokenizer.decode(ids, skip_special_tokens=False)


def run_suite(title, fixtures, host, device, verify_fixture, verify_device, *, peer=False, probe=native, world=1,
              device_backend=None, model_free=False, device_warmup=1, device_worlds=None, capacity_options=False):
    """/**
     * 后台按指定组执行合成、主机或设备检查并增量保存报告。
     * @param title 验收范围名称。
     * @param fixtures 合成用例名到预期异常的映射。
     * @param host 主机用例名列表。
     * @param device 全部设备用例名，先按完整矩阵核对数量，再按指定卡数选择。
     * @param verify_fixture 生成并核对单个合成用例。
     * @param verify_device 核对实际前向记录和输出。
     * @param peer 将检查器切换到同批退出场景。
     * @param probe 已有产物的执行入口，返回设备验收所需的参数。
     * @param world 设备用例启动的实际 TP 组大小。主机和模拟检查单独标识。
     * @param device_backend 跨多个 TP 规模的设备套件可提供总体说明，实际配置仍逐例记录。
     * @param model_free 纯通信专项使用 --build 和 --architecture 选择设备，无需模型目录。
     * @param device_warmup 设备用例预热次数，加载阶段就应拒绝的测试填零。
     * @param device_worlds 可选的设备用例名到 TP 卡数的映射。省略时按原套件运行。
     * @param capacity_options 仅对支持透传的设备套件开放显存比例和上下文配置。
     * @return 全部检查通过时返回零，否则返回非零。
     */"""
    parser = argparse.ArgumentParser(description=title)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--fixtures-only", action="store_true")
    mode.add_argument("--build", type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--architecture")
    parser.add_argument("--output", type=Path, required=True)
    if device_worlds is not None:
        parser.add_argument("--world", type=int, choices=sorted(set(device_worlds.values())))
    if capacity_options:
        parser.add_argument("--gpu-memory-utilization", type=float)
        parser.add_argument("--max-context-length", type=int)
    args = parser.parse_args()
    if capacity_options and (args.gpu_memory_utilization is not None or args.max_context_length is not None):
        if not args.model or not args.build:
            parser.error("容量配置仅用于真实模型设备检查")
    out = args.output.resolve()
    if not out.is_dir() or (out / "summary.json").exists():
        parser.error("需要独立输出目录")
    if model_free and args.model:
        parser.error("纯通信专项无需 --model，请使用 --build 和 --architecture")
    on_device = bool(args.model or (model_free and args.architecture))
    if on_device and not device:
        parser.error("本组没有设备用例")
    if on_device and (not args.architecture or not args.build):
        parser.error("设备检查需要 --build 和 --architecture")

    if len(fixtures) + len(host) + len(device) > 50:
        parser.error("单个脚本用例总数超过 50")
    if device_worlds is not None:
        if set(device_worlds) != set(device) or world not in device_worlds.values():
            parser.error("设备用例卡数配置不完整")
        if args.world is not None and not on_device:
            parser.error("--world 仅用于设备检查")
        if on_device:
            world = args.world if args.world is not None else world
            device = tuple(name for name in device if device_worlds[name] == world)
    cases = fixtures if args.fixtures_only else (device if on_device else host)
    if not cases:
        parser.error("所选模式没有用例，请选择有对应检查的模式")
    backend = "python/fixture" if args.fixtures_only else ((device_backend or f"process/TP{world}") if on_device else "C++/host")
    meta = dict(report_title=title, expected_case_count=len(cases),
                report_description=backend + "。逐请求生成接受等级和缓存差异见 JSON。", model=str(args.model),
                git=capture(["git", "rev-parse", "HEAD"]), command=shlex.join([sys.executable, *sys.argv]),
                gpu=capture(["nvidia-smi", "--query-gpu=name,uuid", "--format=csv,noheader"]) if on_device else "未使用",
                cuda=capture(["nvidia-smi"]) if on_device else "未使用", architecture=args.architecture or "无 GPU",
                seed=0, warmup=device_warmup if on_device else 0, iterations=1, repeats=1)
    rows = []
    for name in cases:
        row = dict(case=name, backend=backend, status="FAIL")
        try:
            directory = out / name
            directory.mkdir(mode=0o700)
            if args.fixtures_only:
                verify_fixture(directory, name, row)
            else:
                spec = probe(args, directory, row, peer=peer)
                if on_device:
                    verify_device(directory, *spec, row)
            row["status"] = "PASS"
        except Exception:
            row.update(status="FAIL", reason=traceback.format_exc())
            traceback.print_exc()
        rows.append(row)
        (out / f"{name}.json").write_text(json.dumps(row, indent=2))
        status = save_report(out, rows, meta)
    return int(status != "PASS")


if __name__ == "__main__":
    sys.exit(run_suite("单卡批次换序、增减与请求归属", FIXTURES, HOST, ("tp1_batch",), check_fixture, audit))

#!/usr/bin/env python3
"""Qwen3.5 稠密 TP1 前缀恢复。模拟会话、原生主机契约与真实设备输出分开验收。"""

import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

from generation_alignment import compare_generation_top5
from run_process_tp import run_case
from run_qwen35_batch import run_suite
from run_qwen35_tp_session import require
from weaveinfer.util import make_normal_llm_model, make_normal_parser

INVALID = {
    "disabled": "snapshot interval requires", "misaligned": "invalid Qwen3.5 snapshot",
    "zero_pages": "invalid Qwen3.5 snapshot", "overflow": "invalid Qwen3.5 snapshot",
    "metrics": "HiCache metrics", "missing": "configuration mismatch", "bool": "configuration mismatch",
    "changed": "configuration mismatch",
    **{key: "restored prefix length" for key in (
        "unaligned", "over", "fraction", "negative", "wrong_step", "absent")},
}
FIXTURES = tuple("resident_prefix_" + key for key in ("default", "tokens", "pages", *INVALID))
HOST = ("policy", "sharing", "budget", "load", "restore", "receipt")
GPU = ("chunk", "full_page", "changed_token", "clear", "decode", "evicted", "shorter", "non_boundary")


def request(ids, count=1):
    """/** 固定贪心并关闭 EOS，对照双方使用同一份完整输入。 */"""
    return dict(token_ids=ids, max_new_tokens=count, temperature=0, top_k=0, top_p=1, seed=0, eos_token_ids=[])


def options(directory, model, binary, worker, flags, devices=(0,)):
    """/** 经正式解析器指定进程组及设备顺序，实际分块可跨越多个快照边界。 */"""
    spec = "1" if devices == (0,) else ",".join(map(str, devices))
    args = make_normal_parser("process").parse_args([
        str(model), "--tp-backend", "process", "--tp", spec, "--tp-binary", str(binary),
        "--tp-worker", str(worker), "--tp-output", str(directory), "--tp-timeout", "600",
        "--max_batch", "2", "--max_batched_tokens", "512", "--chunked_prefill_size", "320", *flags])
    args.command = "serve"
    return args


def fixture(directory, name, row, *, devices=(0,), invalid=INVALID):
    """/** 模拟协调器只用于验证参数传递、会话清理及不可信回执的拒绝。 */"""
    key = name.removeprefix("resident_prefix_")
    (directory / "config.json").write_text(json.dumps(
        dict(model_type="qwen3_5", text_config=dict(model_type="qwen3_5_text", vocab_size=16, eos_token_id=15))))
    binary = Path(__file__).with_name("qwen35_entry_fixture.py").resolve()
    flags = ["--prefix-cache", "false" if key == "disabled" else "true"]
    if key in ("pages", "zero_pages", "overflow"):
        flags += ["--prefix-cache-snapshot-interval-pages", {"pages": "2", "zero_pages": "0"}.get(key, "16777216")]
    elif key != "default":
        flags += ["--prefix-cache-snapshot-interval-tokens", {"misaligned": "127", "wrong_step": "256"}.get(key, "128")]
    if key == "metrics":
        flags += ["--enable-metrics"]
    if key.startswith("host_"):
        flags += ["--enable-hierarchical-cache"]
        if key.startswith("host_disk_"):
            flags += ["--hicache-disk-dir", str(directory.resolve()), "--hicache-disk-bytes", "9007199254740993"]
        if key == "host_selective":
            flags += ["--hicache-write-policy", "write_through_selective", "--hicache-eviction-policy", "arc"]
        if key == "host_writeback":
            flags += ["--hicache-write-policy", "write_back"]
        if key == "host_disabled":
            flags[1] = "false"
    args = options(directory / "logs", directory, binary, binary, flags, devices)
    module = SimpleNamespace(AutoTokenizer=SimpleNamespace(from_pretrained=lambda *a, **kw: SimpleNamespace()))
    visible = ",".join(map(str, range(len(devices))))
    with patch.dict(os.environ, CUDA_VISIBLE_DEVICES=visible, WEAVEINFER_PREFIX_CACHE="0", WEAVEINFER_CUDA_GRAPH="0"), \
            patch.dict(sys.modules, transformers=module):
        try:
            with make_normal_llm_model(args) as model:
                row["ready"] = model.ready
                require([worker["device"] for worker in model.ready["workers"]] == list(devices), "wrong TP group")
                expected = dict(snapshot_tokens=0 if key in ("pages", "default") else 256 if key == "wrong_step" else 128,
                                snapshot_pages=2 if key == "pages" else 0)
                require(model.ready["prefix_cache"] == expected, "interval not forwarded")
                row["outputs"] = []
                for i, length in enumerate((0, 256, 0)):
                    if i == 2:
                        row["clear"] = model.clear_prefix_cache()
                    result = model.generate(request([1] * 257))
                    row["outputs"].append(result)
                    require(result["restored_tokens"] == length and result["token_ids"] == [3], "receipt mismatch")
            require(key not in invalid and model.session.process_group_reaped, "missed rejection or leaked process")
        except (ValueError, RuntimeError) as error:
            if key not in invalid or invalid[key] not in str(error):
                raise
            row["detected"] = str(error)


def probe(args, directory, row, *, peer=False):
    """/** 仅使用指定目录已有产物，不触发编译。 */"""
    if args.model:
        return (args,)
    name = row["case"]
    command = [str(args.build.resolve() / "weaveinfer_prefix_check"), name]
    result = run_case(name, command, directory, 30, parse_json=False)
    row["native"] = result
    require(result["status"] == "PASS" and "PREFIX_PASS " + name in
            (directory / f"{name}.stdout.log").read_text().splitlines(), "missing native verdict")


def device(directory, args, row, *, devices=(0,)):
    """/** 同一常驻进程内通过清空快照建立冷对照，逐请求核对恢复边界、原始输出及三级证据。 */"""
    os.environ.update(WEAVEINFER_PREFIX_CACHE="0", WEAVEINFER_CUDA_GRAPH="0", USE_TORCH="0",
                      WEAVEINFER_QWEN35_ENABLE_MTP="0", WEAVEINFER_SKIP_WARMUP="0")
    name = row["case"]
    flags = ["--prefix-cache", "true", "--prefix-cache-snapshot-interval-tokens", "128"]
    build = args.build.resolve()
    config = options(directory / "logs", args.model.resolve(), build / "weaveinfer_tp_generate",
                     build / "weaveinfer_tp_worker", flags, devices)
    with make_normal_llm_model(config) as model:
        row["ready"] = model.ready
        require(model.backend == f"qwen35_process_tp{len(devices)}_eager" and
                [worker["device"] for worker in model.ready["workers"]] == list(devices) and
                model.ready["prefix_cache"]["snapshot_tokens"] == 128, "unexpected or disabled execution path")
        source = [11 + i % 27 for i in range(257)]
        seed = source[:127] if name == "decode" else source
        row["seed"] = model.generate(request(seed, 2 if name == "decode" else 1))
        require(row["seed"]["restored_tokens"] == 0, "unexpected warm startup")
        target, expected = source.copy(), 256
        if name == "full_page":
            target, expected = source[:256], 128
        elif name in ("changed_token", "shorter"):
            target[0 if name == "changed_token" else 201] = 44
            expected = 0 if name == "changed_token" else 128
        elif name == "clear":
            row["clear"] = model.clear_prefix_cache()
            expected = 0
        elif name == "decode":
            target, expected = seed + [row["seed"]["token_ids"][0], 19], 128
        elif name == "evicted":
            row["pressure"] = [model.generate(request([i] * 257)) for i in range(40, 49)]
            expected = 0
        elif name == "non_boundary":
            target += [29, 28]
        job = dict(request(target, 8), trace_top5=True)
        for label in ("result", "reference"):
            if label == "reference":
                model.clear_prefix_cache()
            data = model.generate(job)
            row[label] = data
            require(data["restored_tokens"] == (expected if label == "result" else 0), "invalid restore position")
            data["text"] = model.hf_tokenizer.decode(data["token_ids"], skip_special_tokens=False)
        row["comparison"] = compare_generation_top5(row["result"], row["reference"])
        require(row["comparison"]["status"] == "PASS", "generation mismatch")
    require(model.session.process_group_reaped, "leaked worker")


if __name__ == "__main__":
    sys.exit(run_suite("稠密单卡混合前缀恢复", FIXTURES, HOST, GPU, fixture, device, probe=probe))

#!/usr/bin/env python3
"""Qwen3.5 稠密显式多卡生成。设备模式用相同请求逐一对照 TP1、TP2 和 TP4。"""

import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import shlex
import sys
import traceback

from generation_alignment import compare_generation_top5
from run_process_tp import capture, save_report
from weaveinfer.qwen3_process_chat import BACKEND, check_qwen35_process, prepare_request, qwen35_backend, run_native

# 每项只破坏一个输入或一处回执。协调进程和 Worker 的原始身份来自真实的模拟子进程。
FAULTS = {
    "rank": "worker identity", "order": "worker identity", "bool_device": "worker identity",
    "duplicate_pid": "worker identity", "coordinator": "worker identity", "count": "one Qwen3.5 worker",
    "backend": "execution mode", "gpu": "worker profile", "total": "worker profile",
    "aggregate": "startup candidate", "no_attempts": "startup evidence", "no_ratio": "startup evidence",
    "attempt_order": "startup worker group", "attempt_count": "startup worker group",
    "attempt_bool": "startup worker group", "attempt_root": "startup worker group",
    "retry_duplicate": "startup worker group",
}


OUTPUT_FAULTS = {
    "compat_qwen3_order": "invalid session workers", "compat_qwen2_moe_duplicate": "invalid session workers",
    "compat_qwen3_dirty": "per-worker release", "compat_qwen2_moe_short": "per-worker release",
    "compat_qwen3_unload": "per-worker release", "compat_qwen2_moe_flag": "per-worker release",
    "compat_qwen3_bytes": "per-worker release",
    "tp_missing_release": "per-worker release", "tp_bool_release": "per-worker release",
    "tp1_active": "per-worker release", "tp1_missing_release": "per-worker release",
    "tp1_bool_release": "per-worker release", "tp1_no_unload": "per-worker release",
    "tp1_no_steps": "generation steps", "tp1_bad_token": "generation steps",
    "tp1_bad_type": "generation steps", "tp1_extra_step": "generation steps",
    "tp1_outside_vocab": "invalid session generated output",
    "tp1_echo_bool": "generation request mismatch", "tp1_echo_float": "generation request mismatch",
}


def simulate(name, folder, row):
    """核对正式单次入口、启动回执及退出检查。进程已回收后只核对身份数据。"""
    compat = name.startswith("compat_")
    devices = [1, 0] if name == "tp2" or compat else [3, 1, 2, 0]
    if name == "tp1" or name.startswith("tp1_"):
        devices = [0]
    if name in FAULTS:
        data = deepcopy(json.loads((folder.parent / "tp4" / "started.json").read_text()))
        workers = data["workers"]
        attempt = data["startup_attempts"][0]
        if name == "rank":
            workers[-1]["rank"] = 1
        elif name == "order":
            workers[-1]["device"] = devices[0]
        elif name == "bool_device":
            workers[-1]["device"] = False
        elif name == "duplicate_pid":
            workers[-1]["pid"] = workers[1]["pid"]
        elif name == "coordinator":
            workers[-1]["pid"] = data["coordinator_pid"]
        elif name == "count":
            workers.pop()
        elif name == "backend":
            data["backend"] = "qwen35_process_tp1_eager"
        elif name == "gpu":
            workers[1].pop("gpu")
        elif name == "total":
            workers[1]["device_total_bytes"] = "0"
        elif name == "aggregate":
            data["startup_candidate"]["device_total_bytes"] = str(sum(int(w["device_total_bytes"]) for w in workers))
        elif name == "no_attempts":
            data.pop("startup_attempts")
        elif name == "no_ratio":
            data.pop("gpu_memory_utilization")
        elif name == "attempt_order":
            attempt["worker_pids"][1:] = reversed(attempt["worker_pids"][1:])
        elif name == "attempt_count":
            attempt["worker_pids"].pop()
        elif name == "attempt_bool":
            attempt["worker_pids"][2] = True
        elif name == "attempt_root":
            attempt["worker_pid"] = workers[1]["pid"]
        elif name == "retry_duplicate":
            data["startup_attempts"].insert(0, dict(attempt, status="capacity", reason="simulated",
                                                     worker_pids=[attempt["worker_pid"]] * len(devices)))
        row.update(evidence=data, devices=devices)
        try:
            check_qwen35_process(data, devices, data["coordinator_pid"], live=False)
        except RuntimeError as error:
            if FAULTS[name] not in str(error):
                raise
            row["detected"] = str(error)
            return
        raise AssertionError("accepted " + name)

    fixture = Path(__file__).with_name("qwen35_entry_fixture.py").resolve()
    # 模拟进程在逐步记录与最终序列中都返回 3。相同的 ID 在词表大小为 4 时合法，为 3 时越界。
    vocab = {"tp1": 4, "tp1_outside_vocab": 3}.get(name, 5000)
    model_type = "qwen3_5"
    if compat:
        model_type = "qwen3" if name.startswith("compat_qwen3_") else "qwen2_moe"
    (folder / "config.json").write_text(json.dumps(dict(model_type=model_type, vocab_size=vocab)))
    request = dict(token_ids=[1, 2], max_new_tokens=1, temperature=0, top_k=0, top_p=1, seed=0, eos_token_ids=[])
    if name == "tp1_large_sampling":
        request.update(temperature=10**18 + 1, repeat_penalty=10**18 - 1)
    invalid = OUTPUT_FAULTS.get(name)
    row.update(devices=devices, request=request)
    try:
        row["result"] = run_native(fixture, fixture, folder, request, ",".join(map(str, devices)), folder,
                                   max_batched_tokens=128 if name == "tp2" else -1)
    except RuntimeError as error:
        if not invalid or invalid not in str(error):
            raise
        row["detected"] = str(error)
        return
    expected = BACKEND if compat else qwen35_backend(devices)
    if name == "tp1_large_sampling":
        wire = json.loads((folder / "request.json").read_text())
        if (type(wire["temperature"]) is not float or wire["temperature"] != 1e18
                or wire["repeat_penalty"] != 10**18 - 1 or request["temperature"] != 10**18 + 1):
            raise AssertionError("changed input or inconsistent sampling precision")
    if invalid or row["result"]["token_ids"] != [3] or row["result"]["backend"] != expected:
        raise RuntimeError("unexpected simulated generation")


def resident_generation(model, build, target, selected, request, row):
    """经模型工厂加载一次，检查两个独立请求的流式结果、进程身份与退出确认。"""
    from weaveinfer.util import make_normal_llm_model, make_normal_parser
    config = make_normal_parser("process").parse_args([
        str(model), "--tp-backend", "process", "--tp", ",".join(map(str, selected)),
        "--tp-binary", str(build / "weaveinfer_tp_generate"), "--tp-worker", str(build / "weaveinfer_tp_worker"),
        "--tp-output", str(target), "--tp-timeout", "600", "--max_batch", "2", "--max_batched_tokens", "128"])
    with make_normal_llm_model(config) as runner:
        row["ready"] = runner.ready
        if runner.backend != qwen35_backend(selected) or runner.ready.get("continuous_batching") != 1:
            raise RuntimeError("unexpected resident backend")
        for key in ("result", "reuse"):
            streamed = []
            result = runner.generate(request, on_token=streamed.append)
            row[key] = result
            if (result["token_ids"] != streamed or result["workers"] != runner.ready["workers"]
                    or result.get("trace_logits") is not False):
                raise RuntimeError("stream, execution path or worker mismatch")
            result["text"] = runner.hf_tokenizer.decode(streamed, skip_special_tokens=False)
        if row["result"]["uuid"] == row["reuse"]["uuid"]:
            raise RuntimeError("duplicate resident request UUID")
    row["shutdown"] = runner.session.shutdown
    if runner.state != "closed" or not runner.session.process_group_reaped:
        raise RuntimeError("resident group still active")


def compare(args, folder, row, devices, long_prompt):
    """按实际模型配置构造一次输入，顺序启动两个独立副本，保留双方生成与完整三级结论。"""
    os.environ.update(WEAVEINFER_PREFIX_CACHE="0", WEAVEINFER_CUDA_GRAPH="0",
                      WEAVEINFER_QWEN35_ENABLE_MTP="0", WEAVEINFER_SKIP_WARMUP="0", USE_TORCH="0")
    from transformers import AutoTokenizer
    model, build = args.model.resolve(), args.build.resolve()
    tokenizer = AutoTokenizer.from_pretrained(str(model), trust_remote_code=False, local_files_only=True)
    prompt = "简述连续批处理。" if not long_prompt else "总结这段话。" + "各卡按计划计算并独立管理显存。" * 50
    request = prepare_request(model, tokenizer, prompt, ignore_eos=True, max_new_tokens=16)
    request["trace_top5"] = True
    row.update(request=request, devices=devices, prompt_tokens=len(request["token_ids"]), max_batched_tokens=128)
    if long_prompt and len(request["token_ids"]) <= 128:
        raise ValueError("long case did not require chunking")
    for label, selected in (("reference", devices[:1]), ("result", devices)):
        target = folder / label
        target.mkdir()
        if args.resident and label == "result":
            resident_generation(model, build, target, selected, request, row)
            continue
        data = run_native(build / "weaveinfer_tp_generate", build / "weaveinfer_tp_worker", model, request,
                          ",".join(map(str, selected)), target, max_batched_tokens=128)
        row[label] = data
        data["text"] = tokenizer.decode(data["token_ids"], skip_special_tokens=False)
        if data["backend"] != qwen35_backend(selected) or data.get("trace_logits") is not False:
            raise RuntimeError("incorrect execution path")
    row.update(compare_generation_top5(row["result"], row["reference"]))
    if args.resident:
        row["reuse_check"] = compare_generation_top5(row["reuse"], row["reference"])
        if row["reuse_check"]["status"] != "PASS":
            row.update(status="FAIL", reason="reused group failed generation comparison")


def main():
    """分开执行纯模拟和已有设备产物。任一失败保留报告并返回非零。"""
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--fixtures-only", action="store_true")
    mode.add_argument("--build", type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--architecture")
    parser.add_argument("--devices")
    parser.add_argument("--resident", action="store_true", help="使用常驻模型工厂，逐次核对两次生成")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    out = args.output.resolve()
    if not out.is_dir() or (out / "summary.json").exists():
        parser.error("需要新的独立运行目录")
    if args.fixtures_only:
        if args.devices or args.model or args.architecture or args.resident:
            parser.error("模拟不需要设备或模型配置")
        cases = {name: [] for name in ("tp1", "tp2", "tp4", "compat_qwen3_ok", "compat_qwen2_moe_ok",
                                       "tp1_large_sampling", *OUTPUT_FAULTS, *FAULTS)}
    else:
        if not args.devices or not args.model or not args.architecture:
            parser.error("需要设备列表、模型目录和编译架构")
        devices = list(map(int, args.devices.split(",")))
        if len(devices) not in (2, 4):
            parser.error("请提供 2 或 4 个逻辑设备")
        qwen35_backend(devices)
        cases = {f"tp{size}_{kind}": devices[:size] for size in (2, 4) if size <= len(devices)
                 for kind in ("short", "chunked")}

    meta = dict(report_title="Qwen3.5 多卡常驻生成" if args.resident else "Qwen3.5 显式多卡单次生成",
                expected_case_count=len(cases),
                report_description="仅模拟入口应答" if args.fixtures_only else "TP1 对照，FP16 Eager，贪心 16 步，128 Token 预算",
                model=str(args.model), git=capture(["git", "rev-parse", "HEAD"]),
                command=shlex.join([sys.executable, *sys.argv]), seed=0,
                gpu=capture(["nvidia-smi", "--query-gpu=name,uuid", "--format=csv,noheader"]) if args.build else "未使用",
                cuda=capture(["nvidia-smi"]) if args.build else "未使用",
                architecture=args.architecture or "未编译", warmup=int(bool(args.build)), iterations=1, repeats=1)
    rows = []
    for name, selected in cases.items():
        row = dict(case=name, backend=qwen35_backend(selected) if selected else "fixture", status="FAIL")
        try:
            folder = out / name
            folder.mkdir()
            if args.fixtures_only:
                simulate(name, folder, row)
                row["status"] = "PASS"
            else:
                compare(args, folder, row, selected, name.endswith("_chunked"))
        except Exception:
            row.update(reason=traceback.format_exc(), status="FAIL")
        rows.append(row)
        (out / (name + ".json")).write_text(json.dumps(row, indent=2))
        status = save_report(out, rows, meta)
    return int(status != "PASS")


if __name__ == "__main__":
    sys.exit(main())

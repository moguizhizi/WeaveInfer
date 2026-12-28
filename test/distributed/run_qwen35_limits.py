#!/usr/bin/env python3
"""分开验证调度上限传参、C++ 联合约束和单卡实际分块。"""

from contextlib import redirect_stderr, redirect_stdout
import json
import os
import sys
from types import SimpleNamespace
from unittest.mock import patch

from run_process_tp import run_case
from run_qwen35_batch import run_suite
from run_qwen35_entry import run_entry
from weaveinfer.qwen3_process_chat import BACKEND, QWEN35_BACKEND, check_qwen35_process, schedule_arguments
from weaveinfer.util import load_model_args, make_normal_llm_model, make_normal_parser

# 入口、两个显式配置和实际输入参数。单次命令直接使用 Python 公开接口。
ENTRY = {
    "auto": ("serve", -1, -1, ["--max_batch", "-1", "--max_batched_tokens", "-1"]),
    "batch": ("chat", 1, -1, ["--max_batch", "1"]),
    "tokens": ("server", -1, 17, ["--max-batched-tokens", "17"]),
    "both": ("run", 1, 2, ["--max-batch", "1", "--max_batched_tokens", "2", "--chunked_prefill_size", "4"]),
    "chunk": ("run", -1, 7, ["--max_batched_tokens", "7", "--chunked_prefill_size", "3"]),
    "single": ("single", 1, 1, []),
    "large": ("serve", 1, 2147483647, ["--max_batch", "1", "--max_batched_tokens", "2147483647"]),
}
INVALID = {
    "zero": (1, 0, "positive int32"), "negative": (1, -2, "positive int32"),
    "boolean": (True, -1, "positive int32"), "float": (-1, 1.0, "positive int32"),
    "large_token": (-1, 1 << 31, "positive int32"), "large_batch": (1 << 31, -1, "positive int32"),
    "unsupported": (2, -1, "--max_batch=1"), "legacy": (-1, 64, "Qwen3.5 process backend"),
}
REPLY = ("missing", "reduced_batch", "reduced_budget", "infeasible", "increased_budget")
CONFIG = ("json_limits", "json_conflict", "thread", "factory_batch", "factory_tokens")
FIXTURES = (*ENTRY, *INVALID, *REPLY, *CONFIG)
# 显式并发、显式每轮上限、最小块长、候选组合或预期错误信息。
HOST = {
    "automatic": (-1, -1, 1, (256, 2048)), "only_batch": (8, -1, 2, (8, 2048)),
    "only_tokens": (-1, 10, 2, (9, 10)), "keep_slots": (-1, 2049, 2, (256, 2049)),
    "one_slot": (-1, 2, 2, (1, 2)), "short": (-1, 1, 2, "--max_batched_tokens >= 2"),
    "exact": (8, 9, 2, (8, 9)), "above": (8, 10, 2, (8, 10)),
    "below": (8, 8, 2, "--max_batched_tokens >= 9"), "one": (8, 8, 1, (8, 8)),
    "raise_auto": (2048, -1, 2, (2048, 2049)), "zero_chunk": (1, -1, 0, "minimum Prefill chunk"),
    "int_max": (2147483647, 2147483647, 1, (2147483647, 2147483647)),
    "sum_overflow": (2147483647, -1, 2, "exceeds int32"),
    "batch_zero": (0, -1, 1, "--max_batch must"), "tokens_zero": (-1, 0, 1, "--max_batched_tokens must"),
    "negative": (-2, -1, 1, "--max_batch must"), "decimal": (-1, "1.5", 1, "--max_batched_tokens must"),
    "out_of_range": (-1, 2147483648, 1, "--max_batched_tokens must"),
    "malformed": ("9" * 40, 1, 1, "--max_batch must"),
}
DEVICE = {"both": 2, "chunk": 3, "single": 1}


def entry(args, directory, row):
    """/** 走模型工厂或单次入口，隔离服务输出，核对真实命令、启动和收尾。 */"""
    command, batch, tokens, flags = ENTRY[row["case"]]
    row.update(max_batch=batch, max_batched_tokens=tokens, flags=flags)
    with (directory / "stdout.log").open("w") as out, (directory / "stderr.log").open("w") as err:
        with redirect_stdout(out), redirect_stderr(err):
            row["result"] = run_entry(args, directory, command, batch=batch, tokens=tokens, extra=flags)


def fixture(directory, name, row):
    """/** 启动模拟协调器或单独注入类型错误、旧应答及显式值漂移，保留拒绝原因。 */"""
    if name in ENTRY:
        entry(SimpleNamespace(fixtures_only=True), directory, row)
        return
    if name in CONFIG:
        check_config(directory, name, row)
        return
    if name in INVALID:
        batch, tokens, reason = INVALID[name]
        row.update(max_batch=batch, max_batched_tokens=tokens)
        try:
            schedule_arguments(BACKEND if name == "legacy" else QWEN35_BACKEND, batch, tokens)
        except ValueError as error:
            if reason not in str(error):
                raise
            row["rejected"] = str(error)
            return
        raise AssertionError("invalid schedule option accepted")

    pid = os.getpid() + 1
    report = dict(backend=QWEN35_BACKEND, model_type="qwen3_5", execution="eager", coordinator_pid=pid,
                  workers=[dict(rank=0, device=0, pid=pid + 1)])
    if name != "missing":
        slots, budget = {"reduced_batch": (1, 8), "reduced_budget": (1, 7),
                         "infeasible": (9, 8), "increased_budget": (1, 9)}[name]
        report["startup_candidate"] = dict(mode="offline", device_total_bytes=str(24 << 30),
                                           max_batch=slots, max_batched_tokens=budget)
    row["report"] = report
    try:
        check_qwen35_process(report, [0], pid, live=False, max_batch=2 if name == "reduced_batch" else -1,
                             max_batched_tokens=8)
    except RuntimeError as error:
        if "startup schedule" not in str(error):
            raise
        row["rejected"] = str(error)
        return
    raise AssertionError("incorrect startup limits accepted")


def check_config(directory, name, row):
    """/** 验证 JSON 别名、重复配置及不支持的入口在加载前明确失败。 */"""
    parser = make_normal_parser("limits")
    if name.startswith("json_"):
        path = directory / "options.json"
        options = {"max-batch": 1, "max-batched-tokens": 5}
        if name == "json_conflict":
            options["max_batched_tokens"] = 6
        path.write_text(json.dumps(options))
        args = parser.parse_args([str(path)])
        try:
            load_model_args(args)
        except ValueError as error:
            if name != "json_conflict" or "cannot contain both" not in str(error):
                raise
            row["rejected"] = str(error)
            return
        if name != "json_limits" or (args.max_batch, args.max_batched_tokens) != (1, 5):
            raise ValueError("incorrect schedule JSON aliases")
        return

    (directory / "config.json").write_text(json.dumps({"model_type": "qwen3_5", "text_config": {"vocab_size": 16}}))
    flags, reason = {
        "thread": (["thread", "--max_batched_tokens", "3"], "requires --tp_backend process"),
        "factory_batch": (["process", "--max_batch", "17"], "replica request slot capacity"),
        "factory_tokens": (["process", "--max_batched_tokens", "0"], "positive int32"),
    }[name]
    args = parser.parse_args([str(directory), "--tp", "1", "--tp-backend", *flags])
    with patch("weaveinfer.process_tp.native_binary", side_effect=AssertionError("unexpected binary lookup")):
        try:
            make_normal_llm_model(args)
        except ValueError as error:
            if reason not in str(error):
                raise
            row["rejected"] = str(error)
            return
    raise AssertionError("unsupported schedule accepted")


def probe(args, directory, row, *, peer=False):
    """/** 使用已有产物，主机模式核对 C++ 计算或拒绝原因，设备模式保留协调器计数。 */"""
    name = row["case"]
    if args.model:
        with patch.dict(os.environ, WEAVEINFER_GENERATION_PROGRESS_TRACE="1"):
            entry(args, directory, row)
        return (DEVICE[name],)

    batch, tokens, chunk, expected = HOST[name]
    binary = args.build.resolve() / "weaveinfer_qwen35_index_check"
    cmd = [str(binary), "--schedule-limits", name, str(batch), str(tokens), str(chunk)]
    result = run_case(name, cmd, directory, 30, parse_json=False)
    row.update(native=result, expected=expected)
    lines = (directory / f"{name}.stdout.log").read_text().splitlines()
    if isinstance(expected, tuple):
        valid = f"QWEN35_LIMITS {name} {expected[0]} {expected[1]}" in lines
    else:
        valid = any(line.startswith(f"QWEN35_LIMITS_REJECT {name} ") and expected in line for line in lines)
    if result["status"] != "PASS" or not valid:
        raise ValueError(f"unexpected C++ schedule result {lines}, expected {expected}")


def audit(directory, limit, row):
    """/** 对照实际模板长度逐段检查提交、完成和末段采样，不能用启动参数回显替代。 */"""
    if row["case"] == "single":
        root = directory
        result = row["result"]
    else:
        root, = directory.glob("logs/*/session")
        result = json.loads((root / "request-000001.response.json").read_text())
    length = len(result["request"]["token_ids"])
    events = [line.split() for line in (root / "native.stderr.log").read_text(errors="replace").splitlines()
              if line.startswith("WEAVEINFER_GENERATION_PROGRESS ")]
    row.update(prompt_tokens=length, events=events)
    if (length <= limit or not events or result["token_ids"] != row["result"]["token_ids"] or
            [step["token_id"] for step in result["steps"]] != result["token_ids"]):
        raise ValueError("missing multi-chunk execution or output")
    key = result.get("uuid", events[0][1])
    expected = []
    for start in range(0, length, limit):
        count = min(length - start, limit)
        end = start + count
        step = int(end == length)
        for event in ("submit", "forward", "sample") if step else ("submit", "forward"):
            sampled = int(event == "sample")
            expected.append(list(map(str, ("WEAVEINFER_GENERATION_PROGRESS", key, 1, event, "prefill", start,
                                             count, step, end, start if event == "submit" else end, sampled,
                                             result["token_ids"][0] if sampled else -1))))
    if events != expected:
        raise ValueError(f"unexpected forward ranges or output for limit {limit}, expected {expected}")


if __name__ == "__main__":
    sys.exit(run_suite("显式调度限制及最小 Prefill 预算", FIXTURES, HOST, DEVICE, fixture, audit, probe=probe))

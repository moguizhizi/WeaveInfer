#!/usr/bin/env python3
"""进程预热必须覆盖该请求允许的最大分块。设备模式通过已有的正式生成入口核对。"""

from contextlib import redirect_stderr, redirect_stdout
import json
import os
import sys
from unittest.mock import patch

from run_process_tp import run_case
from run_qwen35_batch import run_suite
from run_qwen35_entry import run_entry
from run_qwen35_limits import audit as audit_progress
from weaveinfer.qwen3_process_chat import check_startup_attempts, validate_request

HOST = ("old", "one", "full", "slots", "combined", "wide", "wrong_op", "wrong_batch", "oversized",
        "zero", "too_many", "marker", "truncated", "repeat", "reversed", "repeat_memory")
FIXTURES = {
    "context_long": 8192, "context_tail": 2049, "context_short": 127, "context_retry": 4096,
    "context_invalid": 8193, "context_wrong_chunk": 8192, "context_bad_retry": 4096,
    "one_token": 1, "full_context": 2048, "below_page": 127, "page": 128, "above_page": 129,
    "shortened": 2048, "ignored_budget": 2, "bad_context": 2048, "bad_page": 2048, "missing": 2048,
    "duplicate": 2048, "after_planning": 2048, "truncated": 2048, "no_budget": 2048, "no_memory": 2048,
}
# 每轮预算、单请求上限、应执行的最大块长。1921 是通用入口原裁剪边界后的首个值。
DEVICE = {"auto_full": (-1, -1, 2048), "above_old_cap": (1921, 2048, 1921), "one": (1, -1, 1),
          "small_chunk": (9, 3, 3), "small_budget": (2, 4, 2), "bounded": (8192, 4096, 2048)}


def check_warmup(log, length, row, *, context, previous=()):
    """/**
     * 确认实际预热前向只记录一次，且在本卡确定页池容量和发布模型之前。
     * @param log 协调器与本卡 Worker 的标准错误日志。
     * @param length 根据部署上下文、分块上限和每轮 Token 预算推导的长度。
     * @param row 保留相关原始行，异常时同样写入用例报告。
     * @param context 最终生效的上下文上限，与单轮预热长度分别核对。
     * @param previous 旧 Worker 各次尝试的预热长度与上下文上限。
     */"""
    records = [s for s in log.read_text(errors="replace").splitlines()
               if s.startswith(("WORKER_WARMUP_PREFILL", "WORKER_KV_BUDGET ", "WORKER_MEMORY "))]
    row.update(expected_prefill=length, warmup_records=records)
    expected = [f"WORKER_WARMUP_PREFILL tokens={n} context={limit} page_size=128"
                for n, limit in (*previous, (length, context))]
    if (len(records) < len(expected) + 2 or records[:len(expected)] != expected or
            not records[-1].startswith("WORKER_MEMORY gpu=0 ") or
            not all(s.startswith("WORKER_KV_BUDGET gpu=0 ") for s in records[len(expected):-1])):
        raise ValueError(f"unexpected warmup or memory planning sequence, expected {expected}")


def fixture(directory, name, row):
    """/** 单独改变形状、记录完整性或顺序，验证先预热后确定页数的检查。 */"""
    length = FIXTURES[name]
    if name.startswith("context_"):
        # 复用正式服务的加载回执校验，覆盖上下文、分块与本轮预算分别成为约束的情况。
        budget = 512 if name == "context_tail" else 2048
        attempt = dict(context_limit=length, prefill_limit=min(budget, length), max_batch=1,
                       max_batched_tokens=budget, worker_pid=31, status="ready")
        report = dict(model_context_limit=8192, context_limit=length, chunked_prefill_size=2048,
                      startup_candidate=dict(max_batch=1, max_batched_tokens=budget),
                      workers=[dict(pid=31)], startup_attempts=[attempt])
        if name in ("context_retry", "context_bad_retry"):
            reason = "context_capacity" if name == "context_retry" else "slot_capacity"
            report["startup_attempts"].insert(0, dict(attempt, context_limit=8192, worker_pid=30,
                                                       status=reason, reason="insufficient capacity"))
        if name == "context_wrong_chunk":
            attempt["prefill_limit"] = 8192
        row["result"] = report
        valid = name not in ("context_invalid", "context_bad_retry", "context_wrong_chunk")
        try:
            check_startup_attempts(report, -1, budget)
        except RuntimeError as error:
            if valid:
                raise
            row["rejected"] = str(error)
        else:
            if not valid:
                raise AssertionError("accepted invalid context receipt")
            validate_request(dict(token_ids=[1] * length, max_new_tokens=1, temperature=0.0,
                                  top_k=0, top_p=1.0, seed=0, eos_token_ids=[]), 13)
        return
    actual = {"shortened": 1920, "ignored_budget": 2048}.get(name, length)
    context = 1920 if name == "bad_context" else 2048
    page = 64 if name == "bad_page" else 128
    lines = [f"WORKER_WARMUP_PREFILL tokens={actual} context={context} page_size={page}",
             "WORKER_KV_BUDGET gpu=0 target=18", "WORKER_KV_BUDGET gpu=0 target=18", "WORKER_MEMORY gpu=0 slots=1"]
    if name == "missing":
        lines.pop(0)
    elif name == "duplicate":
        lines.insert(0, lines[0])
    elif name == "after_planning":
        lines[0], lines[1] = lines[1], lines[0]
    elif name == "truncated":
        lines[0] = lines[0].split(" context")[0]
    elif name == "no_budget":
        del lines[1:-1]
    elif name == "no_memory":
        lines.pop()
    log = directory / "native.stderr.log"
    log.write_text("\n".join(lines) + "\n")
    valid = name in ("one_token", "full_context", "below_page", "page", "above_page")
    try:
        check_warmup(log, length, row, context=2048)
    except ValueError as error:
        if valid:
            raise
        row["rejected"] = str(error)
    else:
        if not valid:
            raise AssertionError("accepted incorrect warmup shape or order")


def probe(args, directory, row, *, peer=False):
    """/** 主机走正式加载帧，设备用例经 CLI 加载模型并生成一个 Token。 */"""
    name = row["case"]
    if not args.model:
        cmd = [str(args.build.resolve() / "weaveinfer_qwen35_index_check"), "--warmup-protocol", name]
        result = run_case(name, cmd, directory, 30, parse_json=False)
        row["native"] = result
        if (result["status"] != "PASS" or f"QWEN35_WARMUP_PASS {name}" not in
                (directory / f"{name}.stdout.log").read_text().splitlines()):
            raise RuntimeError(f"warmup frame check failed for {name}")
        return

    tokens, chunk, length = DEVICE[name]
    extra = ["--max-context-length", "2048", "--max_batched_tokens", str(tokens), "--chunked_prefill_size", str(chunk)]
    with patch.dict(os.environ, WEAVEINFER_GENERATION_PROGRESS_TRACE="1"):
        with (directory / "stdout.log").open("w") as out, (directory / "stderr.log").open("w") as err:
            with redirect_stdout(out), redirect_stderr(err):
                row["result"] = run_entry(args, directory, "run", tokens=tokens, extra=extra)
    return (length,)


def audit(directory, length, row):
    """/** 核对实际执行形状和生成。短预算逐段核对进度，完整预热另查实际输出。 */"""
    root, = directory.glob("logs/*/session")
    attempts = row["result"]["startup_attempts"]
    if attempts[0]["prefill_limit"] != length:
        raise ValueError("incorrect initial warmup length")
    previous = [(attempt["prefill_limit"], attempt["context_limit"]) for attempt in attempts[:-1]]
    length = attempts[-1]["prefill_limit"]
    check_warmup(root / "native.stderr.log", length, row, context=row["result"]["context_limit"], previous=previous)
    result = json.loads((root / "request-000001.response.json").read_text())
    if len(result["request"]["token_ids"]) > length:
        audit_progress(directory, length, row)
    elif [step["token_id"] for step in result["steps"]] != row["result"]["token_ids"]:
        raise ValueError("sample and generation result disagree")


if __name__ == "__main__":
    sys.exit(run_suite("进程预热分块与加载协议", FIXTURES, HOST, DEVICE, fixture, audit, probe=probe))

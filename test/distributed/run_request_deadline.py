#!/usr/bin/env python3
"""请求绝对时限的 Python 服务协议模拟及 C++ 主机调度检查。"""

from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import sys
import time

from run_http_admission import call, payload, require, serving
from run_process_tp import run_case
from run_qwen35_batch import run_suite
from weaveinfer.qwen3_process_session import GenerationCleanupError, GenerationTimedOut, Qwen3ProcessSession

BAD_INPUTS = dict(zero=0, negative=-1, boolean=True, text="1", overflow=2**63, sentinel=2**63 - 1)
FAULTS = ("capability", "mismatch", "early", "missing", "conflict", "unallocated", "bad_flag",
          "unsolicited", "cleanup", "no_cache")
FIXTURES = tuple("mux_round_deadline_" + mode for mode in ("http", "legacy", "cancel", "partial",
                 *FAULTS, *("invalid_" + name for name in BAD_INPUTS)))
RESTORE = {
    "deadline_restore_peer_ok": ("length", 512),
    "deadline_restore_peer_cancel": ("cancelled", 0),
    "deadline_restore_peer_discard": ("length", 512),
    "deadline_restore_peer_mismatch": "rank=3 inconsistent TP control progress",
    "deadline_restore_peer_stale": "rank 3: process TP session/sequence mismatch",
    "deadline_restore_ok": ("length", 512),
    "deadline_restore_cancel": ("cancelled", 0),
    "deadline_restore_timeout": ("timeout", 0),
    "deadline_restore_missing": "incomplete TP control replies",
    "deadline_restore_mismatch": "rank=3 inconsistent TP control progress",
}
# 逐项模拟主机检查器的证据，独立验证正常交付与故障隔离均不能仅凭退出码通过。
EVIDENCE = {
    "resumed": ("ok", {"finish_reason": "length", "restored_tokens": 512, "handoff_verified": True}, True),
    "cancelled": ("cancel", {"finish_reason": "cancelled", "restored_tokens": 0, "handoff_verified": True}, True),
    "expired": ("timeout", {"finish_reason": "timeout", "restored_tokens": 0, "handoff_verified": True}, True),
    "missing_rank": ("missing", {"failure": "incomplete TP control replies"}, True),
    "bad_position": ("mismatch", {"failure": "rank=3 inconsistent TP control progress"}, True),
    "early": ("ok", {"finish_reason": "length", "restored_tokens": 512}, False),
    "stale": ("cancel", {"finish_reason": "cancelled", "restored_tokens": 512, "handoff_verified": True}, False),
    "conflict": ("missing", {"failure": "incomplete TP control replies", "restored_tokens": 0}, False),
    "wrong_rank": ("mismatch", {"failure": "rank=1 inconsistent TP control progress"}, False),
    "wrong_reason": ("timeout", {"finish_reason": "length", "restored_tokens": 0, "handoff_verified": True}, False),
}
FIXTURES += tuple("restore_evidence_" + key for key in EVIDENCE)
HOST = ("deadline_wait", "deadline_running", "deadline_expired", "deadline_cancel", "deadline_index",
        "deadline_wire", "deadline_trace", "deadline_cleanup", "deadline_running_cancel", "deadline_trace_cancel", *RESTORE)


def http_case(directory, mode, session, row):
    """/** 入口保留原始时限，超时和显式取消各走对应协议。确认后续 HTTP 生成仍使用原连接。 */"""
    timeout = 4 if mode == "cancel" else 0.4
    with serving(directory, session, 1, timeout=timeout) as (service, server), ThreadPoolExecutor(1) as pool:
        status, _ = call(server, "inject", dict(payload(), deadline_ns="1"))
        require(status == 400, "client supplied a private deadline")
        first = pool.submit(call, server, "A", payload())
        until = time.monotonic() + 3
        while not (directory / "first").exists():
            require(not first.done() and time.monotonic() < until, "request was not delivered")
            time.sleep(0.005)
        message = json.loads((directory / "first.json").read_text())
        with service._condition:
            job = service._jobs["A"]
            expected = str(math.ceil(job.deadline * 1_000_000_000)) if mode != "legacy" else None
        require(message.get("deadline_ns") == expected, "service changed original deadline")
        if mode == "cancel":
            require(job.internal_uuid == message["uuid"], "coordinator received a different UUID")
            require(call(server, "A", method="DELETE", headers={"X-Submission-ID": "0" * 32})[0] == 404,
                    "unmatched submission cancelled")
            require(call(server, "A", method="DELETE", headers={"X-Submission-ID": message["uuid"]})[0] == 202,
                    "explicit cancellation failed")
        status, response = first.result(timeout=6)
        row.update(status_code=status, response=response, original_deadline=expected)
        require(status == (499 if mode == "cancel" else 504), str(response))
        require(response["error"]["message"] == ("request cancelled" if mode == "cancel"
                else "request deadline exceeded"), "wrong client error")
        status, response = call(server, "B", payload("B"))
        require(status == 200 and response["choices"][0]["message"]["content"] == "4", str(response))
        require(service.health()["inflight_requests"] == 0, "entry leaked")


def fixture(directory, name, row):
    """/** 模拟执行端仅收发协议，实际 HTTP 入口和客户端负责验证应答、交付结果及隔离异常。 */"""
    if name.startswith("restore_evidence_"):
        case, result, accepted = EVIDENCE[name.removeprefix("restore_evidence_")]
        row["result"] = result
        try:
            verify_restore("deadline_restore_" + case, result)
        except AssertionError:
            if accepted:
                raise
            row["rejected"] = True
        else:
            require(accepted, "accepted invalid restore report")
        return

    mode = name.removeprefix("mux_round_deadline_")
    config = dict(model_type="qwen3_5", text_config=dict(model_type="qwen3_5_text", vocab_size=16, eos_token_id=15))
    (directory / "config.json").write_text(json.dumps(config))
    binary = Path(__file__).with_name("qwen35_entry_fixture.py").resolve()
    session = Qwen3ProcessSession(binary, binary, directory, "0", directory / "logs", timeout=8,
                                  environment=dict(os.environ, CUDA_VISIBLE_DEVICES="0"),
                                  online=True, max_batch=2, max_batched_tokens=7)
    try:
        with session:
            if mode in ("http", "legacy", "cancel"):
                http_case(directory, mode, session, row)
            else:
                request = dict(token_ids=[1], max_new_tokens=2)
                if mode.startswith("invalid_"):
                    try:
                        session.generate(request, _deadline_ns=BAD_INPUTS[mode.removeprefix("invalid_")])
                    except ValueError as error:
                        require("request deadline" in str(error), str(error))
                    else:
                        raise AssertionError("invalid deadline reached coordinator")
                deadline = None if mode == "unsolicited" else 1
                if mode == "early":
                    deadline = time.monotonic_ns() + 30_000_000_000
                if mode == "partial":
                    deadline = time.monotonic_ns() + 100_000_000
                tokens = []
                try:
                    session.generate(request, _deadline_ns=deadline,
                                     on_token=tokens.append if mode == "partial" else None)
                except GenerationTimedOut as error:
                    require(mode == "partial" or mode.startswith("invalid_"), "accepted bad receipt")
                    require(error.report["admitted"] is (mode == "partial") and
                            tokens == ([2] if mode == "partial" else []), "lost partial response")
                    row.update(receipt=error.report, tokens=tokens)
                else:
                    raise AssertionError("timeout treated as success")
                result = session.generate(dict(token_ids=[3], max_new_tokens=1))
                require(result["id"] == 2 and result["token_ids"] == [4], "connection not reusable")
        require(mode not in FAULTS and session.state == "closed", "expected isolated connection")
    except RuntimeError as error:
        expected = {"capability": "invalid request deadline capability", "cleanup": "request cleanup failed",
                    "no_cache": "invalid KV state"}.get(mode, "invalid request deadline receipt")
        if mode not in FAULTS or expected not in str(error) or session.state != "failed":
            raise
        require(isinstance(error, GenerationCleanupError) == (mode == "cleanup"), "wrong failure type")
        row.update(error=str(error), state=session.state)
    require(session.process_group_reaped, "fixture processes leaked")


def probe(args, directory, row, *, peer=False):
    """/** 仅使用已有的 C++ 主机检查器，要求调度和资源确认均通过。 */"""
    name = row["case"]
    result = run_case(name, [str(args.build.resolve() / "weaveinfer_tp_check"), "--control-only",
                            "--case", name], directory, 20)
    row["result"] = result
    require(result.get("status") == "PASS" and result.get("case") == name and result.get("reaped") is True
            and result.get("backend") == "process/control-only" and result.get("deadline_verified") is True,
            str(result))
    if name in RESTORE:
        verify_restore(name, result)


def verify_restore(name, result):
    """/** 逐项核对 TP4 主机回执，确认正常续算、结束后收尾和整组隔离互不替代。 */"""
    expected = RESTORE[name]
    if name.startswith("deadline_restore_peer_"):
        for key in ("early_ranks", "progress_ranks"):
            require(result.get(key) == [2, 0, 1] and all(type(rank) is int for rank in result[key]), str(result))
        if isinstance(expected, str):
            require("peer_finish" not in result, str(result))
        else:
            require(result.get("peer_finish") == ("cancelled" if name.endswith("_discard") else "length"), str(result))
    if isinstance(expected, str):
        require(result.get("failure") == expected and "restored_tokens" not in result
                and "handoff_verified" not in result, str(result))
    else:
        require(result.get("handoff_verified") is True and "failure" not in result
                and (result.get("finish_reason"), result.get("restored_tokens")) == expected, str(result))


if __name__ == "__main__":
    sys.exit(run_suite("服务请求时限与在途回执", FIXTURES, HOST, (), fixture, None, probe=probe))

#!/usr/bin/env python3
"""进程准入策略。正式 HTTP 和客户端接模拟协调器，C++ 调度行为单独用已构建的检查器验证。"""

from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import sys
from unittest import mock

from run_http_admission import call, payload, require, serving
from run_process_tp import run_case
from run_qwen35_batch import run_suite
from weaveinfer import process_admission
from weaveinfer.process_tp import ProcessTPModel, validate_options
from weaveinfer.util import make_normal_parser

# 分别统计 HTTP 的策略、字段、授权和返回码。传输用例另走完整模型适配层。
HTTP = {
    "fcfs_absent": ({}, 200), "fcfs_zero": ({"priority": 0}, 200),
    "fcfs_negative": ({"priority": -10}, 400), "fcfs_positive": ({"priority": 5}, 400),
    "fcfs_string": ({"priority": "-10"}, 400), "priority_string": ({"priority": "-10"}, 400),
    "priority_absent": ({}, 200), "priority_zero": ({"priority": 0}, 200),
    "priority_bool": ({"priority": True}, 400), "priority_float": ({"priority": 1.0}, 400),
    "priority_null": ({"priority": None}, 400), "priority_missing": ({"priority": -10}, 403),
    "priority_wrong": ({"priority": 5}, 403), "priority_unconfigured": ({"priority": -1}, 403),
    "priority_duplicate": ({"priority": 1}, 403), "priority_forged": ({"priority": -1, "authorized": True}, 400),
}
CONFIG = {"policy_default": {}, "policy_fcfs_flag": {},
          "policy_explicit": dict(scheduling_policy="priority", admission_lookahead=0),
          "policy_bad": dict(scheduling_policy="other"), "policy_negative": dict(admission_lookahead=-1),
          "policy_overflow": dict(admission_lookahead=2**31), "policy_bool": dict(waiting_protection_ms=False),
          "policy_zero": dict(waiting_protection_ms=0)}
SESSION = ("mux_round_policy", "mux_round_policy_large", "mux_round_policy_missing",
           "mux_round_policy_fcfs", "mux_round_policy_changed", "mux_round_policy_bool")
HOST = ("policy_signed", "policy_stable", "policy_large", "policy_fcfs", "policy_invalid",
        "policy_skip", "policy_cutoff", "policy_disabled", "policy_reset", "policy_no_reset", "policy_unblocked",
        "policy_before", "policy_exact", "policy_longest", "policy_surplus", "policy_cancel", "policy_resume",
        "policy_bypass", "policy_preempt", "policy_tie")


def http_case(directory, name, row):
    """/** 经回环 HTTP 检查拒绝发生在提交前，省略和零值不要求凭证。 */"""
    fields, expected = HTTP[name]
    mode = "fcfs" if name.startswith("fcfs") else "priority"
    ready = dict(token_events=True, cancellation="request_id_datagram", workers=[], session_multiplex=1,
                 admission_policy=dict(process_admission.DEFAULT_POLICY, policy=mode))
    session = mock.Mock(spec=["ready", "generate", "close", "state", "timeout"], ready=ready, state="ready", timeout=8)
    session.generate.return_value = dict(id=1, token_ids=[2], finish_reason="length")
    session.close.side_effect = lambda: setattr(session, "state", "closed")
    headers = {}
    if name in ("priority_duplicate", "priority_unconfigured", "fcfs_positive", "priority_string"):
        headers["Authorization"] = "Bearer fixture-only"
    if name in ("priority_wrong", "priority_duplicate"):
        headers["authorization"] = "Bearer incorrect"
    if name == "priority_unconfigured":
        os.environ.pop(process_admission.PRIORITY_KEY)
    with serving(directory, session, 1) as (service, server):
        status, data = call(server, "A", dict(payload(), **fields), headers=headers)
        row.update(http_status=status, response=data, submissions=session.generate.call_count)
        require(status == expected and session.generate.call_count == int(expected == 200), "wrong admission")
        if expected == 200:
            require(data["choices"][0]["message"]["content"] == "2", "wrong output")
            require(not session.generate.call_args.kwargs.get("priority"), "unexpected priority")
        else:
            reason = ("not authorized" if expected == 403 else "unsupported" if name == "priority_forged" else
                      "scheduling-policy" if name in ("fcfs_positive", "fcfs_negative") else "integer")
            require(reason in data["error"]["message"] and not service._inflight, "bad rejection or slot leak")


def session_case(directory, name, row):
    """/** 正式模型适配层到模拟原生会话，检查启动、授权传输、乱序结果及关闭。 */"""
    binary = str(Path(__file__).with_name("qwen35_entry_fixture.py").resolve())
    args = make_normal_parser("check").parse_args([str(directory), "--tp_backend", "process", "--tp", "1",
        "--tp-binary", binary, "--tp-worker", binary, "--tp-output", str(directory / "logs"), "--tp-timeout", "10", "--tp-request-timeout", "7",
        "--max-batch", "2", "--max-batched-tokens", "7", "--scheduling-policy", "priority",
        "--admission-lookahead", "0", "--waiting-protection-ms", "250"])
    args.command = "serve"
    invalid = name not in ("mux_round_policy", "mux_round_policy_large")
    a, b = (2**61 + 1, 2**61) if name.endswith("large") else (-10, 5)
    try:
        with mock.patch.dict(sys.modules, transformers=mock.Mock()), ProcessTPModel(args) as model:
            row["policy"] = model.ready["admission_policy"]
            require(row["policy"] == dict(policy="priority", lookahead=0, protection_ms=250), "bad configuration")
            with serving(directory, model, 2) as (_, server), ThreadPoolExecutor(max_workers=2) as pool:
                jobs = [pool.submit(call, server, key, dict(payload(key, stream), priority=value),
                                    headers={"Authorization": "Bearer fixture-only"})
                        for key, stream, value in (("A", False, a), ("B", True, b))]
                answers = [job.result(timeout=12) for job in jobs]
                row["answers"] = answers
                require(answers[0][0] == 200 and answers[0][1]["choices"][0]["message"]["content"] == "2"
                        and answers[1] == (200, "4"), "lost JSON/SSE result or crossed requests")
                row["wire"] = json.loads((directory / "priorities.json").read_text())
                require(row["wire"] == {"1": str(a), "3": str(b)}, "priority precision or identity lost")
    except RuntimeError as error:
        if not invalid or "admission policy" not in str(error):
            raise
        row["rejected"] = str(error)
    else:
        require(not invalid and model.session.process_group_reaped, "bad receipt or leaked coordinator")
    require(not any(b"fixture-only" in p.read_bytes() for p in directory.rglob("*") if p.is_file()),
            "credential logged")


def fixture(directory, name, row):
    """/** 配置用例通过正式解析与校验，其余用例仅替换原生执行端或分词器。 */"""
    text = dict(model_type="qwen3_5_text", vocab_size=16, eos_token_id=15)
    (directory / "config.json").write_text(json.dumps(dict(model_type="qwen3_5", text_config=text)))
    with mock.patch.dict(os.environ, WEAVEINFER_PRIORITY_API_KEY="fixture-only", CUDA_VISIBLE_DEVICES="0"):
        if name in SESSION:
            return session_case(directory, name, row)
        if name in HTTP:
            return http_case(directory, name, row)
        flags = ["--scheduling-policy", "fcfs"] if name == "policy_fcfs_flag" else []
        args = make_normal_parser("check").parse_args([str(directory), "--tp_backend", "process", "--tp", "1", *flags])
        vars(args).update(CONFIG[name])
        valid = name in ("policy_default", "policy_fcfs_flag", "policy_explicit")
        try:
            validate_options(args)
        except ValueError as error:
            if valid or not any(key.replace("_", "-") in str(error) for key in CONFIG[name]):
                raise
            row["rejected"] = str(error)
        else:
            row["policy"] = process_admission.settings(**process_admission.options(args))
            require(valid and row["policy"] == (dict(policy="priority", lookahead=0, protection_ms=5000)
                    if CONFIG[name] else dict(policy="fcfs", lookahead=8, protection_ms=5000)), "bad settings")


def probe(args, directory, row, *, peer=False):
    """/** 仅使用已有原生产物，要求检查器确实验证了调度顺序。 */"""
    name = row["case"]
    command = [str(args.build.resolve() / "weaveinfer_tp_check"), "--control-only", "--case", name]
    result = run_case(name, command, directory, 20)
    row["result"] = result
    require(result.get("status") == "PASS" and result.get("case") == name and result.get("reaped") is True
            and result.get("backend") == "process/control-only" and result.get("policy_verified") is True,
            f"missing policy evidence: {result}")


if __name__ == "__main__":
    raise SystemExit(run_suite("准入顺序、累计等待保护与权限", tuple(HTTP) + tuple(CONFIG) + SESSION, HOST,
                               (), fixture, None, probe=probe))

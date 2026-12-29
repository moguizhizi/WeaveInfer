#!/usr/bin/env python3
"""核对常驻批处理的活动 KV 页反馈。模拟服务和已有主机检查器独立运行。"""

import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

from run_http_admission import require
from run_input_rejection import probe
from run_qwen35_batch import run_suite
from weaveinfer.qwen3_process_session import GenerationRejected, Qwen3ProcessSession
from weaveinfer.util import make_normal_llm_model, make_normal_parser

RETRY = {
    "retry_limit": ["--release-retry-limit", "2"],
    "retry_interval": ["--release-retry-interval-ms", "10000"],
    "retry_boundary": ["--release-retry-limit", "3", "--release-retry-interval-ms", "10000"],
    "retry_once": ["--release-retry-limit", "1", "--release-retry-interval-ms", "29999"],
    "retry_lookup": ["--release-retry-limit", "2", "--release-retry-interval-ms", "10000"],
}
FAILURES = {
    "protocol_bool": "invalid session startup response", "count_float": "invalid session startup response",
    "retry_missing": "inconsistent release retry configuration",
    "retry_bool": "inconsistent release retry configuration",
    "version": "invalid load telemetry version", "bool": "invalid load telemetry version",
    "missing": "missing resident load capability", "wrong_limit": "inconsistent resident KV load",
    "at_start": "invalid KV load page counts", "zero": "inconsistent resident KV load",
    "pressure": "invalid KV load usage", "unbalanced": "inconsistent resident KV load",
    "drift": "inconsistent resident KV load", "sequence": "out-of-order KV load event",
    "incomplete": "missing final KV load statistics",
}
CASES = tuple("resident_load_" + n for n in ("tp1", "tp2", "tp4", "other", "stream", "off", "rejected",
                                             *RETRY, *FAILURES))
CASES += ("sync_load_valid", "sync_load_missing", "sync_load_wrong_token")
HOST = ("round_all_rejected",)


def factory(directory, tp, *extra, moe=False):
    """/** 由正式解析器启动本地 FP16 模拟模型，保持嵌套文本配置与设备选择。 */"""
    data = dict(model_type="qwen3_5", text_config=dict(model_type="qwen3_5_text", vocab_size=16, eos_token_id=15))
    if moe:
        from run_qwen35_moe_entry import config
        data = config("run")
    (directory / "config.json").write_text(json.dumps(data))
    binary = Path(__file__).with_name("qwen35_entry_fixture.py").resolve()
    args = make_normal_parser("process").parse_args([
        str(directory), "--tp-backend", "process", "--tp", str(tp), "--tp-binary", str(binary),
        "--tp-worker", str(binary), "--tp-output", str(directory / "logs"), "--tp-timeout", "10", "--tp-request-timeout", "8",
        "--max_batch", "2", "--max_batched_tokens", "128", "--chunked_prefill_size", "64", *extra])
    args.command = "serve"
    return args


def tokenizer_module():
    tok = SimpleNamespace(chat_template="fixture", eos_token_id=15, apply_chat_template=lambda *a, **kw: [1, 2],
                          decode=lambda ids, **kw: "答" if ids == [3] else "unexpected")
    return SimpleNamespace(AutoTokenizer=SimpleNamespace(from_pretrained=lambda *a, **kw: tok))


def sync_events(directory, name, row):
    """/**
     * 保持最终回执正确，单独验证同步会话在回调前核对中间帧身份。
     * @param directory 本次模拟的模型和进程日志目录。
     * @param name 正常序列、缺失负载 UUID 或错配 Token UUID。
     * @param row 保留实际交付的事件以及会话回收结果。
     */"""
    (directory / "config.json").write_text(json.dumps(dict(model_type="qwen3_5", vocab_size=16)))
    binary = Path(__file__).with_name("qwen35_entry_fixture.py")
    session = Qwen3ProcessSession(binary, binary, directory, "0", directory / "logs", timeout=8,
                                  environment=dict(os.environ, CUDA_VISIBLE_DEVICES="0"))
    samples = row["samples"] = []
    tokens = row["tokens"] = []
    try:
        with session:
            require(not session.ready.get("session_multiplex"), "expected synchronous protocol")
            session.load_observer = samples.append
            result = session.generate(dict(token_ids=[1], max_new_tokens=1), on_token=tokens.append,
                                      _uuid="00112233445546778899aabbccddeeff")
    except RuntimeError as error:
        row["error"] = str(error)
        if name == "sync_load_valid" or "executor response UUID mismatch" not in str(error):
            raise
        require(session.state == "failed" and not tokens, "mismatched Token was delivered")
        require([s["kv_cache_usage"] for s in samples] == ([0.125] if name == "sync_load_wrong_token" else []),
                "mismatched load was delivered")
    else:
        require(name == "sync_load_valid" and result["token_ids"] == tokens == [3], "accepted wrong identity")
        require([s["kv_cache_usage"] for s in samples] == [0.125, 0.0], "missing load")
    row["reaped"] = session.process_group_reaped
    require(row["reaped"], "session not reaped")


def fixture(directory, name, row):
    """/** 检查回调、序号、逐卡容量、运行与完成的页压力以及真实返回 Token。 */"""
    if name.startswith("sync_load_"):
        return sync_events(directory, name, row)
    kind = name.removeprefix("resident_load_")
    size = {"tp1": 1, "tp4": 4, "rejected": 1}.get(kind, 2)
    request = dict(token_ids=[1] * 129, max_new_tokens=1, top_k=0, top_p=1, temperature=0, seed=0, eos_token_ids=[])
    actions = row["samples"] = []
    tokens = row["tokens"] = []
    flags = RETRY.get(kind, RETRY["retry_once"] if kind.startswith("retry_") else [])
    args = factory(directory, size, *flags)
    if kind in ("retry_limit", "retry_interval", "retry_boundary"):
        try:
            with make_normal_llm_model(args):
                raise AssertionError("invalid release retry policy accepted")
        except ValueError as error:
            row["error"] = str(error)
            require("--release-retry-limit" in row["error"] and not (directory / "started.json").exists(),
                    "unrelated or late rejection")
        return
    with patch.dict(sys.modules, transformers=tokenizer_module()):
        try:
            with make_normal_llm_model(args) as model:
                row["workers"] = model.ready["workers"]
                row["retry"] = {k: v for k, v in model.ready.items() if k.startswith("release_retry_")}
                require(row["retry"] == {k[2:].replace("-", "_"): int(v) for k, v in zip(flags[::2], flags[1::2])},
                        "release retry flags lost or added")
                require(model.session.load_state["kv_cache_usage"] == 0, "not empty at startup")
                if kind != "off":
                    model.session.load_observer = actions.append
                if kind == "rejected":
                    try:
                        model.generate(request, on_token=tokens.append)
                    except GenerationRejected as error:
                        row["rejection"] = error.report
                        require(str(error) == "invalid prefill input range" and not tokens and len(actions) == 1 and
                                actions[0]["kv_cache_usage"] == 0 and
                                error.report["load_samples"] == [dict(actions[0], phase="complete", sequence=0)],
                                "unexpected progress for rejected request")
                    else:
                        raise AssertionError("accepted rejected input")
                    actions.clear()
                result = model.generate(request, on_token=tokens.append if kind == "stream" else None)
                row["result"] = result
                require(result["token_ids"] == [3] and len(row["workers"]) == size, "wrong output or rank count")
                require(tokens == ([3] if kind == "stream" else []), "wrong Token event")
                if kind == "off":
                    require(not actions and "load_samples" not in result, "unsubscribed data")
                else:
                    require([(s["sequence"], s["phase"]) for s in result["load_samples"]] ==
                            [(0, "running"), (1, "complete")], "invalid sampling order")
                    expected = [2, 1 if kind == "other" else 0]
                    for sample, used in zip(result["load_samples"], expected):
                        require(sample["kv_cache_usage"] == used / 16 and sample["workers"] == [
                            dict(rank=i, total_pages=16 + i, free_pages=16 + i - used) for i in range(size)],
                            "wrong active pages")
                    require([s["kv_cache_usage"] for s in actions] == [n / 16 for n in expected] and
                            actions[-1]["sampled_at"] >= actions[0]["sampled_at"], "out-of-order observation")
        except RuntimeError as error:
            row["error"] = str(error)
            if kind not in FAILURES or FAILURES[kind] not in str(error):
                raise
        else:
            require(kind not in FAILURES, "accepted invalid resident evidence")


if __name__ == "__main__":
    sys.exit(run_suite("稠密常驻副本 KV 负载反馈", CASES, HOST, (), fixture, None, probe=probe))

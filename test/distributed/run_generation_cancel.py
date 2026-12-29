#!/usr/bin/env python3
"""单卡连续批处理的取消与拒绝应答。使用正式 Python 客户端和模拟进程，不加载模型。"""

import json
import os
from pathlib import Path
from threading import Event

from run_http_admission import require
from run_qwen35_batch import run_suite
from run_session_io import fixture as concurrent_fixture
from weaveinfer.qwen3_process_session import (GenerationCancelled, GenerationCleanupError,
                                             GenerationObserverError, GenerationRejected, Qwen3ProcessSession)

VALID = ("waiting", "old_waiting", "partial", "old_active", "observer", "completed")
FAULTS = dict.fromkeys(("unsolicited", "flag", "no_flag", "status", "error", "conflict", "other", "missing_request",
                        "not_admitted", "bad_admitted", "extra", "overrun", "after_eos", "bad_token", "double_cache"),
                       "invalid request cancellation receipt")
FAULTS.update(dict.fromkeys(("stream", "missing_step"), "token events do not match final result"))
FAULTS.update(dict.fromkeys(("active", "numeric_bool", "bool_count"), "invalid KV state"))
FAULTS["cleanup"] = "request cleanup failed"
FAULTS["bad_success"] = "invalid session generated output"
INVALID_REJECTION = {
    f"mux_round_reject_{mode}": "invalid generation rejection"
    for mode in ("unadmitted_output", "wrong_request", "no_error", "conflict", "bad_flag",
                 "missing_request", "final_tokens", "double_cache", "bad_steps", "outside_vocab")
}
REJECTIONS = dict(mux_round_reject_waiting=GenerationRejected, mux_round_reject_active=GenerationRejected,
                  mux_round_reject_partial=GenerationRejected)
FIXTURES = tuple("mux_round_abort_" + mode for mode in (*VALID, *FAULTS)) + (*INVALID_REJECTION, *REJECTIONS)


def fixture(directory, name, row):
    """/**
     * 验证取消与请求级拒绝。检查应答能否保留已交付内容并隔离有问题的会话。
     * @param directory 仅本例使用的模型配置和协议记录目录。
     * @param name 用例名指定唯一时序或应答故障。
     * @param row 保存实际流式输出、原始应答或异常，以及后续生成结果。
     */"""
    if name.startswith("mux_round_reject_"):
        return concurrent_fixture(directory, name, row, broken=INVALID_REJECTION, rejected=REJECTIONS)
    mode = name.removeprefix("mux_round_abort_")
    cfg = dict(model_type="qwen3_5", text_config=dict(model_type="qwen3_5_text", vocab_size=16))
    (directory / "config.json").write_text(json.dumps(cfg))
    binary = Path(__file__).with_name("qwen35_entry_fixture.py").resolve()
    session = Qwen3ProcessSession(binary, binary, directory, "0", directory / "logs", timeout=8,
                                  environment=dict(os.environ, CUDA_VISIBLE_DEVICES="0"),
                                  online=True, max_batch=2, max_batched_tokens=7)
    request = dict(token_ids=[1], max_new_tokens=1 if mode == "completed" else 3, eos_token_ids=[15])
    waiting = mode in ("waiting", "old_waiting")
    cancel = Event()
    if waiting:
        cancel.set()
    tokens = row["tokens"] = []

    def observe(token):
        tokens.append(token)
        if mode == "observer":
            raise ValueError("stop callback")
        if mode != "unsolicited":
            cancel.set()

    try:
        with session:
            try:
                result = session.generate(request, cancel_event=cancel, on_token=observe)
            except (GenerationCancelled, GenerationObserverError) as error:
                require(mode in VALID and mode != "completed" and
                        isinstance(error, GenerationObserverError) == (mode == "observer"), "wrong cancellation")
                result = error.report
                require(result["cancelled"] is True and result["admitted"] is not waiting and
                        result["steps"] == [dict(token_id=t) for t in tokens], "incorrect partial output")
            else:
                require(mode == "completed" and result["token_ids"] == [2], "wrong success")
            row["receipt"] = result
            require(tokens == ([] if waiting else [2]), "invalid prefix")
            notice = json.loads((directory / "cancel.json").read_text())
            require(notice == dict(id=result["id"], op="cancel", uuid=result["uuid"]), "wrong cancellation owner")
            peer = row["peer"] = session.generate(dict(token_ids=[3], max_new_tokens=1))
            require(peer["token_ids"] == [4] and peer["id"] == 2, "not reusable")
        require(session.state == "closed" and mode in VALID, "missing failure")
    except RuntimeError as error:
        if (mode not in FAULTS or FAULTS[mode] not in str(error) or session.state != "failed"
                or isinstance(error, GenerationCleanupError) != (mode == "cleanup")):
            raise
        row.update(error=str(error), state=session.state)
    require(session.process_group_reaped, "fixture processes leaked")


if __name__ == "__main__":
    raise SystemExit(run_suite("取消、拒绝回执与部分生成结果", FIXTURES, (), (), fixture, None))

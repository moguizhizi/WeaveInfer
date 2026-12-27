#!/usr/bin/env python3
"""通过正式模型工厂和服务提交入口验证 Qwen3.5 稠密 TP。分词器和设备应答使用模拟实现。"""

from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch
import uuid

from run_qwen35_batch import run_suite
from weaveinfer.qwen3_process_chat import qwen35_backend
from weaveinfer.qwen3_process_server import ChatService
from weaveinfer.qwen3_process_session import GenerationRejected
from weaveinfer.util import make_normal_llm_model, make_normal_parser

FAILURES = {
    "resident_no_batch": "batching capability", "resident_no_capacity": "requires multiplex and KV",
    "resident_bad_idle": "invalid KV state", "resident_bad_close": "invalid KV state",
    "resident_switched": "worker changed", "resident_bad_result": "session failed",
    "resident_short_result": "invalid KV state",
}
CASES = ("resident_tp1", "resident_tp2", "resident_tp4", "mux_tp2", "mux_tp4", "kv_http_factory", *FAILURES)


def require(ok, message):
    if not ok:
        raise AssertionError(message)


def service_request(model, directory, row):
    """核对服务交付的原始截止时间、内部 UUID 和已完成请求的外部 ID 复用。"""
    service = ChatService(model, model.hf_tokenizer, directory, "fixture", model.output, request_timeout=10)
    try:
        jobs = []
        for idx in (1, 2):
            job = service.submit(dict(model="fixture", messages=[dict(role="user", content="A")],
                                      max_tokens=1), request_id="same-client-id")
            require(job.done.wait(12) and job.status == 200, service.failure or str(job.response))
            frame = json.loads((directory / f"frame-{idx}.json").read_text())
            require(frame["uuid"] == job.internal_uuid and frame["id"] == idx, "request identity")
            require(frame["deadline_ns"] == str(math.ceil(job.deadline * 1_000_000_000)), "deadline mismatch")
            require(job.response["choices"][0]["message"]["content"] == "答" and
                    job.response["usage"]["completion_tokens"] == 1, "wrong service output")
            jobs.append(frame)
        require(jobs[0]["uuid"] != jobs[1]["uuid"], "reused internal UUID")
        health = service.health()
        require(health["status"] == "ready" and health["direct_submission"] and not health["inflight_requests"]
                and health["backend"] == model.backend and health["workers"] == model.ready["workers"], "bad health")
        row.update(health=health, jobs=jobs)
    finally:
        service.close()


def concurrent(model, row):
    """两个请求必须在同一常驻组中并发提交，模拟协调器收到两者后逆序反馈。"""
    keys = [uuid.uuid4().hex for _ in range(2)]
    events = [[], []]

    def submit(i):
        request = dict(token_ids=[i + 1], max_new_tokens=1, temperature=0, top_p=1, top_k=0, seed=0, eos_token_ids=[])
        return model.generate(request, _uuid=keys[i], on_token=events[i].append)

    with ThreadPoolExecutor(2) as pool:
        results = list(pool.map(submit, range(2)))
    for i, data in enumerate(results):
        require(data["uuid"] == keys[i] and data["token_ids"] == events[i] == [i + 2], "crossed token or result")
        require(data["workers"] == model.ready["workers"], "changed workers")
    row.update(results=results, events=events)


def fixture(directory, name, row):
    """经真实 Python 会话启动本地模拟子进程，错误握手和不可信归还都必须隔离。"""
    devices = [0] if name == "resident_tp1" else [2, 0, 3, 1] if name.endswith("tp4") else [1, 0]
    (directory / "config.json").write_text(json.dumps(
        dict(model_type="qwen3_5", text_config=dict(model_type="qwen3_5_text", vocab_size=16, eos_token_id=15))))
    tokenizer = SimpleNamespace(chat_template="fixture", eos_token_id=15,
                                apply_chat_template=lambda *a, **kw: [1, 2],
                                decode=lambda ids, **kw: "答" if ids == [3] else "unexpected")
    binary = Path(__file__).with_name("qwen35_entry_fixture.py").resolve()
    spec = "1" if len(devices) == 1 else ",".join(map(str, devices))
    args = make_normal_parser("process").parse_args([
        str(directory), "--tp-backend", "process", "--tp", spec, "--tp-binary", str(binary),
        "--tp-worker", str(binary), "--tp-output", str(directory / "logs"), "--tp-timeout", "20", "--tp-request-timeout", "10",
        "--max_batch", "2", "--max_batched_tokens", "128", "--chunked_prefill_size", "64"])
    args.command = "serve"
    module = SimpleNamespace(AutoTokenizer=SimpleNamespace(from_pretrained=lambda *a, **kw: tokenizer))
    with patch.dict(os.environ, CUDA_VISIBLE_DEVICES="0,1,2,3", WEAVEINFER_PREFIX_CACHE="0", WEAVEINFER_CUDA_GRAPH="0"), \
            patch.dict(sys.modules, transformers=module):
        try:
            with make_normal_llm_model(args) as model:
                row["ready"] = model.ready
                require(model.backend == model.ready["backend"] == qwen35_backend(devices), "backend mismatch")
                require([w["device"] for w in model.ready["workers"]] == devices, "rank mismatch")
                require(model.ready["startup_candidate"]["mode"] == "online", "online mode missing")
                if name.startswith("mux_"):
                    concurrent(model, row)
                elif name == "kv_http_factory":
                    request = dict(token_ids=[1] * 2049, max_new_tokens=1, top_k=0, top_p=1,
                                   temperature=0, seed=0, eos_token_ids=[])
                    try:
                        model.generate(request)
                    except GenerationRejected as error:
                        row["rejection"] = error.report
                        require(error.report.get("error") == "kv_cache_capacity_exceeded"
                                and error.report["kv_rejection"]["required_pages"] == 17, "invalid rejection")
                    else:
                        raise AssertionError("oversized request accepted")
                    require(model.generate(dict(request, token_ids=[1]))["token_ids"] == [3], "failed to reuse")
                elif name in FAILURES:
                    model.generate(dict(token_ids=[1], max_new_tokens=1, top_k=0, top_p=1,
                                        temperature=0, seed=0, eos_token_ids=[]))
                else:
                    service_request(model, directory, row)
        except RuntimeError as error:
            if name not in FAILURES or FAILURES[name] not in str(error):
                raise
            row["detected"] = str(error)
        else:
            require(name not in FAILURES, "invalid multi-worker receipt accepted")
            require(model.state == "closed" and model.session.process_group_reaped, "group not reaped")
            row["shutdown"] = model.session.shutdown
        started = json.loads((directory / "started.json").read_text())
        pids = [started["coordinator_pid"], *(worker["pid"] for worker in started["workers"])]
        require(len(set(pids)) == len(devices) + 1 and all(not Path(f"/proc/{pid}").exists() for pid in pids),
                "invalid worker identity or group leak")
        row["reaped"] = pids


if __name__ == "__main__":
    sys.exit(run_suite("稠密常驻 TP 入口与服务提交", CASES, (), (), fixture, None))

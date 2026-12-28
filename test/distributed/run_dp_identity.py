#!/usr/bin/env python3
"""通过正式 DP 工厂和会话连接核对一次提交的 UUID。仅模型和设备使用 Python 模拟。"""

import json
import sys
import time
import uuid

from run_http_admission import require
from run_qwen35_batch import run_suite
from test_process_dp import ProcessDPTests
from weaveinfer.qwen3_process_server import ChatService
from weaveinfer.util import make_normal_llm_model

POLICIES = ("load", "round_robin", "prefix")
CASES = tuple(f"{kind}_{policy}" for policy in POLICIES for kind in ("chat", "cancel", "stream", "direct")) + (
    "queued", "duplicate", "short_uuid", "wrong_version", "uppercase", "mismatch", "duplicate_ticket", "withdrawn")


def records(folder, pattern):
    return [json.loads(path.read_text()) for path in sorted(folder.glob(pattern))]


def reservation_case(model, request, name, row):
    """/** 直接通过预约入口核对同名冲突、撤销、格式和重复消费。 */"""
    key = uuid.uuid4().hex
    invalid = dict(short_uuid=key[:-1], wrong_version=key[:12] + "1" + key[13:], uppercase="ABCDEF" + key[6:])
    if name in invalid:
        try:
            model._reserve(_uuid=invalid[name])
        except ValueError:
            require(not model._reservations and model._next_rank == 0 and model._next_id == 1, "invalid UUID routed")
            return
        raise AssertionError("invalid UUID accepted")
    ticket = model._reserve(_uuid=key)
    if name == "withdrawn":
        require(model._withdraw(ticket) and not model._withdraw(ticket), "duplicate withdrawal")
    else:
        if name == "duplicate_ticket":
            require(model._generate_reserved(ticket, request)["token_ids"] == [1], "first attempt failed")
        try:
            if name == "duplicate":
                model._reserve(_uuid=key)
            elif name == "mismatch":
                model._generate_reserved(ticket, request, _uuid=uuid.uuid4().hex)
            else:
                model._generate_reserved(ticket, request)
        except ValueError:
            require(model._next_id == 2 and model._next_rank == 1, "unexpected scheduling side effects")
        else:
            raise AssertionError("accepted conflicting reservation")
        if name != "duplicate_ticket":
            result = model._generate_reserved(ticket, request)
            require(result["token_ids"] == [1] and result["uuid"] == key, "original admission was lost")

    row["dispatch"] = records(model.output, "dispatch-*.json")
    require(len(row["dispatch"]) == 1 and row["dispatch"][0]["uuid"] == key and
            row["dispatch"][0]["status"] == ("FAIL" if name == "withdrawn" else "PASS"), "wrong dispatch identity")


def chat_case(model, directory, folder, kind, row):
    """/** 通过入口提交任务，等到模拟进程收到生成消息才取消。复用外部 ID 后检查新旧身份。 */"""
    service = ChatService(model, model.hf_tokenizer, folder, "fixture", directory, queue_size=3, request_timeout=8)
    body = dict(model="fixture", messages=[dict(role="user", content="问")], max_tokens=1)
    try:
        jobs = []
        if kind in ("cancel", "queued"):
            for index in range(2 if kind == "queued" else 1):
                job = service.submit(dict(body, max_tokens=128), f"busy-{index}")
                jobs.append(job)
                until = time.monotonic() + 4
                while len(list(folder.glob("uuid-*.json"))) < index + 1:
                    require(not job.done.is_set() and time.monotonic() < until, f"generation not sent: {job.response}")
                    time.sleep(0.01)
            if kind == "queued":
                queued = service.submit(body, "queued")
                require(queued.reservation["uuid"] == queued.internal_uuid, "wrong queued UUID")
                require(service.cancel_submission(queued.id, queued.internal_uuid)[0] == 202 and
                        queued.done.wait(2) and queued.status == 499, "queue cancel did not complete")
                require(queued.internal_uuid not in model._reserved_uuids, "queued reservation leaked")
            for job in jobs:
                require(service.cancel_submission(job.id, job.internal_uuid)[0] == 202, "cancel not accepted")
                require(job.done.wait(4) and job.status == 499, f"cancel failed: {job.response}")
            row["cancel"] = records(folder, "cancel-*.json")
            require(sorted(item["uuid"] for item in row["cancel"]) == sorted(j.internal_uuid for j in jobs),
                    "wrong cancellation at coordinator")

        for _ in range(2):
            job = service.submit(body, "busy-0")
            require(job.done.wait(4) and job.status == 200, str(job.response))
            require(job.response["choices"][0]["message"]["content"] == "答", "wrong generated text")
            jobs.append(job)
        keys = {j.internal_uuid for j in jobs}
        require(len(keys) == len(jobs), "reused identity")
        row["messages"] = records(folder, "uuid-*.json")
        require(len(row["messages"]) == len(jobs) and {m["uuid"] for m in row["messages"]} == keys,
                "unexpected coordinator identity")
        row["dispatch"] = records(model.output, "dispatch-*.json")
        if kind == "queued":
            jobs.append(queued)
        require({d["dp_request_id"]: d["uuid"] for d in row["dispatch"]} ==
                {j.dp_request_id: j.internal_uuid for j in jobs}, "wrong audit mapping")
    finally:
        service.close()


def fixture(directory, name, row):
    """/** 入口、选卡、调度日志及进程通信均走正式路径，保留模拟协调器的消息用于复核。 */"""
    case = ProcessDPTests()
    try:
        case.setUp()
        case.rename_model("dp_routing_uuid")
        kind, _, policy = name.partition("_")
        if policy not in POLICIES:
            kind, policy = name, "load"
        flags = ["--dp-routing", policy, "--tp-output", str(directory / "output")]
        if policy == "prefix":
            flags += ["--prefix-cache", "true"]
        with make_normal_llm_model(case.args(*flags)) as model:
            if kind in ("chat", "cancel", "queued"):
                chat_case(model, directory, case.model, kind, row)
            elif kind in ("stream", "direct"):
                if kind == "stream":
                    require("".join(model.stream_response("问", max_length=1)) == "答", "bad stream")
                else:
                    result = model.generate(case.request)
                    require(result["token_ids"] == [1], "wrong generated token")
                row["dispatch"] = records(model.output, "dispatch-*.json")
                row["messages"] = records(case.model, "uuid-*.json")
                require(len(row["dispatch"]) == len(row["messages"]) == 1, "unexpected forwarding")
                key = row["messages"][0]["uuid"]
                require(uuid.UUID(hex=key).version == 4 and key == row["dispatch"][0]["uuid"], "identity changed")
            else:
                reservation_case(model, case.request, name, row)
            require(not model._reservations and not model._reserved_uuids, "residual admission")
        require(model.state == "closed", "pool shutdown failed")
    finally:
        case.doCleanups()


if __name__ == "__main__":
    if "--fixtures-only" not in sys.argv:
        sys.exit("仅允许使用模拟执行端")
    sys.exit(run_suite("普通 DP 提交身份与取消", CASES, (), (), fixture, None))

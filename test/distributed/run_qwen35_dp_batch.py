#!/usr/bin/env python3
"""验证正式普通 DP 服务可把多个请求交给同一个原生副本，按原提交处理乱序应答。"""

import json
import math
import os
import sys
import threading
import time
from unittest.mock import patch

from run_dp_isolation import terminate, wait_for
from run_http_admission import call, payload, require, serving
from run_qwen35_batch import run_suite
from run_qwen35_dp import environment
from run_resident_load import factory
from weaveinfer.process_admission import PRIORITY_KEY
from weaveinfer.qwen3_process_server import HTTPError
from weaveinfer.util import make_normal_llm_model

PAIRS = ("load", "rr", "tp1", "cancel", "priority", "limit", "stream", "failure")
CASES = tuple("resident_load_dp_pair_" + k for k in PAIRS) + tuple(
    "resident_load_dp_" + k for k in ("relay", "auth", "invalid", "fallback", "invalid_priority",
                                      "expiry", "sseexpiry"))

MOE_CASES = tuple("resident_load_dp_pair_moe_" + k for k in PAIRS if k != "tp1")


def snapshot(model, expected, row):
    """/** 同时核对两个副本已交付的请求数与活动页，不能因一个请求结束便把副本标为空闲。 */"""
    def matches():
        loads = model.load_snapshot()
        return (len(loads) == 2 and all(s["running"] == expected and s["waiting"] == 0 and
                s["kv_cache_usage"] == (expected / 16 if model.routing == "load" else None) for s in loads))

    wait_for(matches, f"wrong occupancy for {expected} calls per replica")
    row.setdefault("load", []).append(model.load_snapshot())


def pair(directory, model, service, server, tp, kind, row):
    """/** 两组都收到第二个提交才允许产生第一个结果，分两次放行，核实取消和迟到应答不会串流。 */"""
    jobs = []
    frames = row["frames"] = []
    try:
        for index in range(4):
            data = payload("AB"[index // 2], stream=kind == "stream")
            auth = ()
            if kind == "priority":
                data["priority"] = -9 - index
                auth = ("Bearer fixture-key",)
            job = service.submit(data, f"job-{index}", authorization=auth)
            jobs.append(job)
            path = directory / f"dev{index % 2 * tp}-frame-{index // 2 + 1}.json"
            wait_for(path.exists, "another request blocked this submission")
            frame = json.loads(path.read_text())
            frames.append(frame)
            require(frame["uuid"] == job.internal_uuid and int(frame["deadline_ns"]) == math.ceil(job.deadline * 1e9),
                    "deadline or identity changed")
            value = str(data["priority"]) if "priority" in data else None
            require(frame.get("priority") == value and "priority" not in frame["request"], "wrong priority")
        snapshot(model, 2, row)
        status, health = call(server, "health", method="GET")
        require(status == 200 and health["direct_submission"] and health["inflight_requests"] == 4 and
                not health["queued_request_ids"] and all(not job.done.is_set() for job in jobs), "serialized calls")
        if kind == "limit":
            status, body = call(server, "extra", payload())
            row["limited"] = body
            require(status == 503 and "limit" in str(body), "missing shared limit")
        if kind == "cancel":
            status, body = call(server, "job-2", method="DELETE")
            require(status == 202 and body["cancellation_requested"], "cancel not accepted")
        if kind == "failure":
            terminate(model)
            require(all(job.done.wait(3) and job.status == 503 for job in jobs[::2]), "ambiguous request replay")
            wait_for(lambda: model.replicas[0].session.process_group_reaped, "old group still running")
            require(not any(job.done.is_set() for job in jobs[1::2]), "independent calls interrupted")

        (directory / "release-2").touch()
        require(all(job.done.wait(3) for job in jobs[2:]) and not jobs[1].done.is_set(), "head-of-line blocking")
        if kind == "failure":
            require([item["running"] for item in model.load_snapshot()] == [0, 1], "old execution slot leaked")
        else:
            require(not jobs[0].done.is_set(), "first call finished too soon")
            snapshot(model, 1, row)
    finally:
        (directory / "release-2").touch()
        (directory / "release-1").touch()

    require(all(job.done.wait(3) for job in jobs), "unfinished request")
    if kind == "failure":
        require([item["running"] for item in model.load_snapshot()] == [0, 0] and
                len(list(directory.glob("dev*-frame-*.json"))) == 4, "unexpected replay after isolation")
    else:
        snapshot(model, 0, row)
    row["responses"] = [dict(status=j.status, result=j.response, rank=j.dp_rank) for j in jobs]
    for index, job in enumerate(jobs):
        require(job.dp_rank == index % 2, "wrong rank")
        if kind == "failure" and index % 2 == 0:
            continue
        if kind == "cancel" and index == 2:
            require(job.status == 499, "cancelled request accepted")
            continue
        expected = str(frames[index]["request"]["token_ids"][0] + index // 2 + 1 + tp * (index % 2))
        require(job.status == 200 and job.response["choices"][0]["message"]["content"] == expected,
                f"wrong output for {index}, expected {expected}, received {job.response}")
    require(len({j.dp_request_id for j in jobs}) == 4, "reused DP submission")


def fault(service, server, kind, row):
    """/** 检查进入原生会话之前的失败不会遗留预约，后续同一客户端可以重新提交。 */"""
    if kind == "relay":
        with patch.object(threading.Thread, "start", side_effect=RuntimeError("relay unavailable")):
            try:
                service.submit(payload(), "probe")
            except HTTPError as error:
                require(error.status == 503, "wrong relay error")
                row["failure"] = str(error)
            else:
                raise AssertionError("relay failure ignored")
    elif kind in ("expiry", "sseexpiry"):
        # 只推迟取得选卡锁的时刻。仍由真实副本池核对时限并决定是否分配预约。
        reserve = service.session._reserve
        cursor = service.session._next_rank, service.session._next_id

        def delayed(cancel, deadline, **identity):
            time.sleep(max(0, deadline - time.monotonic()))
            return reserve(cancel, deadline, **identity)

        with patch.object(service, "request_timeout", 0.05), patch.object(service.session, "_reserve", delayed):
            status, body = call(server, "probe", payload(stream=kind == "sseexpiry"))
        row["failure"] = body
        require(status == 504 and "deadline" in body["error"]["message"], "missing admission timeout")
        require(cursor == (service.session._next_rank, service.session._next_id), "expired request took a turn")
        require(not service._jobs and not service.session._reserved_uuids, "expired submission retained")
    elif kind in ("auth", "invalid_priority"):
        status, body = call(server, "probe", dict(payload(), priority=1))
        row["failure"] = body
        require(status == (403 if kind == "auth" else 400), "priority bypass")
    elif kind == "invalid":
        status, body = call(server, "probe", payload("invalid"))
        row["failure"] = body
        require(status == 400, "bad vocabulary accepted")
    else:
        require(not service._native_deadlines, "partial capability advertised")

    require(not service.session._reservations and not service._inflight, "failed request leaked")
    status, result = call(server, "probe", payload())
    row["response"] = result
    require(status == 200 and result["choices"][0]["message"]["content"] == "3", "next request failed")


def fixture(directory, name, row):
    """/** 使用真实 HTTP 服务和进程连接，替换模型计算与硬件枚举。 */"""
    kind = name.rsplit("_", 1)[-1]
    if name.endswith("_invalid_priority"):
        kind = "invalid_priority"
    moe = name.startswith("resident_load_dp_pair_moe_")
    tp = 1 if moe or kind == "tp1" else 2
    flags = ["--dp", "2"]
    if kind == "rr":
        flags += ["--dp-routing", "round_robin"]
    if kind in ("priority", "auth"):
        flags += ["--scheduling-policy", "priority", "--admission-lookahead", "2"]
    args = factory(directory, tp, *flags, moe=moe)
    with environment(), patch.dict(os.environ, {PRIORITY_KEY: "fixture-key"}):
        with make_normal_llm_model(args) as model, serving(directory, model, 4) as (service, server):
            if kind in PAIRS:
                pair(directory, model, service, server, tp, kind, row)
            else:
                fault(service, server, kind, row)
            require(not model._busy and not model._reserved_uuids and not model._reservations, "DP call leaked")


if __name__ == "__main__":
    if "--fixtures-only" not in sys.argv:
        sys.exit("仅使用本地模拟协调器")
    sys.exit(run_suite("普通多副本并发提交与独立收尾", (*CASES, *MOE_CASES), (), (), fixture, None))

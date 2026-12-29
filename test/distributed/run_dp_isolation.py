#!/usr/bin/env python3
"""普通 DP 独立故障域，正式服务和副本工厂配合真实的 Python 模拟进程。"""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import http.client
import json
import os
from pathlib import Path
from unittest.mock import patch
import signal
import socket
import sys
import threading
import time

from run_dp_identity import POLICIES, records
from run_http_admission import call, payload, require, serving
from run_qwen35_batch import run_suite
from test_process_dp import ProcessDPTests
from weaveinfer.process_dp import ReplicaUnavailable
from weaveinfer.qwen3_process_session import GenerationCancelled
from weaveinfer.util import make_normal_llm_model

CASES = tuple(f"{kind}_{policy}" for policy in POLICIES for kind in ("idle", "pending", "json", "sse", "rotation")) + (
    "reserved_round_robin", "reserved_prefix",
    "idle_tp2", "pending_all_down", "cache_disconnect", "disconnect", "all_down", "pending_timeout", "pending_cancel", "normal_close", "both_active", "busy_exit")


def wait_for(condition, message):
    deadline = time.monotonic() + 5
    while not condition():
        require(time.monotonic() < deadline, message)
        time.sleep(0.005)


def terminate(model, rank=0):
    """/** 仅关闭本用例在独立进程组创建的模拟协调器。 */"""
    session = model.replicas[rank].session
    os.kill(session._process.pid, signal.SIGKILL)


def rotation_case(model, request, reserved, row):
    """/**
     * 在 DP4 中排除首个副本，检查剩余三个副本的两轮实际生成结果。
     * @param model 已启动的普通 DP 模拟服务，路由和预约使用正式实现。
     * @param request 固定请求模板，单 Token 输入确保可复用前缀均为零。
     * @param reserved 为真时保留首个预约，否则终止首个模拟协调器。
     * @param row 记录分配顺序和每次选择时的隔离集合。
     */"""
    prompt = dict(request, token_ids=[1])
    ticket = None
    if reserved:
        ticket = model._reserve(request=prompt)
    else:
        terminate(model)
        wait_for(lambda: model.replicas[0].session.process_group_reaped, "failed group not reaped")

    try:
        if reserved:
            require(ticket["rank"] == 0, "unexpected reservation")
        ranks = row["ranks"] = []
        isolated = row["isolated"] = []
        for _ in range(6):
            result = model.generate(prompt)
            ranks.append(result["dp_rank"])
            isolated.append(result["dp_routing"]["isolated_ranks"])
            require(result["token_ids"] == [1], "wrong generated token")
        expected = [] if reserved else [0]
        require(all(values == expected for values in isolated), "wrong isolation scope")
        require(ranks == [1, 2, 3, 1, 2, 3], f"uneven replica rotation: {ranks}")
    finally:
        if ticket is not None:
            model._withdraw(ticket)


def queued_case(model, request, kind, row):
    """/** 预约仍属 Python 时允许改派，同一凭据的取消信号和原时限继续有效。 */"""
    cancelled = threading.Event()
    deadline = time.monotonic() + (0.15 if kind == "pending_timeout" else 8)
    ticket = model._reserve(cancelled, deadline, request)
    key = ticket["uuid"]
    terminate(model)
    wait_for(lambda: model.replicas[0].session.process_group_reaped, "idle group leaked")
    if kind == "pending_cancel":
        cancelled.set()
    if kind == "pending_timeout":
        wait_for(lambda: time.monotonic() >= deadline, "clock stalled")
    if kind == "pending":
        result = model._generate_reserved(ticket, request)
        row["route"] = result["dp_routing"]
        require(result["uuid"] == key and result["dp_rank"] == 1 and result["token_ids"] == [1] and
                result["dp_routing"]["previous_ranks"] == [0], "reroute changed identity or result")
    else:
        try:
            model._generate_reserved(ticket, request)
        except (GenerationCancelled, TimeoutError) as exc:
            require(isinstance(exc, GenerationCancelled if kind == "pending_cancel" else TimeoutError),
                    "wrong end reason")
        else:
            raise AssertionError("cancelled or expired submission dispatched")
        require(model.replicas[1].session._next_id == 1, "unexpected native send")
    require(ticket["deadline"] == deadline and ticket["cancel"] is cancelled, "lost time or cancel relation")


def http_case(model, folder, kind, row):
    """/** 通过套接字核对中断反馈，不重发旧请求，不中断健康副本。 */"""
    with serving(folder, model, 5, timeout=10) as (service, server), ThreadPoolExecutor(2) as pool, ExitStack() as clients:
        if kind == "all_down":
            for rank in range(2):
                terminate(model, rank)
            wait_for(lambda: all(r.session.process_group_reaped for r in model.replicas), "cleanup not confirmed")
            require(call(server, "health", method="GET")[0] == 503, "all replicas stale")
            require(call(server, "new", payload())[0] == 503, "accepted with no healthy replica")
            require(not records(folder, "uuid-*.json"), "sent despite failure")
            return

        stream = kind == "sse"
        body = dict(payload(stream=stream), max_tokens=128)
        if stream:
            conn = http.client.HTTPConnection(*server.server_address, timeout=6)
            clients.callback(conn.close)
            conn.request("POST", "/v1/chat/completions", json.dumps(body),
                         {"Content-Type": "application/json", "X-Request-ID": "A"})
            reply = conn.getresponse()
            require(reply.status == 200, "no stream")
            initial = b"".join(reply.readline() for _ in range(4)).decode()
            row["initial"] = initial
            frames = [json.loads(line[6:]) for line in initial.splitlines() if line.startswith("data: ")]
            require([f["choices"][0]["delta"]["content"] for f in frames] == ["", "1"], "no token delivered")
        else:
            first = pool.submit(call, server, "A", body)
            wait_for(lambda: len(list(folder.glob("uuid-*.json"))) == 1, "A not sent")
        if kind == "both_active":
            other = pool.submit(call, server, "B", dict(payload("B"), max_tokens=128))
            wait_for(lambda: len(list(folder.glob("uuid-*.json"))) == 2, "B not sent")

        terminate(model)
        if stream:
            tail = row["tail"] = reply.read().decode()
            chunks = [json.loads(line[6:]) for line in tail.splitlines() if line.startswith("data: ")]
            require(len(chunks) == 1 and chunks[0]["error"]["code"] == 503 and "[DONE]" not in tail,
                    "interrupted stream ended successfully")
        else:
            status, error = first.result(6)
            row["error"] = error
            require(status == 503 and "interrupted" in error["error"]["message"], "uncertain result replayed")

        status, health = call(server, "health", method="GET")
        row["faults"] = health.get("replica_faults")
        require(status == 200 and [x["dp_rank"] for x in row["faults"]] == [0], "healthy replica stopped")
        if kind == "both_active":
            require(not other.done() and not service._jobs["B"].cancel.is_set(), "cancel leaked")
            require(call(server, "B", method="DELETE")[0] == 202 and other.result(4)[0] == 499, "B lost")
        status, text = call(server, "C", payload("B"))
        row["new_reply"] = text
        require(status == 200 and text["choices"][0]["message"]["content"] == "3", "new job failed")
        row["native"] = records(folder, "uuid-*.json")
        audit = records(folder, "http-*.json")
        require(len(row["native"]) == len(audit) == (3 if kind == "both_active" else 2) and
                sorted(msg["uuid"] for msg in row["native"]) == sorted(r["uuid"] for r in audit),
                "unconfirmed request was resubmitted")


def fixture(directory, name, row):
    """/** 模拟设备环境，记录进程组退出、任务归属和保留的原始消息。 */"""
    template = ProcessDPTests()
    try:
        template.setUp()
        template.rename_model("dp_routing_uuid")
        kind, _, policy = name.partition("_")
        if policy not in POLICIES:
            kind, policy = name, "load"
        flags = ["--dp-routing", policy, "--tp-output", str(directory / "output")]
        if kind in ("rotation", "reserved"):
            flags.extend(["--dp", "4"])
        if kind == "idle_tp2":
            flags.extend(["--tp", "2"])
        if policy == "prefix":
            flags.extend(["--prefix-cache", "true"])
        with make_normal_llm_model(template.args(*flags)) as model:
            failed, healthy = (r.session for r in model.replicas[:2])
            row["workers"] = model.ready["workers"]
            if kind in ("rotation", "reserved"):
                rotation_case(model, template.request, kind == "reserved", row)
            elif kind in ("json", "sse", "both_active", "all_down"):
                http_case(model, template.model, kind, row)
            elif kind == "pending_all_down":
                ticket = model._reserve(request=template.request)
                terminate(model)
                terminate(model, 1)
                wait_for(lambda: all(r.session.process_group_reaped for r in model.replicas), "group leaked")
                require(ticket["state"] == "cancelled" and isinstance(ticket["error"], ReplicaUnavailable),
                        "orphaned reservation after losing all replicas")
                try:
                    model._generate_reserved(ticket, template.request)
                except ReplicaUnavailable:
                    pass
                else:
                    raise AssertionError("stale request ran after all replicas failed")
            elif kind == "cache_disconnect":
                def lose_connection():
                    failed._socket.shutdown(socket.SHUT_RDWR)
                    raise ConnectionError("disconnected during cache clear")

                with patch.object(model.replicas[0], "clear_prefix_cache", side_effect=lose_connection):
                    try:
                        model.clear_prefix_cache()
                    except ReplicaUnavailable:
                        pass
                    else:
                        raise AssertionError("false maintenance success")
                result = model.generate(template.request)
                require(result["dp_rank"] == 1 and result["token_ids"] == [1], "cache fault spread")
            elif kind.startswith("pending"):
                queued_case(model, template.request, kind, row)
            elif kind == "busy_exit":
                first = threading.Event()
                with ThreadPoolExecutor(1) as pool:
                    future = pool.submit(model.generate, dict(template.request, max_new_tokens=128),
                                         on_token=lambda token: first.set())
                    require(first.wait(4), "missing first token")
                    terminate(model)
                    try:
                        future.result(5)
                    except ReplicaUnavailable:
                        pass
                    else:
                        raise AssertionError("lost result returned as success")
                    require(healthy._next_id == 1, "sent automatic retry")
                    require(model.generate(template.request)["token_ids"] == [1], "lost healthy replica")
            elif kind != "normal_close":
                if kind == "disconnect":
                    os.kill(failed._process.pid, signal.SIGSTOP)
                    failed._socket.shutdown(socket.SHUT_RDWR)
                else:
                    terminate(model)
                wait_for(lambda: failed.process_group_reaped, "unreaped process")
                row["faults"] = model.replica_faults()
                if kind == "idle_tp2":
                    ranks = failed.ready["workers"]
                    require(len(ranks) == 2 and not any(Path(f"/proc/{w['pid']}").exists() for w in ranks),
                            "some failed TP workers survived")
                if kind == "disconnect":
                    require("exited" not in row["faults"][0]["reason"], "confused disconnection with exit")
                require(model.state == "ready" and not healthy.process_group_reaped, "healthy group affected")
                result = model.generate(template.request)
                require(result["dp_rank"] == 1 and result["token_ids"] == [1], "new admission failed")
                try:
                    model.clear_prefix_cache()
                except ReplicaUnavailable:
                    pass
                else:
                    raise AssertionError("claimed to clear isolated group")
                require(model.state == "ready", "maintenance poisoned pool")
            row["dispatch"] = records(model.output, "dispatch-*.json")
            require(not model._reservations and not model._busy and not model._reserved_uuids, "residual work")
        require(not model._monitor.is_alive() and model.state == "closed", "monitor leaked")
        require(all(r.session.process_group_reaped for r in model.replicas), "incomplete cleanup")
        require(not any(Path(f"/proc/{w['pid']}").exists() for w in row["workers"]), "worker still alive")
        if kind == "normal_close":
            require(not model.replica_faults(), "shutdown mistaken for failure")
    finally:
        template.doCleanups()


if __name__ == "__main__":
    if "--fixtures-only" not in sys.argv:
        sys.exit("仅使用本机 Python 模拟协调器及 Worker")
    sys.exit(run_suite("普通 DP 协调器故障隔离", CASES, (), (), fixture, None))

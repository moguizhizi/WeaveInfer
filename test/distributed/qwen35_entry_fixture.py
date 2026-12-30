#!/usr/bin/env python3
"""只为进程入口测试模拟原生应答，协调器和工作进程使用独立的真实 PID。"""

from contextlib import ExitStack
import json
import os
from pathlib import Path
import socket
import struct
import subprocess
import sys
import time


def send(channel, message):
    """/** 将本次模拟的 JSON 应答按常驻会话格式封装。 */"""
    data = json.dumps(message).encode()
    channel.sendall(struct.pack("!I", len(data)) + data)


def growth_response(channel, name, report, cache, data):
    """/**
     * 模拟已交付部分 Token 的常驻页增长错误，保留真实消息标识供会话核对。
     * @param channel 本次会话连接。
     * @param name 用例目录名，指定所需的单处证据破坏。
     * @param report 协调器与参与卡身份。
     * @param cache 各卡已完成清理时的零占用证据。
     * @param data 会话发送的原始请求。
     */"""
    mode = name.removeprefix("resident_growth_")
    steps = [dict(token_id=7), dict(token_id=8)] if mode == "stream" else [dict(token_id=7)]
    if data.get("stream_tokens"):
        for index, step in enumerate(steps):
            send(channel, dict(event="token", id=data["id"], uuid=data["uuid"], index=index, **step))
    result = dict(report, event="result", status="FAIL", cancelled=False, reusable=True, admitted=True,
                  id=data["id"], uuid=data["uuid"], steps=steps, request=data["request"], finish_reason="error",
                  cache_after_error=cache, error="next generation step exceeds resident KV capacity")
    changes = dict(waiting=dict(admitted=False), no_steps=dict(steps=[]), flag=dict(cancelled=True),
                   wrong_request=dict(request={}), wrong_reason=dict(finish_reason="length"),
                   new_output=dict(token_ids=[7]), bad_token=dict(steps=[dict(token_id=True)]),
                   active=dict(cache_after_error=[dict(cache[0], active=True), *cache[1:]]))
    result.update(changes.get(mode, {}))
    send(channel, result)


def deadline_responses(channel, model, report, cache, receive, reader):
    """/**
     * 检查原始外层时限和取消帧，模拟到期回执，再用同一连接交付下一次生成。
     * @param channel 常驻协议套接字，生命周期由调用者管理。
     * @param model 当前用例目录，保存实际接收到的消息。
     * @param report 模拟后端和 Worker 身份。
     * @param cache 已清理的本请求占用证据。
     * @param receive 读取一个完整 JSON 帧。
     * @param reader 供非法应答场景确认客户端断开。
     */"""
    mode = model.name.removeprefix("mux_round_deadline_")
    if mode == "capability":
        reader.read(1)
        return
    a = receive()
    (model / "first.json").write_text(json.dumps(a))
    (model / "first").touch()
    if a["id"] != 1 or a["op"] != "generate" or "deadline_ns" in a["request"]:
        raise ValueError("unexpected submission")
    ns = a.get("deadline_ns")
    if mode in ("legacy", "unsolicited"):
        if ns is not None:
            raise ValueError("unexpected deadline")
    elif not isinstance(ns, str) or ns != str(int(ns)) or int(ns) <= 0:
        raise ValueError("missing monotonic deadline")

    result = dict(report, event="result", id=1, uuid=a["uuid"], request=a["request"], status="FAIL",
                  reusable=True, steps=[], admitted=False, cache_after_error=cache, cancelled=False)
    if mode in ("cancel", "legacy"):
        if receive() != dict(op="cancel", id=1, uuid=a["uuid"]):
            raise ValueError("missing cancellation")
        result.update(error="request cancelled", cancelled=True)
    else:
        result.update(error="request deadline exceeded", finish_reason="timeout", deadline_ns=ns)
        if mode == "partial":
            result.update(steps=[dict(token_id=2)], admitted=True)
            send(channel, dict(event="token", id=1, uuid=a["uuid"], index=0, token_id=2))
        if mode in ("http", "partial"):
            time.sleep(max(0, (int(ns) - time.monotonic_ns()) / 1e9) + 0.03)
        if mode == "cleanup":
            result.update(reusable=False, request_cleanup=dict(uuid=a["uuid"], generation="1",
                          finish_reason="timeout", error="release failed"))
            result.pop("cache_after_error")
        if mode == "no_cache":
            result.pop("cache_after_error")
        if mode == "missing":
            result.pop("finish_reason")
        changes = {"mismatch": dict(deadline_ns="2"), "conflict": dict(cancelled=True),
                   "unallocated": dict(steps=[dict(token_id=1)]), "bad_flag": dict(admitted=0)}
        result.update(changes.get(mode, {}))
    send(channel, result)
    if mode not in ("http", "partial", "legacy", "cancel") and not mode.startswith("invalid_"):
        reader.read(1)
        return
    b = receive()
    if b["op"] != "generate" or b["id"] != 2 or b["uuid"] == a["uuid"]:
        raise ValueError("unexpected cancellation or sequence after timeout")
    send(channel, dict(report, event="result", id=2, uuid=b["uuid"], request=b["request"],
                       token_ids=[4], finish_reason="length", reusable=True, cache_after_generate=cache))
    if receive() != dict(op="shutdown", id=3):
        raise ValueError("unexpected trailing frame")
    send(channel, dict(report, event="shutdown", id=3, cache_after_unload=cache, shutdown_complete=True))


def cancel_responses(channel, model, report, cache, receive, reader):
    """/**
     * 以实际取消帧为交接点，模拟等待中、已有输出和结果先到三种时序。
     * @param channel 会话的控制连接。
     * @param model 用例目录，保留实际收到的取消帧。
     * @param report 协调器能力和身份。
     * @param cache 已确认清空的请求占用。
     * @param receive 按帧读取服务命令。
     * @param reader 异常回执后等待客户端关闭连接。
     */"""
    mode = model.name.removeprefix("mux_round_abort_")
    a = receive()
    if a["op"] != "generate" or a["id"] != 1:
        raise ValueError("unexpected request")
    waiting = mode in ("waiting", "old_waiting")
    steps = [] if waiting else [dict(token_id=2)]
    if a.get("stream_tokens") and steps:
        send(channel, dict(event="token", id=1, uuid=a["uuid"], index=0, token_id=2))
    if mode != "unsolicited":
        notice = receive()
        (model / "cancel.json").write_text(json.dumps(notice))
        if notice != dict(id=1, uuid=a["uuid"], op="cancel"):
            raise ValueError("wrong cancellation")

    result = dict(report, event="result", id=1, uuid=a["uuid"], request=a["request"], status="FAIL",
                  reusable=True, steps=steps, admitted=not waiting, cancelled=True, cache_after_error=cache,
                  finish_reason="cancelled", error="generation cancelled")
    if mode == "completed":
        result = dict(report, event="result", id=1, uuid=a["uuid"], request=a["request"], status="PASS",
                      reusable=True, steps=steps, token_ids=[2], finish_reason="length", cache_after_generate=cache)
    elif mode in ("old_active", "old_waiting"):
        result.pop("finish_reason")
        if waiting:
            result.pop("request")
    elif mode == "missing_request":
        result.pop("request")
    elif mode == "cleanup":
        result.pop("cache_after_error")
        result.update(reusable=False, request_cleanup=dict(uuid=a["uuid"], generation="1",
                      finish_reason="cancelled", error="release failed"))
    else:
        result.update({
            "conflict": dict(finish_reason="length"), "flag": dict(cancelled=1),
            "no_flag": dict(cancelled=False), "status": dict(status="PASS"), "error": dict(error="worker failed"),
            "bad_success": dict(status="PASS", cancelled=False, finish_reason="length"),
            "other": dict(request=dict(a["request"], token_ids=[7])), "not_admitted": dict(admitted=False),
            "bad_admitted": dict(admitted=1), "extra": dict(token_ids=[2]), "overrun": dict(steps=steps * 4),
            "after_eos": dict(steps=[dict(token_id=15), dict(token_id=3)]),
            "bad_token": dict(steps=[dict(token_id=False)]), "stream": dict(steps=[dict(token_id=3)]),
            "missing_step": dict(steps=[]), "active": dict(cache_after_error=[dict(cache[0], active=True)]),
            "numeric_bool": dict(cache_after_error=[dict(cache[0], active=0)]),
            "bool_count": dict(cache_after_error=[dict(cache[0], tokens=False)]),
            "double_cache": dict(cache_after_generate=cache),
        }.get(mode, {}))
    send(channel, result)
    if mode not in ("waiting", "old_waiting", "partial", "old_active", "observer", "completed"):
        reader.read(1)
        return
    b = receive()
    if b["op"] != "generate" or b["id"] != 2 or b["uuid"] == a["uuid"]:
        raise ValueError("duplicate cancellation or sequence reuse")
    send(channel, dict(report, event="result", id=2, uuid=b["uuid"], request=b["request"],
                       token_ids=[4], finish_reason="length", reusable=True, cache_after_generate=cache))
    if receive() != dict(op="shutdown", id=3):
        raise ValueError("unexpected trailing frame")
    send(channel, dict(report, event="shutdown", id=3, cache_after_unload=cache, shutdown_complete=True))


def concurrent(channel, model, report, cache):
    """/** 收齐两个生成命令才回包，故意打乱应答顺序。未正确关联的取消直接使夹具失败。 */"""
    case = model.name
    ready = dict(report, event="ready", protocol=1, model_load_count=1, cache=cache,
                 token_events=True, cancellation="request_id_datagram",
                 session_multiplex=True if case == "mux_bad_capability" else 1)
    if (case.startswith("mux_round_") or len(cache) > 1) and case != "mux_round_no_kv":
        ready["kv_capacity"] = dict(page_tokens=128, max_available_pages=16)
    if case == "mux_round_no_mux":
        ready["session_multiplex"] = 0
    if case.startswith("mux_round_deadline_") and case != "mux_round_deadline_legacy":
        ready["request_deadline"] = True if case.endswith("_capability") else "monotonic_ns"
    send(channel, ready)
    if case in ("mux_round_qwen3_supervised", "mux_round_qwen2_moe_supervised"):
        # 首个模拟协调器在就绪后按测试信号断开，子进程随上下文退出。重建组正常接单。
        marker = model / "disconnect"
        if not marker.exists():
            deadline = time.monotonic() + 8
            while not marker.exists():
                if time.monotonic() >= deadline:
                    raise TimeoutError("no recovery trigger")
                time.sleep(0.01)
            return
    with channel.makefile("rb") as reader:
        def receive():
            size = struct.unpack("!I", reader.read(4))[0]
            return json.loads(reader.read(size))

        if case.startswith("mux_round_deadline_"):
            return deadline_responses(channel, model, report, cache, receive, reader)
        if case.startswith("mux_round_abort_"):
            return cancel_responses(channel, model, report, cache, receive, reader)
        a = receive()
        (model / "first").touch()
        b = receive()
        if (a["op"], a["id"], b["op"], b["id"]) != ("generate", 1, "generate", 2) or a["uuid"] == b["uuid"]:
            raise ValueError("expected two distinct requests")
        if case == "mux_disconnect":
            return
        if case.startswith("mux_round_policy"):
            if any("priority" in data["request"] for data in (a, b)):
                raise ValueError("priority must stay outside model inputs")
            values = {data["request"]["token_ids"][0]: data.get("priority") for data in (a, b)}
            (model / "priorities.json").write_text(json.dumps(values))

        def token(data):
            return dict(id=data["id"], uuid=data["uuid"], event="token", index=0,
                        token_id=data["request"]["token_ids"][0] + 1)

        def success(data):
            return dict(report, event="result", id=data["id"], uuid=data["uuid"], request=data["request"],
                        token_ids=[token(data)["token_id"]], finish_reason="length",
                        reusable=True, cache_after_generate=cache)

        if case.startswith("mux_round_reject_"):
            mode = case.removeprefix("mux_round_reject_")
            partial = mode in ("partial", "unadmitted_output")
            answer = dict(report, event="result", id=2, uuid=b["uuid"], status="FAIL", reusable=True,
                          admitted=mode != "waiting", cancelled=False, error=case, cache_after_error=cache,
                          steps=[dict(token_id=4)] if partial else [])
            if mode != "waiting":
                answer.update(request=b["request"], finish_reason="error")
            if mode == "no_error":
                answer.pop("error")
            elif mode == "missing_request":
                answer.pop("request")
            else:
                answer.update({
                    "unadmitted_output": dict(admitted=False), "wrong_request": dict(request=a["request"]),
                    "conflict": dict(finish_reason="length"), "bad_flag": dict(admitted=1),
                    "final_tokens": dict(token_ids=[4]), "double_cache": dict(cache_after_generate=cache),
                    "bad_steps": dict(steps=[dict(token_id=True)]),
                    "outside_vocab": dict(steps=[dict(token_id=16)]),
                }.get(mode, {}))
            if partial:
                send(channel, token(b))
            send(channel, answer)
            if mode not in ("waiting", "active", "partial"):
                reader.read(1)
                return
            send(channel, token(a))
            send(channel, success(a))
            if receive() != dict(op="shutdown", id=3):
                raise ValueError("unexpected frame after rejection")
            send(channel, dict(report, event="shutdown", id=3, cache_after_unload=cache, shutdown_complete=True))
            return

        if case in ("mux_vocab_stream", "mux_vocab_final"):
            if b.get("stream_tokens"):
                send(channel, dict(token(b), token_id=16))
            send(channel, dict(success(b), token_ids=[16], admitted=True, steps=[dict(token_id=16)]))
            reader.read(1)
            return
        if case == "mux_large_sampling":
            # 模拟协调器按双精度解析 19 位采样参数，18 位整数仍原样回显。
            b["request"]["repeat_penalty"] = float(b["request"]["repeat_penalty"])
        if case == "mux_bool_echo":
            send(channel, token(b))
            send(channel, dict(success(b), request=dict(b["request"], max_new_tokens=True)))
            reader.read(1)
            return
        if case in ("mux_bad_step", "mux_missing_step", "mux_not_admitted"):
            send(channel, token(b))
            answer = success(b)
            answer["admitted"] = case != "mux_not_admitted"
            if case != "mux_missing_step":
                answer["steps"] = [dict(token_id=2 if case == "mux_bad_step" else 4)]
            send(channel, answer)
            reader.read(1)
            return
        if case in ("mux_wrong_id", "mux_wrong_uuid", "mux_bad_index", "mux_bad_result"):
            bad = dict(mux_wrong_id=dict(id=3), mux_wrong_uuid=dict(uuid=a["uuid"]),
                       mux_bad_index=dict(index=1), mux_bad_result=dict(event="result", uuid=a["uuid"]))
            send(channel, dict(token(b), **bad[case]))
            reader.read(1)
            return
        if a.get("stream_tokens"):
            send(channel, token(a))
        if b.get("stream_tokens") and case not in ("mux_cancel", "mux_reject"):
            send(channel, token(b))
        if case in ("mux_cancel", "mux_observer", "mux_reject"):
            cancel = case != "mux_reject"
            if cancel and receive() != dict(id=2, op="cancel", uuid=b["uuid"]):
                raise ValueError("cancel must only target B")
            steps = [dict(token_id=token(b)["token_id"])] if case == "mux_observer" else []
            send(channel, dict(report, event="result", id=2, uuid=b["uuid"], status="FAIL", reusable=True,
                               steps=steps, error=case, cancelled=cancel, cache_after_error=cache))
        else:
            send(channel, success(b))
        send(channel, success(a))
        if receive() != dict(op="shutdown", id=3):
            raise ValueError("shutdown sequence or unexpected cancel")
        if case == "mux_round_changed":
            report.pop("continuous_batching")
        if case == "mux_round_policy_changed":
            report["admission_policy"]["lookahead"] += 1
        send(channel, dict(report, event="shutdown", id=3, cache_after_unload=cache, shutdown_complete=True))


def resident_load(report, active):
    """/** 模拟各卡有效单池上限不同、同一请求占用的活动页数相同。 */"""
    pages = report.get("kv_capacity", {}).get("rank_pages") or [16 + w["rank"] for w in report["workers"]]
    workers = [dict(rank=i, total_pages=n, free_pages=n - active) for i, n in enumerate(pages)]
    if report.get("ep", 1) > 1:
        # 单个 EP 请求只占归属卡的页。重建前后分别选最后和第一张卡，检验旧归属不会继续生效。
        owner = 0 if report.get("worker_epoch") else len(pages) - 1
        for worker in workers:
            if worker["rank"] != owner:
                worker["free_pages"] = worker["total_pages"]
        return dict(workers=workers, kv_cache_usage=active / pages[owner])
    return dict(workers=workers, kv_cache_usage=active / min(pages))


def resident_events(channel, report, data, case):
    """/** 仅在入口显式订阅后返回按提交编号和 UUID 关联的常驻负载。 */"""
    if not data.get("stream_load"):
        return
    first = resident_load(report, 2)
    if case == "resident_load_unbalanced":
        first["workers"][1]["free_pages"] += 1
    if case == "resident_load_drift":
        first["workers"][1].update(total_pages=18, free_pages=16)
    if case == "resident_load_zero":
        first = resident_load(report, 0)
    if case == "resident_load_pressure":
        first["kv_cache_usage"] = 0.75
    event = dict(event="load", id=data["id"], uuid=data["uuid"], sequence=0, phase="running", **first)
    if case == "resident_load_sequence":
        event["sequence"] = 1
    if case == "sync_load_missing":
        del event["uuid"]
    send(channel, event)
    if data.get("stream_tokens"):
        key = "10112233445546778899aabbccddeeff" if case == "sync_load_wrong_token" else data["uuid"]
        send(channel, dict(event="token", id=data["id"], uuid=key, index=0, token_id=3))
    if case != "resident_load_incomplete":
        final = resident_load(report, 1 if case == "resident_load_other" else 0)
        send(channel, dict(event="load", id=data["id"], uuid=data["uuid"], sequence=1, phase="complete", **final))


def dp_pair(channel, reader, model, report, cache):
    """/** 两个请求均已送达本组后再逆序应答，逐项释放。用于检查另一个请求仍在执行时的归属和占用。 */"""
    device = report["workers"][0]["device"]

    def read():
        header = reader.read(4)
        if not header:
            raise RuntimeError("DP session closed during batch")
        return json.loads(reader.read(struct.unpack("!I", header)[0]))

    def load(data, active, final):
        if data.get("stream_load"):
            snapshot = resident_load(report, active)
            if report.get("ep"):
                # 每个请求在对应的独立 Attention 卡占一页，先结束第 2 个请求。
                for worker in snapshot["workers"]:
                    worker["free_pages"] = worker["total_pages"] - int(worker["rank"] < active)
                snapshot["kv_cache_usage"] = int(active > 0) / snapshot["workers"][0]["total_pages"]
            send(channel, dict(event="load", id=data["id"], uuid=data["uuid"], sequence=int(final),
                               phase="complete" if final else "running", **snapshot))

    frames = []
    for index in (1, 2):
        data = read()
        if data["op"] != "generate" or data["id"] != index or data["request"]["max_new_tokens"] != 1:
            raise RuntimeError("expected multiplexed DP submissions")
        frames.append(data)
        load(data, index, False)
        path = model / f"dev{device}-frame-{index}.json"
        path.with_suffix(".tmp").write_text(json.dumps(data))
        path.with_suffix(".tmp").replace(path)

    for data in reversed(frames):
        index = data["id"]
        cancel = device == 0 and index == 2 and model.name.endswith("_cancel")
        if cancel:
            if read() != dict(id=index, uuid=data["uuid"], op="cancel"):
                raise RuntimeError("misdirected DP cancellation")
        else:
            end = time.monotonic() + 6
            while not (model / f"release-{index}").exists():
                if time.monotonic() >= end:
                    raise TimeoutError("missing release notification")
                time.sleep(0.005)

        result = dict(report, event="result", id=index, uuid=data["uuid"], request=data["request"], reusable=True)
        if cancel:
            result.update(status="FAIL", cancelled=True, admitted=True, steps=[], cache_after_error=cache,
                          finish_reason="cancelled", error="generation cancelled")
        else:
            token = data["request"]["token_ids"][0] + index + device
            if data.get("stream_tokens"):
                send(channel, dict(event="token", id=index, uuid=data["uuid"], index=0, token_id=token))
            result.update(token_ids=[token], finish_reason="length", cache_after_generate=cache)
        load(data, index - 1, True)
        send(channel, result)


def recovery_mode(case):
    """/** 让普通 TP 和专家组共用同一组故障与交接场景，过滤其他入口的相似名字。 */"""
    for prefix in ("resident_load_dp_wr_", "resident_load_dp_moe_wr_", "resident_load_moe_ep_wr_"):
        if case.startswith(prefix):
            return case.removeprefix(prefix)
    return None


def replace_workers(channel, root, report, ready, children, stack, during=None):
    """/** 在同一模拟协调器内实际回收旧子进程并换新。父进程用标记文件控制故障和恢复时机。 */"""
    mode = recovery_mode(root.name)
    if mode == "supervised" and (root / "resume").exists():
        # 只在初始协调器注入一次 Worker 故障。替换协调器必须从新组第零代开始。
        return
    if report["workers"][0]["device"] and mode != "all":
        return

    def wait(name):
        deadline = time.monotonic() + 10
        while not (root / name).exists():
            if time.monotonic() > deadline:
                raise TimeoutError(name)
            time.sleep(0.01)

    if mode == "probe" or mode.startswith("flight_"):
        if children[-1].wait(timeout=8) != -9:
            raise RuntimeError("test worker did not exit as expected")
    else:
        wait("trigger")
    pid = os.getpid()
    if mode != "survivor":
        for child in children:
            child.stdin.close()
            child.wait(timeout=3)
    if mode == "probe" or mode.startswith("flight_"):
        # 模拟会话以旧组首个子进程号区分，退出依据使用实际 wait 结果，不假定其余成员被信号终止。
        for worker, child in zip(report["workers"], children, strict=True):
            evidence = dict(session=str(children[0].pid), rank=worker["rank"], device=worker["device"],
                            pid=child.pid, reaped=child.returncode is not None, timed_out=False)
            if child.returncode < 0:
                evidence["signal"] = -child.returncode
            else:
                evidence["exit_code"] = child.returncode
            print("WEAVEINFER_WORKER_STOP", json.dumps(evidence), file=sys.stderr, flush=True)
    lost = dict(event="worker_group_unavailable", coordinator_pid=pid, worker_epoch=0, reason="idle exit")
    if mode == "origin":
        lost["coordinator_pid"] += 1
    if mode != "unsolicited":
        send(channel, lost)
    if mode == "duplicate":
        send(channel, lost)
    if mode == "failed":
        send(channel, dict(event="worker_group_failed", coordinator_pid=pid, worker_attempts=2, reason="load failed"))
        return

    if during is not None:
        during()
    wait("resume")
    new = [stack.enter_context(subprocess.Popen([sys.executable, "-c", "import sys; sys.stdin.buffer.read()"],
                                                stdin=subprocess.PIPE)) for _ in children]
    workers = [dict(old, pid=child.pid) for old, child in zip(report["workers"], new, strict=True)]
    if mode == "stale":
        workers[0]["pid"] = children[0].pid
    if mode == "rank":
        workers[0]["rank"] = 1
    if mode == "foreign":
        workers[0]["pid"] = pid
    report.update(workers=workers, worker_epoch={"epoch": 0, "skip": 2, "excess": 3, "bool": True}.get(mode, 1))
    fresh = dict(ready, event="worker_group_ready", **report)
    if report.get("ep", 1) > 1 and not mode.startswith("resize_"):
        fresh["kv_capacity"] = dict(ready["kv_capacity"], rank_pages=[w["total_pages"] for w in ready["load"]["workers"]])
    if mode == "capacity":
        fresh["kv_capacity"]["max_available_pages"] += 1
    if mode == "history":
        fresh["startup_attempts"][0]["worker_pid"] = new[0].pid
    if mode == "load":
        fresh["load"] = resident_load(report, 2)
    if mode == "drift":
        fresh["load"]["workers"][1].update(total_pages=18, free_pages=18)
    if mode.startswith("resize_"):
        name = mode.removeprefix("resize_")
        totals = [20, 18] if name in ("grow", "slow", "old_reject") or name.startswith("growth_") else [19, 16]
        capacity = dict(page_tokens=128, max_available_pages=min(totals), rank_pages=totals)
        fresh.update(kv_capacity=capacity)
        fresh["load"] = resident_load(fresh, 0)
        ready.update(kv_capacity=capacity)
        if name == "mismatch":
            fresh["load"]["workers"][0].update(total_pages=18, free_pages=18)
        if name == "missing":
            totals.pop()
        if name == "fraction":
            totals[0] = 19.0
        if name == "too_small":
            totals[1] = capacity["max_available_pages"] = 15
        if name == "length":
            capacity["page_tokens"] = 64
        if name == "wrong_min":
            capacity["max_available_pages"] += 1
    send(channel, fresh)
    if mode == "old_result":
        report["workers"] = report["initial_workers"]


def reject_resize(channel, root, report, ready, children, stack, cache, data):
    """/** 复查超限发生在新组就绪后。旧组拒绝的用例让调用线程在负载回调中跨过重建。 */"""
    mode = root.name.removeprefix("resident_load_dp_wr_resize_")
    old = mode == "old_reject"
    if not old:
        replace_workers(channel, root, report, ready, children, stack)
    key = dict(id=data["id"], uuid=data["uuid"])
    send(channel, dict(key, event="load", sequence=0, phase="complete", **resident_load(ready, 0)))
    evidence = dict(input_tokens=2049, required_pages=17, max_available_pages=16, max_supported_input_tokens=2048)
    if mode == "stale":
        evidence.update(max_available_pages=18, max_supported_input_tokens=2304)
    result = dict(report, **key, event="result", request=data["request"], status="FAIL", steps=[],
                  cancelled=False, admitted=mode in ("retry", "leak", "unmarked"), reusable=True,
                  error="kv_cache_capacity_exceeded", finish_reason="error", kv_rejection=evidence,
                  cache_after_error=cache)
    if mode in ("retry", "leak"):
        result.update(worker_recovery=dict(kind="capacity", generation="2", worker_epoch=1))
    if mode == "leak":
        result["steps"] = [dict(token_id=3)]
    send(channel, result)
    if old:
        replace_workers(channel, root, report, ready, children, stack)


def inflight_probe(channel, root, report, ready, children, stack, cache, data):
    """/** 验证专用检查器的注入时刻与服务事件。只处理模拟提交，不产生原生进度证据。 */"""
    key = dict(id=data["id"], uuid=data["uuid"])
    inject = data["id"] == 2
    decode = "flight_decode_" in root.name
    send(channel, dict(key, event="load", sequence=0, phase="running", **resident_load(report, 2)))
    if inject and not decode:
        replace_workers(channel, root, report, ready, children, stack)
    top = dict(format="native_top5_v1", vocab_size=16, logits_max=5, log_sum_exp=0.5,
               candidates=[dict(token_id=3 + i, logit=5 - i) for i in range(5)])
    count = 2 if inject and decode else data["request"]["max_new_tokens"]
    if data.get("stream_tokens"):
        for step in range(count):
            send(channel, dict(key, event="token", index=step, token_id=3))
    if inject and decode:
        replace_workers(channel, root, report, ready, children, stack)
    send(channel, dict(key, event="load", sequence=1, phase="complete", **resident_load(report, 0)))
    result = dict(report, event="result", **key, admitted=True, request=data["request"],
                  steps=[dict(token_id=3, top5=top)] * count, reusable=True)
    if inject and decode:
        result.update(status="FAIL", cancelled=False, finish_reason="error", cache_after_error=cache,
                      error="generation interrupted by worker group failure",
                      worker_recovery=dict(generation="1", worker_epoch=1, kind="interrupted"))
    else:
        result.update(token_ids=[3] * count, finish_reason="length", cache_after_generate=cache)
    send(channel, result)


def stop_in_rebuild(channel, reader, root, report, ready, children, stack, cache, data):
    """/** 在新组尚未就绪时，仅交付收到取消或到期的原提交。等待测试端放行后才启动新组。 */"""
    name = root.name.removeprefix("resident_load_dp_wr_stop_")
    key = dict(id=data["id"], uuid=data["uuid"])
    prefill = name.startswith("prefill")
    if prefill:
        send(channel, dict(key, event="load", sequence=0, phase="running", **resident_load(report, 2)))

    def stop():
        timeout = "deadline_ns" in data
        if not timeout and name != "unsent":
            cancel = json.loads(reader.read(struct.unpack("!I", reader.read(4))[0]))
            if cancel != dict(key, op="cancel"):
                raise RuntimeError("unexpected cancellation frame")
        if timeout and name != "early":
            time.sleep(max(0, (int(data["deadline_ns"]) - time.monotonic_ns()) / 1e9))
        info = dict(kind="stopped", worker_epoch=0, old_group_reaped=name != "unreaped")
        result = dict(report, event="result", **key, admitted=prefill, reusable=True, worker_recovery=info,
                      request=data["request"], status="FAIL", cancelled=not timeout, steps=[], cache_after_error=cache,
                      finish_reason="timeout" if timeout else "cancelled",
                      error="request deadline exceeded" if timeout else "generation cancelled")
        if timeout:
            result["deadline_ns"] = "1" if name == "wrong_deadline" else data["deadline_ns"]
        if name == "output":
            result["steps"] = [dict(token_id=3)]
        if name == "epoch":
            info["worker_epoch"] = 1
        send(channel, result)

    replace_workers(channel, root, report, ready, children, stack, during=stop)


def fail_group(channel, reader, mode):
    """/** 收齐指定提交后模拟单次组失败，覆盖准备、生成、收尾并保留错序回执。 */"""
    rows = []
    kinds = ("waiting", "prefill", "interrupted", "cleanup") if mode in ("mixed", "duplicate", "bad_group") else ("waiting",)
    # 故障帧只有步数和原因。流式调用另从故障前的实际 Token 事件取得末步证据。
    finished = {
        "end_eos": ("eos", [15]), "end_stop": ("stop", [3, 4]), "end_overlap": ("eos", [15]),
        "end_silent": ("stop", [4]), "bad_no_eos": ("eos", []), "bad_no_stop": ("stop", []),
        "bad_tail": ("eos", [3]), "bad_stop": ("stop", [3]), "bad_overlap": ("stop", [15]),
        "bad_length": ("length", [3, 4]), "bad_silent": ("stop", [3]),
        "bad_interrupted": ("error", [15]),
        "end_eos_silent": ("eos", [15]), "bad_eos_silent": ("eos", [15]), "bad_overlap_silent": ("stop", [15]),
    }
    if mode in finished:
        kinds = ("interrupted" if mode == "bad_interrupted" else "cleanup",)
    for kind in kinds:
        data = json.loads(reader.read(struct.unpack("!I", reader.read(4))[0]))
        key = dict(id=data["id"], uuid=data["uuid"])
        count = int(kind == "interrupted") + 2 * int(kind == "cleanup")
        reason, ids = finished.get(mode, ("length" if kind == "cleanup" else "error", list(range(3, 3 + count))))
        if data.get("stream_tokens"):
            for step, token in enumerate(ids):
                send(channel, dict(key, event="token", index=step, token_id=token))
        rows.append(dict(key, generation="1", kind=kind, admitted=kind != "waiting", step_count=len(ids),
                         finish_reason=reason))
    pid = os.getpid()
    send(channel, dict(event="worker_group_unavailable", coordinator_pid=pid, worker_epoch=0, reason="lost"))
    failed = dict(event="worker_group_failed", coordinator_pid=pid, worker_attempts=2, requests=rows,
                  reason="attempts exhausted")
    if mode == "reap":
        failed.update(reason="worker still present", worker_attempts=0)
    if mode == "mixed":
        rows.reverse()
    if mode == "duplicate":
        rows[-1] = rows[0]
    if mode == "bad_group":
        rows[-1]["finish_reason"] = "eos"
    if mode == "unconfirmed":
        rows.clear()
    if mode == "bad_uuid":
        rows[0]["uuid"] = "bad"
    if mode == "wrong_id":
        rows[0]["id"] += 1
    if mode == "bad_count":
        rows[0].update(kind="interrupted", admitted=True, step_count=1)
    if mode == "bad_reason":
        rows[0]["finish_reason"] = "length"
    if mode == "bad_generation":
        rows[0]["generation"] = "0"
    if mode == "bad_list":
        failed["requests"] = {}
    if mode == "bad_attempt":
        failed["worker_attempts"] = 3
    send(channel, failed)


def handoff(channel, root, report, ready, children, stack, cache, data):
    """/** 在 Prefill 或首步后重建，按原提交反馈重算、中断或收尾。中断只携带逐步记录。 */"""
    mode = recovery_mode(root.name)
    cleanup = mode == "cleanup" or mode.startswith("terminal_cleanup_")
    retry = mode in ("retry", "retry_stale")
    key = dict(id=data["id"], uuid=data["uuid"])
    send(channel, dict(key, event="load", sequence=0, phase="running", **resident_load(report, 2)))
    if not retry and data.get("stream_tokens"):
        send(channel, dict(key, event="token", index=0, token_id=3))
    replace_workers(channel, root, report, ready, children, stack)
    if retry:
        send(channel, dict(key, event="load", sequence=1, phase="running", **resident_load(report, 2)))
        if data.get("stream_tokens"):
            send(channel, dict(key, event="token", index=0, token_id=3))
    send(channel, dict(key, event="load", sequence=2 if retry else 1, phase="complete",
                       **resident_load(report, 0)))
    result = dict(report, event="result", **key, request=data["request"], steps=[dict(token_id=3)],
                  admitted=True, reusable=True)
    if mode == "retry_stale":
        # 新组已汇报重算进度。旧组迟到的终帧使用同一提交号、同一 UUID 和合法输出。
        result["workers"] = report["initial_workers"]
    if not retry:
        result["worker_recovery"] = dict(generation="1", worker_epoch=1,
                                         kind="cleanup" if cleanup else "interrupted")
    if retry or cleanup:
        reason = mode.removeprefix("terminal_cleanup_") if mode.startswith("terminal_cleanup_") else "length"
        result.update(token_ids=[3], finish_reason=reason, cache_after_generate=cache)
    else:
        result.update(status="FAIL", cancelled=False, finish_reason="error", cache_after_error=cache,
                      error="generation interrupted by worker group failure")
        if mode == "bad_epoch":
            result["worker_recovery"]["worker_epoch"] = 0
        if mode == "bad_generation":
            result["worker_recovery"]["generation"] = "01"
        if mode == "bad_output":
            result["token_ids"] = [3]
    send(channel, result)


def serve(args, report, children, stack):
    """/** 按原始请求标识返回单个固定 Token，或等待 Python 入口完成收尾。 */"""
    cache = [dict(active=False, tokens=0, capacity=0, device_bytes=0) for _ in report["workers"]]
    with socket.socket(fileno=int(args["--session-fd"])) as channel:
        if Path(args["--model"]).name.startswith("mux_"):
            return concurrent(channel, Path(args["--model"]), report, cache)
        case = Path(args["--model"]).name
        capability = {}
        if case.startswith("resident_prefix_") or case == "resident_load_dp_cache":
            if args.get("--prefix-cache") != "1":
                raise ValueError("expected native prefix cache")
            if case.startswith("resident_prefix_host_"):
                cfg = json.loads(os.environ["WEAVEINFER_WORKER_HICACHE"])
                selective = case.endswith("_selective")
                disk = case.startswith("resident_prefix_host_disk_")
                if disk:
                    if (cfg.get("hicache_disk_bytes") != "9007199254740993" or
                            cfg.get("hicache_disk_dir") != str(Path(args["--model"]).resolve())):
                        raise ValueError("wrong worker disk prefix configuration")
                elif any(key in cfg for key in ("hicache_disk_bytes", "hicache_disk_dir")):
                    raise ValueError("unexpected worker disk prefix configuration")
                if (not cfg["enable_hierarchical_cache"] or cfg["enable_metrics"] or
                        cfg["local_processes"] != len(report["workers"]) or
                        cfg["available_bytes"] != str(64 << 30) or
                        cfg["prefix_cache_snapshot_interval_tokens"] != 128 or
                        cfg["hicache_write_policy"] != ("write_through_selective" if selective else "write_through") or
                        cfg["hicache_eviction_policy"] != ("arc" if selective else "lru")):
                    raise ValueError("wrong worker host cache configuration")
            elif "WEAVEINFER_WORKER_HICACHE" in os.environ:
                raise ValueError("unexpected worker host cache configuration")
            if case.startswith(("resident_prefix_host_", "resident_prefix_caps_")):
                base = ["text", "greedy", "gpu_sampling", "chunked_prefill", "prefix_cache", "preempt_release"]
                if case.startswith("resident_prefix_host_"):
                    base.append("host_prefix")
                    if disk and not case.endswith("_missing"):
                        base.append("disk_prefix")
                ranks = [list(base) for _ in report["workers"]]
                report["model_features"] = dict(common=list(base), ranks=ranks)
                if len(ranks) > 1:
                    ranks[0].append("optional_on_root")
                    ranks[-1].reverse()
                if case.endswith("_disk_partial"):
                    ranks[-1].remove("disk_prefix")
                    report["model_features"]["common"].remove("disk_prefix")
                fault = case.removeprefix("resident_prefix_caps_")
                if fault == "count":
                    ranks.pop()
                elif fault == "null":
                    report["model_features"] = None
                elif fault == "extra":
                    report["model_features"]["extra"] = []
                elif fault == "missing":
                    ranks[-1].remove("gpu_sampling")
                elif fault == "expert":
                    ranks[-1].append("expert_parallel")
                elif fault == "release":
                    ranks[-1].remove("preempt_release")
                    report["model_features"]["common"].remove("preempt_release")
                elif fault == "prefix":
                    ranks[-1].remove("prefix_cache")
                    # 公共能力必须与实际交集一致，才能单独检验该卡遗漏前缀能力时的拒绝。
                    report["model_features"]["common"].remove("prefix_cache")
                elif fault == "host":
                    ranks[0].append("host_prefix")
                elif fault == "duplicate":
                    ranks[0].append("text")
                elif fault == "invalid":
                    ranks[0].append("Bad")
                elif fault == "overlong":
                    ranks[0].append("a" * 65)
                elif fault == "oversized":
                    ranks[0].extend("a" + str(i) for i in range(64))
                elif fault == "empty":
                    ranks[0].clear()
                elif fault == "wrong_common":
                    report["model_features"]["common"].append("optional_on_root")
                elif fault == "order":
                    report["model_features"]["common"].reverse()
                elif fault == "not_string":
                    ranks[0].append([])
                elif case == "resident_prefix_host_missing":
                    report.pop("model_features")
            report["prefix_cache"] = {
                "snapshot_" + unit: int(args.get("--prefix-cache-snapshot-interval-" + unit, 0))
                for unit in ("tokens", "pages")}
            if case == "resident_prefix_missing":
                report.pop("prefix_cache")
            if case == "resident_prefix_bool":
                report["prefix_cache"]["snapshot_pages"] = False
        if case.startswith("resident_") or (args.get("--cuda-graph") == "1" and len(cache) > 1):
            capability = dict(session_multiplex=1, kv_capacity=dict(page_tokens=128, max_available_pages=16),
                              request_deadline="monotonic_ns")
            if case.startswith("resident_load_"):
                capability.update(load_stats=2, load=resident_load(report, 0))
                if case == "resident_load_moe_ep_stats":
                    capability.pop("load_stats")
                if case.startswith("resident_load_dp_") and report["workers"][0]["device"] != 0:
                    if case.endswith("_fallback"):
                        capability.pop("request_deadline")
                    if case.endswith("_legacy"):
                        capability["load_stats"] = 1
                    if case.endswith("_missing"):
                        capability.pop("kv_capacity")
                        capability.pop("load_stats")
                    if case.endswith("_device"):
                        report["workers"][0]["device"] = 0
                if case == "resident_load_version":
                    capability["load_stats"] = 3
                if case == "resident_load_bool":
                    capability["load_stats"] = True
                if case == "resident_load_missing":
                    capability.pop("kv_capacity")
                if case == "resident_load_wrong_limit":
                    capability["kv_capacity"]["max_available_pages"] = 17
                if case == "resident_load_at_start":
                    capability.update(load=resident_load(report, 1))
            if case == "resident_no_batch":
                report.pop("continuous_batching")
            elif case == "resident_no_capacity":
                capability.pop("kv_capacity")
            elif case == "resident_bad_idle":
                cache.pop()
        if case.startswith("kv_http_") and case != "kv_http_legacy":
            pages = 16.0 if case == "kv_http_bad_limit" else (48 if case == "kv_http_large" else 16)
            capability = dict(session_multiplex=1, kv_capacity=dict(page_tokens=128, max_available_pages=pages))
        if "--release-retry-limit" in args and not case.endswith("_retry_missing"):
            report.update(release_retry_limit=int(args["--release-retry-limit"]),
                          release_retry_interval_ms=int(args["--release-retry-interval-ms"]))
            if case.endswith("_retry_bool"):
                report["release_retry_limit"] = True
        if "--worker-restart-limit" in args and not case.endswith("_no_ack"):
            report.update(worker_epoch=0, worker_restart_limit=int(args["--worker-restart-limit"]),
                          worker_restart_interval_ms=int(args["--worker-restart-interval-ms"]),
                          initial_workers=report["workers"])
        ready = dict(report, event="ready", protocol=1, model_load_count=1, cache=cache,
                     token_events=True, cancellation="request_id_datagram", **capability)
        if case.startswith("sync_load_"):
            ready.update(load_stats=1, load=resident_load(report, 0))
        if case == "resident_load_protocol_bool":
            ready["protocol"] = True
        if case == "resident_load_count_float":
            ready["model_load_count"] = 1.0
        resize = case.removeprefix("resident_load_dp_wr_resize_") if case.startswith("resident_load_dp_wr_resize_") else ""
        if resize in ("waiting", "retry", "leak", "stale", "unmarked"):
            ready["kv_capacity"]["max_available_pages"] = 18
            ready["load"] = resident_load({"kv_capacity": {"rank_pages": [18, 21]}, "workers": report["workers"]}, 0)
        send(channel, ready)
        stopping = case.startswith("resident_load_dp_wr_stop_")
        restarting = recovery_mode(case)
        midflight = (stopping or restarting in ("retry", "retry_stale", "cleanup", "interrupt",
                                               "bad_epoch", "bad_generation", "bad_output")
                     or case.startswith("resident_load_dp_wr_terminal_"))
        deferred = (resize in ("waiting", "retry", "leak", "stale", "unmarked", "old_reject")
                    or resize.startswith("growth_cleanup"))
        if (restarting and not midflight and not deferred
                and not case.endswith(("_no_ack", "_slow", "_probe"))):
            replace_workers(channel, Path(args["--model"]), report, ready, children, stack)
        with channel.makefile("rb") as reader:
            if case.startswith("resident_load_dp_final_") and not report["workers"][0]["device"]:
                return fail_group(channel, reader, case.removeprefix("resident_load_dp_final_"))
            if case.startswith(("resident_load_dp_pair_", "resident_load_moe_ep_pair_", "resident_load_text_pair_")):
                dp_pair(channel, reader, Path(args["--model"]), report, cache)
            while header := reader.read(4):
                data = json.loads(reader.read(struct.unpack("!I", header)[0]))
                if data["op"] == "shutdown":
                    if case == "exact_changed":
                        report["cuda_graph_padding"] = True
                    if case == "tp_changed_peer":
                        report["model_features"]["ranks"][-1].append("private_extension")
                    if case == "graph_lost_at_shutdown":
                        report.pop("model_features")
                    if case == "resident_prefix_caps_lost":
                        report.pop("model_features")
                    if case == "resident_prefix_caps_changed":
                        report["model_features"]["ranks"][0].append("changed")
                    if case == "resident_prefix_changed":
                        report["prefix_cache"]["snapshot_tokens"] = 256
                    if case == "resident_bad_close":
                        cache[-1]["active"] = True
                    if case == "resident_switched":
                        report["workers"][-1]["gpu"] = "changed"
                    if Path(args["--model"]).name == "switched_worker":
                        report["workers"][0]["pid"] += 10000000
                    send(channel, dict(report, event="shutdown", id=data["id"], cache_after_unload=cache,
                                       shutdown_complete=True))
                    return
                if case.startswith("resident_"):
                    marker = f'dev{report["workers"][0]["device"]}-' if case.startswith("resident_load_dp_") else ""
                    (Path(args["--model"]) / f'{marker}frame-{data["id"]}.json').write_text(json.dumps(data))
                    if case == "resident_load_moe_ep_supervise_busy":
                        # 故障组只记录已接收的提交，替换组单独留证，检查失联请求没有被自动重发。
                        root = Path(args["--model"])
                        with (root / f"submitted-{os.getpid()}").open("a") as log:
                            print(data["uuid"], file=log)
                        if (root / "hold-submission").exists():
                            time.sleep(20)
                    if case.startswith("resident_growth_") and data["id"] == 1:
                        growth_response(channel, case, report, cache, data)
                        continue
                    if case == "resident_bad_result":
                        report["workers"][-1]["rank"] = True
                    if case == "resident_short_result":
                        cache.pop()
                if case.startswith("kv_http_") and data["id"] == 1 and case not in ("kv_http_equal", "kv_http_legacy"):
                    result = dict(report, event="result", id=data["id"], uuid=data["uuid"], status="FAIL",
                                  reusable=True, steps=[], cancelled=False, admitted=False, cache_after_error=cache,
                                  error="kv_cache_capacity_exceeded")
                    evidence = dict(input_tokens=2049, required_pages=17, max_available_pages=16,
                                    max_supported_input_tokens=2048)
                    if case == "kv_http_context":
                        result["error"] = "invalid request length"
                    elif case != "kv_http_missing":
                        if case == "kv_http_large":
                            evidence.update(input_tokens=8192, required_pages=64, max_available_pages=48,
                                            max_supported_input_tokens=6144)
                        if case == "kv_http_wrong_pages":
                            evidence["max_available_pages"] = 15
                        if case == "kv_http_wrong_demand":
                            evidence["required_pages"] = 16
                        if case == "kv_http_wrong_length":
                            evidence["input_tokens"] = 2050
                        if case == "kv_http_non_integer":
                            evidence["required_pages"] = 17.0
                        if case == "kv_http_spurious":
                            evidence.update(input_tokens=2048, required_pages=16)
                        result["kv_rejection"] = evidence
                    send(channel, result)
                    continue
                if case.startswith("resident_load_dp_wr_flight_"):
                    inflight_probe(channel, Path(args["--model"]), report, ready, children, stack, cache, data)
                    continue
                if stopping and data["id"] == 1:
                    stop_in_rebuild(channel, reader, Path(args["--model"]), report, ready, children, stack, cache, data)
                    continue
                if midflight and data["id"] == 1:
                    handoff(channel, Path(args["--model"]), report, ready, children, stack, cache, data)
                    continue
                if case.startswith(("resident_load_", "sync_load_")):
                    if case == "resident_load_rejected" and data["id"] == 1:
                        # 首块预检未通过，没有设备执行或占页。归还确认后只发布完成负载。
                        send(channel, dict(event="load", id=data["id"], uuid=data["uuid"], sequence=0,
                                           phase="complete", **resident_load(report, 0)))
                        send(channel, dict(report, event="result", id=data["id"], uuid=data["uuid"],
                                           request=data["request"], status="FAIL", finish_reason="error",
                                           reusable=True, steps=[], cancelled=False, admitted=True,
                                           cache_after_error=cache, error="invalid prefill input range"))
                        continue
                    if resize.startswith("growth_") and data["id"] == 1:
                        # 旧组先交付首个 Token，清理时故障。新组只补交原终态和当前空闲负载。
                        key = dict(id=data["id"], uuid=data["uuid"])
                        active = ready["kv_capacity"]["max_available_pages"]
                        send(channel, dict(key, event="load", sequence=0, phase="running", **resident_load(ready, active)))
                        send(channel, dict(key, event="token", index=0, token_id=7))
                        if deferred:
                            replace_workers(channel, Path(args["--model"]), report, ready, children, stack)
                        send(channel, dict(key, event="load", sequence=1, phase="complete", **resident_load(ready, 0)))
                        receipt = dict(report)
                        if deferred:
                            receipt["worker_recovery"] = dict(kind="cleanup", generation="1", worker_epoch=1)
                        growth_response(channel, case, receipt, cache, dict(data, stream_tokens=False))
                        continue
                    if deferred and data["id"] == 1:
                        reject_resize(channel, Path(args["--model"]), report, ready, children, stack, cache, data)
                        continue
                    resident_events(channel, ready if resize or restarting == "resize_ep" else report, data, case)
                if data["op"] == "clear_prefix_cache" and case.startswith((
                        "resident_prefix_", "resident_load_dp_", "resident_moe_prefix", "resident_load_moe_ep_")):
                    send(channel, dict(event="prefix_cache_cleared", id=data["id"], status="PASS",
                                       execution=report["execution"], cache=cache))
                    continue
                if data["op"] != "generate" or data["request"]["max_new_tokens"] != 1:
                    raise ValueError("unexpected test operation")
                case = Path(args["--model"]).name
                if case.startswith("cleanup_"):
                    info = dict(uuid=data["uuid"], generation="1", finish_reason="cancelled", error="release rejected")
                    result = dict(report, event="result", id=data["id"], uuid=data["uuid"], status="FAIL",
                                  cancelled=True, error="generation cancelled", request_cleanup=info, reusable=False)
                    if case == "cleanup_after_eos":
                        info["finish_reason"] = "eos"
                        result.update(cancelled=False, error=info["error"])
                    elif case == "cleanup_after_error":
                        info["finish_reason"] = "error"
                        result.update(cancelled=False, error="observer stopped")
                    elif case == "cleanup_wrong_uuid":
                        info["uuid"] = "11112233445546778899aabbccddeeff"
                    elif case == "cleanup_zero":
                        info["generation"] = "0"
                    elif case == "cleanup_overflow":
                        info["generation"] = str(1 << 64)
                    elif case == "cleanup_missing_error":
                        del info["error"]
                    elif case == "cleanup_reason":
                        info["finish_reason"] = "none"
                    elif case == "cleanup_reusable":
                        result["reusable"] = True
                    elif case == "cleanup_conflict":
                        result["cancelled"] = False
                    send(channel, result)
                    return
                result = dict(report, event="result", id=data["id"], uuid=data["uuid"], request=data["request"],
                              token_ids=[3], finish_reason="length", reusable=True, cache_after_generate=cache)
                if case == "graph_changed_result":
                    result["execution"] = "eager"
                if case in ("resident_load_dp_cache", "resident_load_dp_moe_cache"):
                    result.pop("prefix_cache", None)
                    result["restored_tokens"] = 0 if data["id"] == 1 else 128
                if case.startswith("resident_load_moe_ep_") and "prefix_cache" in report:
                    result.pop("prefix_cache")
                    result["restored_tokens"] = 0
                if case.startswith("resident_moe_prefix"):
                    result.pop("prefix_cache", None)
                    result["restored_tokens"] = 128 if data["id"] == 2 else 0
                if case.startswith("resident_prefix_"):
                    result.pop("prefix_cache", None)
                    result["restored_tokens"] = {
                        "resident_prefix_unaligned": 127, "resident_prefix_over": 384,
                        "resident_prefix_fraction": 128.0, "resident_prefix_negative": -128,
                        "resident_prefix_wrong_step": 128,
                    }.get(case, 256 if data["id"] == 2 else 0)
                    if case == "resident_prefix_absent":
                        result.pop("restored_tokens")
                if restarting == "probe" and data["request"].get("trace_top5"):
                    top = dict(format="native_top5_v1", vocab_size=16, logits_max=5, log_sum_exp=0.5,
                               candidates=[dict(token_id=3 + i, logit=5 - i) for i in range(5)])
                    result["steps"] = [dict(token_id=3, top5=top)]
                send(channel, result)
                if (restarting in ("slow", "probe") or resize == "slow") and data["id"] == 1:
                    replace_workers(channel, Path(args["--model"]), report, ready, children, stack)


def check_device(args):
    """/** 按模拟设备清单核对原逻辑编号、父进程及 CUDA UUID 的两个小端片段。 */"""
    if "WEAVEINFER_PRIORITY_API_KEY" in os.environ:
        raise ValueError("unexpected service credential in device probe")
    index = int(args["--device"])
    identity = (4 - index).to_bytes(16, "big")
    if (len(args) != 4 or int(args["--parent-pid"]) != os.getppid() or
            int(args["--check-device-low"]) != int.from_bytes(identity[:8], "little") or
            int(args["--check-device-high"]) != int.from_bytes(identity[8:], "little")):
        raise SystemExit(1)
    print("WEAVEINFER_DEVICE_READY", flush=True)
    raise SystemExit(0)


def main():
    """/** 核对入口下发的真实参数，使用继承进程组的子进程模拟 Worker。 */"""
    args = dict(zip(sys.argv[1::2], sys.argv[2::2]))
    if "--check-device-low" in args:
        check_device(args)
    if "WEAVEINFER_PRIORITY_API_KEY" in os.environ:
        raise ValueError("unexpected service credential in coordinator")
    devices = [int(d) for d in args["--devices"].split(",")]
    moe = Path(args["--model"]).name.startswith(
        ("resident_moe_", "resident_load_dp_moe_", "resident_load_dp_pair_moe_", "resident_load_moe_ep_"))
    dense3 = Path(args["--model"]).name.startswith("mux_round_qwen3_")
    moe2 = Path(args["--model"]).name.startswith("mux_round_qwen2_moe_")
    target = "qwen2_moe" if moe2 else "qwen3" if dense3 else ("qwen3_5_moe" if moe else "qwen3_5")
    model = Path(args["--model"])
    compat = model.name.startswith(("compat_qwen3_", "compat_qwen2_moe_")) and "--request" in args
    if compat:
        target = None  # 单次兼容入口由加载器读取配置，不传显式组批执行器键。
    if args.get("--model-type") != target or len(devices) != len(set(devices)) or min(devices) < 0:
        raise ValueError("unexpected executor or devices")
    with ExitStack() as stack:
        children = [stack.enter_context(subprocess.Popen(
            [sys.executable, "-c", "import sys; sys.stdin.buffer.read()"], stdin=subprocess.PIPE)) for _ in devices]
        child = children[0]
        workers = [dict(rank=i, device=d, pid=children[i].pid, gpu="fixture") for i, d in enumerate(devices)]
        report = dict(status="PASS", backend=f"qwen35_process_tp{len(devices)}_eager", execution="eager", model_type="qwen3_5",
                      gpu_memory_utilization=args.get("--gpu-memory-utilization", "0.90"),
                      coordinator_pid=os.getpid(), workers=workers)
        if args.get("--cuda-graph") == "1":
            names = ["text", "greedy", "gpu_sampling", "chunked_prefill", "preempt_release", "decode_graph_1"]
            ranks = [list(names) for _ in devices]
            common = list(names)
            report.update(backend=f"qwen35_process_tp{len(devices)}_decode_graph", execution="decode_cuda_graph",
                          model_features=dict(common=common, ranks=ranks))
            if model.name == "tp_missing_peer":
                ranks.pop()
            if model.name == "tp_peer_no_graph":
                ranks[-1].pop()
            if model.name == "tp_bad_union":
                ranks[0].append("private_extension")
                common.append("private_extension")
            if model.name == "tp_above_slots":
                ranks[0].append("decode_graph_2")
            if model.name == "tp_reversed":
                common.reverse()
            if model.name == "tp_duplicate_size":
                ranks[-1].append("decode_graph_1")
            if model.name == "tp_bad_size":
                ranks[-1].append("decode_graph_01")
            if model.name == "tp_large_size":
                ranks[-1].append("decode_graph_17")
            if model.name == "tp_unpaired":
                ranks[-1].append("decode_graph_pad_4")
            if model.name in ("tp_private", "tp_no_pad"):
                ranks[-1].extend(["decode_graph_4", "decode_graph_pad_4"])
            if model.name == "tp_common_pad":
                for features in [common, *ranks]:
                    features.extend(["decode_graph_4", "decode_graph_pad_4"])
            report["cuda_graph_padding"] = args.get("--cuda-graph-padding", "1") == "1"
            if model.name == "exact_missing":
                report.pop("cuda_graph_padding")
            if model.name == "exact_ignored":
                report["cuda_graph_padding"] = True
            if model.name == "exact_integer":
                report["cuda_graph_padding"] = 0
            if model.name == "graph_missing":
                report.pop("model_features")
            if model.name == "graph_wrong_rank":
                report["model_features"]["ranks"][0].pop()
            if model.name == "graph_wrong_mode":
                report["execution"] = "eager"
            if model.name == "graph_unexpected_backend":
                report["backend"] = "qwen35_process_tp1_eager"
        if model.name.startswith("resident_load_dp_"):
            # 保留每次启动的真实 PID，启动在最后一个副本失败时也能逐组核实清理。
            (model / f"startup-{os.getpid()}.json").write_text(
                json.dumps([os.getpid(), *(w["pid"] for w in workers)]))
        mode = args.get("--schedule-mode", "offline")
        tokens = int(args.get("--max-batched-tokens", 2048 if mode == "online" else 8192))
        batch = int(args.get("--max-batch", min(256, tokens)))
        report["startup_candidate"] = dict(mode=mode, device_total_bytes=str(24 << 30), max_batch=batch,
                                           max_batched_tokens=tokens)
        if len(devices) > 1 or model.name.startswith("resident_"):
            for w in workers:
                w.update(device_total_bytes=str((80 if w["rank"] == 0 else 24) << 30),
                         gpu="H100" if w["rank"] == 0 else "fixture")
            session = "--session-fd" in args
            if session:
                report["continuous_batching"] = 1
            report["chunked_prefill_size"] = int(args.get("--chunked-prefill-size", 2048))
            report["startup_attempts"] = [
                dict(max_batch=min(16 if session else 1, batch), max_batched_tokens=tokens,
                     prefill_limit=min(2048, tokens, report["chunked_prefill_size"]), worker_pid=child.pid,
                     worker_pids=[w["pid"] for w in workers], status="ready")]
            if session:
                report["admission_policy"] = dict(policy=args.get("--scheduling-policy", "fcfs"),
                    lookahead=int(args.get("--admission-lookahead", 8)),
                    protection_ms=int(args.get("--waiting-protection-ms", 5000)))
        if model.name.startswith("mux_round_"):
            report["continuous_batching"] = 1
            report["chunked_prefill_size"] = 2048
            report["startup_attempts"] = [
                dict(max_batch=min(16, batch), max_batched_tokens=tokens, prefill_limit=min(2048, tokens),
                     worker_pid=child.pid, status="ready")]
        if dense3 or moe2:
            names = ["text", "greedy", "chunked_prefill", "preempt_release", "gpu_sampling", "random_sampling"]
            if moe2:
                names.append("moe")
            report.update(backend=f"{target}_batch_process_tp{len(devices)}_eager", model_type=target,
                          model_features=dict(common=list(names), ranks=[list(names) for _ in devices]))
            report["startup_attempts"][0]["worker_pids"] = [w["pid"] for w in workers]
            if model.name.endswith("_legacy"):
                report["model_features"]["ranks"][-1].append("single_request")
            if model.name.endswith(("_sampling", "_expert")):
                missing = "moe" if model.name.endswith("_expert") else "random_sampling"
                report["model_features"]["ranks"][-1].remove(missing)
                report["model_features"]["common"].remove(missing)
            if model.name.endswith("_ep"):
                report["model_features"]["ranks"][-1].append("expert_parallel")
            if model.name.endswith("_missing"):
                report.pop("model_features")
            if model.name.endswith("_identity"):
                report["model_type"] = "qwen3_5"
        if model.name.startswith("mux_round_policy"):
            if model.name != "mux_round_policy_missing":
                report["admission_policy"] = dict(policy=args["--scheduling-policy"],
                    lookahead=int(args["--admission-lookahead"]), protection_ms=int(args["--waiting-protection-ms"]))
                if model.name == "mux_round_policy_bool":
                    report["admission_policy"]["lookahead"] = False
                if model.name == "mux_round_policy_fcfs":
                    report["admission_policy"]["policy"] = "fcfs"
        if model.name == "adjust_session":
            report["chunked_prefill_size"] = 2048
            report["startup_attempts"] = [
                dict(max_batch=1, max_batched_tokens=tokens, prefill_limit=2048, worker_pid=child.pid + 1,
                     status="capacity", reason="simulated warmup capacity"),
                dict(max_batch=1, max_batched_tokens=1024, prefill_limit=1024, worker_pid=child.pid, status="ready")]
        if moe:
            if model.name == "resident_moe_budget" and os.getenv("WEAVEINFER_WORKER_WEIGHT_READERS") != "3":
                raise ValueError("incorrect worker reader count")
            expert = model.name.startswith("resident_load_moe_ep_")
            graph = args.get("--cuda-graph") == "1"
            if (not expert and len(devices) != 1) or (expert and graph):
                raise ValueError("unexpected MoE options")
            names = ["text", "greedy", "gpu_sampling", "chunked_prefill", "preempt_release"]
            if args.get("--prefix-cache") == "1":
                report["prefix_cache"] = {
                    "snapshot_" + unit: int(args.get("--prefix-cache-snapshot-interval-" + unit, 0))
                    for unit in ("tokens", "pages")}
                if model.name != "resident_moe_missing_prefix":
                    names.append("prefix_cache")
                if model.name.startswith(("resident_moe_prefix_tier_", "resident_load_moe_ep_tier_",
                                          "resident_load_moe_ep_supervise_tier_")):
                    cfg = json.loads(os.environ["WEAVEINFER_WORKER_HICACHE"])
                    disk = "_disk" in model.name
                    if (not cfg["enable_hierarchical_cache"] or cfg["enable_metrics"] or
                            cfg["local_processes"] != len(devices) or cfg["prefix_cache_snapshot_interval_tokens"] != 128 or
                            cfg["hicache_write_policy"] != ("write_through_selective" if "selective" in model.name
                                                           else "write_through") or
                            ("hicache_disk_dir" in cfg) != disk or
                            (disk and (cfg["hicache_disk_dir"] != str(model.resolve()) or
                                       cfg["hicache_disk_bytes"] != "1048576"))):
                        raise ValueError("wrong MoE worker cache configuration")
                    if not model.name.endswith("missing_host"):
                        names.append("host_prefix")
                    if disk and not model.name.endswith("missing_disk"):
                        names.append("disk_prefix")
            if "--mtp" in args:
                if expert or args["--mtp"] != "7":
                    raise ValueError("unexpected MoE prediction configuration")
                names.extend(["mtp", "mtp_max_4"])
                report.update(mtp=7, mtp_limit=3 if model.name == "resident_moe_bad_mtp" else 4)
            backend = "qwen35_moe_process_tp1_eager"
            if graph:
                backend = "qwen35_moe_process_tp1_decode_graph"
                if model.name != "resident_moe_missing_graph":
                    names.append("decode_graph_1")
                if "--mtp" in args:
                    names.append("mtp_graph_1_6" if model.name == "resident_moe_bad_graph_width" else "mtp_graph_1_5")
            if expert:
                size = len(devices)
                if any(args[k] != str(size) for k in ("--attention-dp", "--ep")):
                    raise ValueError("unexpected expert group")
                names.append("expert_parallel")
                backend = f"qwen35_moe_process_ep{size}_eager"
                report.update(ep=size, attention_dp=size, dp_routing=args["--dp-routing"])
            else:
                workers[0].update(device_total_bytes=str(24 << 30), gpu="fixture")
            report.update(backend=backend, model_type=target,
                          model_features=dict(common=names, ranks=[list(names) for _ in devices]))
            if model.name == "resident_load_moe_ep_members":
                report["model_features"]["ranks"][-1].remove("expert_parallel")
                report["model_features"]["common"].remove("expert_parallel")
            elif model.name.startswith("resident_load_moe_ep_partial_"):
                report["model_features"]["ranks"][-1].append(model.name.removeprefix("resident_load_moe_ep_partial_"))
            elif model.name == "resident_load_moe_ep_policy":
                report["dp_routing"] = "bogus"
            elif model.name == "resident_load_moe_ep_count":
                report["ep"] = 2.0
            elif model.name == "resident_load_moe_ep_attention":
                report.pop("attention_dp")
            if model.name == "resident_moe_identity":
                report["model_type"] = "qwen3_5"
            elif model.name == "resident_moe_features":
                report.pop("model_features")
        (model / "started.json").write_text(json.dumps(report))
        if model.name == "ratio_missing":
            report.pop("gpu_memory_utilization")
        if model.name == "same_pid":
            report["workers"][0]["pid"] = os.getpid()
        if model.name in ("wrong_coordinator", "single_wrong_coordinator"):
            report["coordinator_pid"] = child.pid
        if "--session-fd" in args:
            serve(args, report, children, stack)
        else:
            request = json.loads(Path(args["--request"]).read_text())
            if model.name == "tp1_large_sampling":
                request["temperature"] = float(request["temperature"])
            if model.name == "tp1_echo_bool":
                request["temperature"] = False
            if model.name == "tp1_echo_float":
                request["token_ids"][0] = 1.0
            report["cache_after_generate"] = [dict(active=False, tokens=0, capacity=0, device_bytes=0)
                                              for _ in devices]
            report["cache_after_unload"] = [dict(item) for item in report["cache_after_generate"]]
            if compat:
                report = {k: report[k] for k in ("status", "workers", "cache_after_generate", "cache_after_unload")}
                report["backend"] = "qwen3_process_generate_cublas_nccl"
                # 旧协调器将字节数序列化为浮点数，其余三个字段仍为布尔和整数。
                for entry in report["cache_after_generate"] + report["cache_after_unload"]:
                    entry["device_bytes"] = 0.0
                if model.name == "compat_qwen3_order":
                    workers.reverse()
                if model.name == "compat_qwen2_moe_duplicate":
                    workers[1]["pid"] = workers[0]["pid"]
                if model.name == "compat_qwen3_dirty":
                    report["cache_after_generate"][1]["device_bytes"] = 128
                if model.name == "compat_qwen2_moe_short":
                    report["cache_after_generate"].pop()
                if model.name == "compat_qwen3_unload":
                    del report["cache_after_unload"]
                if model.name == "compat_qwen2_moe_flag":
                    report["cache_after_unload"][1]["active"] = 0
                if model.name == "compat_qwen3_bytes":
                    report["cache_after_generate"][1]["device_bytes"] = False
            if model.name in ("graph_bad_release", "tp1_active"):
                report["cache_after_unload"][0]["active"] = True
            if model.name in ("tp_missing_release", "tp1_missing_release"):
                report["cache_after_generate"].pop()
            if model.name in ("tp_bool_release", "tp1_bool_release"):
                report["cache_after_unload"][-1]["tokens"] = False
            if model.name == "tp1_no_unload":
                del report["cache_after_unload"]
            if model.name != "tp1_no_steps":
                steps = {"tp1_bad_token": [4], "tp1_bad_type": [3.0], "tp1_extra_step": [3, 3]}
                report["steps"] = [dict(token_id=token) for token in steps.get(model.name, [3])]
            print(json.dumps(dict(report, request=request, token_ids=[3], finish_reason="length",
                                  shutdown_complete=True)))


if __name__ == "__main__":
    main()

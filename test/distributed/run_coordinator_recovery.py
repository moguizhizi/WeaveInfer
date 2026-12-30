#!/usr/bin/env python3
"""真实 HTTP 和 GPU 会话下验证协调进程恢复、在途请求不重发及重建次数上限。"""

import http.client
import json
import os
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path
import socket
import threading
from unittest.mock import patch

from run_expert_coordinator import stop_coordinator
from run_http_admission import call, require
from run_mixed_recovery import progress
from run_qwen35_batch import run_suite
from run_worker_recovery import wait
from weaveinfer.qwen3_process_server import ChatHTTPServer, ChatService
from weaveinfer.util import make_normal_llm_model, make_normal_parser


def interrupt_stream(server, session, payload, row):
    """/** 确认已有可见文本后只终止本用例的组长。允许缓冲中的增量，禁止追加成功终态。 */"""
    conn = http.client.HTTPConnection(*server.server_address, timeout=90)
    frames = row["frames"] = []
    try:
        conn.request("POST", "/v1/chat/completions", json.dumps(dict(payload, stream=True, max_tokens=128)),
                     {"Content-Type": "application/json", "X-Request-ID": "partial"})
        response = conn.getresponse()
        require(response.status == 200, "stream did not start")
        injected = False
        for line in response:
            if not line.startswith(b"data: "):
                continue
            require(b"[DONE]" not in line, "successful terminal after interruption")
            event = json.loads(line[6:])
            frames.append(event)
            if not injected and event["choices"][0]["delta"].get("content"):
                stop_coordinator(session)
                injected = True
        require(injected and frames[-1]["error"]["code"] == 503 and
                all("error" not in f and not f["choices"][0].get("finish_reason") for f in frames[:-1]),
                "missing or duplicate interruption")
    finally:
        conn.close()


def break_submission(server, session, payload, row):
    """/** 已登记后只发长度头与部分正文，再关闭本次专属连接写端，让真实套接字报告失败。 */"""
    responses = session._responses
    original = responses._send

    def partial(frame):
        message = json.loads(frame[4:])
        require(message["op"] == "generate" and "partial_uuid" not in row, "unexpected second submission")
        row["partial_uuid"] = message["uuid"]
        cut = len(frame) // 2
        original(frame[:cut])
        row["sent_bytes"] = cut
        session._socket.shutdown(socket.SHUT_WR)
        original(frame[cut:])

    with patch.object(responses, "_send", partial):
        status, result = call(server, "broken", payload)
    row["submission_error"] = result
    require(row.get("sent_bytes", 0) > 4 and status == 503 and "error" in result, "unknown outcome replayed")


def queued(output):
    """/** 返回本会话成功入队的 UUID 和顺序。在线读取时忽略写入中的最后一行。 */"""
    with (output / "native.stderr.log").open(errors="replace") as log:
        return [(parts[1], int(parts[2]), int(parts[3])) for line in log
                if line.startswith("WEAVEINFER_GENERATION_QUEUED ") and line.endswith("\n")
                for parts in [line.split()]]


def interrupt_pending(server, session, payload, row):
    """/**
     * 单运行名额下，按 C++ 进度锁定一个尚未采样的长输入和一个排队请求。
     * @param server 独占的回环 HTTP 服务。
     * @param session 只允许终止本用例创建且核实过身份的协调进程。
     * @param payload 固定的非流式请求，长输入由副本扩展。
     * @param row 保存原生进度和两份独立的 HTTP 故障回执。
     */"""
    def partial():
        traces = progress(session.output)
        return len(traces) == 1 and any(e[1:3] == ("forward", "prefill") and 0 < e[5] < 1200
                                       for e in next(iter(traces.values())))

    long_input = dict(payload, messages=[dict(role="user", content=" alpha" * 1400)])
    with ThreadPoolExecutor(max_workers=2) as clients:
        first = clients.submit(call, server, "prefill", long_input)
        wait(lambda: partial() or first.done(), "confirmed partial Prefill")
        require(not first.done(), "first request already ended")
        second = clients.submit(call, server, "queued", payload)
        wait(lambda: len(queued(session.output)) >= 2 or second.done() or first.done(), "second native enqueue")
        require(not first.done() and not second.done() and not session.worker_recovering
                and not session.coordinator_fault(), "not two healthy pending requests")
        stop_coordinator(session)
        for name, future in (("prefill", first), ("queued", second)):
            status, response = future.result()
            row[name] = response
            require(status == 503 and "error" in response and "choices" not in response,
                    f"{name} missing unique interruption")

    arrivals = row["arrivals"] = queued(session.output)
    traces = row["progress"] = progress(session.output)
    require(len(arrivals) == 2 and arrivals[0][1] != arrivals[1][1] and
            [order for _, _, order in arrivals] == [1, 2] and set(traces) == {arrivals[0][0]},
            "wrong queued identities or request already scheduled")
    steps = traces[arrivals[0][0]]
    require(any(e[1] == "forward" for e in steps) and
            all(e[0] == 1 and e[1] in ("submit", "forward") and e[2] == "prefill" and e[6] == -1 for e in steps),
            "Prefill did not stop before first sample")


def exercise(server, pool, dp, row):
    """/** 首次中断后核对新组就绪，第二次发送中断耗尽限额。健康副本须能独立完成请求。 */"""
    payload = dict(model="qwen35", messages=[dict(role="user", content="Count from one to one hundred.")],
                   max_tokens=12, seed=0, temperature=0)
    old = pool.replicas[0].session
    row["before"] = old.ready
    peer = pool.replicas[1].session if dp == 2 else None

    def generate(label):
        status, answer = call(server, label, payload)
        row[label] = answer
        require(status == 200 and answer["choices"][0]["message"]["content"] and
                answer["usage"]["completion_tokens"] > 0, "no generated output")

    if row["case"] == "pending_tp2":
        interrupt_pending(server, old, payload, row)
    else:
        interrupt_stream(server, old, payload, row)
    if peer:
        generate("independent")
        require(pool.replicas[0].session is old, "missed isolation window")
    wait(lambda: pool.replicas[0].session is not old or pool.state == "failed" or pool._recovery_errors,
         "coordinator restart", 180)
    new = pool.replicas[0].session
    row["after"] = new.ready
    require(new is not old and old.process_group_reaped and new.state == "ready" and
            old.ready["coordinator_pid"] != new.ready["coordinator_pid"] and
            all(not Path(f"/proc/{w['pid']}").exists() for w in old.ready["workers"]),
            f"unsafe replacement {pool.replica_faults()}")
    generate("resumed")
    if peer:
        generate("peer")
    break_submission(server, new, payload, row)
    wait(lambda: pool.replica_faults() and not pool.replica_faults()[0]["recovering"], "restart limit", 30)
    faults = row["faults"] = pool.replica_faults()
    require(len(faults) == 1 and faults[0]["dp_rank"] == 0 and
            faults[0]["attempts"] == faults[0]["restart_limit"] == 1, "wrong restart count")
    if peer:
        require(pool.replicas[1].session is peer and pool.state == "ready", "healthy replica lost")
        generate("survived")
    else:
        require(pool.state == "failed" and call(server, "health", method="GET")[0] == 503, "still accepting")


def probe(args, directory, row, *, peer=False):
    """/** 独占本轮生成的协调进程和 HTTP 端口，按正式服务参数启动真实分词器和模型。 */"""
    pending = row["case"] == "pending_tp2"
    tp = 2 if pending else 4 if row["case"] == "tp4" else 1
    dp = 1 if tp > 1 else int(row["case"][-1])
    build = args.build.resolve()
    options = row["options"] = [
        str(args.model.resolve()), "--tp-backend", "process", "--tp", str(tp), "--dp", str(dp),
        "--dp-routing", "round_robin", "--dp-restart-limit", "1", "--dp-restart-interval-ms", "0",
        "--tp-output", str(directory / "logs"), "--tp-binary", str(build / "weaveinfer_tp_generate"),
        "--tp-worker", str(build / "weaveinfer_tp_worker"), "--tp-timeout", "180", "--max_batch", "1" if pending else "2",
        "--max_batched_tokens", "128", "--chunked_prefill_size", "64", "--prefix-cache", "false"]
    config = make_normal_parser("process").parse_args(options)
    config.command = "serve"
    trace = patch.dict(os.environ, WEAVEINFER_GENERATION_PROGRESS_TRACE="1") if pending else nullcontext()
    with trace, make_normal_llm_model(config) as pool:
        require(len(pool.replicas) == dp and all(r.ready["backend"] == f"qwen35_process_tp{tp}_eager" and
                [w["device"] for w in r.ready["workers"]] == list(range(i * tp, (i + 1) * tp))
                for i, r in enumerate(pool.replicas)),
                "unexpected device mapping")
        service = ChatService(pool, pool.hf_tokenizer, args.model, "qwen35", directory, max_inflight_requests=4)
        try:
            with ChatHTTPServer(("127.0.0.1", 0), service) as server:
                thread = threading.Thread(target=server.serve_forever, kwargs=dict(poll_interval=0.01))
                thread.start()
                try:
                    exercise(server, pool, dp, row)
                finally:
                    server.shutdown()
                    thread.join(5)
                    require(not thread.is_alive(), "HTTP thread not stopped")
        finally:
            service.close()
    require(not service._inflight and all(r.session.process_group_reaped for r in pool.replicas), "leaked group")
    return dp, pool.output


def audit(directory, dp, output, row):
    """/** 按内部 UUID 对齐 HTTP、调度与原生提交总数，核对失联请求只失败一次且未改派。 */"""
    http = [json.loads(p.read_text()) for p in directory.glob("http-*.json")]
    dispatch = [json.loads(p.read_text()) for p in output.glob("dispatch-*.json")]
    row["dispatch"] = dispatch
    expected = dict(partial=0, resumed=0, broken=0)
    if row["case"] == "pending_tp2":
        expected = dict(prefill=0, queued=0, resumed=0, broken=0)
        original = [key for key, _, _ in row["arrivals"]]
        submitted = [key for log in output.rglob("native.stderr.log") for key, _, _ in queued(log.parent)]
        require(len(submitted) == 3 and len(set(submitted)) == 3 and set(submitted) == {
            e["uuid"] for e in http if e["id"] != "broken"}, "missing or replayed native enqueue")
        require(original == [next(e["uuid"] for e in http if e["id"] == label) for label in ("prefill", "queued")],
                "interrupted UUID mismatch")
    if dp == 2:
        expected.update(independent=1, peer=1, survived=1)
    indexed = {r["uuid"]: r for r in dispatch}
    native = [p for p in output.rglob("request-*.json") if p.stem.split("-")[-1].isdigit()]
    require(len(native) == len(dispatch) == len(indexed) == len(http) == len(expected) and
            {r["id"] for r in http} == set(expected) and {r["uuid"] for r in http} == set(indexed),
            "missing or duplicate delivery")
    for event in http:
        label = event["id"]
        entry = indexed[event["uuid"]]
        failure = label in ("partial", "broken", "prefill", "queued")
        require(entry["dp_rank"] == expected[label] and entry["status"] == ("FAIL" if failure else "PASS") and
                event["status"] == (503 if failure else 200), "wrong dispatch or terminal status")
        if label == "broken":
            require(event["uuid"] == row["partial_uuid"], "changed submission identity")
    shutdown = row["shutdown"] = json.loads((output / "replicas.shutdown.json").read_text())
    require(shutdown["status"] == "PASS" and shutdown["restart_attempts"] == [1] + [0] * (dp - 1),
            "incorrect shutdown or excessive restarts")


if __name__ == "__main__":
    # world 用于选择每个副本的 TP 宽度，DP2 另需第二张专用卡。
    widths = {"dp1": 1, "dp2": 1, "tp4": 4, "pending_tp2": 2}
    raise SystemExit(run_suite("真实 HTTP 协调进程故障与重建", (), (), tuple(widths), None, audit,
                               device_worlds=widths, device_backend="Qwen3.5 HTTP/Eager", probe=probe))

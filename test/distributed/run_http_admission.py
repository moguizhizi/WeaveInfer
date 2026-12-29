#!/usr/bin/env python3
"""常驻进程 HTTP 入口并发转发与未结束请求计数。仅本机回环，使用模拟执行端。"""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import http.client
import json
import os
from pathlib import Path
import sys
import threading
import time
from unittest import mock

from run_qwen35_batch import run_suite
from weaveinfer.process_tp import validate_options
from weaveinfer.qwen3_process_server import ChatHTTPServer, ChatService, HTTPError
from weaveinfer.qwen3_process_session import GenerationCancelled, GenerationTimedOut, Qwen3ProcessSession
from weaveinfer.util import make_normal_parser

CASES = ("mux_http_json", "mux_http_sse", "full_cancel", "timeout_hold", "pre_submit", "reuse", "parallel",
         "unlimited", "pool_total", "invalid_body", "thread_failure", "duplicate_id", "cli_default",
         "cli_positive", "cli_zero", "cli_negative", "cli_boolean", "http_default", "http_limit", "last_slot",
         "legacy_output_cancel", "legacy_output_timeout", "direct_output_cancel", "direct_output_timeout",
         "sse_first_cancel", "sse_first_timeout", "sse_first_native", "sse_next_cancel", "sse_next_timeout",
         "sse_next_native")


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def payload(text="A", stream=False):
    return dict(model="fixture", messages=[dict(role="user", content=text)], max_tokens=1, stream=stream)


def call(server, name, body=None, method="POST", *, headers=None, raw_sse=False):
    """/** 从本机 HTTP 入口读取完整 JSON 或 SSE 输出，保留实际状态码。 */"""
    conn = http.client.HTTPConnection(*server.server_address, timeout=10)
    try:
        path = {"GET": "/health", "DELETE": f"/v1/requests/{name}", "POST": "/v1/chat/completions"}[method]
        conn.request(method, path, json.dumps(body) if body is not None else None,
                     {"Content-Type": "application/json", "X-Request-ID": name, **(headers or {})})
        response = conn.getresponse()
        data = response.read().decode()
        if response.getheader("Content-Type", "").startswith("text/event-stream"):
            frames = [line[6:] for line in data.splitlines() if line.startswith("data: ")]
            if raw_sse:
                return response.status, [frame if frame == "[DONE]" else json.loads(frame) for frame in frames]
            require(frames[-1] == "[DONE]", "missing SSE end")
            chunks = [json.loads(frame) for frame in frames[:-1]]
            require(all(chunk["id"] == "chatcmpl-" + name for chunk in chunks), "crossed streams")
            data = "".join(chunk["choices"][0]["delta"].get("content", "") for chunk in chunks)
        else:
            data = json.loads(data)
        return response.status, data
    finally:
        conn.close()


@contextmanager
def serving(directory, session, limit, timeout=7):
    """/** 使用正式模板适配、限流、HTTP 与收尾流程，模拟分词器和后端。 */"""
    tokenizer = mock.Mock(chat_template="template", eos_token_id=15)
    tokenizer.apply_chat_template.side_effect = lambda messages, **kw: [
        {"A": 1, "B": 3, "invalid": 100}.get(messages[0]["content"], 5)]
    tokenizer.decode.side_effect = lambda ids, **kw: ",".join(map(str, ids))
    service = ChatService(session, tokenizer, directory, "fixture", directory, queue_size=1,
                          request_timeout=timeout, max_inflight_requests=limit)
    with ChatHTTPServer(("127.0.0.1", 0), service) as server:
        runner = threading.Thread(target=server.serve_forever, kwargs=dict(poll_interval=0.01))
        runner.start()
        try:
            yield service, server
        finally:
            server.shutdown()
            runner.join(3)
            service.close()
            require(not runner.is_alive() and not service._relays and not service._inflight, "leaked request")


def concurrent(directory, name, row):
    """/** 协调器须先收到两个 HTTP 请求才能回包。覆盖真实套接字上的交错归属。 */"""
    binary = Path(__file__).with_name("qwen35_entry_fixture.py").resolve()
    session = Qwen3ProcessSession(binary, binary, directory, "0", directory / "logs", timeout=8,
                                  environment=dict(os.environ, CUDA_VISIBLE_DEVICES="0"))
    stream = name == "mux_http_sse"
    with session, serving(directory, session, 2) as (service, server), ThreadPoolExecutor(max_workers=2) as pool:
        a = pool.submit(call, server, "A", payload("A", stream))
        deadline = time.monotonic() + 4
        while not (directory / "first").exists():
            if a.done() or time.monotonic() > deadline:
                raise AssertionError("A was not forwarded")
            time.sleep(0.01)
        b = pool.submit(call, server, "B", payload("B", stream))
        for key, future, expected in (("B", b, "4"), ("A", a, "2")):
            status, response = future.result(timeout=9)
            row[key] = response
            require(status == 200, str(response))
            if not stream:
                require(response["id"] == "chatcmpl-" + key, "incorrect response id")
                response = response["choices"][0]["message"]["content"]
            require(response == expected, "wrong token")
        require(service.health()["inflight_requests"] == 0, "not drained")
    logs = [json.loads(path.read_text()) for path in directory.glob("http-*.json")]
    for item in logs:
        command = json.loads((directory / "logs" / f'request-{item["native_id"]:06d}.response.json').read_text())
        require(command["uuid"] == item["uuid"], "HTTP and native UUID differ")
    require(len(logs) == 2 and session.process_group_reaped, "missing logs or cleanup")


def late_output(directory, name, row, session):
    """/**
     * 固定原生返回后、HTTP 交付前的窗口，检查迟到的文本不会覆盖取消或超时。
     * @param directory 独立的模型配置与 HTTP 日志目录。
     * @param name 选择原队列或直接转发，以及主动取消或到期。
     * @param row 记录原请求的响应和收尾前的名额占用。
     * @param session 模拟执行端，生成立即完成，文本解码由测试线程放行。
     */"""
    timeout = name.endswith("_timeout")
    session.generate.return_value = dict(id=1, token_ids=[2], finish_reason="length")
    decoding, release = threading.Event(), threading.Event()

    def decode(ids, **kwargs):
        require(ids == [2], "wrong output token")
        decoding.set()
        require(release.wait(5), "no text release")
        return "2"

    with serving(directory, session, 1, 0.5 if timeout else 7) as (service, server), ThreadPoolExecutor(1) as client:
        service.tokenizer.decode.side_effect = decode
        first = client.submit(call, server, "A", payload())
        try:
            require(decoding.wait(3), "not decoding output")
            with service._condition:
                job = service._active["A"]
            if not timeout:
                require(call(server, "A", method="DELETE")[0] == 202, "cancel not accepted")
            require(job.cancel.wait(3), "missing cancel or timeout")
            row["held"] = service.health()["inflight_requests"]
            require(row["held"] == 1 and not first.done(), "released before text completion")
        finally:
            release.set()

        status, response = row["reply"] = first.result(timeout=4)
        expected = (504, "request deadline exceeded") if timeout else (499, "request cancelled")
        require((status, response.get("error", {}).get("message")) == expected, f"late output: {response}")
        require(not service.health()["inflight_requests"], "slot leaked")
        status, response = call(server, "B", payload())
        require(status == 200 and response["choices"][0]["message"]["content"] == "2", "failed next request")
        require(session.generate.call_count == 2, "unexpected submission count")


def buffered_stream(directory, name, row, session):
    """/**
     * 在 HTTP 线程已取出增量但尚未写入连接时，注入取消、入口超时或原生超时。
     * @param directory 本用例的模型配置和 HTTP 日志目录。
     * @param name first 拦截首段，next 保留已发送的首段并拦截第二段。
     * @param row 原样保留 JSON 或流式事件，便于核对错误和有无迟到的文本。
     * @param session 模拟执行端，确认收尾后原请求才可归还名额。
     */"""
    first = "_first_" in name
    native = name.endswith("_native")
    cancel = name.endswith("_cancel")
    taken, resume, retire = threading.Event(), threading.Event(), threading.Event()

    def generate(request, *, on_token, **kwargs):
        on_token(2)
        on_token(3)
        require(retire.wait(5), "missing generation release")
        if native:
            raise GenerationTimedOut(dict(id=1, error="request deadline exceeded"))
        raise GenerationCancelled(dict(id=1, error="request cancelled"))

    session.generate.side_effect = generate
    timeout = 0.5 if name.endswith("_timeout") else 7
    with serving(directory, session, 1, timeout) as (service, server), ThreadPoolExecutor(1) as client:
        submit = service.submit

        def hold_text(*args, **kwargs):
            job = submit(*args, **kwargs)
            get = job.events.get

            def receive(*params, **options):
                text = get(*params, **options)
                if text == ("2" if first else ",3"):
                    taken.set()
                    require(resume.wait(5), "missing HTTP release")
                return text

            job.events.get = receive
            return job

        service.submit = hold_text
        pending = client.submit(call, server, "A", dict(payload(stream=True), max_tokens=2), raw_sse=True)
        try:
            require(taken.wait(3), "no buffered text")
            with service._condition:
                job = service._active["A"]
            if cancel:
                require(call(server, "A", method="DELETE")[0] == 202, "cancel not accepted")
            if native:
                retire.set()
                require(job.done.wait(3) and not job.cancel.is_set(), "expected native timeout only")
            else:
                require(job.cancel.wait(3), "missing HTTP cancellation")
                require(service.health()["inflight_requests"] == 1, "slot released before confirmation")
        finally:
            resume.set()
            retire.set()

        status, data = row["reply"] = pending.result(timeout=4)
        code = 499 if cancel else 504
        message = "request cancelled" if cancel else "request deadline exceeded"
        if first:
            require(status == code and data["error"]["message"] == message, "started a cancelled stream")
        else:
            require(status == 200 and len(data) == 3 and data[0]["choices"][0]["delta"]["role"] == "assistant"
                    and data[1]["choices"][0]["delta"] == {"content": "2"}
                    and data[2]["error"]["code"] == code and data[2]["error"]["message"] == message,
                    "unexpected stream content or termination")
        require(not service.health()["inflight_requests"], "stream slot leaked")


def controlled(directory, name, row):
    """/** 通过事件控制原生确认时机，区分已取消、已确认结束和提交前失败。 */"""
    entered, cancelled, release = threading.Event(), threading.Event(), threading.Event()
    pool_mode = name == "pool_total"
    ready = dict(token_events=True, cancellation="request_id_datagram", workers=[], session_multiplex=int(not pool_mode))
    session = mock.Mock(spec=["ready", "generate", "close", "state", "timeout", "concurrency", "dp_size"],
                        ready=ready, state="ready", timeout=8, concurrency=2 if pool_mode else 1,
                        dp_size=2 if pool_mode else 1)
    session.close.side_effect = lambda: setattr(session, "state", "closed")
    if name.startswith("sse_"):
        return buffered_stream(directory, name, row, session)
    if "_output_" in name:
        session.ready["session_multiplex"] = int(name.startswith("direct_"))
        return late_output(directory, name, row, session)

    def generate(request, *, cancel_event, on_token, _uuid=None):
        entered.set()
        if name in ("full_cancel", "timeout_hold"):
            require(cancel_event.wait(4), "missing cancellation")
            cancelled.set()
        require(release.wait(6), "no release confirmation")
        if cancel_event.is_set():
            raise GenerationCancelled(dict(id=1, error="cancelled"))
        return dict(id=1, token_ids=[request["token_ids"][0] + 1], finish_reason="length")

    session.generate.side_effect = generate
    limit = {"parallel": 3, "unlimited": None, "pool_total": 2, "http_default": None,
             "http_limit": 12, "last_slot": 12}.get(name, 1)
    with serving(directory, session, limit, 0.3 if name == "timeout_hold" else 7) as (service, server):
        try:
            if name in ("http_default", "http_limit"):
                with ThreadPoolExecutor(max_workers=13) as clients:
                    waiting = []
                    try:
                        for index in range(12 if limit else 13):
                            pending = clients.submit(call, server, str(index), payload())
                            waiting.append(pending)
                            deadline = time.monotonic() + 3
                            while session.generate.call_count != index + 1:
                                require(not pending.done() and time.monotonic() < deadline, "stalled forwarding")
                                time.sleep(0.005)
                        if limit:
                            require(call(server, "extra", payload())[0] == 503, "13th request admitted")
                            require(call(server, "0", method="DELETE")[0] == 202, "no control slot")
                        status, health = call(server, "probe", method="GET")
                        row["accepted"] = health["inflight_requests"]
                        require(status == 200 and row["accepted"] == len(waiting), "wrong pending count")
                        require(session.generate.call_count == len(waiting), "rejected request forwarded")
                    finally:
                        release.set()
                    expected = [200] * len(waiting)
                    if limit:
                        expected[0] = 499
                    require([item.result(timeout=5)[0] for item in waiting] == expected, "wrong final statuses")
            elif name == "last_slot":
                jobs = [service.submit(payload(), str(i)) for i in range(11)]
                start = threading.Barrier(2, timeout=3)

                def contend(index):
                    start.wait()
                    try:
                        return service.submit(payload(), str(index))
                    except HTTPError as exc:
                        require(exc.status == 503, str(exc))
                        return None

                with ThreadPoolExecutor(max_workers=2) as pool:
                    jobs.extend(job for job in pool.map(contend, (11, 12)) if job)
                require(len(jobs) == 12 and service.health()["inflight_requests"] == 12, "oversubscribed")
                release.set()
                require(all(job.done.wait(5) and job.status == 200 for job in jobs), "incomplete forwarding")
            elif name in ("parallel", "unlimited"):
                def submit(index):
                    try:
                        return service.submit(payload(), str(index))
                    except HTTPError as exc:
                        require(exc.status == 503, str(exc))
                        return None
                with ThreadPoolExecutor(max_workers=12) as pool:
                    jobs = [job for job in pool.map(submit, range(12)) if job]
                row["accepted"] = len(jobs)
                require(len(jobs) == (limit or 12) and not service.health()["queued_request_ids"], "non-atomic admission")
                release.set()
                require(all(job.done.wait(4) and job.status == 200 for job in jobs), "failed admitted job")
                require(session.generate.call_count == len(jobs), "unexpected native calls")
            elif name == "pool_total":
                first = service.submit(payload(), "one")
                require(entered.wait(3), "first replica missing")
                second = service.submit(payload(), "two")
                require(call(server, "extra", payload())[0] == 503, "pool limit exceeded")
                release.set()
                require(all(job.done.wait(4) and job.status == 200 for job in (first, second)), "pool result")
                require(session.generate.call_count == 2, "pool submission count")
            elif name in ("pre_submit", "invalid_body", "thread_failure"):
                if name == "thread_failure":
                    with mock.patch.object(threading.Thread, "start", side_effect=RuntimeError("unavailable")):
                        try:
                            service.submit(payload(), "A")
                        except HTTPError as exc:
                            require(exc.status == 503, "wrong start error")
                        else:
                            raise AssertionError("accepted failed relay")
                else:
                    data = payload("invalid") if name == "pre_submit" else dict(payload(), max_tokens=0)
                    require(call(server, "A", data)[0] == 400, "expected rejection")
                require(not session.generate.called and not service.health()["inflight_requests"], "claim leaked")
                release.set()
                require(call(server, "A", payload())[0] == 200, "no re-admission")
            else:
                first = service.submit(payload(), "A")
                require(entered.wait(3), "missing generation")
                if name in ("full_cancel", "timeout_hold"):
                    if name == "full_cancel":
                        require(call(server, "A", method="DELETE")[0] == 202, "cancel unavailable at limit")
                    require(cancelled.wait(3), "no cancel signal")
                    row["held"] = call(server, "probe", method="GET")[1]["inflight_requests"]
                    require(row["held"] == 1 and not first.done.is_set(), "early release")
                    require(call(server, "B", payload("B"))[0] == 503, "cancel returned a slot early")
                elif name == "duplicate_id":
                    require(call(server, "A", payload())[0] == 409, "duplicate ID not rejected")
                release.set()
                expected = {"full_cancel": 499, "timeout_hold": 504}.get(name, 200)
                require(first.done.wait(4) and first.status == expected, "wrong final status")
                require(session.generate.call_count == 1, "unexpected forwarding")
                if name == "reuse":
                    release.clear()
                    second = service.submit(payload("B"), "A")
                    require(first.internal_uuid != second.internal_uuid, "UUID reused")
                    require(not service.cancel("A", expected_job=first), "stale cancel")
                    with service._condition:
                        service._finish(first, 503, {})
                    require(service.health()["inflight_requests"] == 1 and first.status == 200, "stale completion")
                    release.set()
                    require(second.done.wait(4) and second.status == 200, "wrong reused result")
            require(service.health()["inflight_requests"] == 0, "slot leaked")
            row["submitted"] = session.generate.call_count
        finally:
            release.set()


def fixture(directory, name, row):
    if name.startswith("cli_"):
        value = dict(cli_default=None, cli_positive=2, cli_zero=0, cli_negative=-1, cli_boolean=True)[name]
        command = ["fixture", "--tp_backend", "process", "--tp", "1"]
        if value is not None and type(value) is int:
            command += ["--tp-max-inflight-requests", str(value)]
        args = make_normal_parser("check").parse_args(command)
        if name == "cli_boolean":
            args.tp_max_inflight_requests = True
        require(args.tp_max_inflight_requests == value, "parser changed limit")
        try:
            validate_options(args)
        except ValueError as error:
            if name in ("cli_default", "cli_positive") or "tp-max-inflight-requests" not in str(error):
                raise
        else:
            require(name in ("cli_default", "cli_positive"), "invalid limit accepted")
        return
    config = dict(model_type="qwen3_5", text_config=dict(model_type="qwen3_5_text", vocab_size=16, eos_token_id=15))
    (directory / "config.json").write_text(json.dumps(config))
    (concurrent if name.startswith("mux_") else controlled)(directory, name, row)


if __name__ == "__main__":
    if "--fixtures-only" not in sys.argv:
        sys.exit("仅允许本机 HTTP 协议模拟")
    sys.exit(run_suite("HTTP 入口限流与并发转发", CASES, (), (), fixture, None))

#!/usr/bin/env python3
"""正式 HTTP 入口的单次提交定位。仅模拟分词器和执行端，回环套接字传递 HTTP。"""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import http.client
import json
import socket
import sys
import threading
from unittest import mock
import uuid

from run_http_admission import call, payload, require, serving
from run_qwen35_batch import run_suite
from weaveinfer.qwen3_process_session import GenerationCancelled

CASES = ("receipt_json", "receipt_sse", "receipt_auto", "queued", "legacy_active", "legacy_finished",
         "legacy_reused", "old_uuid", "expired_uuid", "expired_legacy", "unknown_uuid", "wrong_id",
         "missing", "duplicate_key", "empty_key", "client_key", "bad_opt_in", "concurrent", "exact_reused",
         "disconnect_json", "disconnect_sse", "stale_callback", "index_failure", "cancel_finished", "retained_collision",
         "legacy_reused_finished", "index_write_failure")


@contextmanager
def submit(server, name, stream):
    """/** 直接读取同一连接的中间回执和最终响应，避免 HTTP 库吞掉 1xx 回执。 */"""
    body = json.dumps(payload(stream=stream)).encode()
    header = (f"X-Request-ID: {name}\r\n" if name else "")
    with socket.create_connection(server.server_address, timeout=5) as sock, sock.makefile("rb") as reader:
        sock.sendall(("POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\n"
                      f"{header}Content-Length: {len(body)}\r\nX-Request-Receipt: 1\r\n\r\n").encode() + body)
        require(reader.readline().split()[:2] == [b"HTTP/1.1", b"102"], "missing interim receipt")
        headers = http.client.parse_headers(reader)
        key = headers["X-Submission-ID"]
        require(uuid.UUID(hex=key).version == 4 and headers["X-Request-ID"], "bad receipt")
        if name:
            require(headers["X-Request-ID"] == name, "wrong external ID")
        yield headers["X-Request-ID"], key, reader


def check_final(reader, name, key, expected, stream, row):
    """/** 核对正式结束状态、响应身份和输出，拒绝未完成或被串用的响应。 */"""
    status = int(reader.readline().split()[1])
    headers = http.client.parse_headers(reader)
    data = reader.read().decode()
    row.update(final_http=status, final_body=data)
    require(status == expected and headers["X-Submission-ID"] == key and headers["X-Request-ID"] == name,
            "invalid final response")
    if status == 499:
        require(json.loads(data)["error"]["message"] == "request cancelled", "wrong cancellation")
    elif stream:
        items = [s[6:] for s in data.splitlines() if s.startswith("data: ")]
        require(items[-1] == "[DONE]" and "".join(json.loads(i)["choices"][0]["delta"].get("content", "")
                for i in items[:-1]) == "2", "bad stream")
    else:
        require(json.loads(data)["choices"][0]["message"]["content"] == "2", "bad generation")


def exercise_target(service, server, delete, job, old, key, name, row):
    """/** 在原生请求未结束时调用正式取消接口，检查目标身份、重复信号和取消受理返回值。 */"""
    cancel = name in ("legacy_active", "cancel_finished", "exact_reused", "concurrent")
    if name in ("legacy_reused", "expired_legacy"):
        status, error = delete()
        require(status == 409 and "X-Submission-ID" in error["error"]["message"], "ambiguous key accepted")
    elif name in ("old_uuid", "expired_uuid"):
        require(delete(key=old.internal_uuid)[0] == (404 if name == "expired_uuid" else 200),
                "wrong old submission response")
        require(old.status == 200 and not old.cancel.is_set(), "rewrote previous result")
    elif name == "stale_callback":
        require(not service.cancel("A", expected_job=old), "cancelled wrong object")
    elif name == "index_failure":
        service._history._index.close()
        require(delete()[0] == 503, "guessed identity after failed lookup")
    elif name == "duplicate_key":
        conn = http.client.HTTPConnection(*server.server_address, timeout=3)
        try:
            conn.putrequest("DELETE", "/v1/requests/A")
            for value in (key, "bad"):
                conn.putheader("X-Submission-ID", value)
            conn.endheaders()
            require(conn.getresponse().status == 400, "duplicate keys accepted")
        finally:
            conn.close()
    elif name == "wrong_id":
        require(delete("B", key)[0] == 404, "ignored external ID")
    elif name in ("unknown_uuid", "empty_key"):
        require(delete(key="" if name == "empty_key" else "a" * 32)[0] == 404, "fell back to bare ID")
    elif cancel:
        with mock.patch.object(job.native_cancel, "set", wraps=job.native_cancel.set) as signal:
            with ThreadPoolExecutor(4) as pool:
                keys = [None] if name == "legacy_active" else [key] * (4 if name == "concurrent" else 1)
                replies = list(pool.map(lambda k: delete(key=k), keys))
            row["replies"] = replies
            require(all(r == (202, dict(id="A", cancellation_requested=True)) for r in replies),
                    "cancel was not accepted")
            require(signal.call_count == 1 and not job.done.is_set(), "wrong number of signals or early finish")
    require(job.cancel.is_set() == cancel, "unrelated submission affected")
    return cancel


def fixture(directory, name, row):
    """/** 暂停模拟的资源归还，以区分取消受理、请求结束及被其他提交复用。 */"""
    config = dict(model_type="qwen3_5", text_config=dict(model_type="qwen3_5_text", vocab_size=16, eos_token_id=15))
    (directory / "config.json").write_text(json.dumps(config))
    ready = dict(token_events=True, cancellation="request_id_datagram", workers=[], session_multiplex=int(name != "queued"))
    session = mock.Mock(spec=["ready", "generate", "close", "state", "timeout", "concurrency"],
                        ready=ready, state="ready", timeout=8, concurrency=1)
    session.close.side_effect = lambda: setattr(session, "state", "closed")
    entered, release = threading.Event(), threading.Event()
    invocations = []

    def generate(request, *, cancel_event, on_token, _uuid=None):
        invocations.append(_uuid)
        entered.set()
        require(release.wait(5), "missing simulated release")
        if cancel_event.is_set():
            raise GenerationCancelled(dict(id=1, error="cancelled"))
        if on_token:
            on_token(2)
        return dict(id=1, token_ids=[2], finish_reason="length")

    session.generate.side_effect = generate
    with serving(directory, session, 3) as (service, server):
        def delete(target="A", key=None):
            return call(server, target, method="DELETE", headers={} if key is None else {"X-Submission-ID": key})

        if name in ("bad_opt_in", "client_key", "missing"):
            if name == "missing":
                require(delete()[0] == 404, "cancelled nonexistent job")
            else:
                header = {"X-Request-Receipt": "yes"} if name == "bad_opt_in" else {"X-Submission-ID": "a" * 32}
                require(call(server, "A", payload(), headers=header)[0] == 400, "accepted invalid header")
            require(not invocations, "invalid request submitted")
            return

        try:
            if name in ("retained_collision", "legacy_reused_finished", "index_write_failure"):
                release.set()
                if name == "index_write_failure":
                    service._history._index.close()
                first = service.submit(payload(), "A")
                require(first.done.wait(2) and first.status == 200, "failed first generation")
                if name == "retained_collision":
                    with mock.patch.object(uuid, "uuid4", return_value=uuid.UUID(hex=first.internal_uuid)):
                        require(call(server, "A", payload())[0] == 503, "colliding UUID accepted")
                    require(len(invocations) == 1, "collision reached execution")
                elif name == "legacy_reused_finished":
                    require(call(server, "A", payload())[0] == 200, "ID not reusable")
                    require(delete()[0] == 409, "multiple retired records ambiguous")
                else:
                    require(delete()[0] == 503 and delete(key=first.internal_uuid)[0] == 200,
                            "failed index compromised exact lookup")
                return
            if name == "queued":
                blocker = service.submit(payload(), "blocker")
                require(entered.wait(2), "first request not running")
                with submit(server, "A", False) as (_, key, reader):
                    require(service.health()["queued_request_ids"] == ["A"], "not queued")
                    require(delete(key=key)[0] == 202, "queue cancellation failed")
                    check_final(reader, "A", key, 499, False, row)
                    require(delete(key=key)[0] == 200, "missing queue cleanup")
                release.set()
                require(blocker.done.wait(2) and blocker.status == 200 and len(invocations) == 1, "queue leaked")
                return

            old = None
            if name in ("legacy_reused", "old_uuid", "expired_uuid", "expired_legacy", "exact_reused", "stale_callback"):
                release.set()
                service._history._capacity = 1
                old = service.submit(payload(), "A")
                require(old.done.wait(2) and old.status == 200, "first generation failed")
                if name.startswith("expired"):
                    require(call(server, "other", payload())[0] == 200, "eviction failed")
                entered.clear()
                release.clear()

            stream = name.endswith("_sse")
            with submit(server, None if name == "receipt_auto" else "A", stream) as (target, key, reader):
                require(entered.wait(2) and invocations[-1] == key, "wrong native UUID")
                job = service._jobs[target]
                row.update(submission=key, external_id=target)
                if name.startswith("disconnect"):
                    reader.close()
                    # 离开上下文时关闭套接字，随后才等待断连回调。
                else:
                    cancel = exercise_target(service, server, delete, job, old, key, name, row)
                    release.set()
                    check_final(reader, target, key, 499 if cancel else 200, stream, row)
                    if name in ("legacy_finished", "cancel_finished"):
                        status, reply = delete(key=None if name == "legacy_finished" else key)
                        require(status == 200 and reply["status"] == "finished", "missing final record")
                        require(job.status == (499 if cancel else 200), "late cancel changed final status")
                    return

            require(job.native_cancel.wait(2), "disconnect not delivered")
            release.set()
            require(job.done.wait(2) and job.status == 499 and job.cancel_reason == "client disconnected",
                    "disconnect did not finish")
        finally:
            release.set()


if __name__ == "__main__":
    if "--fixtures-only" not in sys.argv:
        sys.exit("仅允许本机回环与模拟执行端")
    sys.exit(run_suite("HTTP 按单次提交取消", CASES, (), (), fixture, None))

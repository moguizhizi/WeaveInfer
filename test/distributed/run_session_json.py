#!/usr/bin/env python3
"""常驻连接的真实 Python 收发线程和单次文件入口，C++ 主机侧单独检查原始字节。"""
import json
from pathlib import Path
import socket
import struct
import sys
import time
from unittest.mock import patch

from run_qwen35_batch import run_suite
from run_session_io import fixture as concurrent_fixture, probe as probe_session
from weaveinfer import tp_session_io
from weaveinfer.qwen3_process_chat import parse_report
from weaveinfer.qwen3_process_session import Qwen3ProcessSession
from weaveinfer.tp_session_io import SessionResponses

BAD = dict(id=r'"id":1,"id":2', alias=r'"id":1,"\u0069d":2', uuid=r'"uuid":"C","uuid":"B"',
           event=r'"event":"result","event":"token"', token=r'"token_id":9,"token_id":3',
           nested=r'"load":{"a":1,"a":2}', array=r'"steps":[{"n":1,"\u006e":2}]',
           overflow=r'"load":1e999', nan=r'"load":NaN', infinity=r'"load":-Infinity',
           surrogate=r'"text":"\ud800"', badkey=r'"\udc00":true')
MUX = (*BAD, "utf8", "utf16", "valid", "oversize", "nonfinite")
SYNC = ("valid", "alias", "nested", "surrogate", "utf8", "utf16", "overflow")
FILE = ("valid", "alias", "array", "overflow", "nan")
FIXTURES = tuple("mux_" + name for name in MUX) + tuple("sync_" + name for name in SYNC)
FIXTURES += tuple("file_" + name for name in FILE)
FIXTURES += ("deadline_ready", "deadline_missing", "deadline_boundary", "deadline_late")
FIXTURES += ("mux_large_sampling", "mux_bool_echo")
HOST = tuple("session_json_" + name for name in (
    "valid", "precision", "id", "alias", "op", "uuid", "cancel", "child", "array", "surrogate", "badkey", "utf8", "overflow"))
HOST += ("session_token_identity", "session_load_identity")
SAMPLING = dict(temperature=1e-15, top_p=1 / 3, repeat_penalty=1.0000000000000002,
                seed=4294967295, token_ids=[12, 34])


def probe(args, directory, row, *, peer=False):
    """/** 复用原生收发验证，再以 Python 单次生成入口解析原始回执并逐项比对。 */"""
    probe_session(args, directory, row, peer=peer)
    if row["case"] in ("session_token_identity", "session_load_identity"):
        if row["result"].get("observed") != "unknown session event":
            raise AssertionError("missing session event rejection")
    if row["case"] == "session_json_precision":
        result = parse_report(row["result"]["response_json"])
        if result != dict(event="result", id=2, uuid="B", request=SAMPLING):
            raise AssertionError(f"changed sampling parameters: {result}")


def body(name):
    """/**
     * 构造第二个请求的原始字节，重复标识的最后一次出现均可匹配原请求。
     * @param name 正常或故障类别。
     * @return 未包含长度头的原始帧体。
     */"""
    values = dict(id="2", uuid='"B"', event='"token"', token_id="3")
    if name in BAD:
        values.pop("id" if name == "alias" else name, None)
    parts = [f'"{key}":{value}' for key, value in values.items()]
    parts.append(BAD.get(name, r'"items":[{"k":"中:\"\\:"},{"k":"\ud83d\ude80"}]'))
    raw = "{" + ",".join(parts) + "}"
    if name == "utf16":
        return raw.encode("utf-16-le")
    return raw.encode().replace("中".encode(), b"\xc0\x80") if name == "utf8" else raw.encode()


def expected_error(name):
    """/**
     * 核对原始解码错误，防止用超时、断连或业务层二次拒绝替代字段检查。
     * @param name 单一输入故障。
     * @return 应出现在异常中的诊断文本。
     */"""
    if name in ("overflow", "nan", "infinity"):
        return "invalid session JSON value"
    if name in ("surrogate", "badkey", "utf8"):
        return "utf-8"
    if name == "utf16":
        return "property name"
    return "duplicate session JSON key"


def packet(raw):
    """/** 为原始字节加上网络序长度头，便于保留歧义字段。 */"""
    return struct.pack("!I", len(raw)) + raw


def request(channel):
    """/** 从对端读取一个完整请求，核对实际发送的序号和正文。 */"""
    def exact(n):
        parts = bytearray()
        while len(parts) < n:
            piece = channel.recv(n - len(parts))
            if not piece:
                raise RuntimeError("truncated request")
            parts.extend(piece)
        return parts

    size = struct.unpack("!I", exact(4))[0]
    return json.loads(exact(size).decode("utf-8"))


def check_mux(name, raw, row):
    """/**
     * 同时保留 A、B 两个提交。非法帧必须在业务回调前使两个等待者失败。
     * @param name 故障名称，超长和非有限请求在本地发送前拒绝。
     * @param raw 发给 B 的原始 Token 事件。
     * @param row 保存实际交付记录与接收错误。
     */"""
    observed, errors = [], []
    row.update(events=observed, errors=errors)
    client, server = socket.socketpair()
    with client, server:
        server.settimeout(3)
        mux = SessionResponses(client, 3, observed.append)
        try:
            messages = [dict(op="generate", id=i, uuid=key, stream_tokens=True,
                             request=dict(token_ids=[i], max_new_tokens=1)) for i, key in ((1, "A"), (2, "B"))]
            if name == "valid":
                messages[1]["request"].update(SAMPLING)
            first = mux.submit(messages[0])
            if name in ("oversize", "nonfinite"):
                value = "X" * (1024 * 1024) if name == "oversize" else float("inf")
                try:
                    mux.submit(dict(messages[1], request=dict(test=value)))
                except ValueError as error:
                    row["local_rejection"] = str(error)
                else:
                    raise AssertionError("invalid outgoing message accepted")
            second = mux.submit(messages[1])
            if [request(server), request(server)] != messages:
                raise AssertionError("changed request")
            server.sendall(packet(raw))
            if name in ("valid", "oversize", "nonfinite"):
                for message in reversed(messages):
                    reply = dict(event="result", id=message["id"], uuid=message["uuid"], request=message["request"])
                    server.sendall(packet(json.dumps(reply).encode()))
                tokens = []
                a = mux.wait(first)
                b = mux.wait(second, on_event=tokens.append)
                if (a["uuid"], b["uuid"]) != ("A", "B") or observed != tokens + [b, a] or tokens != [json.loads(raw)]:
                    raise AssertionError("incorrect response association")
                if b["request"] != messages[1]["request"]:
                    raise AssertionError("changed sampling parameters")
            else:
                for ticket in (first, second):
                    try:
                        mux.wait(ticket)
                    except RuntimeError as error:
                        if "session receive failed" not in str(error) or expected_error(name) not in str(error):
                            raise
                        errors.append(str(error))
                    else:
                        raise AssertionError("ambiguous response reached a caller")
                if not mux.failed or observed or len(errors) != 2:
                    raise AssertionError("partial dispatch")
        finally:
            mux.stop()


def check_deadline(name, row):
    """/**
     * 用同一连接的第二条应答确认前一帧已分发，隔离回调耗时与真实收包时刻。
     * @param name 首个请求的最终应答按时、缺失、恰好到期或迟到。
     * @param row 保存交付顺序和超时证据。
     */"""
    client, server = socket.socketpair()
    with client, server, patch.object(tp_session_io, "time") as clock:
        clock.monotonic.return_value = 10
        server.settimeout(3)
        mux = SessionResponses(client, 3, lambda event: None)
        tokens = row["tokens"] = []
        first = dict(op="generate", id=1, uuid="A", stream_tokens=True)
        second = dict(op="generate", id=2, uuid="B")
        final = dict(event="result", id=1, uuid="A")
        peer = dict(event="result", id=2, uuid="B")

        def consume(event):
            tokens.append(event["token_id"])
            if len(tokens) > 1:
                return
            if name != "ready":
                clock.monotonic.return_value = 13 if name == "boundary" else 14
            other = mux.submit(second)
            if request(server) != second:
                raise AssertionError("wrong peer request")
            if name == "ready":
                server.sendall(tp_session_io.encode_session_frame(dict(event="token", id=1, uuid="A", token_id=8)))
            if name != "missing":
                server.sendall(tp_session_io.encode_session_frame(final))
            server.sendall(tp_session_io.encode_session_frame(peer))
            row["peer"] = mux.wait(other)
            clock.monotonic.return_value = 15

        try:
            ticket = mux.submit(first)
            if request(server) != first:
                raise AssertionError("wrong stream request")
            server.sendall(tp_session_io.encode_session_frame(dict(event="token", id=1, uuid="A", token_id=7)))
            try:
                result = mux.wait(ticket, on_event=consume)
            except TimeoutError as error:
                if name == "ready" or str(error) != "session response deadline exceeded" or tokens != [7]:
                    raise
                row["timeout"] = str(error)
            else:
                if name != "ready" or result != final or tokens != [7, 8]:
                    raise AssertionError("incorrect deadline or stream ordering")
            if row.get("peer") != peer or mux.failed:
                raise AssertionError("peer response lost")
        finally:
            mux.stop()


def fixture(directory, case, row):
    """/**
     * 检查常驻并发、同步接收及单次文件三种正式 Python 解码入口。
     * @param directory 独立用例目录，保存原始正文。
     * @param case 入口与输入组合。
     * @param row 保留异常证据。
     */"""
    if case in ("mux_large_sampling", "mux_bool_echo"):
        return concurrent_fixture(directory, case, row, broken=dict(mux_bool_echo="invalid session generated output"))
    kind, name = case.split("_", 1)
    if kind == "deadline":
        return check_deadline(name, row)
    raw = body(name)
    (directory / "frame.bin").write_bytes(raw)
    if kind == "mux":
        return check_mux(name, raw, row)
    try:
        if kind == "file":
            result = parse_report("startup log\n" + raw.decode())
        else:
            config = dict(model_type="qwen3_5", text_config=dict(model_type="qwen3_5_text", vocab_size=16))
            (directory / "config.json").write_text(json.dumps(config))
            session = Qwen3ProcessSession(Path(__file__), Path(__file__), directory, "0", directory / "logs", timeout=3)
            client, server = socket.socketpair()
            with client, server:
                session._socket = client
                server.sendall(packet(raw))
                result = session._read(time.monotonic() + 3)
    except (RuntimeError, ValueError) as error:
        if (name == "valid" or expected_error(name) not in str(error) or
                (kind == "sync" and "invalid session response" not in str(error))):
            raise
        row["observed_error"] = str(error)
        return
    if name != "valid" or json.loads(raw) != result:
        raise AssertionError("unexpected response")
    row["result"] = result


if __name__ == "__main__":
    sys.exit(run_suite("进程会话 JSON 消息与提交归属", FIXTURES, HOST, (), fixture, None, probe=probe))

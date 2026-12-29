#!/usr/bin/env python3
"""仅模拟 TP2 的进程消息。先返回一张卡的完整分片，另一卡按测试条件退出或回复。"""
import os
from pathlib import Path
import socket
import struct
import sys

from control_exit_worker import BYE, HELLO, INITIALIZE, READY, SHUTDOWN, frame, receive, wait_for

CREATE_ID, UNIQUE_ID, EXECUTE, REPLY, FAILURE = 2, 3, 45, 46, 49
PLAN = struct.Struct("<16sQIIIQI")


def accept(payload):
    """/** 仅识别两条指定的普通首步请求，拒绝其他输入或重放。 */"""
    if len(payload) != 8 + 2 * PLAN.size or struct.unpack_from("<II", payload) != (3, 2):
        raise ValueError("unexpected batch")
    for i, fields in enumerate(PLAN.iter_unpack(payload[8:]), 1):
        if fields != (bytes([i]) + bytes(15), 7, 0, 0, 1, 1, 0):
            raise ValueError("unexpected generation or position")


def reply(payload, rank, mode, session):
    """/** 一张卡只返回本地进度，采样结果仅由 Rank 0 返回。终止帧保留来源及原生错误码。 */"""
    if mode in ("nccl", "cuda"):
        code, scope, native = (14, 5, 3) if mode == "nccl" else (13, 4, 700)
        text = b"mock device failure"
        body = struct.pack("<4s7I", b"EFR1", rank, 3, code, scope, 2, native, len(text)) + text
        return frame(FAILURE, session, 3, body)
    if mode == "mixed":
        body = struct.pack("<4s4I", b"BSF1", rank, 2, 2, 8)
        for i in range(2):
            body += payload[8 + i * PLAN.size:8 + (i + 1) * PLAN.size] + struct.pack("<IQQQ", 1, 1, 1, 0)
        return frame(REPLY, session, 3, body)

    body = struct.pack("<I", 2)
    for i, (uuid, generation, _, _, _, step, _) in enumerate(PLAN.iter_unpack(payload[8:])):
        part = struct.pack("<I16sQQII", 3, uuid, generation, step, 8, 1)
        if not rank:
            part += struct.pack("<I", 5 + i)
        part += struct.pack("<QQQ", 1, 1, 0)
        if not rank:
            part += bytes(4)
        body += struct.pack("<I", len(part)) + part
    return frame(REPLY, session, 2 if mode == "stale" else 3, body)


def main():
    """/** 独立子进程只连接继承的模拟控制通道。放行前不产生故障，故障后绝不执行后续批次。 */"""
    args = dict(zip(sys.argv[1::2], sys.argv[2::2]))
    if args["--world-size"] != "2" or args["--control-only"] != "0":
        raise ValueError("expected TP2 fixture")
    root = Path(os.environ["WEAVEINFER_TEST_EXIT_DIR"])
    mode, target = os.environ["WEAVEINFER_TEST_EXIT_MODE"].split("_")
    session, rank = int(args["--session"]), int(args["--rank"])
    conn = socket.socket(fileno=int(args["--control-fd"]))
    conn.settimeout(12)
    hello = struct.pack("<6I", rank, rank, os.getpid(), 1, 0, 0) + bytes([rank + 1]) * 16 + b"fixture (no GPU)"
    conn.sendall(frame(HELLO, session, 0, hello))
    if not rank:
        if receive(conn) != (CREATE_ID, session, 1, b""):
            raise ValueError("missing group initialization")
        conn.sendall(frame(UNIQUE_ID, session, 1, b"mock"))
    if receive(conn) != (INITIALIZE, session, 2, b"mock"):
        raise ValueError("wrong group identity")
    conn.sendall(frame(READY, session, 2))

    kind, actual, seq, payload = receive(conn)
    if (kind, actual, seq) != (EXECUTE, session, 3):
        raise ValueError("wrong request identity")
    accept(payload)
    inject = rank == int(target)
    if inject:
        (root / "blocked").touch()
        wait_for((root / "release").exists)
    packet = reply(payload, rank, mode if inject else "ok", session)
    if inject and mode in ("exit", "short"):
        if mode == "short":
            conn.sendall(packet[:-1])
        os._exit(23)
    conn.sendall(packet)
    if not inject:
        (root / "sent").touch()
    diagnostic = mode in ("query", "split")
    if diagnostic and not inject:
        if receive(conn) != (EXECUTE, session, 4, struct.pack("<I", 5) + bytes(24)):
            raise ValueError("expected one worker query")
        snapshot = struct.pack("<I16sQQIIIQQQI", 5, bytes(16), 0, 0, 8, 0, 0, 2, 2, 128 + rank, 0)
        message = frame(REPLY, session, 4, snapshot)
        if mode == "split":
            # 分别在帧头、正文中间停下，等主机收到批次后才允许补齐。
            cut = 13 if rank else 51
            conn.sendall(message[:cut])
            (root / "partial_query").touch()
            wait_for((root / "finish_query").exists)
            message = message[cut:]
        conn.sendall(message)
    try:
        following = receive(conn)
    except (EOFError, ConnectionResetError):
        if mode == "ok" or diagnostic:
            raise
        return
    shutdown = 5 if diagnostic else 4
    if (mode != "ok" and not diagnostic) or following != (SHUTDOWN, session, shutdown, b""):
        (root / "unexpected_dispatch").touch()
        raise ValueError("unexpected dispatch after failure")
    conn.sendall(frame(BYE, session, shutdown))


if __name__ == "__main__":
    main()

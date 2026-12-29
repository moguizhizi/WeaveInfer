#!/usr/bin/env python3
"""仅模拟 TP2 的进程消息。先返回一张卡的完整分片，另一卡按测试条件退出或回复。"""
import os
from pathlib import Path
import select
import socket
import struct
import sys

from control_exit_worker import BYE, HEADER, HELLO, INITIALIZE, READY, SHUTDOWN, frame, receive, wait_for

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


def release_peer(conn, root, mode, slow, session, rank):
    """/** 仅在本卡所有操作均已答复后接收一次诊断，慢卡保留最终归还并核对关闭序号。 */"""
    key = bytes([3]) + bytes(15)
    preempt = mode == "preempt"
    paired = mode in ("overlap", "reserved", "pairretry")
    retry = mode in ("queryretry", "pairretry", "wrongretry")
    invalid = mode in ("badquery", "wrongretry")
    point = struct.pack("<4sIQ", b"REL1", 5, 2) if preempt else b""
    command = (struct.pack("<II16sQ", 3, 0, key, 7) + point if preempt else
               struct.pack("<I16sQI", 4, key, 7, 3))
    if mode in ("reserved", "tail", "pairretry"):
        command = struct.pack("<4sQ", b"RTY1", 3) + command
    if receive(conn) != (EXECUTE, session, 3, command):
        raise ValueError("wrong release request")
    if mode == "tail" and receive(conn) != (EXECUTE, session, 4, command):
        raise ValueError("expected one release retry")

    result = struct.pack("<I16sQQIIIQQQI", 3 if preempt else 4, key, 7, 0, 8, 0, 0, 0, 0, 0, 0) + point
    if slow:
        if not preempt:
            conn.sendall(frame(48, session, 3, command))
    else:
        conn.sendall(frame(REPLY, session, 3, result))

    seq = 4 + int(mode in ("tail", "reserved", "pairretry"))
    if paired:
        kind, actual, step, data = receive(conn)
        if (kind, actual, step) != (EXECUTE, session, seq):
            raise ValueError("wrong reserved batch sequence")
        accept(data)
        conn.sendall(frame(REPLY, session, seq, reply(data, rank, "ok", session)[HEADER.size:]))
        seq += 1

    if slow:
        (root / "blocked").touch()
        if invalid:
            if conn.recv(1):
                raise ValueError("unexpected dispatch to slow worker")
            return
        wait_for((root / "release").exists)
        conn.sendall(frame(REPLY, session, 3, result))
        if mode == "tail":
            conn.sendall(frame(REPLY, session, 4, result))
    else:
        (root / "sent").touch()
        query = struct.pack("<I16sQ", 5, key, 7) if mode == "miss" else struct.pack("<I", 5) + bytes(24)
        wire = struct.pack("<4sQ", b"RTY1", seq) + query if retry else query
        if receive(conn) != (EXECUTE, session, seq, wire):
            raise ValueError("wrong release query target or sequence")
        if retry and receive(conn) != (EXECUTE, session, seq + 1, wire):
            raise ValueError("wrong retry identity or target")
        if mode == "tail":
            conn.sendall(frame(REPLY, session, 4, result))
        snapshot = (query + struct.pack("<Q4sI", 0, b"QER1", 1) if mode == "miss" else
                    struct.pack("<I16sQQIIIQQQI", 5, bytes(16), 0, 0, 8, 0, 0, 2, 2, 128 + rank, 0))
        conn.sendall(frame(REPLY, session, 3 if invalid else seq + retry, snapshot))
        if retry and not invalid:
            conn.sendall(frame(REPLY, session, seq, snapshot))
        if invalid:
            if conn.recv(1):
                raise ValueError("query protocol violation not isolated")
            return

    seq += int(retry)
    if receive(conn) != (SHUTDOWN, session, seq + 1, b""):
        raise ValueError("lost diagnostic sequence")
    conn.sendall(frame(BYE, session, seq + 1))


def heartbeat_peer(conn, root, mode, slow, session, rank, payload):
    """/** 双卡快慢互换。各卡只接收一次探测，查询、批次与心跳分别核对序号。 */"""
    broken = mode in ("beatseq", "beatbody", "beatid")
    if slow:
        (root / "blocked").touch()
        if broken:
            if conn.recv(1):
                raise ValueError("heartbeat sent before computation")
            return
        wait_for((root / "release").exists)
        if select.select([conn], [], [], 0)[0]:
            raise ValueError("slow worker probed before reply")
    conn.sendall(reply(payload, rank, "ok", session))
    if not slow:
        (root / "sent").touch()

    def diagnostic(seq):
        """/** 只有快卡接受定向诊断，保留独立响应内容。 */"""
        query = struct.pack("<I16sQ", 5, bytes(16), 0)
        if receive(conn) != (EXECUTE, session, seq, query):
            raise ValueError("query out of order")
        conn.sendall(frame(REPLY, session, seq, query + struct.pack("<QIIIQQQI", 0, 8, 0, 0, 2, 2, 128 + rank, 0)))

    if not slow and mode == "beatbefore":
        diagnostic(4)
    seq = 5 if mode == "beatbefore" else 4
    if receive(conn) != (6, session, seq, b""):
        raise ValueError("wrong heartbeat")
    pong = frame(7, session ^ int(mode == "beatid"), seq - int(mode == "beatseq" or
                 (mode == "beatlate" and not slow)), b"x" if mode == "beatbody" else b"")
    if not slow and mode in ("beatsplit", "beatlate"):
        conn.sendall(pong[:13])
        (root / "fast_ping").touch()
        wait_for((root / "finish_pong").exists)
        conn.sendall(pong[13:])
    else:
        conn.sendall(pong)
        (root / ("slow_ping" if slow else "fast_ping")).touch()
    if broken or mode == "beatlate":
        if conn.recv(1):
            raise ValueError("continued after bad Pong")
        return
    if mode == "beatafter":
        seq += 1
        if not slow:
            diagnostic(seq)
    if receive(conn) != (SHUTDOWN, session, seq + 1, b""):
        raise ValueError("repeated heartbeat or wrong shutdown sequence")
    conn.sendall(frame(BYE, session, seq + 1))


def partial_begin(conn, root, mode, owner, session, rank):
    """/**
     * 模拟双卡分配结果不同的首次准入或抢占重入，拒绝卡始终禁止收到归还。
     * @param conn 本卡控制连接，首条业务指令序号为 3。
     * @param root 独立的证据目录，保留本卡实际收到的归还帧。
     * @param mode 每个异常模式仅损坏一个条件。
     * @param owner 本卡是否获得新槽位。
     * @param session 本次进程组会话。
     * @param rank 本卡的连接编号。
     */"""
    key = bytes([1]) + bytes(15)
    prefix = mode.startswith("rollx")
    generation = 2 if mode == "rollxresume" else 1
    begin = struct.pack("<I16sQIII", 2, key, 1, 3, 1, 1)
    if prefix:
        begin = struct.pack("<I16sQII129IQ4sII", 2, key, generation, 130, 129, *([1] * 129), 0, b"RST1", 128, 1)
    if receive(conn) != (EXECUTE, session, 3, begin):
        raise ValueError("unexpected initial request")
    if owner:
        pages = int(mode == "rollxclaim")
        reply_body = struct.pack("<I16sQQIIIQQQI", 2, key, generation, 0, 8, pages * 128, 0, pages,
                                 int(mode != "rollslot"), int(mode == "rollxbytes"), 0)
        if mode == "rollxdecline":
            reply_body += struct.pack("<4sI", b"DCL1", 128)
        elif prefix:
            reply_body += struct.pack("<4sI", b"SHR1", 0)
            if mode != "rollxmissing":
                reply_body += struct.pack("<4sII", b"KVR2", 9, 12)
        conn.sendall(frame(REPLY, session, 3, reply_body))
    else:
        busy = mode == "rollbusy"
        rejection = struct.pack("<4s5I16sQ", b"EFR1", rank ^ int(mode == "rollrank"), 2, 9 if busy else 10,
                                2, 1 if busy else 5, key, generation + int(mode == "rollkey"))
        if not busy:
            rejection += struct.pack("<3Q", 0, 0, int(mode == "rollusage"))
        conn.sendall(frame(50, session, 3, rejection + struct.pack("<I", 4) + b"test"))

    invalid = mode in ("rollslot", "rollbusy", "rollrank", "rollkey", "rollusage", "rollxclaim",
                       "rollxbytes", "rollxdecline", "rollxmissing")
    if owner and not invalid:
        end = struct.pack("<I16sQI", 4, key, generation, 6)
        if mode == "rollretry":
            end = struct.pack("<4sQ", b"RTY1", 4) + end
        for seq in range(4, 6 if mode == "rollretry" else 5):
            actual = receive(conn)
            (root / f"received_{rank}_{seq}.bin").write_bytes(frame(*actual))
            if actual != (EXECUTE, session, seq, end):
                raise ValueError("unexpected rollback")
        if mode == "rollpending":
            conn.sendall(frame(48, session, 4, end))
        ack = struct.pack("<I16sQQIIIQQQI", 4, key, generation, 0, 8 + int(mode == "rollvocab"), 0, 0,
                          int(mode == "rollresidual"), 0, 0, 0)
        if prefix and mode != "rollxabsent":
            ack += struct.pack("<4sII", b"KVR2", 9 - int(mode == "rollxready"), 12 - int(mode == "rollxsafe"))
        conn.sendall(frame(REPLY, session, 3 if mode == "rollstale" else 4, ack))
        if mode == "rollretry":
            conn.sendall(frame(REPLY, session, 5, ack))

    if invalid or mode in ("rollresidual", "rollvocab", "rollstale", "rollxabsent", "rollxready", "rollxsafe"):
        if conn.recv(1):
            (root / "unexpected_dispatch").touch()
            raise ValueError("sent traffic after invalid evidence")
        return

    ping = 6 if mode == "rollretry" else 5
    if receive(conn) != (6, session, ping, b""):
        raise ValueError("lost connection after rollback")
    conn.sendall(frame(7, session, ping))
    if receive(conn) != (SHUTDOWN, session, ping + 1, b""):
        raise ValueError("unexpected shutdown")
    conn.sendall(frame(BYE, session, ping + 1))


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
    if mode.startswith("roll"):
        return partial_begin(conn, root, mode, rank == int(target), session, rank)
    if mode in ("return", "preempt", "overlap", "reserved", "tail", "miss", "badquery",
                "queryretry", "pairretry", "wrongretry"):
        return release_peer(conn, root, mode, rank == int(target), session, rank)

    kind, actual, seq, payload = receive(conn)
    if (kind, actual, seq) != (EXECUTE, session, 3):
        raise ValueError("wrong request identity")
    accept(payload)
    inject = rank == int(target)
    if mode.startswith("beat"):
        return heartbeat_peer(conn, root, mode, inject, session, rank, payload)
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
    retry = mode in ("batchretry", "splitretry")
    diagnostic = mode in ("query", "split") or retry
    if diagnostic and not inject:
        query = struct.pack("<I", 5) + bytes(24)
        wire = struct.pack("<4sQ", b"RTY1", 4) + query if retry else query
        if receive(conn) != (EXECUTE, session, 4, wire):
            raise ValueError("expected one worker query")
        snapshot = struct.pack("<I16sQQIIIQQQI", 5, bytes(16), 0, 0, 8, 0, 0, 2, 2, 128 + rank, 0)
        message = frame(REPLY, session, 4, snapshot)
        if mode in ("split", "splitretry"):
            # 分别在帧头、正文中间停下，等主机收到批次后才允许补齐。
            cut = 13 if rank else 51
            conn.sendall(message[:cut])
            (root / "partial_query").touch()
            wait_for((root / "finish_query").exists)
            message = message[cut:]
        if retry:
            if receive(conn) != (EXECUTE, session, 5, wire):
                raise ValueError("query retry lost original operation")
            # 批次先结束时补完原帧，否则只返回补发应答。
            if mode == "splitretry":
                conn.sendall(message)
            message = frame(REPLY, session, 5, snapshot)
        conn.sendall(message)
    try:
        following = receive(conn)
    except (EOFError, ConnectionResetError):
        if mode == "ok" or diagnostic:
            raise
        return
    shutdown = 5 + retry if diagnostic else 4
    if (mode != "ok" and not diagnostic) or following != (SHUTDOWN, session, shutdown, b""):
        (root / "unexpected_dispatch").touch()
        raise ValueError("unexpected dispatch after failure")
    conn.sendall(frame(BYE, session, shutdown))


if __name__ == "__main__":
    main()

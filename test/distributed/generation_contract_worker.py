#!/usr/bin/env python3
"""仅模拟两个 Rank 的通信帧，供主机契约检查使用。没有模型权重，不执行 GPU 计算。"""
import os
import socket
import struct
import sys

from control_exit_worker import BYE, HELLO, INITIALIZE, PING, PONG, READY, SHUTDOWN, frame, receive

CREATE_ID, UNIQUE_ID = 2, 3
LOAD, LOADED, UNLOAD, UNLOADED = 13, 14, 17, 18
LOGITS, BEGIN, DECODE, END, ENDED, QUERY, STATE, CLEAR, CLEARED = range(22, 31)
CANCELLABLE, CANCEL, CANCELLED = 42, 43, 44


def state(active, prefix):
    """单卡请求与资源证据。仅被借用的活动请求或故意损坏的回执带占用。"""
    data = bytearray(192)
    if active:
        struct.pack_into("<III", data, 0, 1, 2, 4)
        struct.pack_into("<Q", data, 16, 64)
    struct.pack_into("<Q", data, 96, 1024)  # 通信工作区
    struct.pack_into("<I", data, 104, int(prefix))
    struct.pack_into("<I", data, 176, 1)  # 无快照的 v1 目录
    return data


def main():
    args = dict(zip(sys.argv[1::2], sys.argv[2::2]))
    case = os.environ["WEAVEINFER_TEST_GENERATION"]
    if args["--control-only"] != "0" or args["--world-size"] != "2":
        raise ValueError("generation fixture requires two protocol peers")
    rank = int(args["--rank"])
    session = int(args["--session"])
    prefix = args["--prefix-cache"] == "1"
    conn = socket.socket(fileno=int(args["--control-fd"]))
    conn.setblocking(True)
    hello = struct.pack("<IIIIII", rank, int(args["--device"]), os.getpid(), 1, 0, 0)
    conn.sendall(frame(HELLO, session, 0, hello + bytes([rank]) * 16 + b"protocol fixture (no GPU)"))
    loaded = active = False
    steps = 0

    while True:
        kind, incoming, sequence, payload = receive(conn)
        if incoming != session:
            raise ValueError("unexpected session")
        data = b""
        if kind == CREATE_ID and rank == 0:
            reply, data = UNIQUE_ID, b"fixture"
        elif kind == INITIALIZE and payload == b"fixture":
            reply = READY
        elif kind == PING:
            reply = PONG
        elif kind == LOAD and not loaded and struct.unpack_from("<Q", payload)[0] == 4096:
            loaded = True
            reply, data = LOADED, struct.pack("<IQQ", 1, 64, 0)
        elif kind in (BEGIN, CANCELLABLE) and loaded and not active:
            position, _, capacity, first, second = struct.unpack("<5I", payload)
            if (position, capacity, first, second) != (0, 4, 3, 1):
                raise ValueError("unexpected initial plan")
            active, steps, previous = True, 1, 0
            if kind == CANCELLABLE:
                if case != "generation_reload" or receive(conn) != (CANCEL, session, sequence, b""):
                    raise ValueError("missing correlated cancellation")
                conn.sendall(frame(CANCELLED, session, sequence))
                continue
            reply = LOGITS
        elif kind == DECODE and active and steps < 3:
            previous, _ = struct.unpack("<II", payload)
            steps += 1
            reply = LOGITS
        elif kind == END and active and not payload:
            active = False
            reply, data = ENDED, state(case == "generation_cleanup" and rank == 1, prefix)
        elif kind == QUERY and case == "generation_borrowed":
            # 只有借用入口可在生成前查询。普通路径若追加查询，直接判错。
            reply, data = STATE, state(active, prefix)
        elif kind == CLEAR and loaded and not active:
            reply, data = CLEARED, state(False, prefix)
        elif kind == UNLOAD and loaded and not active:
            loaded = False
            reply = UNLOADED
        elif kind == SHUTDOWN and not loaded:
            conn.sendall(frame(BYE, session, sequence))
            return
        else:
            raise ValueError(f"unexpected command {kind}, loaded={loaded}, active={active}")

        if reply == LOGITS:
            # 通过分数第零项回显实际收到的 Decode ID，验证协调器使用了上一步采样结果。
            scores = (previous, 2.0, 2.0, 1.0)
            data = struct.pack("<QQQff", rank * 2, 2, 4, *scores[rank * 2:rank * 2 + 2])
            if case == "generation_stale" and rank == 1 and steps == 2:
                sequence -= 1
        conn.sendall(frame(reply, session, sequence, data))


if __name__ == "__main__":
    main()

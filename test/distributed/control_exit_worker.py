#!/usr/bin/env python3
"""仅用于控制面故障测试的 worker；不加载 CUDA，不替代正式推理 worker。"""

import os
from pathlib import Path
import signal
import socket
import struct
import sys
import time


MAGIC = 0x46545031
VERSION = 7
HEADER = struct.Struct("<IIIIQQ")
HELLO, INITIALIZE, READY, PING, PONG, SHUTDOWN, BYE, ERROR = 1, 4, 5, 6, 7, 8, 9, 10
ERROR_TEXT = b"injected worker failure before exit"


def frame(kind, session, sequence, payload=b""):
    return HEADER.pack(MAGIC, VERSION, kind, len(payload), session, sequence) + payload


def receive(connection):
    def exact(size):
        result = bytearray()
        while len(result) < size:
            data = connection.recv(size - len(result))
            if not data:
                raise EOFError("coordinator disconnected")
            result.extend(data)
        return bytes(result)

    magic, version, kind, length, session, sequence = HEADER.unpack(exact(HEADER.size))
    if magic != MAGIC or version != VERSION or length > 1024 * 1024:
        raise ValueError("invalid test command")
    return kind, session, sequence, exact(length)


def wait_for(predicate):
    deadline = time.monotonic() + 10
    while not predicate():
        if time.monotonic() >= deadline:
            raise TimeoutError("test worker barrier timed out")
        time.sleep(0.005)


def process_exited(pid):
    """/** 仅确认已退出或已回收。读到空快照时等待下一次检查，权限错误仍须上报。 */"""
    try:
        # 协调器可能在打开 stat 后、读取前回收同伴。文件不存在和进程已消失均为正常退出证据。
        record = Path(f"/proc/{pid}/stat").read_bytes()
    except (FileNotFoundError, ProcessLookupError):
        return True
    if not record:
        return False
    _, delimiter, state = record.rpartition(b") ")
    if not delimiter or not state:
        raise ValueError("invalid process status")
    return state.startswith(b"Z")


def startup_fault(connection, root, mode, rank, session, sequence, hello):
    """/** Rank 0 保持半帧不退出，Rank 1 发送完整的故障证据后等候控制连接关闭。 */"""
    marker = root / f"{session}.partial"
    if rank == 0:
        packet = frame(READY if sequence else HELLO, session, sequence, b"" if sequence else hello)
        connection.sendall(packet[:12])
        marker.touch()
    else:
        wait_for(marker.exists)
        if mode.endswith("_error"):
            packet = frame(ERROR, session, sequence, b"injected startup failure")
        elif sequence:
            packet = frame(READY, session, sequence + int(mode.endswith("_sequence")),
                           b"unexpected" if mode.endswith("_payload") else b"")
        else:
            broken = bytearray(hello)
            for key, offset in (("rank", 0), ("device", 4), ("pid", 8), ("capability", 12)):
                if mode.endswith("_" + key):
                    broken[offset] ^= 1
            packet = frame(HELLO, session + int(mode.endswith("_session")), 0, broken)
            if mode.endswith("_size"):
                packet = frame(HELLO, session, 0, bytes(4097))[:HEADER.size]
        connection.sendall(packet)
    receive(connection)
    raise ValueError("coordinator advanced past the startup failure")


def main():
    args = dict(zip(sys.argv[1::2], sys.argv[2::2]))
    if args["--control-only"] != "1" or args["--world-size"] != "2":
        raise ValueError("exit fixture requires control-only TP=2")
    rank = int(args["--rank"])
    session = int(args["--session"])
    mode = os.environ["WEAVEINFER_TEST_EXIT_MODE"]
    root = Path(os.environ["WEAVEINFER_TEST_EXIT_DIR"])
    marker = root / f"{session}.waiting"
    own_pid = root / f"{session}.{rank}.pid"
    # 同伴以最终文件的存在为就绪条件，不能让它读到尚未写完的 PID。
    staging = own_pid.with_suffix(f".{os.getpid()}.tmp")
    staging.write_text(str(os.getpid()))
    staging.replace(own_pid)
    connection = socket.socket(fileno=int(args["--control-fd"]))
    connection.setblocking(True)

    if mode in ("startup_peer_exit", "startup_nonzero_exit", "startup_signal_exit"):
        if rank == 0:
            marker.touch()
            # 等待父进程关闭连接；不发送 Hello，令其阻塞在 rank 0。
            receive(connection)
        else:
            wait_for(marker.exists)
            if mode == "startup_nonzero_exit":
                os._exit(23)
            if mode == "startup_signal_exit":
                os.kill(os.getpid(), signal.SIGKILL)
        return

    hello = struct.pack("<IIIIII", rank, int(args["--device"]), os.getpid(), 0, 0, 0)
    hello += bytes(16) + b"control exit fixture"
    if mode.startswith("startup_hello_"):
        return startup_fault(connection, root, mode, rank, session, 0, hello)
    connection.sendall(frame(HELLO, session, 0, hello))
    ping_count = 0
    while True:
        kind, message_session, sequence, payload = receive(connection)
        if message_session != session or payload:
            raise ValueError("unexpected test command")
        if kind == INITIALIZE:
            if mode.startswith("startup_ready_"):
                return startup_fault(connection, root, mode, rank, session, sequence, hello)
            connection.sendall(frame(READY, session, sequence))
        elif kind == SHUTDOWN:
            if mode.startswith("shutdown_bad_"):
                if rank == 0:
                    connection.sendall(frame(BYE, session, sequence)[:12])
                    marker.touch()
                else:
                    wait_for(marker.exists)
                    if mode.endswith("_error"):
                        connection.sendall(frame(ERROR, session, sequence, b"injected shutdown failure"))
                    elif mode.endswith("_disconnect"):
                        return
                    else:
                        connection.sendall(frame(BYE, session + int(mode.endswith("_session")),
                                                 sequence + int(mode.endswith("_sequence")),
                                                 b"unexpected" if mode.endswith("_payload") else b""))
                continue
            if mode == "shutdown_nonzero" and rank == 1:
                connection.sendall(frame(BYE, session, sequence))
                os._exit(23)
            if mode == "shutdown_order" and rank == 0:
                peer = root / f"{session}.1.pid"
                wait_for(peer.exists)
                wait_for(lambda: process_exited(int(peer.read_text())))
            connection.sendall(frame(BYE, session, sequence))
            return
        elif kind == PING:
            ping_count += 1
            if mode in ("io_queue", "io_stop", "io_error"):
                if sequence != ping_count + 1:
                    raise ValueError("out-of-order control command")
                (root / f"ping.{ping_count}.{rank}").touch()
                if ping_count == 1 and rank == 0:
                    # 仅阻塞第一张卡，让第二张卡的响应先就绪。测试方完成排队检查后放行。
                    wait_for((root / "release").exists)
                    if mode == "io_error":
                        connection.sendall(frame(ERROR, session, sequence, b"queued worker failure"))
                        continue
                connection.sendall(frame(PONG, session, sequence))
            elif mode in ("heartbeat_healthy", "stop_heartbeat"):
                (root / f"heartbeat.{ping_count}.{rank}").touch()
                if mode == "heartbeat_healthy":
                    connection.sendall(frame(PONG, session, sequence))
                # stop_heartbeat 保持进程存活但不回复，用于关闭与心跳超时的竞态。
            elif mode.startswith("shutdown_"):
                connection.sendall(frame(PONG, session, sequence))
            elif mode == "current_error_exit" and rank == 0:
                connection.sendall(frame(ERROR, session, sequence, ERROR_TEXT))
                return
            elif mode == "reply_then_exit":
                if rank == 1:
                    peer = root / f"{session}.0.pid"
                    wait_for(peer.exists)
                    wait_for(lambda: process_exited(int(peer.read_text())))
                connection.sendall(frame(PONG, session, sequence))
                if rank == 0:
                    return
            elif rank == 0:
                if mode in ("partial_header_peer_exit", "out_of_order_error"):
                    connection.sendall(frame(PONG, session, sequence)[:8])
                elif mode == "partial_payload_peer_exit":
                    connection.sendall(frame(PONG, session, sequence, b"12345678")[:-4])
                marker.touch()
                # 不回复本次 Ping，继续读命令；失败清理时 EOF 会结束本进程。
            elif mode in ("stall", "current_error_exit"):
                connection.sendall(frame(PONG, session, sequence))
            else:
                wait_for(marker.exists)
                if mode == "out_of_order_error":
                    # 第一张卡永远只有半个头，第二张卡报告完整错误后保持存活。
                    connection.sendall(frame(ERROR, session, sequence, b"independent worker error"))
                    continue
                if mode == "nonzero_exit":
                    os._exit(23)
                if mode == "signal_exit":
                    os.kill(os.getpid(), signal.SIGKILL)
                if mode in ("buffered_error_exit", "partial_error_exit", "stale_error_exit"):
                    reply = frame(ERROR, session, sequence + (mode == "stale_error_exit"), ERROR_TEXT)
                    connection.sendall(reply[:-4] if mode == "partial_error_exit" else reply)
                return
        else:
            raise ValueError(f"unexpected test command kind={kind}")


if __name__ == "__main__":
    try:
        main()
    except (EOFError, BrokenPipeError, ConnectionResetError):
        pass

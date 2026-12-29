#!/usr/bin/env python3
"""普通 TP 在途归还与定向查询。分开检查 Python 对端和 C++ 通信线程。"""
import struct

from control_exit_worker import frame, receive, wait_for
from run_batch_peer import probe as batch_probe, verify_reply
from run_http_admission import require
from run_qwen35_batch import run_suite
from test_control_exit_worker import workers

CASES = tuple(f"{mode}_{rank}" for mode in ("return", "preempt", "overlap", "reserved", "tail", "miss", "badquery")
              for rank in (0, 1))


def fixture(directory, name, row):
    """/** 独立检查帧身份、双卡放行点与关闭序号，不调用原生进程组。 */"""
    mode, slow = name.split("_")
    slow = int(slow)
    fast = 1 - slow
    key = struct.pack("<QQQ", 3, 0, 7)
    point = struct.pack("<IIQ", 0x314C4552, 5, 2) if mode == "preempt" else b""
    command = (struct.pack("<II", 3, 0) + key + point if point else struct.pack("<I", 4) + key + struct.pack("<I", 3))
    if mode in ("tail", "reserved"):
        command = struct.pack("<IQ", 0x31595452, 3) + command
    returned = struct.pack("<I", 3 if point else 4) + key + struct.pack("<QI", 0, 8) + bytes(36) + point
    paired = mode in ("overlap", "reserved")
    batch_sequence = 5 if mode == "reserved" else 4
    query_sequence = {"reserved": 6, "overlap": 5, "tail": 5}.get(mode, 4)

    with workers(name, evidence=directory, batch=True) as (sockets, peers):
        row.update(target=fast, pids=[p.pid for p in peers], query_sequence=query_sequence)
        for rank, sock in enumerate(sockets):
            kind, session, seq, hello = receive(sock)
            require((kind, session, seq) == (1, 123, 0) and
                    struct.unpack_from("<3I", hello) == (rank, rank, peers[rank].pid), "wrong worker")
            if not rank:
                sock.sendall(frame(2, 123, 1))
                require(receive(sock) == (3, 123, 1, b"mock"), "bad identifier")
            sock.sendall(frame(4, 123, 2, b"mock"))
            require(receive(sock) == (5, 123, 2, b""), "not ready")
            sock.sendall(frame(45, 123, 3, command))
            if mode == "tail":
                sock.sendall(frame(45, 123, 4, command))
            if rank == fast:
                require(receive(sock) == (46, 123, 3, returned), "bad fast release")
            elif not point:
                require(receive(sock) == (48, 123, 3, command), "missing release progress")
            if paired:
                plans = struct.pack("<II", 3, 2) + b"".join(
                    struct.pack("<QQQIIIQI", i, 0, 7, 0, 0, 1, 1, 0) for i in (1, 2))
                sock.sendall(frame(45, 123, batch_sequence, plans))
                kind, session, step, data = receive(sock)
                require(step == batch_sequence, "wrong batch sequence")
                verify_reply((kind, session, step, data), rank, "ok", directory, sequence=batch_sequence)

        wait_for((directory / "blocked").exists)
        request = struct.pack("<I", 5) + (key if mode == "miss" else bytes(24))
        sockets[fast].sendall(frame(45, 123, query_sequence, request))
        if mode == "tail":
            require(receive(sockets[fast]) == (46, 123, 4, returned), "wrong retry tail")
        kind, session, step, body = receive(sockets[fast])
        (directory / "query.bin").write_bytes(body)
        expected = (request + struct.pack("<QII", 0, 0x31524551, 1) if mode == "miss" else
                    request + struct.pack("<QIIIQQQI", 0, 8, 0, 0, 2, 2, 128 + fast, 0))
        require((kind, session, step, body) == (46, 123, 3 if mode == "badquery" else query_sequence, expected),
                "wrong query evidence")
        if mode != "badquery":
            (directory / "release").mkdir()
            require(receive(sockets[slow]) == (46, 123, 3, returned), "missing final release")
            if mode == "tail":
                require(receive(sockets[slow]) == (46, 123, 4, returned), "missing slow tail")
        for rank, sock in enumerate(sockets):
            if mode == "badquery":
                sock.shutdown(1)
            else:
                sock.sendall(frame(8, 123, query_sequence + 1))
                require(receive(sock) == (9, 123, query_sequence + 1, b""), "wrong Bye")
            require(peers[rank].wait(timeout=3) == 0, "failed release peer")


def probe(args, directory, row, *, peer=False):
    """/** 仅主机模式调用已有进程组检查器，复用对端部署和退出码核对。 */"""
    batch_probe(args, directory, row, peer=peer, release=True)


if __name__ == "__main__":
    raise SystemExit(run_suite("归还期间定向查询", CASES, CASES, (), fixture, None, probe=probe))

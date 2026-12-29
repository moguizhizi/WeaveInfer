#!/usr/bin/env python3
"""普通 TP2 计算期间的全组心跳。Python 对端证据和已有 C++ 进程组检查器分别运行。"""
import struct

from control_exit_worker import frame, receive, wait_for
from run_batch_peer import probe as batch_probe, verify_reply
from run_http_admission import require
from run_qwen35_batch import run_suite
from test_control_exit_worker import workers

CASES = tuple(f"beat{mode}_{rank}" for mode in
              ("ping", "auto", "retry", "before", "after", "split", "late", "seq", "body", "id")
              for rank in (0, 1))


def fixture(directory, name, row):
    """/** 核对逐卡完整消息、快卡半帧和错误注入。仅在测试驱动中按序放行，无自动计时结论。 */"""
    mode, slow = name.split("_")
    slow = int(slow)
    fast = 1 - slow
    seq = 5 if mode == "beatbefore" else 4
    plans = struct.pack("<II", 3, 2) + b"".join(
        struct.pack("<QQQIIIQI", i, 0, 7, 0, 0, 1, 1, 0) for i in (1, 2))
    with workers(name, evidence=directory, batch=True) as (sockets, peers):
        row.update(fast=fast, pids=[p.pid for p in peers], ping_sequence=seq)
        for rank, sock in enumerate(sockets):
            kind, session, step, hello = receive(sock)
            require((kind, session, step) == (1, 123, 0) and
                    struct.unpack_from("<3I", hello) == (rank, rank, peers[rank].pid), "wrong identity")
            if not rank:
                sock.sendall(frame(2, 123, 1))
                require(receive(sock) == (3, 123, 1, b"mock"), "bad group id")
            sock.sendall(frame(4, 123, 2, b"mock"))
            require(receive(sock) == (5, 123, 2, b""), "not ready")
            sock.sendall(frame(45, 123, 3, plans))
        verify_reply(receive(sockets[fast]), fast, "ok", directory)
        wait_for((directory / "blocked").exists)

        def query(step):
            """/** 额外的单卡诊断不得影响另一张卡的心跳归属。 */"""
            command = struct.pack("<I16sQ", 5, bytes(16), 0)
            sockets[fast].sendall(frame(45, 123, step, command))
            response = command + struct.pack("<QIIIQQQI", 0, 8, 0, 0, 2, 2, 128 + fast, 0)
            require(receive(sockets[fast]) == (46, 123, step, response), "bad query")

        if mode == "beatbefore":
            query(4)
        sockets[fast].sendall(frame(6, 123, seq))
        wait_for((directory / "fast_ping").exists)
        broken = mode in ("beatseq", "beatid", "beatbody")
        split = mode in ("beatsplit", "beatlate")
        early = b""
        if split:
            with sockets[fast].makefile("rb") as stream:
                early = stream.read(13)
            require(early == frame(7, 123, seq)[:13], "wrong Pong header")
        else:
            got = receive(sockets[fast])
            require(got == (7, 122 if mode == "beatid" else 123, seq - int(mode == "beatseq"),
                            b"x" if mode == "beatbody" else b""), "wrong heartbeat evidence")
        if not broken:
            (directory / "release").mkdir()
            verify_reply(receive(sockets[slow]), slow, "ok", directory)
            sockets[slow].sendall(frame(6, 123, seq))
            require(receive(sockets[slow]) == (7, 123, seq, b""), "bad slow heartbeat")
            if split:
                (directory / "finish_pong").mkdir()
                with sockets[fast].makefile("rb") as stream:
                    packet = early + stream.read(19)
                (directory / "split.bin").write_bytes(packet)
                require(packet == frame(7, 123, seq - int(mode == "beatlate")), "bad Pong continuation")
            if mode == "beatafter":
                seq += 1
                query(seq)
        for rank, sock in enumerate(sockets):
            if broken or mode == "beatlate":
                sock.shutdown(1)
            else:
                sock.sendall(frame(8, 123, seq + 1))
                require(receive(sock) == (9, 123, seq + 1, b""), "wrong shutdown")
            require(peers[rank].wait(timeout=3) == 0, "worker failed")


def probe(args, directory, row, *, peer=False):
    """/** 只在主机模式运行已有进程组检查器，使用同一双卡对端。 */"""
    batch_probe(args, directory, row, peer=peer, release=True)


if __name__ == "__main__":
    raise SystemExit(run_suite("多卡批次与心跳交错", CASES, CASES, (), fixture, None, probe=probe))

#!/usr/bin/env python3
"""TP2 的一侧完整返回后，另一侧故障时的进程组隔离和未发送任务撤销。"""

import os
from pathlib import Path
import shutil
import struct

from control_exit_worker import HEADER, frame, receive, wait_for
from run_http_admission import require
from run_process_tp import run_case
from run_qwen35_batch import run_suite
from test_control_exit_worker import workers

CASES = tuple(f"{mode}_{rank}" for mode in ("ok", "exit", "short", "cuda", "nccl", "mixed", "stale", "query", "split")
              for rank in (0, 1))
# 正式协议的分类编号和首个原生码，-1 表示本用例预期不携带原生码。
DEVICE_ERRORS = {"device_cuda": (13, 700), "device_cuda_cleanup": (16, 700),
                 "device_nccl": (14, 3), "device_nccl_cleanup": (14, 3),
                 "device_plain": (13, -1), "device_cleanup": (16, 719), "device_load": (4, 700)}
# 主机检查器的实际通信确认次数和调用采样的行数。无设备上下文。
CHECKS = {"check_prefill": (1, 0), "check_prefill_error": (1, 0), "check_forward_error": (1, 0),
          "check_sample": (2, 2), "check_sample_error": (2, 2), "check_invalid": (2, 2),
          "check_invalid_error": (2, 2)}


def verify_reply(packet, rank, mode, directory, *, sequence=3):
    """/** 按接收侧布局核对会话、执行行、错误归属和应答边界。 */"""
    kind, session, seq, data = packet
    (directory / f"body{rank}.bin").write_bytes(data)
    require(session == 123 and seq == (2 if mode == "stale" else sequence), "wrong identity")
    if mode in ("nccl", "cuda"):
        expected = (14, 5, 3) if mode == "nccl" else (13, 4, 700)
        tag, sender, op, code, scope, flags, native, size = struct.unpack_from("<4s7I", data)
        require((kind, tag, sender, op, flags) == (49, b"EFR1", rank, 3, 2) and
                (code, scope, native) == expected and data[32:] == b"mock device failure" and
                len(data) == size + 32, "invalid terminal frame")
        return
    require(kind == 46, "wrong response kind")
    if mode == "mixed":
        require(struct.unpack_from("<4s4I", data) == (b"BSF1", rank, 2, 2, 8) and len(data) == 172,
                "bad failure header")
        for i, values in enumerate(struct.iter_unpack("<16sQIIIQIIQQQ", data[20:]), 1):
            require(values == (bytes([i]) + bytes(15), 7, 0, 0, 1, 1, 0, 1, 1, 1, 0), "bad failure evidence")
        return
    require(struct.unpack_from("<I", data)[0] == 2, "missing peer result")
    parser = struct.Struct("<I16sQQIIQQQ" if rank else "<I16sQQIIIQQQI")
    offset = 4
    for i in (1, 2):
        require(struct.unpack_from("<I", data, offset)[0] == parser.size, "bad row length")
        values = parser.unpack_from(data, offset + 4)
        expected = (1, 1, 0) if rank else (4 + i, 1, 1, 0, 0)
        require(values == (3, bytes([i]) + bytes(15), 7, 1, 8, 1, *expected), "invalid successful response")
        offset += 4 + parser.size
    require(offset == len(data), "unclaimed suffix")


def snapshot(sock, rank, directory, sequence=4):
    """/** 单独记录已返回卡的资源快照，不能把它交付为另一张卡的批次数据。 */"""
    kind, session, seq, payload = receive(sock)
    (directory / ("query.bin" if sequence == 4 else "query_retry.bin")).write_bytes(payload)
    require((kind, session, seq) == (46, 123, sequence) and
            struct.unpack("<I16sQQIIIQQQI", payload) == (5, bytes(16), 0, 0, 8, 0, 0, 2, 2, 128 + rank, 0),
            "wrong diagnostic result")


def fixture(directory, name, row):
    """/** 启动真实 Python 子进程，使用已有协议握手，只放行一张卡的完整回执。 */"""
    mode, target = name.split("_")
    target = int(target)
    payload = struct.pack("<II", 3, 2) + b"".join(
        struct.pack("<16sQIIIQI", bytes([i]) + bytes(15), 7, 0, 0, 1, 1, 0) for i in (1, 2))
    with workers(name, evidence=directory, batch=True) as (sockets, peers):
        row.update(target=target, pids=[p.pid for p in peers])
        for rank, sock in enumerate(sockets):
            kind, session, seq, hello = receive(sock)
            require((kind, session, seq) == (1, 123, 0) and
                    struct.unpack_from("<6I", hello) == (rank, rank, peers[rank].pid, 1, 0, 0),
                    "bad fixture identity")
            if not rank:
                sock.sendall(frame(2, 123, 1))
                require(receive(sock) == (3, 123, 1, b"mock"), "bad mock id")
            sock.sendall(frame(4, 123, 2, b"mock"))
            require(receive(sock) == (5, 123, 2, b""), "not ready")
            sock.sendall(frame(45, 123, 3, payload))
        verify_reply(receive(sockets[1 - target]), 1 - target, "ok", directory)
        wait_for((directory / "blocked").exists)
        require(peers[target].poll() is None, "fault before gate")
        retry = mode in ("batchretry", "splitretry")
        diagnostic = mode in ("query", "split") or retry
        fast = sockets[1 - target]
        if diagnostic:
            request = struct.pack("<I", 5) + bytes(24)
            if retry:
                request = struct.pack("<IQ", 0x31595452, 4) + request
            fast.sendall(frame(45, 123, 4, request))
            if mode in ("query", "batchretry"):
                if retry:
                    fast.sendall(frame(45, 123, 5, request))
                snapshot(fast, 1 - target, directory, 4 + retry)
            else:
                wait_for((directory / "partial_query").exists)

        (directory / "release").mkdir()
        if mode in ("exit", "short"):
            with sockets[target].makefile("rb") as partial:
                data = partial.read()
            (directory / "partial.bin").write_bytes(data)
            row["received_bytes"] = len(data)
            if mode == "short":
                source = 148 if target else 164
                require(HEADER.unpack_from(data) == (0x46545031, 7, 46, source, 123, 3) and
                        len(data) == HEADER.size + source - 1, "not a partial reply")
            else:
                require(not data, "unexpected reply")
            require(peers[target].wait(timeout=3) == 23, "unexpected exit")
        else:
            verify_reply(receive(sockets[target]), target, mode, directory)
        if mode in ("split", "splitretry"):
            (directory / "finish_query").mkdir()
            if retry:
                fast.sendall(frame(45, 123, 5, request))
            snapshot(fast, 1 - target, directory)
            if retry:
                snapshot(fast, 1 - target, directory, 5)
        shutdown = 5 + retry if diagnostic else 4
        for rank, sock in enumerate(sockets):
            if mode == "ok" or diagnostic:
                sock.sendall(frame(8, 123, shutdown))
                require(receive(sock) == (9, 123, shutdown, b""), "missing Bye")
            elif mode in ("exit", "short") and rank == target:
                continue
            else:
                sock.shutdown(1)
            require(peers[rank].wait(timeout=3) == 0, "peer did not exit")
        require(not (directory / "unexpected_dispatch").exists(), "unexpected batch")


def probe(args, directory, row, *, peer=False, release=False):
    """/** 使用现有 C++ 产物，只有两个协议对端由 Python 提供。 */"""
    name = row["case"]
    source = Path(__file__).resolve().parent
    if name in CASES or release:
        worker = directory / "worker"
        shutil.copyfile(source / "batch_peer_worker.py", worker)
        worker.chmod(0o700)
    env = dict(os.environ, WEAVEINFER_TEST_EXIT_MODE=name, WEAVEINFER_TEST_EXIT_DIR=str(directory),
               PYTHONPATH=str(source), PYTHONDONTWRITEBYTECODE="1")
    command = [str(args.build.resolve() / "weaveinfer_batch_peer_check"), str(directory), name]
    result = row["native"] = run_case(name, command, directory, 35, parse_json=False, environment=env)
    require(result["status"] == "PASS", result.get("reason", "native failed"))
    status, actual, first, second = (directory / f"{name}.stdout.log").read_text().split()
    if name in DEVICE_ERRORS:
        require(status == "CHECKED" and name == actual and (int(first), int(second)) == DEVICE_ERRORS[name],
                "wrong device failure origin")
        row.update(failure_code=int(first), native_code=None if second == "-1" else int(second))
        return
    if name in CHECKS:
        require(status == "CHECKED" and name == actual and (int(first), int(second)) == CHECKS[name],
                "wrong confirmation boundary")
        row.update(confirmations=int(first), samples=int(second))
        return
    require(status == "CHECKED" and name == actual and int(first) > 0 and int(second) > 0 and first != second,
            "missing peer identity")
    row.update(pids=[int(first), int(second)], reaped=True)


if __name__ == "__main__":
    raise SystemExit(run_suite("多卡部分成功与故障组隔离", CASES, CASES + tuple(CHECKS) + tuple(DEVICE_ERRORS),
                               (), fixture, None, probe=probe))

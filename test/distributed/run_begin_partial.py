#!/usr/bin/env python3
"""普通 TP 首次无前缀申请部分成功时的定向归还、失败隔离及同组复用。"""
import os
from pathlib import Path
import shutil
import struct

from control_exit_worker import frame, receive
from run_http_admission import require
from run_process_tp import run_case
from run_qwen35_batch import run_suite
from test_control_exit_worker import workers

RECOVER = ("rollok", "rollpending", "rollretry")
NO_RELEASE = ("rollbusy", "rollrank", "rollkey", "rollusage", "rollslot")
BAD_RELEASE = ("rollresidual", "rollstale", "rollvocab")
CASES = tuple(f"{mode}_{owner}" for mode in RECOVER + NO_RELEASE + BAD_RELEASE for owner in (0, 1))
PREFIX_REJECT = ("rollxclaim", "rollxdecline", "rollxmissing", "rollxbytes")
PREFIX_RELEASE = ("rollxready", "rollxsafe", "rollxabsent")
PREFIX_CASES = tuple(f"{mode}_{owner}" for mode in ("rollxok",) + PREFIX_REJECT + PREFIX_RELEASE for owner in (0, 1))
SCHEDULE = ("rollback_direct", "rollback_round", "rollback_cancel", "rollback_tie")
DEVICE = {"partial_tp2": (2, 0), "partial_tp4": (0, 2, 0, 2)}
PREFIX_DEVICE = {"prefix_tp2": (3, 0), "prefix_tp4": (0, 3, 0, 3)}
KEY = bytes([1]) + bytes(15)
RESULT = struct.Struct("<I16sQQIIIQQQI")


def fixture(directory, name, row):
    """/** 核对独立对端的初始化应答、定向归还范围和错误注入，保存原始回复。 */"""
    mode, target = name.split("_")
    owner = int(target)
    prefix = mode.startswith("rollx")
    expected_generation = 2 if mode == "rollxresume" else 1
    begin = struct.pack("<I16sQIII", 2, KEY, 1, 3, 1, 1)
    if prefix:
        begin = struct.pack("<I16sQII", 2, KEY, expected_generation, 130, 129) + struct.pack("<I", 1) * 129
        begin += bytes(8) + b"RST1" + struct.pack("<II", 128, 1)
    with workers(name, evidence=directory, batch=True) as (sockets, peers):
        row.update(pids=[p.pid for p in peers], owner=owner, release_sequences=[])
        for rank, sock in enumerate(sockets):
            kind, session, seq, body = receive(sock)
            require((kind, session, seq) == (1, 123, 0) and
                    struct.unpack_from("<6I", body) == (rank, rank, peers[rank].pid, 1, 0, 0), "wrong worker")
            if not rank:
                sock.sendall(frame(2, 123, 1))
                require(receive(sock) == (3, 123, 1, b"mock"), "missing handshake")
            sock.sendall(frame(4, 123, 2, b"mock"))
            require(receive(sock) == (5, 123, 2, b""), "worker not ready")
            sock.sendall(frame(45, 123, 3, begin))

        for rank, sock in enumerate(sockets):
            packet = receive(sock)
            (directory / f"begin{rank}.bin").write_bytes(frame(*packet))
            kind, session, seq, data = packet
            require((session, seq) == (123, 3), "wrong initial sequence")
            if rank == owner:
                claim = int(mode == "rollxclaim")
                require(kind == 46 and RESULT.unpack_from(data) ==
                        (2, KEY, expected_generation, 0, 8, 128 * claim, 0, claim, int(mode != "rollslot"),
                         int(mode == "rollxbytes"), 0), "invalid owner evidence")
                extra = b""
                if prefix:
                    extra = b"SHR1" + bytes(4) + b"KVR2" + struct.pack("<II", 9, 12)
                    if mode == "rollxmissing":
                        extra = extra[:8]
                    if mode == "rollxdecline":
                        extra = b"DCL1" + struct.pack("<I", 128)
                require(data[RESULT.size:] == extra, "wrong prefix evidence")
                continue
            tag, sender, op, code, scope, flags, uuid, generation = struct.unpack_from("<4s5I16sQ", data)
            busy = mode == "rollbusy"
            require((kind, tag, sender, op, scope, uuid, generation) ==
                    (50, b"EFR1", rank ^ int(mode == "rollrank"), 2, 2, KEY, expected_generation + int(mode == "rollkey")) and
                    (code, flags) == ((9, 1) if busy else (10, 5)), "invalid rejection")
            require(data[48:-8] == (b"" if busy else struct.pack("<3Q", 0, 0, int(mode == "rollusage"))) and
                    data[-8:] == struct.pack("<I", 4) + b"test", "wrong usage proof")

        if mode not in NO_RELEASE + PREFIX_REJECT:
            end = struct.pack("<I16sQI", 4, KEY, expected_generation, 6)
            if mode == "rollretry":
                end = struct.pack("<4sQ", b"RTY1", 4) + end
            row["release_sequences"] = [4, 5] if mode == "rollretry" else [4]
            for seq in row["release_sequences"]:
                sockets[owner].sendall(frame(45, 123, seq, end))
            if mode == "rollpending":
                require(receive(sockets[owner]) == (48, 123, 4, end), "wrong pending receipt")
            for seq in row["release_sequences"]:
                packet = receive(sockets[owner])
                (directory / f"release{seq}.bin").write_bytes(frame(*packet))
                require(packet[:3] == (46, 123, seq - int(mode == "rollstale")) and
                        RESULT.unpack_from(packet[3]) == (4, KEY, expected_generation, 0, 8 + int(mode == "rollvocab"), 0, 0,
                                                     int(mode == "rollresidual"), 0, 0, 0), "wrong release receipt")
                extra = b""
                if prefix and mode != "rollxabsent":
                    extra = b"KVR2" + struct.pack("<II", 8 if mode == "rollxready" else 9,
                                                   11 if mode == "rollxsafe" else 12)
                require(packet[3][RESULT.size:] == extra, "wrong returned capacity")

        ping = 6 if mode == "rollretry" else 5
        for rank, sock in enumerate(sockets):
            if mode in RECOVER + ("rollxok", "rollxresume"):
                sock.sendall(frame(6, 123, ping))
                require(receive(sock) == (7, 123, ping, b""), "lost heartbeat")
                sock.sendall(frame(8, 123, ping + 1))
                require(receive(sock) == (9, 123, ping + 1, b""), "lost shutdown")
            else:
                sock.shutdown(1)
            require(peers[rank].wait(timeout=3) == 0, "peer failure")
        check_scope(directory, mode, owner)


def check_scope(directory, mode, owner):
    """/** 只允许成功卡收到本次错误归还，预检或混合身份异常时不得发送。 */"""
    actual = {p.name for p in directory.glob("received_*.bin")}
    expected = set() if mode in NO_RELEASE + PREFIX_REJECT else {f"received_{owner}_4.bin"}
    if mode == "rollretry":
        expected.add(f"received_{owner}_5.bin")
    require(actual == expected and not (directory / "unexpected_dispatch").exists(), "wrong rollback scope")


def probe(args, directory, row, *, peer=False):
    """/** 主机以已有 C++ 协调器驱动模拟进程，设备路径由正式 Worker 在指定卡对应申请时注入失败。 */"""
    name = row["case"]
    build = args.build.resolve()
    command = [str(build / "weaveinfer_begin_rejection_check")]
    devices = PREFIX_DEVICE if name in PREFIX_DEVICE else DEVICE
    if name in SCHEDULE or name.startswith("vote_"):
        command.append(name)
        settings = {}
    elif name in devices:
        ranks = len(devices[name])
        mode = "prefix" if name in PREFIX_DEVICE else "partial"
        command.extend([mode, str(build / "weaveinfer_tp_worker"), str(args.model.resolve()), str(ranks)])
        settings = dict(WEAVEINFER_QWEN35_INDEX_TRACE_DIR=str(directory.resolve()),
                        WEAVEINFER_QWEN35_TEST_DESCRIPTOR=",".join(map(str, devices[name])),
                        WEAVEINFER_PREFIX_CACHE="1" if name in PREFIX_DEVICE else "0", WEAVEINFER_CUDA_GRAPH="0", WEAVEINFER_SKIP_WARMUP="0")
        row.update(world=ranks, backend=f"process/TP{ranks}", settings=settings)
    else:
        source = Path(__file__).resolve().parent
        worker = directory.resolve() / "worker"
        shutil.copyfile(source / "batch_peer_worker.py", worker)
        worker.chmod(0o700)
        settings = dict(WEAVEINFER_TEST_EXIT_MODE=name, WEAVEINFER_TEST_EXIT_DIR=str(directory.resolve()),
                        PYTHONPATH=str(source), PYTHONDONTWRITEBYTECODE="1")
        command.extend([name, str(worker)])

    native = row["native"] = run_case(name, command, directory, 600 if name in devices else 35,
                                      parse_json=False, environment=dict(os.environ, **settings))
    output = (directory / f"{name}.stdout.log").read_text()
    require(native["status"] == "PASS", f"native failure {output!r}")
    if name in SCHEDULE:
        require(output.strip() == "PRESERVED 1 3", "changed adjacent request")
    elif name.startswith("vote_"):
        require(output.strip() == f"CHECKED {name}", "missing vote evidence")
    elif name not in devices:
        mode, target = name.split("_")
        verdict = "RECOVERED" if mode in RECOVER + ("rollxok", "rollxresume") else "ISOLATED"
        require(output.strip() == f"{verdict} {name}", "unexpected group disposition")
        check_scope(directory, mode, int(target))
    return name, output


def verify_device(directory, name, output, row):
    """/** 所有卡完成新请求复用，旧请求进度、PID 和后续 Token 已由检查器校验。 */"""
    reuse, summary = output.splitlines()
    state, world, first, second, vocab = summary.split()
    row.update(tokens=[int(first), int(second)], vocab=int(vocab))
    require(reuse == f"REUSED {row['world']}" and state == "RESUMED" and int(world) == row["world"] and
            all(0 <= token < row["vocab"] for token in row["tokens"]), "invalid resumed output")


if __name__ == "__main__":
    raise SystemExit(run_suite("TP 首次申请部分成功的定向回滚", CASES, CASES + SCHEDULE, tuple(DEVICE),
                               fixture, verify_device, probe=probe, device_backend="process/TP2-TP4"))

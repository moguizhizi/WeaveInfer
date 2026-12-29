#!/usr/bin/env python3
"""验证进程组控制连接的交接、停止和故障清理。仅检查控制协议，不使用 GPU。"""

from contextlib import ExitStack
import os
from pathlib import Path
import select
import socket
import struct
import subprocess
import sys

import control_exit_worker as wire
from run_process_tp import run_case
from run_qwen35_batch import run_suite

FIXTURES = ("io_queue", "io_stop", "io_error")
FRAMES = {
    "frame_wire": "wire", "frame_partial": "partial",
    "frame_startup_error": "startup", "frame_hello": "startup",
    "frame_length": "process TP payload exceeds limit",
    "frame_unload": "unexpected process TP unload payload",
    **{f"frame_{tag}": "unknown process TP frame kind" for tag in ("zero", "unknown", "send", "release")},
    **{f"frame_{tag}": "process TP protocol magic/version mismatch" for tag in ("magic", "version")},
    **{f"frame_{tag}": "process TP session/sequence mismatch" for tag in ("session", "sequence", "hello_sequence")},
}
HOST = (*FIXTURES, "io_concurrent", *FRAMES)
COMPLETED = dict(io_queue=2, io_stop=1, io_error=0, io_concurrent=32)


def fixture(directory, name, row):
    """/**
     * 单独核对两卡应答顺序、放行信号和故障注入，不能代替 C++ 进程组验证。
     * @param directory 仅本次用例使用的信号与日志目录。
     * @param name 模拟模式。
     * @param row 收集协议证据。
     */"""
    with ExitStack() as stack:
        clients, workers = [], []
        row["commands"] = []
        for rank in range(2):
            parent, child = socket.socketpair()
            clients.append(stack.enter_context(parent))
            parent.settimeout(5)
            command = [sys.executable, "-B", str(Path(wire.__file__).resolve()), "--control-only", "1",
                       "--control-fd", str(child.fileno()), "--rank", str(rank), "--world-size", "2",
                       "--session", "123", "--device", str(rank)]
            row["commands"].append(command)
            with child:
                worker = subprocess.Popen(
                    command, pass_fds=(child.fileno(),),
                    stdout=stack.enter_context((directory / f"rank{rank}.stdout.log").open("wb")),
                    stderr=stack.enter_context((directory / f"rank{rank}.stderr.log").open("wb")),
                    env=dict(os.environ, WEAVEINFER_TEST_EXIT_DIR=str(directory), WEAVEINFER_TEST_EXIT_MODE=name))
            workers.append(worker)
            stack.callback(worker.wait, timeout=5)
            stack.callback(worker.kill)

        for rank, client in enumerate(clients):
            kind, session, seq, payload = wire.receive(client)
            if (kind, session, seq, struct.unpack("<IIII", payload[:16])) != (wire.HELLO, 123, 0,
                                                                           (rank, rank, workers[rank].pid, 0)):
                raise AssertionError("worker identity mismatch")
            client.sendall(wire.frame(wire.INITIALIZE, 123, 1))
            if wire.receive(client) != (wire.READY, 123, 1, b""):
                raise AssertionError("missing worker ready reply")
            client.sendall(wire.frame(wire.PING, 123, 2))

        if wire.receive(clients[1]) != (wire.PONG, 123, 2, b""):
            raise AssertionError("peer did not progress")
        wire.wait_for((directory / "ping.1.0").exists)
        if select.select([clients[0]], [], [], 0)[0]:
            raise AssertionError("rank 0 replied before release")
        (directory / "release").mkdir()
        response = wire.receive(clients[0])
        expected = (wire.ERROR, 123, 2, b"queued worker failure") if name == "io_error" else (wire.PONG, 123, 2, b"")
        if response != expected:
            raise AssertionError(f"unexpected release reply {response!r}")
        row["first_rank0"] = response[0]
        for client in clients:
            if name == "io_error":
                client.close()
                continue
            if name == "io_queue":
                client.sendall(wire.frame(wire.PING, 123, 3))
                if wire.receive(client) != (wire.PONG, 123, 3, b""):
                    raise AssertionError("wrong second reply")
            seq = 4 if name == "io_queue" else 3
            client.sendall(wire.frame(wire.SHUTDOWN, 123, seq))
            if wire.receive(client) != (wire.BYE, 123, seq, b""):
                raise AssertionError("missing shutdown acknowledgement")
        row["exit_codes"] = [worker.wait(timeout=5) for worker in workers]
        if row["exit_codes"] != [0, 0]:
            raise AssertionError("control fixture failed")


def probe(args, directory, row, *, peer=False):
    """/**
     * 通过正式 C++ 进程组执行控制面用例，检查退出码与逐条提交结果。
     * @param args 已有检查器及 Worker 所在目录，不执行编译。
     * @param directory 独立的夹具和日志目录。
     * @param row 保存原始控制面报告。
     * @param peer 公共报告入口保留参数。
     */"""
    name = row["case"]
    worker = args.build.resolve() / "weaveinfer_tp_worker"
    if name in FIXTURES:
        worker = directory / "control_worker"
        worker.write_bytes(Path(wire.__file__).read_bytes())
        worker.chmod(0o700)
    command = [str(args.build.resolve() / "weaveinfer_tp_check"), "--worker", str(worker), "--devices", "0,1",
               "--control-only", "--case", name]
    result = run_case(name, command, directory, 30, environment=dict(
        os.environ, WEAVEINFER_TEST_EXIT_DIR=str(directory), WEAVEINFER_TEST_EXIT_MODE=name))
    row["result"] = result
    if name in FRAMES:
        if (result.get("status") != "PASS" or result.get("backend") != "process/control-only"
                or result.get("case") != name or result.get("frame") != FRAMES[name]):
            raise AssertionError(f"missing worker frame evidence: {result}")
        return
    if (result.get("status") != "PASS" or result.get("completed") != COMPLETED[name]
            or result.get("reaped") is not True or result.get("backend") != "process/control-only"):
        raise AssertionError(f"missing completion or cleanup evidence: {result}")
    if result.get("snapshot_during_ping" if name in FIXTURES else "restart") is not True:
        raise AssertionError("missing state observation")


if __name__ == "__main__":
    if any(arg == "--model" or arg.startswith("--model=") for arg in sys.argv[1:]):
        sys.exit("仅支持控制协议和主机检查，不接受模型")
    sys.exit(run_suite("Worker 控制连接交接与退出", FIXTURES, HOST, (), fixture, None, probe=probe))

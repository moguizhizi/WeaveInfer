#!/usr/bin/env python3
"""验证初始化身份与就绪回执。模拟、原生控制和专用设备故障分别运行。"""

import os
from pathlib import Path
import re
import shutil
import struct
from unittest.mock import patch

import control_exit_worker as wire
from run_http_admission import require
from run_process_tp import parse_report, run_case
from run_qwen35_batch import run_suite
from test_control_exit_worker import workers
from weaveinfer.util import make_normal_llm_model, make_normal_parser

IDENTITY = ("rank", "device", "pid", "capability")
FAULTS = {
    **{"startup_hello_" + key: "worker identity/CUDA capability mismatch" for key in IDENTITY},
    "startup_hello_error": "injected startup failure",
    "startup_hello_session": "session/sequence mismatch",
    "startup_hello_size": "payload exceeds limit",
    "startup_ready_error": "injected startup failure",
    "startup_ready_sequence": "session/sequence mismatch",
    "startup_ready_payload": "unexpected process TP response payload",
}
MEMBERS = ("valid", "stale_pid", "wrong_world", "wrong_gpu", "missing", "duplicate", "reordered")
HOST = (*FAULTS, "startup_peer_exit", "startup_nonzero_exit", "startup_signal_exit", "shutdown_order")


def verify_members(log, reported):
    """/** 按组内编号关联真实通信组及服务握手成员，接收顺序不参与判定。 */"""
    actual = {}
    for line in log.splitlines():
        if not line.startswith("[worker-comm]"):
            continue
        event = re.fullmatch(r"\[worker-comm\] ready rank=(\d+) world=(\d+) device=(\d+) pid=(\d+)", line)
        require(event, "malformed group event")
        rank, world, device, pid = map(int, event.groups())
        require(rank not in actual and world == len(reported) and rank < world and pid > 0, "invalid member")
        actual[rank] = device, pid
    require(len(actual) == len(reported) > 0 and len({x[1] for x in actual.values()}) == len(actual),
            "missing or duplicate group members")
    for rank, worker in enumerate(reported):
        require(rank == worker["rank"] and actual[rank] == (worker["device"], worker["pid"]), "wrong group owner")


def fixture(directory, name, row):
    """/** 合成成员只检验判定器，控制报错则实际启动两个无 CUDA 的模拟进程。 */"""
    if name in MEMBERS:
        reported = [dict(rank=i, device=1 - i, pid=50 + i) for i in range(2)]
        logs = ["[worker-comm] ready rank=0 world=2 device=1 pid=50",
                "[worker-comm] ready rank=1 world=2 device=0 pid=51"]
        if name == "missing":
            logs.pop()
        elif name == "duplicate":
            logs.append(logs[0])
        elif name == "reordered":
            logs.reverse()
        else:
            for key, source, replacement in (("stale_pid", "pid=51", "pid=49"), ("wrong_world", "world=2", "world=4"),
                                              ("wrong_gpu", "device=0", "device=2")):
                if name == key:
                    logs[1] = logs[1].replace(source, replacement)
        row.update(reported=reported, trace=logs)
        try:
            verify_members("\n".join(logs), reported)
        except AssertionError as error:
            if name in ("valid", "reordered"):
                raise
            row["rejection"] = str(error)
        else:
            require(name in ("valid", "reordered"), "malformed group accepted")
        return

    sequence = int(name.startswith("startup_ready"))
    with workers(name) as (sockets, peers):
        row["pids"] = [p.pid for p in peers]
        if sequence:
            for rank, sock in enumerate(sockets):
                kind, session, seq, data = wire.receive(sock)
                require((kind, session, seq) == (wire.HELLO, 123, 0) and
                        struct.unpack_from("<IIII", data) == (rank, rank, peers[rank].pid, 0), "bad hello")
                sock.sendall(wire.frame(wire.INITIALIZE, 123, sequence))
        with sockets[0].makefile("rb") as reader:
            partial = reader.read(12)
        row["partial"] = partial.hex()
        require(partial == wire.frame(wire.READY if sequence else wire.HELLO, 123, sequence)[:12], "wrong partial")
        if name.endswith("_size"):
            with sockets[1].makefile("rb") as reader:
                header = reader.read(wire.HEADER.size)
            row["header"] = header.hex()
            require(header == wire.frame(wire.HELLO, 123, 0, bytes(4097))[:wire.HEADER.size], "wrong oversized header")
        else:
            kind, session, seq, body = wire.receive(sockets[1])
            row["frame"] = [kind, session, seq, body.hex()]
            require(session == 123 + int(name.endswith("_session")) and seq == sequence + int(name.endswith("_sequence")),
                    "wrong injected session or sequence")
            if name.endswith("_error"):
                require(kind == wire.ERROR and body == b"injected startup failure", "wrong error")
            elif sequence:
                require(kind == wire.READY and body == (b"unexpected" if name.endswith("_payload") else b""), "bad ready")
            else:
                expected = [1, 1, peers[1].pid, 0]
                for index, key in enumerate(IDENTITY):
                    if name.endswith("_" + key):
                        expected[index] ^= 1
                require(kind == wire.HELLO and list(struct.unpack_from("<IIII", body)) == expected, "wrong identity")
        require(all(p.poll() is None for p in peers), "fixture exited instead of holding partial reply")


def probe(args, directory, row, *, peer=False):
    """/** 主机调用已构建的控制检查器。设备路径仅让专用子进程 Rank 2 无法绑定本卡。 */"""
    name = row["case"]
    build = args.build.resolve()
    if not args.model:
        worker = directory / "worker"
        shutil.copyfile(wire.__file__, worker)
        worker.chmod(0o700)
        result = run_case(name, [str(build / "weaveinfer_tp_check"), "--worker", str(worker),
                                "--devices", "0,1", "--control-only", "--case", "watch_" + name], directory, 45,
                          environment=dict(os.environ, WEAVEINFER_TEST_EXIT_MODE=name, WEAVEINFER_TEST_EXIT_DIR=str(directory)))
        row["native"] = result
        require(result["status"] == "PASS" and result.get("workers_reaped"), "control failed")
        if name in FAULTS:
            require(result["failure_phase"] == "startup" and result["fault_rank"] == 1 and
                    FAULTS[name] in result["observed_error"], "wrong failure phase, rank or cause")
        return

    wrapper = directory / "fail-bind-worker"
    shutil.copyfile(Path(__file__).with_name("delayed_weight_worker.py"), wrapper)
    wrapper.chmod(0o700)
    (directory / "native-worker").symlink_to(build / "weaveinfer_tp_worker")
    opts = make_normal_parser("process").parse_args([
        str(args.model.resolve()), "--tp-backend", "process", "--tp", "4", "--tp-output", str(directory / "logs"),
        "--tp-binary", str(build / "weaveinfer_tp_generate"), "--tp-worker", str(wrapper), "--tp-timeout", "180",
        "--max_batch", "1", "--max_batched_tokens", "128", "--prefix-cache", "false"])
    opts.command = "serve"
    with patch.dict(os.environ, USE_TORCH="0", WEAVEINFER_WEIGHT_OFFLOAD_TRACE="1", WEAVEINFER_SKIP_WARMUP="0",
                    WEAVEINFER_CUDA_GRAPH="0", WEAVEINFER_PREFIX_CACHE="0", WEAVEINFER_QWEN35_ENABLE_MTP="0"):
        try:
            with make_normal_llm_model(opts):
                raise AssertionError("faulty group reached ready")
        except RuntimeError as error:
            row["error"] = str(error)
    return ()


def audit(directory, row):
    """/** 只有目标卡绑定失败、组未就绪且退出证据完整才接受，其他启动异常不计通过。 */"""
    log, = (directory / "logs").glob("*/session/native.stderr.log")
    events = log.read_text(errors="replace")
    require("[weight-gate] release rank=2" in events and
            re.search(r"weaveinfer_tp_worker: rank=2 pid=\d+ sequence=0 phase=device_bind command=0: CUDA:", events),
            "missing rank 2 bind failure")
    require("[worker-comm]" not in events and "event=accepted" not in events and
            not (log.parent / "ready.json").exists(), "incomplete group was admitted")
    report = row["native"] = parse_report((log.parent / "native.stdout.log").read_text())
    require(report["status"] == "FAIL" and report["group_failed"] and report["shutdown_complete"] and
            report["group_error"].startswith("rank 2") and not report["steps"], "missing startup failure or cleanup")


if __name__ == "__main__":
    raise SystemExit(run_suite("通信组启动与成员核对", (*FAULTS, *MEMBERS), HOST, ("bind_failure",), fixture, audit,
                               probe=probe, world=4))

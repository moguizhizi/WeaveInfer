#!/usr/bin/env python3
"""分别验证关闭回执、进程组停止接单和 TP2 在途规约的销毁顺序。"""

import os
from pathlib import Path
import re
import shutil
from unittest.mock import patch

import control_exit_worker as wire
from run_communicator_startup import verify_members
from run_http_admission import require
from run_process_tp import run_case
from run_qwen35_batch import run_suite
from test_control_exit_worker import workers


ERRORS = {
    "shutdown_bad_error": ("injected shutdown failure",),
    "shutdown_bad_session": ("session/sequence mismatch",),
    "shutdown_bad_sequence": ("session/sequence mismatch",),
    "shutdown_bad_payload": ("unexpected process TP response payload",),
    "shutdown_bad_disconnect": ("exited during process TP control", "worker disconnected"),
    "shutdown_nonzero": ("exited abnormally after shutdown",),
}
WIRE = ("shutdown_order", *ERRORS)
PROC = {"peer_running": (b"123 (a) b) R 1", False), "peer_zombie": (b"123 (a) Z 1", True),
        "peer_reaped": (FileNotFoundError(), True), "peer_reaped_during_read": (ProcessLookupError(), True),
        "peer_empty": (b"", False), "peer_denied": (PermissionError(), None), "peer_invalid": (b"123", None)}
EVENTS = ("sum", "drained", "released", "destroyed")
TRACES = ("nccl", "custom", "no_sum", "early_destroy", "duplicate", "wrong_rank", "wrong_pid",
          "wrong_backend", "wrong_calls", "missing_rank", "no_destroy", "tp4_clean", "tp4_missing")


def verify_close(log, members, custom, *, check_sum=True):
    """/** 按本次进程身份检查本卡销毁顺序。不同卡的记录可以交错，不能互相填补。 */"""
    verify_members(log, members)
    if check_sum:
        require(len(members) == 2, "expected TP2")
    seen = [[] for _ in members]
    for line in log.splitlines():
        if not line.startswith("[worker-close]"):
            continue
        event = re.fullmatch(r"\[worker-close\] (\w+) rank=(\d+) pid=(\d+) custom=([01])"
                             r"(?: calls=(\d+) nccl=(\d+))?", line)
        require(event, "malformed shutdown record")
        phase, rank, pid, backend, calls, nccl = event.groups()
        index = int(rank)
        require(index < len(seen) and members[index]["pid"] == int(pid), "unexpected communicator owner")
        require(int(backend) == custom, "backend mismatch")
        expected = (("2", "0") if custom else ("0", "2")) if phase == "sum" else (None, None)
        require((calls, nccl) == expected, "incorrect reduction count")
        seen[index].append(phase)
    stages = EVENTS if check_sum else EVENTS[1:]
    require(all(tuple(events) == stages for events in seen), "missing, duplicated or reordered shutdown")
    return seen


def fixture(directory, name, row):
    """/** 模拟协议含真实子进程。合成记录只检查证据判定规则，不代表任何设备执行。 */"""
    if name in PROC:
        value, expected = PROC[name]
        with patch.object(Path, "read_bytes", side_effect=[value]):
            try:
                exited = wire.process_exited(123)
            except (ValueError, PermissionError) as error:
                require(expected is None and isinstance(error, PermissionError if name == "peer_denied" else ValueError),
                        "unexpected status error")
                row["rejected"] = type(error).__name__
                return
        require(expected is not None and exited is expected, "bad exit status")
        row["exited"] = exited
        return
    if name in WIRE:
        with workers(name, evidence=directory) as (sockets, peers):
            row["pids"] = [p.pid for p in peers]
            for sock in sockets:
                require(wire.receive(sock)[:3] == (wire.HELLO, 123, 0), "missing Hello")
                for seq, (kind, reply) in enumerate(((wire.INITIALIZE, wire.READY), (wire.PING, wire.PONG)), 1):
                    sock.sendall(wire.frame(kind, 123, seq))
                    require(wire.receive(sock) == (reply, 123, seq, b""), "unexpected preliminary response")
                sock.sendall(wire.frame(wire.SHUTDOWN, 123, 3))
            if name.startswith("shutdown_bad_"):
                with sockets[0].makefile("rb") as reader:
                    partial = reader.read(12)
                row["partial"] = partial.hex()
                require(partial == wire.frame(wire.BYE, 123, 3)[:12] and peers[0].poll() is None,
                        "no partial Bye")
                if name.endswith("_disconnect"):
                    require(sockets[1].recv(1) == b"" and peers[1].wait(timeout=3) == 0, "peer still connected")
                    return
                kind, session, seq, body = wire.receive(sockets[1])
                row["frame"] = [kind, session, seq, body.hex()]
                require(session == 123 + int(name.endswith("_session")) and seq == 3 + int(name.endswith("_sequence")),
                        "bad test identifiers")
                if name.endswith("_error"):
                    require((kind, body) == (wire.ERROR, b"injected shutdown failure"), "bad error frame")
                else:
                    require((kind, body) == (wire.BYE, b"unexpected" if name.endswith("_payload") else b""),
                            "bad payload")
                return
            for index in (1, 0):
                require(wire.receive(sockets[index]) == (wire.BYE, 123, 3, b""), "bad Bye")
                require(peers[index].wait(timeout=3) == (23 if name == "shutdown_nonzero" and index else 0),
                        "unexpected process status")
        return

    full = name.startswith("tp4_")
    world = 4 if full else 2
    members = [dict(rank=i, device=i, pid=40 + i) for i in range(world)]
    custom = name == "custom"
    logs = [f"[worker-comm] ready rank={i} world={world} device={i} pid={40 + i}" for i in reversed(range(world))]
    for rank in reversed(range(world)):
        events = list(EVENTS[1:] if full else EVENTS)
        if name == "tp4_missing" and rank == 3:
            events.pop()
        if rank == 1:
            if name == "missing_rank":
                continue
            if name == "no_sum":
                events.pop(0)
            if name == "no_destroy":
                events.pop()
            if name == "early_destroy":
                events.reverse()
            if name == "duplicate":
                events.append("destroyed")
        for phase in events:
            line = f"[worker-close] {phase} rank={rank} pid={40 + rank} custom={int(custom)}"
            if phase == "sum":
                line += " calls=2 nccl=0" if custom else " calls=0 nccl=2"
            if rank == 1:
                for case, old, new in (("wrong_rank", "rank=1", "rank=2"), ("wrong_pid", "pid=41", "pid=43"),
                                       ("wrong_backend", "custom=0", "custom=1"), ("wrong_calls", "nccl=2", "nccl=1")):
                    if name == case:
                        line = line.replace(old, new)
            logs.append(line)
    row.update(trace=logs, members=members)
    try:
        verify_close("\n".join(logs), members, custom, check_sum=not full)
    except AssertionError as error:
        if name in ("nccl", "custom", "tp4_clean"):
            raise
        row["rejection"] = str(error)
    else:
        require(name in ("nccl", "custom", "tp4_clean"), "invalid shutdown accepted")


def probe(args, directory, row, *, peer=False):
    """/** 主机和设备均调用正式进程组检查器，设备使用独立目录控制在途规约。 */"""
    name = row["case"]
    build = args.build.resolve()
    env = dict(os.environ)
    command = [str(build / "weaveinfer_tp_check"), "--devices", "0,1", "--worker"]
    if args.architecture:
        command += [str(build / "weaveinfer_tp_worker"), "--case", "collective_stop", "--custom-allreduce",
                    str(int(name == "custom"))]
        env.update(WEAVEINFER_TEST_DRAIN_DIR=str(directory), WEAVEINFER_WEIGHT_OFFLOAD_TRACE="1")
    else:
        worker = directory / "worker"
        shutil.copyfile(wire.__file__, worker)
        worker.chmod(0o700)
        command += [str(worker), "--control-only", "--case", name if name == "io_stop" else "watch_" + name]
        env.update(WEAVEINFER_TEST_EXIT_MODE=name, WEAVEINFER_TEST_EXIT_DIR=str(directory))
    result = row["native"] = run_case(name, command, directory, 120, environment=env)
    require(result["status"] == "PASS", result.get("reason", "invalid native result"))
    if args.architecture:
        return ()
    if name == "io_stop":
        require(result["reaped"] and result["completed"] == 1 and result["snapshot_during_ping"] and
                result["second_error"] == "process TP group closed before dispatch", "queue not closed")
    else:
        require(result["workers_reaped"], "incomplete reap")
        if name in ERRORS:
            require(any(cause in result["observed_error"] for cause in ERRORS[name]), "wrong shutdown failure")


def audit(directory, row):
    """/** 复算两卡输出，保留专属张量误差及告警。实际路径、执行顺序与进程回收必须通过。 */"""
    result = row["native"]
    name = row["case"]
    log = (directory / f"{name}.stderr.log").read_text(errors="replace")
    require(result["inflight_verified"] and result["workers_reaped"], "missing drain evidence")
    row["stages"] = verify_close(log, result["workers"], name == "custom")
    values = result["actual"]
    require(len(values) == 514, "incomplete reduction")
    errors = [abs(value - 3 * (1 + (i % 257) / 8 + 17 / 4)) for i, value in enumerate(values)]
    row.update(compared_elements=len(errors), max_abs_error=max(errors), mean_abs_error=sum(errors) / len(errors),
               failed_elements=sum(error != 0 for error in errors),
               numeric_status="WARNING" if any(errors) else "PASS")
    require(all(row[key] == result[key] for key in ("max_abs_error", "failed_elements", "numeric_status")) and
            abs(row["mean_abs_error"] - result["mean_abs_error"]) <= 1e-12 * max(1, row["mean_abs_error"]),
            "invalid numeric evidence")


if __name__ == "__main__":
    raise SystemExit(run_suite("通信组关闭与在途规约", (*WIRE, *TRACES, *PROC), (*WIRE, "io_stop"), ("nccl", "custom"),
                               fixture, audit, probe=probe, world=2, model_free=True))

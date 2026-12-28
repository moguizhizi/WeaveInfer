#!/usr/bin/env python3
"""在单次生成和常驻 CLI 入口核对每张卡的解码图能力与整组交集。"""

from contextlib import redirect_stderr, redirect_stdout
import json
from pathlib import Path
import re
import shlex
import sys
from types import SimpleNamespace

from run_qwen35_batch import run_suite
from run_qwen35_entry import ENTRY, run_entry
from run_qwen35_graph import require

DEVICE = {f"tp{world}_{name}": (world, name) for world in (2, 4) for name in ENTRY}
INVALID = dict.fromkeys(("tp_missing_peer", "tp_peer_no_graph", "tp_bad_union", "tp_reversed",
                         "tp_duplicate_size", "tp_bad_size", "tp_large_size", "tp_unpaired",
                         "tp_no_pad", "tp_above_slots"), "Decode Graph capability")
INVALID["tp_changed_peer"] = "model features changed during session"
FIXTURES = (*DEVICE, "tp_private", "tp_common_pad", *INVALID)


def probe(args, directory, row, *, peer=False):
    """/** 检查启动参数与进程身份。损坏的回执必须被对应的公开入口拒绝，并回收全部子进程。 */"""
    name = row["case"]
    single = name in ("tp_missing_peer", "tp_bad_union", "tp_above_slots")
    world, entry = DEVICE.get(name, (2, "single" if single else "run"))
    padding = name != "tp_no_pad" and entry not in ("chat", "server")
    try:
        with (directory / "stdout.log").open("x") as out, (directory / "stderr.log").open("x") as err:
            with redirect_stdout(out), redirect_stderr(err):
                result = run_entry(args, directory, entry, graph=True, padding=padding, world=world)
    except (ValueError, RuntimeError) as exc:
        if name not in INVALID or INVALID[name] not in str(exc):
            raise
        started = json.loads((directory / "started.json").read_text())
        pids = [started["coordinator_pid"], *(w["pid"] for w in started["workers"])]
        require(len(pids) == world + 1 and not any(Path(f"/proc/{pid}").exists() for pid in pids), "process leak")
        row.update(observed_error=str(exc), reaped_processes=pids)
        return ()
    require(name not in INVALID, "accepted invalid group capability")
    row["result"] = result
    root, = [directory] if entry == "single" else directory.glob("logs/*/session")
    command = shlex.split((root / "command.txt").read_text())
    for flag, value in (("--devices", ",".join(map(str, range(world)))), ("--cuda-graph", "1"),
                        ("--cuda-graph-padding", None if padding else "0")):
        require(command.count(flag) == int(value is not None) and
                (value is None or command[command.index(flag) + 1] == value), "command " + flag)
    require(result["backend"] == f"qwen35_process_tp{world}_decode_graph" and
            result["execution"] == "decode_cuda_graph" and result["cuda_graph_padding"] is padding and
            len(result["reaped_processes"]) == world + 1, "execution")
    common = result["model_features"]["common"]
    require("decode_graph_1" in common and len(result["model_features"]["ranks"]) == world, "capability")
    if name in ("tp_private", "tp_common_pad"):
        require(("decode_graph_pad_4" in common) == (name == "tp_common_pad"), "intersection")
    return root, world


def fixture(directory, name, row):
    """/** 使用真实 Python 入口和独立模拟进程，不启动设备。 */"""
    probe(SimpleNamespace(fixtures_only=True), directory, row)


def verify_device(directory, root, world, row):
    """/** CLI 仅加载或仅生成首个 Token，逐卡核对已建立和销毁单行图，禁止虚报回放。 */"""
    lines = (root / "native.stderr.log").read_text().splitlines()
    events = row["events"] = [line for line in lines if "QWEN35_GRAPH " in line]
    require(len(events) == 2 * world, "participant count")
    for device in range(world):
        ready = [i for i, line in enumerate(events)
                 if re.fullmatch(rf"QWEN35_GRAPH ready gpu={device} rows=1 pages=[1-9]\d*", line)]
        closed = f"QWEN35_GRAPH unloaded gpu={device} rows=1 replays=0"
        require(len(ready) == 1 and events.count(closed) == 1 and ready[0] < events.index(closed), "lifecycle")


if __name__ == "__main__":
    sys.exit(run_suite("进程 TP 解码图入口与能力交集", FIXTURES, (), DEVICE, fixture, verify_device,
                       probe=probe, device_backend="process/TP2,TP4 graph entry"))

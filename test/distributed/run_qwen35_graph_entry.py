#!/usr/bin/env python3
"""核对普通解码图从 Python 参数到进程组的下发、握手、请求应答与关闭。"""

from contextlib import redirect_stderr, redirect_stdout
import json
from pathlib import Path
import re
import shlex
import sys

from run_qwen35_batch import run_suite
from run_qwen35_entry import run_entry

ENTRIES = ("run", "chat", "serve", "server", "single")
DEVICE = (*ENTRIES, *("exact_" + entry for entry in ENTRIES))
REJECT = dict(graph_missing="Decode Graph capability", graph_wrong_rank="Decode Graph capability",
              graph_wrong_mode="execution mode", graph_unexpected_backend="invalid session startup",
              graph_changed_result="session failed", graph_lost_at_shutdown="Decode Graph capability",
              graph_bad_release="per-worker release evidence")
REJECT.update(dict.fromkeys(("exact_missing", "exact_ignored", "exact_integer", "exact_changed"),
                            "graph padding mismatch"))
REJECT["exact_without_graph"] = "requires executor Decode Graph"
FIXTURES = (*DEVICE, *REJECT)


def probe(args, directory, row, *, peer=False):
    """/** 复用真实 CLI 分发和会话。仅模拟模式替换原生进程应答与分词器。 */"""
    name = row["case"]
    entry = name.removeprefix("exact_") if name in DEVICE else ("single" if name == "graph_bad_release" else "run")
    padding = not name.startswith("exact_")
    try:
        with (directory / "stdout.log").open("x") as out, (directory / "stderr.log").open("x") as err:
            with redirect_stdout(out), redirect_stderr(err):
                row["result"] = run_entry(args, directory, entry, graph=name != "exact_without_graph", padding=padding)
    except (RuntimeError, ValueError) as error:
        if name not in REJECT or REJECT[name] not in str(error):
            raise
        row["observed_error"] = str(error)
        if name == "exact_without_graph":
            if (directory / "started.json").exists():
                raise ValueError("invalid graph options launched native coordinator") from error
            return ()
        started = json.loads((directory / "started.json").read_text())
        pids = [started["coordinator_pid"], *[w["pid"] for w in started["workers"]]]
        if any(Path(f"/proc/{pid}").exists() for pid in pids):
            raise ValueError("graph entry leaked process") from error
        return ()
    if name in REJECT:
        raise ValueError("accepted invalid graph evidence")
    if entry == "single":
        root = directory
    else:
        root, = directory.glob("logs/*/session")
    cmd = shlex.split((root / "command.txt").read_text())
    result = row["result"]
    flag = "--cuda-graph-padding"
    if (cmd.count(flag) != int(not padding) or (not padding and cmd[cmd.index(flag) + 1] != "0")
            or result.get("cuda_graph_padding") is not padding):
        raise ValueError("graph padding setting not confirmed")
    if (cmd.count("--cuda-graph") != 1 or cmd[cmd.index("--cuda-graph") + 1] != "1" or
            result["backend"] != "qwen35_process_tp1_decode_graph" or result["execution"] != "decode_cuda_graph" or
            "decode_graph_1" not in result["model_features"]["common"]):
        raise ValueError("no confirmed graph capability")
    return (root,)


def fixture(directory, name, row):
    """/** 只检查应答关联及拒绝行为，不声明发生设备回放。 */"""
    from types import SimpleNamespace
    probe(SimpleNamespace(fixtures_only=True), directory, row)


def verify_device(directory, root, row):
    """/** 首步停止或仅加载时不得回放，额外检查设备日志中的实际捕获及销毁。 */"""
    lines = (root / "native.stderr.log").read_text().splitlines()
    events = row["events"] = [line for line in lines if "QWEN35_GRAPH" in line]
    if (len(events) != 2 or not re.fullmatch(r"QWEN35_GRAPH ready gpu=0 rows=1 pages=[1-9]\d*", events[0])
            or events[1] != "QWEN35_GRAPH unloaded gpu=0 rows=1 replays=0"):
        raise ValueError("invalid native graph lifetime")


if __name__ == "__main__":
    sys.exit(run_suite("单行图进程入口和应答校验", FIXTURES, (), DEVICE, fixture, verify_device,
                       probe=probe, device_backend="process/TP1 graph entry"))

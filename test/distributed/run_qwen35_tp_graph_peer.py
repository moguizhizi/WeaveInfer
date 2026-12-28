#!/usr/bin/env python3
"""末卡准备延迟或图失效时核对独立提交、整组隔离、采样与进程回收。"""

import errno
import json
import re
import signal
import sys

import numpy as np

from qwen35_batch import SAMPLE
from run_process_tp import parse_report
from run_qwen35_batch import run_suite
from run_qwen35_graph import generate, require
from run_qwen35_tp_graph import audit as audit_generation, build_tp_fixture, inspect

DEVICE = {f"tp{world}_{mode}": (world, mode) for world in (2, 4) for mode in ("delay", "missing")}
FIXTURES = {**dict.fromkeys(DEVICE, ""), "early_peer": "", "blocked": "blocked", "retried": "dispatch",
            "fallback": "dispatch", "mixed": "dispatch", "lost_submit": "dispatch",
            "late_rank": "dispatch", "no_fault": "dispatch", "wrong_exit": "exit", "returned": "published",
            "duplicated_sample": "sampling", "bad_first": "sampling", "no_trace": "sampling",
            "usable": "isolation", "wrong_position": "isolation", "wrong_worker": "failure origin",
            "no_reason": "failure origin", "not_failed": "isolation", "cleanup": "isolation",
            "finished_peer": "progress", "duplicate_stop": "stops", "missing_stop": "stops",
            "wrong_pid": "stops", "new_group": "stops", "timeout": "reap", "still_alive": "reap",
            "no_status": "reap", "clean_exit": "reap", "interrupted_launch": "", "kill_error": "reap",
            "peer_sample": "sampling", "extra_mapping": "sampling"}
REASON = ("scope=Worker scheduled Qwen3.5 decode graph unavailable context=1 generation=1 "
          "start=1 count=1 confirmed=1 usable=0 isolated=1")
STOP = "WEAVEINFER_WORKER_STOP "


def check_events(log, world, mode, row):
    """/** 只约束本卡事件和末卡准备前的可独立工作，不规定各卡集合通信何时返回。 */"""
    events = row["dispatch"] = [line for line in log.splitlines() if line.startswith("QWEN35_PEER ")]
    ranks = [[] for _ in range(world)]
    for index, line in enumerate(events):
        match = re.fullmatch(r"QWEN35_PEER (plan|resume|missing|ready|submitted) gpu=(\d+)", line)
        require(match and int(match[2]) < world, "dispatch event")
        ranks[int(match[2])].append((match[1], index))
    end = ["plan", "missing"] if mode == "missing" else ["plan", "resume", "ready", "submitted"]
    require([event for event, _ in ranks[-1]] == end, "dispatch target")
    for peer in ranks[:-1]:
        names = [event for event, _ in peer]
        # 失效后通信组可能在其他卡的图提交返回前就被中止。
        require(names == ["plan", "ready", "submitted"] or (mode == "missing" and names == ["plan", "ready"]),
                "dispatch peer")
        require(peer[1][1] < ranks[-1][1][1], "blocked peer")


def check_stops(log, workers, row):
    """/** 按实际进程身份核对强制回收，允许故障卡先报错退出，禁止只记录信号发送。 */"""
    pids = {w["pid"] for w in workers}
    stops = [json.loads(line[len(STOP):]) for line in log.splitlines() if line.startswith(STOP)]
    active = row["stops"] = [stop for stop in stops if stop["pid"] in pids]
    require(len(active) == len(workers) == len(pids) and all(type(pid) is int and pid > 0 for pid in pids),
            "stops count")
    key = active[0]["session"]
    require(isinstance(key, str) and key.isascii() and key.isdecimal() and 0 < int(key) < 2**64 and
            active == [event for event in stops if event["session"] == key], "stops session")
    for event, worker in zip(active, workers, strict=True):
        require(all(type(event[k]) is int and event[k] == worker[k] for k in ("pid", "rank", "device")),
                "stops identity")
        require(event.get("signal_errno", 0) in (0, errno.ESRCH) and
                event["reaped"] is True and event["timed_out"] is False and
                (("signal" in event) != ("exit_code" in event)) and
                (event.get("signal") == signal.SIGKILL or event.get("exit_code") == 1), "reap")


def audit_failure(path, world, request, vocab, log, row):
    """/** 核对末卡旧进度不可用，故障步不发布结果，也不重发普通前向。 */"""
    require(row["graph"]["exit_code"] == 1, "exit")
    report = parse_report((path / "stdout.log").read_text())
    workers = report["workers"]
    require(report["status"] == "FAIL" and report["execution"] == "decode_cuda_graph" and
            report["backend"] == f"qwen35_process_tp{world}_decode_graph" and report["request"] == request and
            [(w["rank"], w["device"]) for w in workers] == [(i, i) for i in range(world)], "failure origin")
    require(report["group_failed"] is True and report["shutdown_complete"] is True and
            not {"cache_after_error", "cleanup_error"}.intersection(report), "isolation")
    require(not {"token_ids", "finish_reason", "cache_after_generate", "cache_after_unload"}.intersection(report)
            and len(report["steps"]) == 1, "published")
    victim = workers[-1]
    origin = f"weaveinfer_tp_worker: rank={world - 1} pid={victim['pid']} "
    require(sum(line.startswith(origin) and REASON in line for line in log.splitlines()) == 1,
            "failure origin")
    require(REASON in report.get("group_error", "") and REASON in report["error"], "isolation reason")
    check_stops(log, workers, row)
    require(set(path.glob("rank_*")) == {path / f"rank_{i}" for i in range(world)} and
            all(peer.is_dir() and not any(peer.glob("graph_*")) for peer in path.glob("rank_*")), "progress")
    require(not any(path.glob("rank_*/sample_*")), "sampling peer")
    require({p.name for p in path.glob("sample_*")} == {"sample_1_1_1.bin"} and
            {p.name for p in path.glob("mapping_*")} == {"mapping_1_1_1.txt"}, "sampling files")
    data = (path / "sample_1_1_1.bin").read_bytes()
    require(len(data) == SAMPLE.size + 4 * vocab, "sampling size")
    owner, token = SAMPLE.unpack_from(data)
    scores = np.frombuffer(data, dtype=np.float32, offset=SAMPLE.size)
    require(any(owner) and token < vocab and np.isfinite(scores).all() and scores[token] == scores.max() and
            report["steps"][0]["token_id"] == token, "sampling token")
    row.update(confirmed_steps=1, group_error=report["group_error"])


def audit(directory, request, world, mode, vocab, decode, row):
    """/** 成功对照按完整生成验收。预期失败时仅验证被隔离的操作及已确认的首步。 */"""
    row.update(world=world, mode=mode)
    log = (directory / "graph" / "stderr.log").read_text(errors="replace")
    check_events(log, world, mode, row)
    if mode == "delay":
        audit_generation(directory, request, world, vocab, decode, row)
    else:
        inspect(directory / "eager", request, world, vocab, decode, row["eager"], False)
        audit_failure(directory / "graph", world, request, vocab, log, row)


def probe(args, directory, row, *, peer=False):
    """/** 从单 Token 输入开始，仅对图模式的第一步 Decode 在末卡启用诊断。 */"""
    world, mode = DEVICE[row["case"]]
    request, vocab, decode = generate(args, directory, row, (1, 3), ",".join(map(str, range(world))), peer_mode=mode)
    return request, world, mode, vocab, decode


def failure_fixture(path, world, name, row):
    """/** 生成预期失败的最终报告，故障节点前保留唯一的首轮采样。 */"""
    row["graph"]["exit_code"] = int(name != "wrong_exit")
    report = json.loads((path / "stdout.log").read_text())
    for rank, worker in enumerate(report["workers"]):
        worker["pid"] = 4000 + rank
        for trace in (path / f"rank_{rank}").glob("graph_*"):
            if name != "finished_peer" or rank:
                trace.unlink()
    for index in (2, 3):
        for prefix, ext in (("sample", "bin"), ("mapping", "txt")):
            if index != 2 or name != "duplicated_sample":
                (path / f"{prefix}_1_1_{index}.{ext}").unlink()
    if name == "no_trace":
        (path / "sample_1_1_1.bin").unlink()
    if name == "peer_sample":
        (path / "rank_1" / "sample_1_1_2.bin").touch()
    if name == "extra_mapping":
        (path / "mapping_1_1_2.txt").touch()
    for key in ("finish_reason", "cache_after_generate", "cache_after_unload", "token_ids"):
        report.pop(key)
    if name == "returned":
        report["token_ids"] = [0, 1]
    reason = REASON
    if name == "usable":
        reason = reason.replace("usable=0", "usable=1")
    if name == "wrong_position":
        reason = reason.replace("confirmed=1", "confirmed=2")
    report.update(status="FAIL", group_failed=name != "not_failed", shutdown_complete=name != "cleanup",
                  group_error=reason, error=reason, steps=[dict(token_id=int(name == "bad_first"))])
    (path / "stdout.log").write_text(json.dumps(report))
    rank = 0 if name == "wrong_worker" else world - 1
    lines = [] if name == "no_reason" else [f"weaveinfer_tp_worker: rank={rank} pid={4000 + rank} {REASON}"]
    stops = [dict(w, session="100", reaped=True, timed_out=False, signal=9) for w in report["workers"]]
    stops[-1].pop("signal")
    stops[-1]["exit_code"] = 1
    if name == "new_group":
        stops[-1]["session"] = "101"
    if name == "wrong_pid":
        stops[-1]["pid"] += 10
    if name == "missing_stop":
        stops.pop()
    if name == "duplicate_stop":
        stops.append(stops[-1])
    if name == "timeout":
        stops[0]["timed_out"] = True
    if name == "kill_error":
        stops[0]["signal_errno"] = errno.EPERM
    if name == "still_alive":
        stops[-1]["reaped"] = False
    if name == "no_status":
        stops[-1].pop("exit_code")
    if name == "clean_exit":
        stops[-1]["exit_code"] = 0
    return lines + [STOP + json.dumps(stop) for stop in stops]


def fixture(directory, name, row):
    """/** 构造末卡晚到、提前准备、错误重发和进程退出证据异常。 */"""
    world, mode = DEVICE.get(name, (4, "delay" if name in ("blocked", "early_peer", "lost_submit") else "missing"))
    request, _ = build_tp_fixture(directory, f"tp{world}", row)
    path = directory / "graph"
    last = world - 1
    events = [("plan", last)]
    for rank in range(last):
        events.extend([("plan", rank), ("ready", rank), ("submitted", rank)])
    if mode == "delay":
        events.extend([("resume", last), ("ready", last), ("submitted", last)])
    else:
        events.append(("missing", last))
    if name == "blocked":
        events.insert(1, events.pop(-3))
    if name == "early_peer":
        events.insert(4, events.pop(0))
    if name in ("retried", "fallback", "mixed"):
        events.append((dict(retried="plan", fallback="eager", mixed="submitted")[name], 0))
    if name in ("lost_submit", "interrupted_launch"):
        events.remove(("submitted", 0))
    if name == "late_rank":
        events.append(("ready", last))
    if name == "no_fault":
        events.pop()
    lines = [f"QWEN35_PEER {step} gpu={rank}" for step, rank in events]
    if mode == "missing":
        lines += failure_fixture(path, world, name, row)
    with (path / "stderr.log").open("a") as stream:
        stream.write("\n" + "\n".join(lines) + "\n")
    try:
        audit(directory, request, world, mode, 8, str, row)
    except ValueError as exc:
        if not FIXTURES[name] or FIXTURES[name] not in str(exc):
            raise
        row["expected_error"] = str(exc)
    else:
        require(not FIXTURES[name], "unexpected acceptance")


if __name__ == "__main__":
    sys.exit(run_suite("TP 图计划下发后的末卡延迟与失效", FIXTURES, (), DEVICE, fixture, audit, probe=probe,
                       device_backend="process/TP2,TP4 graph"))

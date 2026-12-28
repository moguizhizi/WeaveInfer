#!/usr/bin/env python3
"""对照同一 TP 组的普通解码与整图回放，逐卡检查启动协商、释放与真实设备输入。"""

import json
import re
import struct
import sys

from generation_alignment import compare_generation_all
from run_process_tp import parse_report
from run_qwen35_batch import run_suite
from run_qwen35_graph import EMPTY, build_fixture, check_inputs, generate, require, sample_output

DEVICE = {f"tp{world}_{name}": (world, length, count) for world in (2, 4)
          for name, length, count in (("short", 1, 6), ("page", 127, 6), ("chunk", 257, 6), ("prefill", 129, 1))}
FIXTURES = {"tp2": "", "tp4": "", "own_pages": "", "shrink": "", "single_size": "",
            "missing_rank": "workers", "missing_features": "capabilities", "missing_common": "capabilities",
            "different_caps": "capabilities", "short_group": "cleanup", "wrong_mode": "mode",
            "no_budget": "warmup", "extra_round": "warmup", "local_below": "warmup", "bad_min": "warmup",
            "early_stop": "warmup", "growing": "warmup", "bad_initial": "warmup", "different_target": "warmup",
            "missing_ready": "lifecycle", "different_pages": "lifecycle", "early_release": "lifecycle",
            "missing_replay": "lifecycle", "extra_replay": "lifecycle", "wrong_device": "lifecycle",
            "different_token": "graph input", "absent_input": "graph steps", "wrong_position": "graph input",
            "extra_peer": "directories", "wrong_page": "graph pages", "duplicate_sample": "peer sample",
            "eager_replay": "unexpected graph", "fake_token": "sample token"}


def lifecycle(logs, world, count, record):
    """/** 允许卡间日志乱序。各卡逐轮采用本组最小候选值，收敛之后才能对外宣布就绪。 */"""
    votes = [[] for _ in range(world)]
    ready, done = {}, set()
    for line in logs:
        match = re.fullmatch(r"QWEN35_GRAPH_KV rank=(\d+) current=(\d+) local=(\d+) target=(\d+)", line)
        if match:
            rank, current, local, target = map(int, match.groups())
            require(rank < world and rank not in ready and 16 <= target <= local, "warmup vote")
            votes[rank].append((current, local, target))
            continue
        match = re.fullmatch(r"QWEN35_GRAPH ready gpu=(\d+) rows=1 pages=(\d+)", line)
        if match:
            device, pages = map(int, match.groups())
            require(device < world and device not in ready, "lifecycle ready")
            ready[device] = pages
            continue
        match = re.fullmatch(r"QWEN35_GRAPH unloaded gpu=(\d+) rows=1 replays=(\d+)", line)
        require(match, "lifecycle log")
        device, calls = map(int, match.groups())
        require(device in ready and device not in done and calls == count - 1, "lifecycle unload")
        done.add(device)
    require(len(done) == world, "lifecycle participants")

    record["warmup"] = votes
    require(votes[0] and all(len(v) == len(votes[0]) for v in votes), "warmup rounds")
    pages = 16
    for index, step in enumerate(zip(*votes, strict=True)):
        target = min(local for _, local, _ in step)
        require(all(old == pages and result == target for old, _, result in step), "warmup minimum")
        require((index == 0 or target <= pages) and (target == pages) == (index == len(votes[0]) - 1),
                "warmup convergence")
        pages = target
    require(set(ready.values()) == {pages}, "lifecycle capacity")
    return pages


def inspect(path, request, world, vocab, decode, record, graph, *, replay=None, eos_step=None):
    """/** 核对正式单请求入口的参与者、每卡规格、设备端 Token 和页表，收集全词表生成证据。 */"""
    require(record["exit_code"] == 0, "exit")
    report = parse_report((path / "stdout.log").read_text())
    backend = f"qwen35_process_tp{world}_" + ("decode_graph" if graph else "eager")
    require(report["backend"] == backend and report["execution"] == ("decode_cuda_graph" if graph else "eager")
            and report["model_type"] == "qwen3_5" and report["trace_logits"] is False, "mode")
    count = request["max_new_tokens"] if eos_step is None else eos_step
    require(report["request"] == request and report["chunked_prefill_size"] == 128 and
            len(report["token_ids"]) == count, "request")
    require([(w["rank"], w["device"]) for w in report["workers"]] == [(i, i) for i in range(world)], "workers")
    features = report["model_features"]
    require(len(features["ranks"]) == world and all(("decode_graph_1" in caps) == graph
            for caps in (features["common"], *features["ranks"])), "capabilities")
    require(report["cache_after_generate"] == report["cache_after_unload"] == EMPTY * world and
            report["shutdown_complete"] is True, "cleanup")
    logs = [line for line in (path / "stderr.log").read_text().splitlines() if "QWEN35_GRAPH" in line]
    record.update(graph_events=logs, backend=backend, token_ids=report["token_ids"])
    require(graph or not logs, "unexpected graph")
    calls = count - 1 if replay is None else len(replay)
    pages = lifecycle(logs, world, calls + 1, record) if graph else 0
    context = sample_output(path, report, vocab, decode, eos_step=eos_step)
    require(set(path.glob("rank_*")) == {path / f"rank_{i}" for i in range(world)}, "directories")
    record["ranks"] = [{} for _ in range(world)]
    for rank, entry in enumerate(record["ranks"]):
        directory = path / f"rank_{rank}"
        require(directory.is_dir() and not any(directory.glob("sample_*")), "peer sample")
        check_inputs(directory, request, report, entry, context, pages, replay=replay)
    return report


def audit(directory, request, world, vocab, decode, row):
    """/** 按进程组规模配对；回放路径不符或输出缺失时不得退化为只比较生成。 */"""
    eager, graph = (inspect(directory / label, request, world, vocab, decode, row[label], label == "graph")
                    for label in ("eager", "graph"))
    row["alignment"] = compare_generation_all(graph, eager)
    require(row["alignment"]["status"] == "PASS", "alignment")


def probe(args, directory, row, *, peer=False):
    """/** 使用同一组可见设备，逐次启动原生入口，保留逐卡证据。 */"""
    world, length, count = DEVICE[row["case"]]
    request, vocab, decode = generate(args, directory, row, (length, count), ",".join(map(str, range(world))))
    return request, world, vocab, decode


def events(world, fault):
    """/** 模拟各卡可放下不同页数的情况，允许只收缩一次或直接满足最低规格。 */"""
    lines = []
    for rank in reversed(range(world)):
        device = world if rank == 0 and fault == "wrong_device" else rank
        pages = 16 if fault == "single_size" else 22
        steps = [(16, pages + rank, pages)]
        if pages != 16:
            steps.append((pages, pages + rank, pages))
        if fault == "shrink":
            steps = [(16, 28 + rank, 28), (28, 22 + rank, 22), (22, 22, 22)]
        if fault == "growing":
            steps = [(16, 19, 19), (19, 22, 22), (22, 22, 22)]
        if fault == "early_stop":
            steps.pop()
        if fault == "bad_min":
            steps[0] = (16, 25, 22)
        if not rank:
            if fault == "extra_round":
                steps.append(steps[-1])
            if fault == "bad_initial":
                steps[0] = (17, 22, 22)
            if fault == "local_below":
                steps[0] = (16, 19, 22)
            if fault == "different_target":
                steps[0] = (16, 24, 23)
            if fault == "no_budget":
                steps.clear()
            if fault == "different_pages":
                pages += 1
        lines.extend(f"QWEN35_GRAPH_KV rank={rank} current={old} local={local} target={target}"
                     for old, local, target in steps)
        replays = 2 + (int(fault == "extra_replay") - int(fault == "missing_replay")) * int(not rank)
        pair = [f"QWEN35_GRAPH ready gpu={device} rows=1 pages={pages}",
                f"QWEN35_GRAPH unloaded gpu={device} rows=1 replays={replays}"]
        if not rank and fault == "missing_ready":
            pair.pop(0)
        if not rank and fault == "early_release":
            pair.reverse()
        lines.extend(pair)
    return lines


def build_tp_fixture(directory, name, row):
    """/** 以相同输入模拟有无回放的两次进程组调用。 */"""
    request = build_fixture(directory, "valid", row)
    world = 4 if name == "tp4" else 2
    for label in ("eager", "graph"):
        path = directory / label
        graph = label == "graph"
        fault = name if graph else ""
        report = json.loads((path / "stdout.log").read_text())
        caps = report["model_features"]["common"]
        report.update(backend=f"qwen35_process_tp{world}_" + ("decode_graph" if graph else "eager"),
                      workers=[dict(rank=i, device=i) for i in range(world - int(fault == "missing_rank"))],
                      model_features=dict(common=[] if fault == "missing_common" else caps,
                                          ranks=[caps] * (world - int(fault == "missing_features"))),
                      cache_after_generate=EMPTY * world, cache_after_unload=EMPTY * (world - int(fault == "short_group")))
        if fault == "different_caps":
            report["model_features"]["ranks"][-1] = []
        if fault == "wrong_mode":
            report["execution"] = "eager"
        if fault == "fake_token":
            report["token_ids"][0] = 1
        (path / "stdout.log").write_text(json.dumps(report))
        lines = events(world, fault) if graph or name == "eager_replay" else []
        (path / "stderr.log").write_text("\n".join(lines))
        for rank in range(world + int(fault == "extra_peer")):
            peer = path / f"rank_{rank}"
            peer.mkdir()
            if rank and fault == "duplicate_sample":
                (peer / "sample_1_1_1.bin").touch()
            for trace in path.glob("graph_*"):
                if rank and fault == "absent_input":
                    continue
                token = int(rank and fault == "different_token")
                pos = int(trace.stem.split("_")[3])
                page = 23 if rank and fault == "wrong_page" else 3 + int(rank and fault == "own_pages")
                (peer / trace.name).write_bytes(struct.pack("=ffiii", token, pos + int(rank and fault == "wrong_position"),
                                                          page, pos, page))
        for trace in path.glob("graph_*"):
            trace.unlink()
    return request, world


def fixture(directory, name, row):
    """/** 在完整双卡或四卡证据中逐项注入故障，保留首次拒绝原因。 */"""
    request, world = build_tp_fixture(directory, name, row)
    try:
        audit(directory, request, world, 8, str, row)
    except ValueError as exc:
        if not FIXTURES[name] or FIXTURES[name] not in str(exc):
            raise
        row["expected_error"] = str(exc)
    else:
        require(not FIXTURES[name], "missed invalid TP graph evidence")


if __name__ == "__main__":
    sys.exit(run_suite("稠密多卡解码图预热与回放", FIXTURES, (), DEVICE, fixture, audit, probe=probe,
                       device_backend="process/TP2,TP4 eager + graph"))

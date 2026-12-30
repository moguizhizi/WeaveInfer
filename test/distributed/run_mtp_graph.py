#!/usr/bin/env python3
"""核对单请求验证图的真实回放、变长回退和普通 Decode 图，逐卡对照最终保留位置。"""

import json
import struct

import run_mtp_process as process
import run_mtp_tp as tp
from run_process_tp import parse_report
from run_qwen35_batch import run_suite
from run_qwen35_graph import require
from run_qwen35_tp_graph import events

DEVICE = {f"tp{world}_{name}": (length, count, limit, 0)
          for world in (1, 2, 4) for name, length, count, limit in (
              ("plain", 128, 2, 3), ("short", 39, 4, 5), ("one", 3, 7, 1), ("page", 127, 9, 4), ("chunk", 257, 7, 5))}
FIXTURES = {"all_kept": "", "tp1": "", "tp4": "", "rejected": "", "lost": "missing verification",
            "dropped": "uncovered input", "duplicate": "decode order", "wrong_kv": "history",
            "stale": "identity", "wrong_rank": "rank", "peer_lost": "different replay",
            "wrong_limit": "history", "out_of_range": "graph range", "overlap": "verification overlap",
            "no_graph": "mode", "extra_replay": "lifecycle", "missing_replay": "lifecycle",
            "missing_step": "graph steps", "bad_input": "graph input", "wrong_offset": "graph input"}


FIXTURES.update(short_eager="", short_missing="verification sequence", short_replay="verification sequence",
                no_spec="verification capability", no_ready="verification lifecycle",
                no_unload="verification lifecycle", lost_verify="verification sequence",
                twice_verify="verification sequence", peer_width="verification sequence",
                wrong_start="verification sequence", wrong_replays="verification lifecycle")


def verification_events(directory, logs, records, world, row):
    """/** 逐卡对照共同规格、真实保留记录、每次成功回放和卸载总次数。 */"""
    width = min(5, row["requested"]) + 1
    features = parse_report((directory / "mtp/stdout.log").read_text())["model_features"]
    tag = f"mtp_graph_1_{width}"
    require(all(tag in caps for caps in [features["common"], *features["ranks"]]), "verification capability")
    expected = [entry["start"] for entry in records if len(entry["candidates"]) + 1 == width]
    row["verification_replays"] = positions = [[] for _ in range(world)]
    paths = [[entry["start"], len(entry["candidates"]) + 1,
              "replay" if len(entry["candidates"]) + 1 == width else "eager"] for entry in records]
    row["verification_paths"] = actual = [[] for _ in range(world)]
    phases = ["initial"] * world
    for line in logs:
        if not line.startswith("QWEN35_VERIFY_GRAPH "):
            continue
        _, event, *parts = line.split()
        fields = dict(pair.split("=") for pair in parts)
        rank = int(fields["rank"])
        require(0 <= rank < world and len(fields) == len(parts), "verification rank")
        if event == "ready":
            require(phases[rank] == "initial" and int(fields["width"]) == width, "verification lifecycle")
            phases[rank] = "ready"
        elif event in ("replay", "eager"):
            require(phases[rank] == "ready", "verification lifecycle")
            actual[rank].append([int(fields["start"]), int(fields["width"]), event])
            require(actual[rank] == paths[:len(actual[rank])], "verification sequence")
            if event == "replay":
                positions[rank].append(int(fields["start"]))
        else:
            require(event == "unloaded" and phases[rank] == "ready" and int(fields["width"]) == width,
                    "verification lifecycle")
            require(positions[rank] == expected and actual[rank] == paths, "verification sequence")
            require(int(fields["replays"]) == len(expected), "verification lifecycle")
            phases[rank] = "unloaded"
    require(all(phase == "unloaded" for phase in phases), "verification lifecycle")
    row["eager_verifications"] = len(records) - len(expected)
    row["verification_width"] = width


def audit(directory, request, world, vocab, decode, row):
    """/** 用已验证的回放记录与实际保留区间分别覆盖所有输入，要求覆盖恰好一次。 */"""
    length = len(request["token_ids"])
    count = request["max_new_tokens"]
    logs = (directory / "mtp/stderr.log").read_text().splitlines()
    replays = row["replayed_inputs"] = [[] for _ in range(world)]
    for line in logs:
        if not line.startswith("QWEN35_MTP_DECODE "):
            continue
        rank, context, generation, start, history, limit = map(int, line.split()[1:])
        require(0 <= rank < world, "rank")
        require(context == generation == 1, "identity")
        require(history == start and limit == min(5, row["requested"]), "history")
        index = start - length
        require(0 <= index < count - 1, "graph range")
        require(not replays[rank] or replays[rank][-1] < index, "decode order")
        replays[rank].append(index)
    require(all(seq == replays[0] for seq in replays), "different replay")
    if world == 1:
        process.audit(directory, request, vocab, decode, row, replay=replays[0])
        records = row["retention"]
    else:
        tp.audit(directory, request, world, vocab, decode, row, replay=replays[0])
        records = row["mtp"]["ranks"][0]["retention"]
    positions = set(replays[0])
    for item in records:
        verified = set(range(item["start"] - length, item["end"] - length))
        require(not verified.intersection(positions), "verification overlap")
        positions.update(verified)
    require(positions == set(range(count - 1)), "uncovered input")
    verification_events(directory, logs, records, world, row)


def probe(args, directory, row, *, peer=False):
    """/** 使用相同提示和分块，对照普通 Eager 和同时启用预测及计算图的进程路径。 */"""
    world = int(row["case"].split("_")[0][2:])
    request, vocab, decode = process.probe(args, directory, row, cases=DEVICE, world=world, graph=True)
    return request, world, vocab, decode


def fixture(directory, name, row):
    """/** 检查完整接受无回放、首位拒绝后补一步、重复回放和回退丢失的证据。 */"""
    mode = name if name == "tp4" else ("tp2" if name in ("all_kept", "overlap", "lost") else "reject")
    request, world = tp.build_mtp_fixture(directory, mode, row)
    path = directory / "mtp"
    short = name.startswith("short_")
    row["requested"] = limit = 2 if short else 1
    plain = int(mode == "reject" or name == "overlap")
    replay = int(plain and name != "dropped")
    if name == "tp1":
        world = 1
    for label in ("mtp", "eager"):
        folder = directory / label
        report = json.loads((folder / "stdout.log").read_text())
        if world == 1:
            report["workers"] = report["workers"][:1]
            report["model_features"]["ranks"] = report["model_features"]["ranks"][:1]
            report["cache_after_generate"] = report["cache_after_generate"][:1]
            report["cache_after_unload"] = report["cache_after_unload"][:1]
            report["backend"] = "qwen35_process_tp1_eager"
        if label == "mtp" and name != "no_graph":
            report.update(backend=f"qwen35_process_tp{world}_decode_graph", execution="decode_cuda_graph")
            for caps in [report["model_features"]["common"], *report["model_features"]["ranks"]]:
                caps.append("decode_graph_1")
                if name != "no_spec":
                    caps.append(f"mtp_graph_1_{limit + 1}")
                if short:
                    caps[caps.index("mtp_max_1")] = "mtp_max_2"
                    report.update(mtp=2, mtp_limit=2)
        # 正式进程可在最终报告前输出 CPU 特性和预热信息。
        (folder / "stdout.log").write_text("Warmup...\n" + json.dumps(report))
    calls = replay + int(name == "extra_replay") - int(name == "missing_replay")
    if world == 1:
        lines = ["QWEN35_GRAPH ready gpu=0 rows=1 pages=22", "QWEN35_MTP 1 1 2 1 2 1 1 0 7",
                 f"QWEN35_GRAPH unloaded gpu=0 rows=1 replays={calls}"]
    else:
        lines = [line.replace("replays=2", f"replays={calls}") for line in events(world, "")]
        if name != "lost":
            lines.extend((path / "stderr.log").read_text().splitlines())

    for rank in range(world):
        if not (rank and name == "no_ready"):
            lines.append(f"QWEN35_VERIFY_GRAPH ready rank={rank} width={limit + 1}")
        first = 1 + int(name == "wrong_start" and rank > 0)
        width = 2 + int(name == "peer_width" and rank > 0)
        event = "eager" if short and name != "short_replay" else "replay"
        if not (rank and name in ("lost_verify", "short_missing")):
            lines.extend([f"QWEN35_VERIFY_GRAPH {event} rank={rank} start={first} width={width}"] *
                         (1 + int(name == "twice_verify")))
        if not (rank and name == "no_unload"):
            total = int(not short) + int(name == "wrong_replays" and rank > 0)
            lines.append(f"QWEN35_VERIFY_GRAPH unloaded rank={rank} width={limit + 1} replays={total}")
        if not replay or (rank and name == "peer_lost"):
            continue
        start = 3 if name == "out_of_range" else 2
        fields = [world if name == "wrong_rank" else rank, 1, 1 + int(name == "stale"), start,
                  start + int(name == "wrong_kv"), limit + int(name == "wrong_limit")]
        line = "QWEN35_MTP_DECODE " + " ".join(map(str, fields))
        lines.extend([line] * (1 + int(name == "duplicate")))
        if name != "missing_step":
            trace = path if world == 1 else path / f"rank_{rank}"
            data = struct.pack("=ffiii", float(name == "bad_input"), start, 3, start + int(name == "wrong_offset"), 3)
            (trace / f"graph_1_1_{start}_1_decode.bin").write_bytes(data)
    (path / "stderr.log").write_text("\n".join(lines))
    try:
        audit(directory, request, world, 8, str, row)
    except (RuntimeError, ValueError) as error:
        if not FIXTURES[name] or FIXTURES[name] not in str(error):
            raise
        row["expected_error"] = str(error)
    else:
        require(not FIXTURES[name], "missed invalid graph evidence")


if __name__ == "__main__":
    raise SystemExit(run_suite("MTP 精确验证图、变长回退与普通图", FIXTURES, (), DEVICE, fixture, audit, probe=probe,
                               device_backend="process/TP1,TP2,TP4"))

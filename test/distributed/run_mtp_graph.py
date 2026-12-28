#!/usr/bin/env python3
"""检查没有匹配验证图时保留候选执行 Eager，只有普通 Decode 使用单步图。"""

import json
import struct

import run_mtp_process as process
import run_mtp_tp as tp
from run_qwen35_batch import run_suite
from run_qwen35_graph import require
from run_qwen35_tp_graph import events

DEVICE = {f"tp{world}_{name}": (length, count, limit, 0)
          for world in (1, 2, 4) for name, length, count, limit in (
              ("plain", 128, 2, 3), ("one", 3, 7, 1), ("page", 127, 9, 4), ("chunk", 257, 7, 5))}
FIXTURES = {"all_kept": "", "tp1": "", "tp4": "", "rejected": "", "lost": "missing verification",
            "dropped": "uncovered input", "duplicate": "decode order", "wrong_kv": "history",
            "stale": "identity", "wrong_rank": "rank", "peer_lost": "different replay",
            "wrong_limit": "history", "out_of_range": "graph range", "overlap": "verification overlap",
            "no_graph": "mode", "extra_replay": "lifecycle", "missing_replay": "lifecycle",
            "missing_step": "graph steps", "bad_input": "graph input", "wrong_offset": "graph input"}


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
    row["eager_verifications"] = len(records)


def probe(args, directory, row, *, peer=False):
    """/** 在相同提示和分块下对照普通 Eager 与启用预测和普通图的进程路径。 */"""
    world = int(row["case"].split("_")[0][2:])
    request, vocab, decode = process.probe(args, directory, row, cases=DEVICE, world=world, graph=True)
    return request, world, vocab, decode


def fixture(directory, name, row):
    """/** 检查完整接受无回放、首位拒绝后补一步、重复回放和回退丢失的证据。 */"""
    mode = name if name == "tp4" else ("tp2" if name in ("all_kept", "overlap", "lost") else "reject")
    request, world = tp.build_mtp_fixture(directory, mode, row)
    path = directory / "mtp"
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
        (folder / "stdout.log").write_text(json.dumps(report))
    calls = replay + int(name == "extra_replay") - int(name == "missing_replay")
    if world == 1:
        lines = ["QWEN35_GRAPH ready gpu=0 rows=1 pages=22", "QWEN35_MTP 1 1 2 1 2 1 1 0 7",
                 f"QWEN35_GRAPH unloaded gpu=0 rows=1 replays={calls}"]
    else:
        lines = [line.replace("replays=2", f"replays={calls}") for line in events(world, "")]
        if name != "lost":
            lines.extend((path / "stderr.log").read_text().splitlines())

    for rank in range(world):
        if not replay or (rank and name == "peer_lost"):
            continue
        start = 3 if name == "out_of_range" else 2
        fields = [world if name == "wrong_rank" else rank, 1, 1 + int(name == "stale"), start,
                  start + int(name == "wrong_kv"), 1 + int(name == "wrong_limit")]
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
    raise SystemExit(run_suite("MTP 验证回退与普通图", FIXTURES, (), DEVICE, fixture, audit, probe=probe,
                               device_backend="process/TP1,TP2,TP4"))

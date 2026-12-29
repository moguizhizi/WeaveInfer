#!/usr/bin/env python3
"""缺少共同图规格时，对比原始批次的整组回退与显式普通前向。"""

import re
import struct
import sys

import numpy as np

from generation_alignment import compare_generation_all, validate_output
from qwen35_batch import SAMPLE, check_cache, generations, progress_file
from run_qwen35_batch import run_suite
from run_qwen35_batch_graph import run_checks
from run_qwen35_graph import require
from run_qwen35_progress import RANGE, cache_parts
from sampling_evidence import audit_sampling, record

DEVICE = {f"tp{world}_{count}": (world, count) for world in (2, 4) for count in (3, 5)}
FIXTURES = {**dict.fromkeys(DEVICE, ""), "missing_rank": "directories", "lost_order": "orders",
            "late_dispatch": "orders", "partial_graph": "orders", "extra_progress": "progress",
            "dropped": "progress", "shifted": "progress", "wrong_token": "wrong forward input",
            "duplicate_sample": "extra sample", "wrong_rank": "orders", "wrong_generation": "orders",
            "page_overwrite": "modified prior KV", "wrong_state": "wrong header", "missing_graph": "lifecycle",
            "replay": "lifecycle", "eager_replay": "lifecycle", "extra_graph": "graph traces",
            "reserved": "lifecycle", "extra_mapping": "mapping", "slot_change": "mapping", "extra_peer": "peer",
            "stale_run": "completion", "kv_warning": "", "conv_warning": "", "state_warning": ""}


def prompt(ctx):
    """/** 每条输入的起始 ID 和长度都不同，方便检查批内换序。 */"""
    return list(range(100 * ctx, 100 * ctx + ctx + 1))


def plan(count):
    """/** 固定一次 Prefill、一次倒序 Decode 和一次正序 Decode。 */"""
    owners = {i: (i, 1, i + 1) for i in range(1, count + 1)}
    batches = ([(i, 0, i + 1) for i in owners], [(i, i + 1, 1) for i in reversed(owners)],
               [(i, i + 2, 1) for i in owners])
    return owners, batches


def layouts(cfg, world):
    """/** 以全局模型配置独立还原每卡 KV 头、卷积通道、递归矩阵。KV 头不足时允许复制。 */"""
    kv, keys, values = (cfg[name] for name in ("num_key_value_heads", "linear_num_key_heads", "linear_num_value_heads"))
    require(kv > 0 and keys >= world and values >= keys and values % keys == 0, "layout")
    types = cfg.get("layer_types")
    order = "".join("L" if (types[i] == "linear_attention" if types else
                             (i + 1) % cfg["full_attention_interval"] != 0) else "F"
                    for i in range(cfg["num_hidden_layers"]))
    result = []
    for rank in range(world):
        kh = keys // world + int(rank < keys % world)
        vh = kh * (values // keys)
        local_kv = max(1, kv // world + int(rank < kv % world))
        matrix = (vh, cfg["linear_key_head_dim"], cfg["linear_value_head_dim"])
        channels = 2 * kh * matrix[1] + vh * matrix[2]
        result.append((order, (local_kv, cfg["head_dim"]), channels, matrix))
    return result


def orders(rank, batches):
    """/** 无匹配规格时要求每卡收到完整原始批次，图行数始终为零。 */"""
    for batch in batches:
        ctx, start, count = batch[0]
        names = [f"{rank} 0 {len(batch)}"]
        names += [f"{i:02x}{'00' * 15} {i} 1 {pos} {size}" for i, pos, size in batch]
        phase = "decode" if start else "prefill"
        yield f"order_{ctx}_1_{start}_{count}_{phase}.bin.txt", names


def lifecycle(path, world, count, side):
    """/** 核对各卡捕获的上限及所有规格的零回放记录，排除将原始批次拆小回放。 */"""
    events = side["events"] = [line for line in (path / "stderr.log").read_text().splitlines()
                               if re.match(r"QWEN35_(BATCH_|FOUR_)?GRAPH ", line)]
    if path.name == "eager":
        require(not events, "lifecycle eager")
        return
    require(len(events) == world * 6, "lifecycle count")
    for rank in range(world):
        lines = [line for line in events if f" gpu={rank} " in line]
        require(len(lines) == 6, "lifecycle rank")
        header = re.fullmatch(rf"QWEN35_GRAPH ready gpu={rank} rows=1 pages=(\d+)", lines[0])
        require(header and int(header[1]) >= 16, "lifecycle ready")
        pages = int(header[1])
        match = re.fullmatch(rf"QWEN35_FOUR_GRAPH ready gpu={rank} pages={pages} padding_page=(-?\d+)", lines[2])
        require(match and int(match[1]) in ((-1,) if count == 3 else (-1, pages)), "lifecycle padding")
        require(lines[1] == f"QWEN35_BATCH_GRAPH ready gpu={rank} rows=2 pages={pages}" and lines[3:] == [
            f"QWEN35_GRAPH unloaded gpu={rank} rows=1 replays=0",
            f"QWEN35_BATCH_GRAPH unloaded gpu={rank} rows=2 replays=0",
            f"QWEN35_FOUR_GRAPH unloaded gpu={rank} exact=0 padded=0"], "lifecycle replay")


def inspect(path, world, count, vocab, decode, side):
    """/** 检查每条计划只有一次完整执行、一次逐项回执及唯一采样。 */"""
    owners, batches = plan(count)
    tag = path.name + ("_three" if count == 3 else "_five")
    require(side["exit_code"] == 0 and f"QWEN35_FALLBACK_PASS {tag} tp={world}" in
            (path / "stdout.log").read_text().splitlines(), "completion")
    lifecycle(path, world, count, side)
    steps = [item for batch in batches for item in batch]
    lines = (path / "results.txt").read_text().splitlines()
    require([list(map(int, line.split()[:-1])) for line in lines] == [[i, 1, pos + n] for i, pos, n in steps],
            "progress")
    records = generations(path, vocab, decode, batches=batches, owners=owners, inputs=prompt,
                          outputs=dict.fromkeys(owners, 3))
    for output in records.values():
        validate_output(output, 5)
    audit_sampling(path, (record(i, 1, i, pos + n - i, 0, 1, 0) for i, pos, n in steps), side)
    mappings = set(path.glob("mapping_*"))
    for i, pos, n in steps:
        trace = path / f"mapping_{i}_1_{pos + n - i}.txt"
        require(trace in mappings and trace.read_text().split() == [str(i - 1 if pos else -1), str(i - 1)], "mapping")
        mappings.remove(trace)
    require(not mappings, "mapping files")
    require(set(path.glob("rank_*")) == {path / f"rank_{rank}" for rank in range(world)}, "directories")
    for rank in range(world):
        peer = path / f"rank_{rank}"
        require(not any(peer.glob("graph_*")), "graph traces")
        require(not any(peer.glob("sample_*")), "peer sample")
        require({f.name: f.read_text().splitlines() for f in peer.glob("order_*")} ==
                dict(orders(rank, batches)), "orders")
        require({f.name for f in peer.glob("progress_*")} ==
                {progress_file(*step, owners=owners) for step in steps}, "progress files")
    return records


def audit(directory, layout, count, vocab, decode, row):
    """/** 对同一逻辑位置、相同 Token 历史比较各卡的三类状态和独立的输出轨迹。 */"""
    owners, _ = plan(count)
    world = len(layout)
    row.update(world=world, rows=count)
    eager, graph = (inspect(directory / label, world, count, vocab, decode, row[label]) for label in ("eager", "graph"))
    row["alignment"] = {ctx: compare_generation_all(graph[ctx], eager[ctx]) for ctx in owners}
    require(all(item["status"] == "PASS" for item in row["alignment"].values()), "alignment")
    row["cache"] = []
    for rank, spec in enumerate(layout):
        peer = f"rank_{rank}"
        row["cache"].append({i: check_cache(directory / "graph" / peer, spec, i, {0: eager[i], i: graph[i]},
            reference=0, segments=[(0, i + 1), (i + 1, 1), (i + 2, 1)], owners=owners,
            comparison_dir=directory / "eager" / peer) for i in owners})


def probe(args, directory, row, *, peer=False):
    """/** 正式进程组加载五个槽，三行禁用补齐，五行超出共同四行上限。 */"""
    world, count = DEVICE[row["case"]]
    config, decode = run_checks(args, directory, row, world=world, fallback=count)
    return layouts(config, world), count, config["vocab_size"], decode


def build_run(path, layout, count, fault, row):
    """/** 独立构造每卡状态记录，模拟各卡头数不同以及一张卡上的回退错误。 */"""
    path.mkdir()
    owners, batches = plan(count)
    world = len(layout)
    row[path.name] = dict(exit_code=int(fault == "stale_run"))
    tag = path.name + ("_three" if count == 3 else "_five")
    (path / "stdout.log").write_text(f"QWEN35_FALLBACK_PASS {tag} tp={world}")
    events, lines = [], []
    for rank, (layers, kv, channels, matrix) in enumerate(layout):
        peer = path / f"rank_{rank}"
        peer.mkdir()
        if path.name == "graph" or fault == "eager_replay":
            events += [f"QWEN35_GRAPH ready gpu={rank} rows=1 pages=16",
                       f"QWEN35_BATCH_GRAPH ready gpu={rank} rows=2 pages=16",
                       f"QWEN35_FOUR_GRAPH ready gpu={rank} pages=16 padding_page={16 if fault == 'reserved' else -1}",
                       f"QWEN35_GRAPH unloaded gpu={rank} rows=1 replays={int(fault == 'replay')}",
                       f"QWEN35_BATCH_GRAPH unloaded gpu={rank} rows=2 replays=0",
                       f"QWEN35_FOUR_GRAPH unloaded gpu={rank} exact=0 padded=0"]
        for name, text in orders(rank, batches):
            (peer / name).write_text("\n".join(text))
        for step, batch in enumerate(batches, 1):
            for i, pos, n in batch:
                token = i * 10 + step
                identity = bytes([i]) + bytes(15)
                if not rank:
                    lines.append(f"{i} 1 {pos + n + int(fault == 'shifted')} {token}")
                    scores = -np.arange(1024, dtype=np.float32)
                    scores[token] = 2
                    (path / f"sample_{i}_1_{step}.bin").write_bytes(SAMPLE.pack(identity, token) + scores.tobytes())
                    file, data = record(i, 1, i, step, 0, 1, 0)
                    (path / file).write_bytes(data)
                    (path / f"mapping_{i}_1_{step}.txt").write_text(f"{i - 1 if pos else -1} {i - 1}")
                with (peer / progress_file(i, pos, n, owners=owners)).open("xb") as stream:
                    stream.write(RANGE.pack(identity, i, 1, pos, pos + n))
                    ids = [token - 1 + int(fault == "wrong_token")] if pos else prompt(i)
                    stream.write(struct.pack(f"={n}I", *ids))
                    for layer, kind in enumerate(layers):
                        for part, fmt, header, shape in cache_parts(kind, layer, pos + n, kv, channels, matrix):
                            arr = np.arange(np.prod(shape), dtype=np.float16).reshape(shape) + rank + i
                            if rank == world - 1 and step == 3 and i == 1:
                                if fault == "page_overwrite" and part == "K":
                                    arr.flat[0] += 1
                                if fault == "wrong_state" and part == "state":
                                    header = (layer + 1, *header[1:])
                                if fault == {"K": "kv_warning", "conv": "conv_warning", "state": "state_warning"}.get(part):
                                    arr.flat[-1] += 1
                            stream.write(fmt.pack(*header))
                            stream.write(arr.tobytes())
    (path / "stderr.log").write_text("\n".join(events[int(fault == "missing_graph"):]))
    (path / "results.txt").write_text("\n".join(lines[int(fault == "dropped"):]))
    order = peer / list(dict(orders(world - 1, batches)))[1]
    if fault == "lost_order":
        order.unlink()
    if fault in ("partial_graph", "wrong_rank", "wrong_generation"):
        raw = order.read_text().splitlines()
        if fault == "partial_graph":
            raw[0] = f"{world - 1} 4 {count}"
        if fault == "wrong_rank":
            raw[0] = f"0 0 {count}"
        if fault == "wrong_generation":
            raw[1] = raw[1].replace(f" {count} 1 ", f" {count} 2 ")
        order.write_text("\n".join(raw))
    for key, target in (("late_dispatch", peer / "order_extra"), ("extra_progress", peer / "progress_x"),
                        ("duplicate_sample", path / "sample_x"), ("extra_graph", peer / "graph_x"),
                        ("extra_mapping", path / "mapping_x"), ("extra_peer", peer / "sample_x")):
        if fault == key:
            target.touch()
    if fault == "missing_rank":
        peer.rename(path / "absent")
    if fault == "slot_change":
        (path / "mapping_1_1_2.txt").write_text("0 2")


def fixture(directory, name, row):
    """/** 覆盖头数不整除、KV 复制及结果、状态、提交顺序异常。 */"""
    world, count = DEVICE.get(name, (2, 3))
    layout = layouts(dict(num_key_value_heads=2, head_dim=2, linear_num_key_heads=5, linear_num_value_heads=10,
                          linear_key_head_dim=2, linear_value_head_dim=3, num_hidden_layers=2,
                          full_attention_interval=2), world)
    target = "eager" if name == "eager_replay" else "graph"
    for label in ("eager", "graph"):
        build_run(directory / label, layout, count, name if label == target else "", row)
    try:
        audit(directory, layout, count, 1024, str, row)
    except ValueError as exc:
        if not FIXTURES[name] or FIXTURES[name] not in str(exc):
            raise
        row["expected_error"] = str(exc)
    else:
        require(not FIXTURES[name], "missed invalid fallback")
        warnings = [(r, i) for r, cache in enumerate(row["cache"]) for i, entry in cache.items()
                    if entry["numeric_status"] == "WARNING"]
        require(warnings == ([(world - 1, 1)] if name.endswith("_warning") else []), "tensor verdict")


if __name__ == "__main__":
    sys.exit(run_suite("稠密 TP 无兼容图时整批普通前向", FIXTURES, (), DEVICE, fixture, audit, probe=probe,
                       device_backend="process/TP2,TP4 graph fallback"))

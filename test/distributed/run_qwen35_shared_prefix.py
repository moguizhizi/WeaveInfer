#!/usr/bin/env python3
"""两请求从同一整页继续，退出、重复归还、再领取及清理均不能改变另一请求。"""

from functools import partial
import math
import struct
import sys

import numpy as np

from generation_alignment import compare_generation_all
from qwen35_batch import SAMPLE, check_cache, generations, progress_file
from run_qwen35_batch import LAYOUT, native, run_suite
from run_qwen35_index import audit as audit_indices
from run_qwen35_peer import REASONS, SEGMENTS
from run_qwen35_progress import RANGE, cache_parts, tensor

# 本卡上下文号映射到 UUID 首字节、代次和输入长度。4 只验证恢复，未执行前向。
OWNERS = {1: (4, 1, 129), 2: (1, 1, 129), 3: (2, 1, 130), 4: (5, 1, 129), 5: (3, 1, 130)}
BATCHES = (((1, 0, 128),), ((3, 128, 2), (2, 128, 1)), ((3, 130, 1),),
           ((3, 131, 1),)) + tuple(((5, *part),) for part in SEGMENTS)
# 阶段名、活跃槽数、活动物理页数、线性状态份数（含空闲槽和只读快照）。
STAGES = (("seed", 0, 0, 2), ("restored", 2, 1, 3), ("suffix", 2, 3, 3), ("retired", 1, 2, 3),
          ("probe", 2, 2, 3), ("cleared", 1, 2, 2), ("released", 0, 0, 2))
FIXTURES = {
    "length": "", "cancel": "", "error": "", "not_shared": "missing physical",
    "tail_alias": "shared writable", "remap": "changed live", "snapshot": "modified snapshot",
    "history": "modified prior KV", "extra_page": "wrong usage", "lost_state": "wrong usage",
    "leak": "wrong usage", "bad_reason": "release evidence", "duplicate": "release evidence",
    "bad_input": "retiring input", "missing": "missing or extra", "truncated": "snapshot",
    "sample": "wrong sample identity", "reject": "rejection evidence", "query": "query evidence",
    "late_release": "execution order", "extra_forward": "execution order",
    "missing_reuse": "state reuse", "moved_buffer": "state reuse", "wrong_slot": "state reuse",
    "duplicate_reuse": "state reuse", "lost_idle": "wrong usage", "counted_twice": "wrong usage",
}


def prompt(ctx):
    """/** A 和 B 只共享首个完整页。 */"""
    return list(range(1000, 1128)) + ([2000] if ctx == 2 else [1128, 1129][:OWNERS[ctx][2] - 128])


def identity(ctx):
    return bytes([OWNERS[ctx][0]]) + bytes(15)


def release_events(mode):
    """/** 只记录真实收尾，第二次归还 A 不允许再产生一次释放。 */"""
    rows = [(1, 4, 128, 1, 0, 0), (2, REASONS[mode], 129, 2, 1, 2), (4, 4, 128, 1, 1, 2),
            (3, 3, 132, 2, 0, 0), (5, 3, 132, 2, 0, 0)]
    return [f"QWEN35_RELEASE {identity(ctx).hex()} 1 {ctx} {reason} {end} {held} {slots} {pages}"
            for ctx, reason, end, held, slots, pages in rows]


def execution_events(layers, releases):
    """/** 只读探针不参与前向，A 和探针均须在 B 继续 Decode 之前退出。 */"""
    visited = ",".join(f"{i}{kind}" for i, kind in enumerate(layers))
    events = [f"QWEN35_LAYERS plan={layers}"]
    after = {0: releases[:1], 1: releases[1:3], 3: releases[3:4], 7: releases[4:]}
    for rnd, batch in enumerate(BATCHES):
        for ctx, start, count in batch:
            phase = "prefill" if start < OWNERS[ctx][2] else "decode"
            events.append(f"QWEN35_LAYERS context={ctx} generation=1 phase={phase} start={start} "
                          f"count={count} layers={visited}")
        events.extend(after.get(rnd, ()))
    return events


def check_usage(directory, layout, row):
    """/** 检查物理页、私有状态及快照的独立计费。清空索引后仍需保留 B 的状态。 */"""
    layers, _, channels, matrix = layout
    name, mode = row["case"], row["exit_mode"]
    stdout = (directory / f"{name}.stdout.log").read_text().splitlines()
    stderr = (directory / f"{name}.stderr.log").read_text().splitlines()
    releases = [s for s in stderr if s.startswith("QWEN35_RELEASE ")]
    if releases != release_events(mode):
        raise ValueError("wrong release evidence")
    events = [s for s in stderr if s.startswith(("QWEN35_LAYERS", "QWEN35_RELEASE"))]
    if events != execution_events(layers, releases):
        raise ValueError("wrong execution order")
    if [s for s in stdout if s.startswith("QWEN35_QUERY ")] != [
            "QWEN35_QUERY 2 2 mismatch", "QWEN35_QUERY 1 1 missing", "QWEN35_QUERY 2 1 live 130 1 2"]:
        raise ValueError("wrong query evidence")
    if [s for s in stdout if s.startswith("QWEN35_PEER_REJECTED")] != (
            ["QWEN35_PEER_REJECTED 1 1"] if mode == "error" else []):
        raise ValueError("wrong rejection evidence")

    # 首次归还 1 后，2 复用槽 0。2 释放后 4 复用同一槽。3 最后释放，5 应复用槽 1。
    row["state_reuse"] = observed = [
        list(map(int, line.split()[1:])) for line in stderr
        if line.startswith("QWEN35_STATE_REUSE ")]
    count = 2 * layers.count("L")
    if observed != [[0, ctx, slot, count, count] for ctx, slot in ((2, 0), (4, 0), (5, 1))]:
        raise ValueError(f"invalid state reuse: {observed}")

    usage = [line.split()[1:] for line in stdout if line.startswith("QWEN35_SHARED ")]
    if len(usage) != len(STAGES):
        raise ValueError("missing usage evidence")
    row.update(usage=usage, releases=releases)
    kv_bytes = int(usage[0][3])
    for side, (stage, slots, pages, count) in zip(usage, STAGES):
        copies = count * layers.count("L")
        if kv_bytes <= 0 or side[0] != stage or list(map(int, side[1:])) != [
                slots, pages, kv_bytes, copies * channels * 4 * 2, copies * math.prod(matrix) * 2]:
            raise ValueError(f"wrong usage at {stage}: {side}")


def check_snapshots(directory, layout):
    """/** 校验三次领取都逐字节复制了原始已发布状态，并检查 A 没有改写首个 KV 页。 */"""
    layers, kv, channels, matrix = layout
    expected = {progress_file(*item, owners=OWNERS) for batch in BATCHES for item in batch}
    expected.update(f"restore_{ctx}_1.bin" for ctx in (2, 3, 4))
    if {p.name for pattern in ("progress_*", "restore_*") for p in directory.glob(pattern)} != expected:
        raise ValueError("missing or extra cache records")
    seed = directory / progress_file(1, 0, 128, owners=OWNERS)
    with seed.open("rb") as original:
        if original.read(RANGE.size) != RANGE.pack(identity(1), 1, 1, 0, 128):
            raise ValueError("wrong publisher")
        if original.read(512) != struct.pack("=128I", *prompt(1)[:128]):
            raise ValueError("wrong publisher input")
        for ctx in (2, 3, 4):
            original.seek(RANGE.size)
            with (directory / f"restore_{ctx}_1.bin").open("rb") as restored:
                if restored.read(RANGE.size) != RANGE.pack(identity(ctx), ctx, 1, 0, 128):
                    raise ValueError("wrong snapshot identity")
                while chunk := original.read(1024 * 1024):
                    if chunk != restored.read(len(chunk)):
                        raise ValueError(f"modified snapshot ctx={ctx}")
                if restored.read(1):
                    raise ValueError("unexpected snapshot data")
        original.seek(RANGE.size + 512)
        with (directory / progress_file(2, 128, 1, owners=OWNERS)).open("rb") as suffix:
            if (suffix.read(RANGE.size) != RANGE.pack(identity(2), 2, 1, 128, 129) or
                    suffix.read(4) != struct.pack("=I", 2000)):
                raise ValueError("wrong retiring input")
            for i, kind in enumerate(layers):
                def parts(end):
                    return cache_parts(kind, i, end, kv, channels, matrix)
                for left, right in zip(parts(128), parts(129)):
                    old = tensor(original, *left[1:], f"seed {i}", allow_vk=left[0] == "state")
                    new = tensor(suffix, *right[1:], f"A {i}", allow_vk=right[0] == "state")
                    if kind == "F" and not np.array_equal(old.view(np.uint16), new[:128].view(np.uint16)):
                        raise ValueError("modified prior KV")
            if original.read(1) or suffix.read(1):
                raise ValueError("trailing prefix data")


def audit(directory, layout, vocab, decode, row):
    """/** 按实际前向、物理页面、快照、收尾回执和独立生成证据联合核实 B 的续算。 */"""
    row.setdefault("exit_mode", row["case"])
    check_usage(directory, layout, row)
    row["compared_steps"] = audit_indices(directory, layout[0], vocab, batches=BATCHES, requests=OWNERS,
                                         retire={1: 1, 2: 2, 4: 3}, shared=(1, {2, 3}))
    check_snapshots(directory, layout)
    records = generations(directory, vocab, decode, batches=BATCHES, owners=OWNERS, inputs=prompt, outputs={3: 3, 5: 3})
    row.update(retired_tokens=records[2]["token_ids"], mixed=records[3]["token_ids"], solo=records[5]["token_ids"],
               generation=compare_generation_all(records[3], records[5]))
    for field in ("exact_status", "top5_status", "top5_near_tie_status", "accepted_by", "warning_count", "policy_version"):
        row[field] = row["generation"].get(field)
    row.update(check_cache(directory, layout, 3, records, reference=5, segments=SEGMENTS, owners=OWNERS,
                           restored={3: directory / "restore_3_1.bin"}))
    if row["generation"]["status"] != "PASS":
        raise ValueError("peer generation failed")


def data_file(path, ctx, start, ids, fault):
    """/** 写入模拟 GPU 采集记录，前缀使用一致的位模式。 */"""
    end = start + len(ids)
    with path.open("xb") as stream:
        stream.write(RANGE.pack(identity(ctx), ctx, 1, start, end))
        stream.write(struct.pack(f"={len(ids)}I", *ids))
        for i, kind in enumerate(LAYOUT[0]):
            for label, fmt, header, shape in cache_parts(kind, i, end, *LAYOUT[1:]):
                data = np.arange(math.prod(shape), dtype=np.float16)
                if fault == "snapshot" and ctx == 4 and label == "conv":
                    data[0] += 1
                if fault == "history" and ctx == 3 and start == 130 and label == "K":
                    data[0] += 1
                stream.write(fmt.pack(*header))
                stream.write(data.tobytes())


def fixture(directory, name, row):
    """/** 每个故障只改变一份独立证据，拒绝原因必须能定位到该证据。 */"""
    mode = name if name in REASONS else "error" if name == "reject" else "cancel"
    row["exit_mode"] = mode
    lines = ["QWEN35_QUERY 2 2 mismatch", "QWEN35_QUERY 1 1 missing", "QWEN35_QUERY 2 1 live 130 1 2"]
    if name == "query":
        lines.pop()
    if mode == "error" and name != "reject":
        lines.append("QWEN35_PEER_REJECTED 1 1")
    for stage, slots, pages, copies in STAGES:
        pages += int(name == "extra_page" and stage == "suffix")
        copies -= int(name == "lost_state" and stage == "cleared")
        copies += int(name == "leak" and stage == "released")
        copies -= int(name == "lost_idle" and stage == "retired")
        copies += int(name == "counted_twice" and stage == "restored")
        lines.append(f"QWEN35_SHARED {stage} {slots} {pages} 65536 {copies * 24} {copies * 12}")
    releases = release_events("length" if name == "bad_reason" else mode)
    events = execution_events(LAYOUT[0], releases)
    i = events.index(releases[1])
    if name == "duplicate":
        events.insert(i, releases[1])
    if name == "late_release":
        events[i:i+3] = [events[i+2], releases[1], releases[2]]
    if name == "extra_forward":
        events.insert(i+1, events[i-1])
    (directory / f"{name}.stdout.log").write_text("\n".join(lines))
    count = 2 * LAYOUT[0].count("L")
    reuse = [f"QWEN35_STATE_REUSE 0 {ctx} {slot} {count} {count}" for ctx, slot in ((2, 0), (4, 0), (5, 1))]
    if name == "missing_reuse":
        reuse.pop()
    if name == "moved_buffer":
        reuse[1] = f"QWEN35_STATE_REUSE 0 4 0 {count - 1} {count}"
    if name == "wrong_slot":
        reuse[2] = f"QWEN35_STATE_REUSE 0 5 0 {count} {count}"
    if name == "duplicate_reuse":
        reuse.append(reuse[1])
    (directory / f"{name}.stderr.log").write_text("\n".join(events + reuse))
    for ctx in (2, 3, 4):
        path = directory / f"restore_{ctx}_1.bin"
        data_file(path, ctx, 0, prompt(ctx)[:128], name)
        if ctx == 4 and name == "missing":
            path.unlink()
        if ctx == 3 and name == "truncated":
            path.write_bytes(path.read_bytes()[:-1])

    replies = []
    for batch in BATCHES:
        offset = 0
        for ctx, start, count in batch:
            tag, _, length = OWNERS[ctx]
            end = start + count
            step = end - length + 1
            previous = 30 + step - 1 if start >= length else 0
            ids = [previous] if start >= length else prompt(ctx)[start:end]
            data_file(directory / progress_file(ctx, start, count, owners=OWNERS), ctx, start,
                      [0] if ctx == 2 and name == "bad_input" else ids, name)
            pages = [0] if end == 128 else [0, 2 if ctx == 3 else 1]
            if name == "tail_alias" and ctx == 3:
                pages[1] = 1
            if name == "not_shared" and ctx == 2:
                pages[0] = 3
            if name == "remap" and ctx == 3 and start == 130:
                pages[1] = 4
            header = f"{identity(ctx).hex()} 1 {ctx} {offset} {start} {count} {previous}"
            mapping = " ".join(map(str, pages * 2))
            (directory / f"index_{ctx}_{start}.txt").write_text(f"{header}\n0 L 0 1\n1 F {mapping}\n")
            offset += count
            token = 30 + step if step > 0 else 0
            replies.append(f"{tag} 1 {end} {token}")
            if token:
                values = np.zeros(4096, dtype=np.float32)
                values[token] = 1
                key = bytes(16) if name == "sample" and ctx == 3 else identity(ctx)
                (directory / f"sample_{ctx}_1_{step}.bin").write_bytes(SAMPLE.pack(key, token) + values.tobytes())
    (directory / "results.txt").write_text("\n".join(replies))
    try:
        audit(directory, LAYOUT, 4096, str, row)
    except ValueError as error:
        if not FIXTURES[name] or FIXTURES[name] not in str(error):
            raise
        row["detected"] = str(error)
    else:
        if FIXTURES[name] or row["accepted_by"] != "exact" or row["failed_elements"]:
            raise AssertionError("incorrect shared prefix verdict")


if __name__ == "__main__":
    sys.exit(run_suite("单卡共享前缀退出与续算", FIXTURES, (), REASONS, fixture, audit,
                       peer=True, probe=partial(native, shared=True)))

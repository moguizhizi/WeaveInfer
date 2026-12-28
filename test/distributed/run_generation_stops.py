#!/usr/bin/env python3
"""单卡常驻会话中途结束一个请求，检查提前提交、撤销、其余行续算和各自的采样槽。"""

from types import SimpleNamespace
import struct

from qwen35_batch import SAMPLE
from run_generation_budget import audit_budget, audit_continuations
from run_generation_rounds import audit_samples, collect_device, require
from run_qwen35_batch import run_suite

FIXTURES = {
    "first": "", "middle": "", "last": "", "no_skip": "worker mask", "wrong_mask": "worker mask",
    "wrong_width": "worker mask", "foreign": "after EOS", "generation": "skip identity",
    "step": "skip identity", "computed": "skip progress", "accepted": "skip progress",
    "sample_again": "after EOS", "late_result": "after EOS", "unsubmitted": "missing continuation",
    "no_adopt": "missing adoption", "wrong_member": "continuation owners", "missing_peer": "peer frame",
    "charged": "continuation budget", "peer_slot": "device mapping", "peer_replaced": "device mapping",
    "sample_after_stop": "extra device row", "no_mapping": "missing device row",
    "wrong_stop": "EOS output", "disabled_stop": "EOS output", "bad_reason": "EOS output",
    "duplicate_id": "ambiguous request", "missing_sample": "missing device row",
    "full_record": "", "wrong_calibration": "wrong EOS calibration", "orphan_mapping": "extra mapping",
}
PROGRESS = "WEAVEINFER_GENERATION_PROGRESS"


def verify_stop(log, row, budget):
    """/**
     * 用同一请求的 UUID、资源代次和生成步把提交、EOS、跳过和同批有效帧关联起来。
     * @param log 含协调器和 Worker 记录的单次会话标准错误。
     * @param row 保留请求结果、逐轮预算与提前计划。三请求中只有 A 提前结束。
     * @param budget 启动时实际确认的每轮 Token 上限。
     */"""
    target, b, c = row["batch"]
    members = {r["id"] for r in (target, b, c)}
    require(len(members) == 3 and len({r["uuid"] for r in row["batch"]}) == 3, "ambiguous request")
    ids = target["request"]["eos_token_ids"]
    require(len(ids) == 1 and target["token_ids"] == ids and target["finish_reason"] == "eos" and
            target["request"]["max_new_tokens"] > 1, "EOS output")
    length = len(target["request"]["token_ids"])

    # 提前采用记录中的轮号是此前已提交的轮数，正好等于本轮预算数组下标。
    adopted = [turn for turn, kind, rid, gen, phase, start, count, step, _ in row["continuations"]
               if rid == target["id"] and kind == "adopt" and
               (gen, phase, start, count, step) == (1, "decode", length, 1, 2)]
    require(len(adopted) == 1 and 0 < adopted[0] < len(row["budgets"]), "missing adoption")
    turn = adopted[0]
    expected = []
    pos = peer_frame = None
    for index, events in enumerate(row["budgets"]):
        planned = [rid for kind, rid, *_ in events if kind == "planned"]
        require(not any(e[0] == "withdrawn" for e in events), "unexpected withdrawal")
        count, tokens = len(planned), budget - events[-1][3]
        if index == turn:
            require(count == 3 and set(planned) == members, "continuation owners")
            require(tokens == count, "continuation budget")
            pos = planned.index(target["id"])
            peer_frame = len(expected)
            # 计划预扣三行，实际执行的两个同伴各消费一个 Decode 位置。
            count -= 1
            tokens -= 1
        if count > 1:
            expected.append((count, tokens))

    frames, masks, progress = [], [], []
    for line in log.splitlines():
        if line.startswith("WEAVEINFER_GENERATION_BATCH "):
            count, prefills, size = map(int, line.split()[1:])
            require(2 <= count <= 3 and 0 <= prefills <= count and count <= size <= budget, "invalid frame")
            frames.append((count, prefills, size))
        elif line.startswith(("WEAVEINFER_AHEAD completed ", "WEAVEINFER_TP_AHEAD 0 completed ")):
            seq, count, mask = map(int, line.split()[-3:])
            require(seq > 0 and 1 <= count <= 3 and 0 <= mask < 1 << count, "invalid skip")
            if mask and count > 1:
                masks.append((count, mask))
        elif line.startswith(f"{PROGRESS} {target['uuid']} "):
            _, _, gen, event, phase, *values = line.split()
            start, count, step, planned, computed, generated, token = map(int, values)
            if step or event in ("skip", "discard"):
                progress.append((event, int(gen), phase, start, count, step, planned, computed, generated, token))
    row.update(frames=frames, masks=masks, target_progress=progress, skip_round=turn, skip_position=pos)
    require(masks == [(3, 1 << pos)], "worker mask")
    require([(count, size) for count, _, size in frames] == expected, "peer frame")
    require(frames[peer_frame] == (2, 0, 2), "peer frame")
    require([event[0] for event in progress[:2]] == ["submit", "submit"], "missing continuation")
    require([event[0] for event in progress[2:]] == ["forward", "sample", "skip"], "after EOS")
    first, offered, forward, sampled, skipped = progress
    require(first[1:6] == forward[1:6] == sampled[1:6] and first[1:3] == (1, "prefill") and
            first[3] + first[4] == length and first[5] == 1 and sampled[7:] == (length, 1, ids[0]), "EOS output")
    require(offered[1:6] == skipped[1:6] == (1, "decode", length, 1, 2), "skip identity")
    require(offered[6] == length + 1 and skipped[6:] == (length + 1, length, 1, -1), "skip progress")


def verify_slots(directory, row, *, late=None):
    """/**
     * 核对参批三行的设备槽归属和每一步来源。命中 EOS 的 A 不应留下第二行采样。
     * @param directory 保存逐步采样头、分数和映射的独立目录。
     * @param row 保存全部请求和结果。独立生成与并发生成允许复用同一物理槽。
     * @param late 可选的已计算但迟到的目标请求，设备应保留两行证据，单独核对交付数量。
     */"""
    keys = {r["uuid"]: r for r in row["batch"]}
    expected = {(uuid, step) for uuid, r in keys.items() for step in range(1, len(r["token_ids"]) + 1)}
    if late is not None:
        require(late["uuid"] not in keys, "ambiguous request")
        keys[late["uuid"]] = late
        expected.update((late["uuid"], step) for step in (1, 2))
    owners = row["owners"] = {}
    mappings = set()
    for path in sorted(directory.glob("sample_*.bin")):
        mapping = directory / (path.stem.replace("sample_", "mapping_", 1) + ".txt")
        require(mapping.is_file(), "missing device row")
        mappings.add(mapping)
        with path.open("rb") as f:
            uuid = SAMPLE.unpack(f.read(SAMPLE.size))[0].hex()
        if uuid not in keys:
            continue
        _, ctx, gen, step = path.stem.split("_")
        key = (uuid, int(step))
        require(key in expected, "extra device row")
        expected.remove(key)
        source, slot = map(int, mapping.read_text().split())
        owner = owners.setdefault(uuid, [int(ctx), slot])
        require(int(ctx) > 0 and gen == "1" and owner == [int(ctx), slot] and
                0 <= slot < 3 and source == (-1 if int(step) == 1 else slot), "device mapping")
    require(not expected, "missing device row")
    require(mappings == set(directory.glob("mapping_*.txt")), "extra mapping")
    require(len({v[1] for v in owners.values()}) == len({v[0] for v in owners.values()}) == 3, "device mapping")


def device(directory, vocab, tokenizer, row):
    """/** 检查正式会话的调度、逐步输入、采样结果及停止条件，保留三条独立生成对照。 */"""
    log = (directory / "session" / "native.stderr.log").read_text()
    active = row["ready"]["startup_attempts"][-1]
    slots, tokens = active["max_batch"], active["max_batched_tokens"]
    row["budgets"] = audit_budget(log, (slots, tokens, row["ready"]["kv_capacity"]["max_available_pages"], slots))
    row["continuations"] = audit_continuations(log)
    verify_stop(log, row, tokens)
    verify_slots(directory, row)
    audit_samples(directory, vocab, tokenizer, row, stop_first=True)


def probe(args, directory, row, *, peer=False):
    """/** 仅使用已有正式可执行文件启动单卡会话。 */"""
    return collect_device(args, directory, row)


def full_records(directory, row, log, fault):
    """/** 生成含校准、独立请求、并发请求、预算与完整小词表的合成证据，调用同一设备判定入口。 */"""
    row["ready"] = dict(startup_attempts=[dict(max_batch=3, max_batched_tokens=17)],
                        kv_capacity=dict(max_available_pages=4))
    solo = row["solo"] = []
    for ctx, item in enumerate(row["batch"], 4):
        item.update(status="PASS", steps=[])
        item["request"].update(temperature=0, top_k=0, top_p=1)
        solo.append(dict(item, id=ctx, uuid=bytes([ctx] * 16).hex()))
    pilot = row["calibration"] = dict(solo[0], id=7, uuid=bytes([7] * 16).hex(),
                                      token_ids=[5 if fault == "wrong_calibration" else 4], finish_reason="length",
                                      request=dict(solo[0]["request"], max_new_tokens=1, eos_token_ids=[]))
    for ctx, item in enumerate([*row["batch"], *solo, pilot], 1):
        for step, token in enumerate(item["token_ids"], 1):
            scores = [float(i == token) for i in range(8)]
            stem = f"{ctx}_1_{step}"
            data = SAMPLE.pack(bytes.fromhex(item["uuid"]), token) + struct.pack("=8f", *scores)
            (directory / f"sample_{stem}.bin").write_bytes(data)
            if ctx > 3:
                (directory / f"mapping_{stem}.txt").write_text(f"{-1 if step == 1 else 0} 0\n")

    lines = []
    for i, events in enumerate(row["budgets"]):
        if i:
            lines.append("WEAVEINFER_CONTINUATION draft 1 1 decode 3 1 2 10")
            lines.append("WEAVEINFER_CONTINUATION adopt 1 1 decode 3 1 2 20")
        for entry in events:
            lines.append("WEAVEINFER_GENERATION_BUDGET " + " ".join(map(str, entry)))
    session = directory / "session"
    session.mkdir()
    (session / "native.stderr.log").write_text("\n".join([*lines, log]))
    device(directory, 8, SimpleNamespace(decode=str), row)


def fixture(directory, name, row):
    """/** 独立构造三请求记录，每项只改变一个条件。合成头只用于检查行归属，不作数值对照。 */"""
    a, b, c = row["batch"] = [
        dict(id=i, uuid=bytes([i] * 16).hex(), request=dict(token_ids=[1, 2, 3], max_new_tokens=2,
             eos_token_ids=[4] if i == 1 else []), token_ids=[4] if i == 1 else [5, 6],
             finish_reason="eos" if i == 1 else "length") for i in (1, 2, 3)]
    pos = {"middle": 1, "last": 2}.get(name, 0)
    order = [2, 3]
    order.insert(pos, 1)
    if name == "wrong_member":
        order[2] = 4
    first = [["planned", rid, 0, 17 - 3 * i, 1, 0] for i, rid in enumerate(order, 1)]
    later = [["planned", rid, 0, 17 - i, 1, 0] for i, rid in enumerate(order, 1)]
    row["budgets"] = [first + [["submit", 0, 0, 8, 1, 0]],
                      later + [["submit", 0, 0, 15 if name == "charged" else 14, 1, 0]]]
    row["continuations"] = [] if name == "no_adopt" else [[1, "adopt", 1, 1, "decode", 3, 1, 2, 10]]
    mask = {"no_skip": 0, "wrong_mask": 2}.get(name, 1 << pos)
    records = ["WEAVEINFER_GENERATION_BATCH 3 3 9",
               f"WEAVEINFER_AHEAD completed 4 {2 if name == 'wrong_width' else 3} {mask}"]
    if name != "missing_peer":
        records.append("WEAVEINFER_GENERATION_BATCH 2 0 2")
    identity = f"{PROGRESS} {a['uuid']} 1 "
    records.append(identity + "submit prefill 0 3 1 3 0 0 -1")
    if name != "unsubmitted":
        records.append(identity + "submit decode 3 1 2 4 0 0 -1")
    records.extend([identity + "forward prefill 0 3 1 4 3 0 -1", identity + "sample prefill 0 3 1 4 3 1 4"])
    fields = [a["uuid"], 1, "skip", "decode", 3, 1, 2, 4, 3, 1, -1]
    for fault, (idx, value) in {"generation": (1, 2), "step": (6, 3), "computed": (8, 4),
                                "accepted": (9, 2), "late_result": (2, "discard")}.items():
        if fault == name:
            fields[idx] = value
    if name == "foreign":
        fields[0] = b["uuid"]
    records.append(PROGRESS + " " + " ".join(map(str, fields)))
    if name == "sample_again":
        records.append(identity + "sample decode 3 1 2 4 4 2 4")
    log = "\n".join(records)
    (directory / "native.stderr.log").write_text(log)

    if name == "wrong_stop":
        a["token_ids"] = [5]
    if name == "disabled_stop":
        a["request"]["eos_token_ids"] = []
    if name == "bad_reason":
        a["finish_reason"] = "length"
    if name == "duplicate_id":
        b["id"] = a["id"]
    for slot, item in enumerate((a, b, c)):
        for step in range(1, 2 if slot == 0 and name != "sample_after_stop" else 3):
            stem = f"{slot + 1}_1_{step}"
            if name == "missing_sample" and slot == 1 and step == 2:
                continue
            (directory / f"sample_{stem}.bin").write_bytes(SAMPLE.pack(bytes.fromhex(item["uuid"]), 4))
            if name == "no_mapping" and slot == 1 and step == 2:
                continue
            source, dest = -1 if step == 1 else slot, slot
            if name == "peer_slot" and slot == 1 and step == 2:
                source = 0
            if name == "peer_replaced" and slot == 2 and step == 2:
                source = dest = 0
            (directory / f"mapping_{stem}.txt").write_text(f"{source} {dest}\n")
    if name == "orphan_mapping":
        (directory / "mapping_1_1_2.txt").write_text("0 0\n")
    try:
        if name in ("full_record", "wrong_calibration"):
            full_records(directory, row, log, name)
        else:
            verify_stop(log, row, 17)
            verify_slots(directory, row)
    except AssertionError as exc:
        row["rejected"] = str(exc)
        if not FIXTURES[name] or str(exc) != FIXTURES[name]:
            raise
    else:
        require(not FIXTURES[name], "accepted bad stop evidence")


if __name__ == "__main__":
    raise SystemExit(run_suite("提前续算中单行 EOS 与同批状态隔离", FIXTURES, (), ("ahead_eos_gpu",),
                               fixture, device, probe=probe))

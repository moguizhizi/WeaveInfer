#!/usr/bin/env python3
"""以调度提交顺序和各请求实际保留记录，核对等长多请求验证图与整批 Eager 路径。"""

import json

import run_mtp_rounds as rounds
from run_generation_rounds import collect_device
from run_mtp_scores import verify_stages
from run_qwen35_batch import run_suite
from run_qwen35_graph import require

DEVICE = {f"tp{world}_batch{batch}": (world, batch) for world in (1, 2, 4) for batch in (2, 3, 4)}
VALID = ("pair", "tp2", "tp4", "fallback", "reorder")
INVALID = {
    "no_common": "capabilities", "no_local": "capabilities", "unplanned": "capabilities",
    "missing_rank": "capabilities", "missing_ready": "event order", "duplicate_ready": "event order",
    "after_unload": "event order", "no_unload": "event order", "lost": "event order",
    "duplicate": "event order", "wrong_size": "event order", "wrong_width": "event order",
    "extra_field": "fields", "duplicate_field": "fields", "rank": "rank",
    "wrong_total": "event order", "first_count": "event order", "ordinary": "event order",
    "replay_fallback": "event order", "eager_match": "event order", "lost_short": "missing width",
    "early_replay": "stage boundary", "late_replay": "stage boundary",
    "swapped": "stage order", "lost_stage": "stage order", "stale_slot": "slot mapping",
}


def inspect(log, contexts, row):
    """/**
     * 按每卡生命周期核验实际图，启动能力和提交记录来自独立通道。三请求保持等长验证但不补齐。
     * @param log 同一模型实例全部卡的有序日志，允许卡间交错。
     * @param contexts 从采样证据读取的本代请求编号到 UUID 的映射。
     * @param row 保存真实阶段、插槽、回放和未命中记录，逐卡对照。
     */"""
    world, size = row["world"], row["verification_batch"]
    features = row["ready"]["model_features"]
    shapes = [(n, width) for n in (2, 4) if n <= size for width in (3, 5)]
    expected = {"mtp_graph_1_5"} | {f"mtp_graph_{n}_{w}" for n, w in shapes}
    require(len(features["ranks"]) == world and
            all({tag for tag in names if tag.startswith("mtp_graph_")} == expected
                for names in [features["common"], *features["ranks"]]), "verification capabilities")
    verify_stages(log, row)
    slots = {(entry["uuid"], entry["step"]): entry["slots"] for entry in row["retained"]}
    counts = dict.fromkeys(shapes, 0)
    events = [("ready", *shape, 0) for shape in shapes]
    covered = set()
    for batch in row["equal_verifications"]:
        n, width = shape = len(batch), batch[0][2]
        if n == size:
            covered.add(width)
        if shape not in counts:
            events.append(("eager", n, width, 0))
            continue
        for index, (ctx, step, _) in enumerate(batch):
            assignment = slots[contexts[ctx], step]
            require(len(assignment) == world and all(slot == index for slot, _, _ in assignment),
                    "graph slot mapping")
        counts[shape] += 1
        events.append(("replay", n, width, counts[shape]))
    require({3, 5} <= covered, "missing width in full batch")
    events.extend(("unloaded", *shape, total) for shape, total in counts.items())
    actual = row["batch_graph_events"] = [[] for _ in range(world)]
    row["expected_batch_graph_events"] = events
    pending = [0] * world
    for line in log.splitlines():
        if line.startswith("QWEN35_VERIFY_STAGE "):
            pending[int(line.split()[1])] += 1
        if not line.startswith("QWEN35_VERIFY_BATCH "):
            continue
        _, event, *fields = line.split()
        values = dict(field.split("=") for field in fields)
        require(len(fields) == 4 and set(values) == {"rank", "batch", "width", "replays"}, "graph fields")
        rank = int(values["rank"])
        require(0 <= rank < world, "graph rank")
        record = (event, int(values["batch"]), int(values["width"]), int(values["replays"]))
        actual[rank].append(record)
        require(len(actual[rank]) <= len(events) and record == events[len(actual[rank]) - 1],
                f"verification event order rank {rank}")
        if event in ("replay", "eager"):
            require(pending[rank] == 2 * record[1], "stage boundary")
            pending[rank] = 0
    for rank, entries in enumerate(actual):
        require(entries == events, f"verification event order rank {rank}")


def fixture(directory, name, row):
    """/** 构造两次宽度切换和一次行换序，末卡单独注入错误，记录未篡改的调度依据及原始日志。 */"""
    world = 1 if name == "pair" else 2 if name == "tp2" else 4
    size = 2 if name == "pair" else 3 if name == "fallback" else 4
    shapes = [(2, 3), (2, 5)] + ([(4, 3), (4, 5)] if size == 4 else [])
    caps = ["mtp_graph_1_5"] + [f"mtp_graph_{n}_{width}" for n, width in shapes]
    features = dict(common=caps[:], ranks=[caps[:] for _ in range(world)])
    if name == "no_common":
        features["common"].pop()
    if name == "no_local":
        features["ranks"][-1].pop()
    if name == "unplanned":
        features["common"].append("mtp_graph_3_3")
    if name == "missing_rank":
        features["ranks"].pop()
    contexts = {i: f"request_{i}" for i in range(1, size + 1)}
    row.update(world=world, verification_batch=size, budget=20, ready=dict(model_features=features),
               retained=[], equal_verifications=[])
    order = list(contexts)
    for step, width in [(2, 5), (7, 3), (10, 5), (15, 2)]:
        if name == "lost_short" and width == 3:
            continue
        batch = [(ctx, step, width) for ctx in order]
        row["equal_verifications"].append(batch)
        for i, ctx in enumerate(order):
            slots = [(i, step, width - 1)] * world
            if name == "stale_slot" and i == 0 and step == 7:
                slots[-1] = (size - 1, step, width - 1)
            row["retained"].append(dict(uuid=contexts[ctx], step=step, slots=slots))
        if name in ("reorder", "stale_slot"):
            order.reverse()

    lines = []
    for rank in reversed(range(world)):
        fault = name if rank == world - 1 else None
        prefix = "QWEN35_VERIFY_BATCH "
        stages, events = [], []
        for n, width in shapes:
            events.append(f"{prefix}ready rank={rank} batch={n} width={width} replays=0")
        first = len(events)
        totals = dict.fromkeys(shapes, 0)
        for batch in row["equal_verifications"]:
            width = batch[0][2]
            for stage in ("predict", "verify"):
                for ctx, step, _ in batch:
                    stages.append(f"QWEN35_VERIFY_STAGE {rank} {stage} {ctx} 1 {step} {width} {size}")
            if size == 3 or width == 2:
                event, count = "eager", 0
            else:
                totals[size, width] += 1
                event, count = "replay", totals[size, width]
            events.append(f"{prefix}{event} rank={rank} batch={size} width={width} replays={count}")
        for (n, width), count in totals.items():
            events.append(f"{prefix}unloaded rank={rank} batch={n} width={width} replays={count}")

        if fault in ("missing_ready", "no_unload", "lost"):
            events.pop({"missing_ready": 0, "no_unload": -1, "lost": first}[fault])
        elif fault in ("duplicate_ready", "duplicate"):
            at = 0 if fault == "duplicate_ready" else first
            events.insert(at, events[at])
        elif fault == "after_unload":
            events.append(events.pop(first))
        elif fault == "wrong_total":
            events[-1] = events[-1].replace("replays=2", "replays=3")
        elif fault == "replay_fallback":
            events[first + 3] = events[first + 3].replace("eager", "replay")
        elif fault in ("extra_field", "duplicate_field"):
            events[first] += " extra=0" if fault == "extra_field" else " width=5"
        elif fault == "swapped":
            stages[0], stages[1] = stages[1], stages[0]
        elif fault == "lost_stage":
            stages.pop()
        else:
            changes = {"wrong_size": ("batch=4", "batch=2"), "wrong_width": ("width=5", "width=3"),
                       "first_count": ("replays=1", "replays=2"), "rank": ("rank=3", "rank=4"),
                       "ordinary": ("width=5", "width=1"), "eager_match": ("replay ", "eager ")}
            if fault in changes:
                events[first] = events[first].replace(*changes[fault])
        combined = events[:first]
        for i, event in enumerate(events[first:]):
            combined.extend(stages[2 * size * i:2 * size * (i + 1)])
            combined.append(event)
        if fault in ("early_replay", "late_replay"):
            at = first + 2 * size
            other = at - 1 if fault == "early_replay" else at + 1
            combined[at], combined[other] = combined[other], combined[at]
        lines.extend(combined)

    log = "\n".join(lines)
    (directory / "session.log").write_text(log)
    (directory / "inputs.json").write_text(json.dumps(row))
    try:
        inspect(log, contexts, row)
    except ValueError as error:
        if name not in INVALID or INVALID[name] not in str(error):
            raise
        row["detected"] = str(error)
        return
    require(name in VALID, "invalid graph trace accepted")


def probe(args, directory, row, *, peer=False):
    """/** 通过常驻在线生成入口先逐个、再按两组并发提交，保留每次回执和流式输出。 */"""
    world, size = DEVICE[row["case"]]
    row.update(world=world, verification_batch=size, budget=20)
    return collect_device(args, directory, row, world=world, mtp=4, budget=20, verification_batch=size)


def device(directory, vocab, tokenizer, row):
    """/** 逐请求验证生成、保留区间、KV 页及预算，再核对本卡和其他卡的整批图。 */"""
    contexts = rounds.device(directory, vocab, tokenizer, row)
    inspect((directory / "session" / "native.stderr.log").read_text(), contexts, row)


if __name__ == "__main__":
    raise SystemExit(run_suite("MTP 多请求等长验证图", (*VALID, *INVALID), (), DEVICE, fixture, device,
                               probe=probe, device_backend="process/TP1,TP2,TP4"))

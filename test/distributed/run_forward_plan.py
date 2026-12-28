#!/usr/bin/env python3
"""沿正式 TP2 入口联合核对协调器下发、本卡前向层序和各卡归约。"""

import json
import re

from run_http_admission import require
from run_qwen35_batch import run_suite
from run_worker_sum import LENGTHS, audit as audit_sums, probe as generate
from weaveinfer.qwen3_process_chat import text_config


FIXTURES = ("dense", "hybrid", "interval", "interleaved", "layer_command", "extra_decode", "missing_plan",
            "wrong_session", "wrong_pid", "wrong_coordinator", "rank_order", "wrong_range", "wrong_size",
            "wrong_kind", "wrong_seq", "duplicate", "changed_layer", "lost_layer", "changed_type", "extra_layer",
            "worker_offset", "worker_size", "no_init", "broken_log", "unpaired_layer", "unexpected_request")
MARKER = "[worker-plan] "
PATTERN = re.compile(r"coordinator=(\d+) session=(\d+) rank=(\d+) pid=(\d+) sequence=(\d+) kind=(\d+) "
                     r"action=(\w+) start=(\d+) count=(\d+) bytes=(\d+)")


def layer_order(config):
    """/** 按模型原始配置展开层号和类型，优先使用显式层序。 */"""
    text = text_config(config)
    count = text["num_hidden_layers"]
    if config["model_type"] == "qwen3":
        order = "F" * count
    elif "layer_types" in text:
        mapping = {"full_attention": "F", "linear_attention": "L"}
        order = "".join(mapping[x] for x in text["layer_types"])
    else:
        interval = text["full_attention_interval"]
        order = "".join("F" if i % interval == 0 else "L" for i in range(1, count + 1))
    require(count == len(order) > 0, "invalid layer order")
    return ",".join(f"{index}{kind}" for index, kind in enumerate(order))


def verify(log, root, config, report, sequences, lengths=LENGTHS):
    """/**
     * 核对短请求每轮只有一条实际前向命令。按各连接的序号关联双卡层序和已验证的 SUM。
     * @param log 协调器和本组两张卡共用的运行日志。
     * @param root 本次双卡前向证据目录。
     * @param config 原始模型配置，独立推导期望。
     * @param report 本轮正式生成的 Worker 身份，兼容入口不要求额外返回协调器 PID。
     * @param sequences 归约检查器已验证的计算指令序号。
     * @param lengths 每条计算命令预期的 Token 数量。
     * @return 按卡保存的控制流与前向区间，任何缺失、冲突或额外单层指令均拒绝。
     */"""
    members = report["workers"]
    require(len(members) == 2 and len(sequences) == len(lengths), "incorrect TP2 evidence")
    order = layer_order(config)
    hybrid = config["model_type"] == "qwen3_5"
    owner = None
    frames = [[], []]
    for line in log.splitlines():
        if "[worker-plan]" not in line:
            continue
        event = PATTERN.fullmatch(line.partition(MARKER)[2])
        require(event, "bad control trace")
        parent, session, rank, pid, seq, kind = map(int, event.groups()[:6])
        action = event.group(7)
        start, count, size = map(int, event.groups()[7:])
        if owner is None:
            owner = parent, session
        require(parent > 0 and session > 0 and owner == (parent, session) and
                parent == report.get("coordinator_pid", parent) and parent not in [m["pid"] for m in members],
                "mixed coordinators or sessions")
        require(rank < 2 and (rank, pid) == (members[rank]["rank"], members[rank]["pid"]), "mixed workers")
        require(seq > 0 and (not frames[rank] or frames[rank][-1][0] < seq), "duplicate or reordered command")
        require(kind not in (19, 32) and action != "layer", "coordinator dispatched individual layers")
        frames[rank].append((seq, kind, action, start, count, size))

    for rank, history in enumerate(frames):
        init = [seq for seq, kind, action, *_ in history if kind == 4 and action == "initialize"]
        require(len(init) == 1 and init[0] < sequences[0], "missing group initialization")
        plans = [item for item in history if item[2] not in ("control", "initialize")]
        require([item[0] for item in plans] == sequences, "unexpected dispatch or absent forward")
        require([item for item in history if sequences[0] <= item[0] <= sequences[-1] and item[1] != 6] == plans,
                "unexpected control inside this request")
        position = 0
        for index, (seq, kind, action, start, count, size) in enumerate(plans):
            require(action == ("decode" if index else "prefill") and count == lengths[index], "wrong batch")
            if hybrid:
                # 公共单请求计划包含请求键和区间，不包含中间张量。
                require(kind == 45 and start == position and size == 56, "unexpected public execution plan")
            elif index:
                require(kind == 24 and size == 8, "unexpected legacy decode")
            else:
                require(kind in (23, 42) and size == 12 + 4 * count and start == 0, "unexpected legacy begin")

            path = root / str(members[rank]["pid"]) / str(seq) / "layers.txt"
            require(path.read_text().splitlines() == [f"{position} {count} {order}"], "wrong forward interval/layers")
            position += count
    require(frames[0] and [x for x in frames[0] if x[0] in sequences] ==
            [x for x in frames[1] if x[0] in sequences], "different peer plans")
    return dict(coordinator=owner[0], session=owner[1], layer_order=order, frames=frames)


def fixture(directory, name, row):
    """/** 使用独立构造的控制报文和本卡层序，分别破坏一个约束。 */"""
    legacy = name == "dense"
    config = dict(model_type="qwen3" if legacy else "qwen3_5", num_hidden_layers=2, vocab_size=4096,
                  full_attention_interval=2)
    if name != "interval" and not legacy:
        config.update(layer_types=["linear_attention", "full_attention"], full_attention_interval=1)
    report = dict(workers=[dict(rank=i, pid=50+i) for i in range(2)])
    if not legacy:
        report.update(coordinator_pid=41)
    sequences = [5, 7, 9]
    events = [[], []]
    for rank in (0, 1):
        def record(seq, kind, action, start, count, size):
            line = (f"{MARKER}coordinator=41 session=1 rank={rank} pid={50+rank} sequence={seq} kind={kind} "
                    f"action={action} start={start} count={count} bytes={size}")
            events[rank].append(line)

        if not rank or name != "no_init":
            record(2, 4, "initialize", 0, 0, 128)
        for index, seq in enumerate(sequences):
            position, count = ((0, 3), (3, 1), (4, 1))[index]
            path = directory / str(50 + rank) / str(seq)
            path.mkdir(parents=True)
            changed = rank and index == 1
            order = "0F,1F" if legacy else "0L,1F"
            if changed:
                order = {"changed_layer": "1F,0L", "lost_layer": "0L", "changed_type": "0F,1F",
                         "extra_layer": "0L,1F,2L"}.get(name, order)
                if name == "layer_command":
                    record(seq - 1, 19, "layer", 0, count, 1024)
                elif name == "unexpected_request":
                    record(seq - 1, 45, "control", 0, 0, 24)
                elif name == "extra_decode":
                    record(seq - 1, 45, "decode", position, 1, 56)
                elif name == "unpaired_layer":
                    record(seq - 1, 32, "control", 0, 1, 1024)
            start = position + int(changed and name == "worker_offset")
            rows = count + int(changed and name == "worker_size")
            (path / "layers.txt").write_text(f"{start} {rows} {order}\n")
            if changed and name == "missing_plan":
                continue
            record(seq, (24 if index else 23) if legacy else 45, "decode" if index else "prefill",
                   0 if legacy else position, count, (8 if index else 24) if legacy else 56)
            if changed:
                for fault, old, new in (("wrong_session", "session=1", "session=2"), ("wrong_pid", "pid=51", "pid=49"),
                                        ("wrong_coordinator", "coordinator=41", "coordinator=42"),
                                        ("wrong_range", "start=3", "start=2"), ("wrong_size", "bytes=56", "bytes=256"),
                                        ("wrong_kind", "kind=45", "kind=23"), ("wrong_seq", "sequence=7", "sequence=6"),
                                        ("broken_log", "bytes=56", "")):
                    if name == fault:
                        events[rank][-1] = events[rank][-1].replace(old, new)
                if name == "duplicate":
                    events[rank].append(events[rank][-1])
                if name == "rank_order":
                    events[rank][-2:] = events[rank][-2:][::-1]

    log = events[0] + events[1]
    if name == "interleaved":
        log = [line for pair in zip(*reversed(events)) for line in pair]
    row.update(config=config, log=log, workers=report["workers"])
    valid = name in ("dense", "hybrid", "interval", "interleaved")
    try:
        summary = verify("\n".join(log), directory, config, report, sequences)
    except AssertionError as error:
        if valid:
            raise
        row["rejection"] = str(error)
    else:
        require(valid, "incorrect plan accepted")
        row["forward"] = summary


def probe(args, directory, row, *, peer=False):
    """/** 两种稠密架构分别用自己的模型目录，沿用正式 TP1 对照和 TP2 诊断。 */"""
    generate(args, directory, row, peer=peer)
    return (json.loads((args.model / "config.json").read_text()),)


def audit(directory, config, row):
    """/** 仅在原始张量和生成对照均完整时关联各卡证据。 */"""
    audit_sums(directory, row)
    log = (directory / "result" / "native.stderr.log").read_text(errors="replace")
    row["forward"] = verify(log, directory / "sums", config, row["result"], row["sequences"], row["lengths"])


if __name__ == "__main__":
    raise SystemExit(run_suite("协调器下发与本卡前向", FIXTURES, (), ("tp2_eager",), fixture, audit, probe=probe, world=2))

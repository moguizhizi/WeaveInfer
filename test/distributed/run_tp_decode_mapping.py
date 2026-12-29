#!/usr/bin/env python3
"""核对稠密 TP 各卡在批内换序、暂缓、同 UUID 新代分配时实际消费的设备 Token。"""
import json
import os
import sys

from run_device_sampling import draws
from run_process_tp import run_case
from run_qwen35_batch import run_suite
from run_sampling_traffic import require

MARK = "WORKER_DECODE_SLOT"
NO_DRAW = 2**64 - 1
DEVICE = {f"tp{world}_{mode}": (world, mode) for world in (2, 4) for mode in ("greedy", "mixed")}
# 列号为用例内的逻辑请求实例。实例 4 继承 A 的 UUID，代次递增，重新执行 Prefill。
BATCHES = ((1, 2, 3), (3, 1), (2,), (1, 3, 2), (4, 2), (3, 4))
FAULTS = {
    "short": "record", "rank": "rank", "size": "rank", "missing": "row count", "extra": "row count",
    "uuid": "identity", "generation": "identity", "old_context": "context", "change_context": "context",
    "step": "identity", "row": "batch position", "batch_size": "batch position", "offset": "batch position",
    "start": "batch position", "count": "batch position", "alias": "slot", "move": "slot",
    "prefill_read": "source", "cross_read": "source", "stale_read": "source", "host_id": "source",
    "output": "output", "peer_draw": "draw", "root_draw": "draw", "wrong_input": "forward input",
    "missing_input": "forward files", "extra_input": "forward files", "wrong_key": "forward input",
    "missing_rank": "rank directories", "missing_reply": "replies", "bad_reply": "reply identity",
    "bad_token": "reply token", "stale_result": "reply identity",
}
FIXTURES = {**dict.fromkeys(DEVICE, ""), **FAULTS}


def plan(mode):
    """/** 独立按提交次序计算每轮的请求键、生成步、逻辑位置和抽样整数。暂停不消耗步数。 */"""
    steps = dict.fromkeys(range(1, 5), 0)
    for batch in BATCHES:
        offset = 0
        for index, owner in enumerate(batch):
            tag, generation = (1, 2) if owner == 4 else (owner, 1)
            steps[owner] += 1
            step = steps[owner]
            count = owner + 2 if step == 1 else 1
            start = 0 if step == 1 else owner + step
            bits = list(draws(tag * 17, step))[-1] if mode == "mixed" and tag != 2 else NO_DRAW
            yield owner, tag, generation, step, index, len(batch), start, count, offset, bits
            offset += count


def audit(directory, world, mode, vocab, row):
    """/**
     * 对照协调器回执、本卡槽位和前向实际 ID。跨卡允许上下文编号不同、日志交错。
     * @param directory 含各卡执行器索引、进程组回执和 Worker 分行证据的独占目录。
     * @param world 普通 TP 组大小。
     * @param mode mixed 下 B 贪心，A 和 C 由根卡按不同种子抽样。
     * @param vocab 有效词表宽度。
     * @param row 保存每卡的全部原始映射及通过核对的前向输入。
     */"""
    schedule = list(plan(mode))
    replies = [list(map(int, line.split())) for line in (directory / "results.txt").read_text().splitlines()]
    require(len(replies) == len(schedule), "replies")
    row["replies"] = replies
    for (_, tag, generation, _, _, _, start, count, _, _), reply in zip(schedule, replies, strict=True):
        require(len(reply) == 4 and reply[:3] == [tag, generation, start + count], "reply identity")
        require(0 <= reply[-1] < vocab, "reply token")
    records = row["mapping"] = [[] for _ in range(world)]
    for line in (directory / (row["case"] + ".stderr.log")).read_text().splitlines():
        if MARK not in line:
            continue
        fields = line.split()
        require(len(fields) == 17 and fields[0] == MARK, "record")
        rank, size = map(int, fields[1:3])
        require(0 <= rank < world and size == world, "rank")
        records[rank].append([fields[3], *map(int, fields[4:])])
    require({p.name for p in directory.glob("rank_*")} == {f"rank_{r}" for r in range(world)}, "rank directories")
    inputs = row["forward"] = []
    for rank, lines in enumerate(records):
        require(len(lines) == len(schedule), "row count")
        peer = directory / f"rank_{rank}"
        expected, contexts, last = {}, {}, {}
        for entry, item, reply in zip(lines, schedule, replies, strict=True):
            owner, tag, generation, step, index, width, start, count, offset, bits = item
            uid, gen, ctx, pos, i, size, begin, length, base, source, slot, previous, token, draw = entry
            require(uid == f"{tag:02x}" + "00" * 15 and gen == generation and pos == step, "identity")
            require(ctx > 0 and contexts.setdefault(owner, ctx) == ctx and
                    len(set(contexts.values())) == len(contexts), "context")
            require((i, size, begin, length, base) == (index, width, start, count, offset), "batch position")
            # 只装载三个槽。本组的首次空闲分配次序固定，A 被释放后新一代只能使用原槽。
            require(slot == (owner - 1) % 3, "slot")
            require(source == (-1 if step == 1 else slot) and previous == last.get(owner, -1), "source")
            require(token == reply[-1], "output")
            require(draw == (NO_DRAW if rank else bits), "draw")
            expected[f"index_{ctx}_{start}.txt"] = [uid, gen, ctx, offset, start, count, max(previous, 0)]
            last[owner] = token
        require(len(expected) == len(schedule) and {p.name for p in peer.glob("index_*")} == expected.keys(),
                "forward files")
        for filename, head in expected.items():
            first = (peer / filename).read_text().splitlines()[0].split()
            actual = [first[0], *map(int, first[1:])]
            inputs.append(dict(rank=rank, file=filename, header=actual))
            require(actual == head, "forward input")


def probe(args, directory, row, *, peer=False):
    """/** 使用现有 C++ 检查器创建真实进程组并发送六批计划，只有执行器回读设备输入。 */"""
    world, mode = DEVICE[row["case"]]
    build, model = args.build.resolve(), args.model.resolve()
    command = [str(build / "weaveinfer_qwen35_index_check"), "--tp-mapping", mode,
               str(build / "weaveinfer_tp_worker"), str(model), str(directory / "results.txt"), str(world)]
    settings = dict(WEAVEINFER_QWEN35_INDEX_TRACE_DIR=str(directory), WEAVEINFER_TRACE_DECODE_SLOTS="1",
                    WEAVEINFER_CUDA_GRAPH="0", WEAVEINFER_PREFIX_CACHE="0", WEAVEINFER_QWEN35_ENABLE_MTP="0")
    env = {k: v for k, v in os.environ.items() if not k.startswith("WEAVEINFER_") or
           k in ("WEAVEINFER_ROOT", "WEAVEINFER_LIBRARY_PATH")}
    row.update(backend=f"process/TP{world}/eager", settings=settings, seeds=[17, 51] if mode == "mixed" else [0])
    native = row["native"] = run_case(row["case"], command, directory, 900, parse_json=False,
                                      environment=dict(env, **settings))
    native["backend"] = row["backend"]
    marker = f"QWEN35_TP_MAPPING_PASS {mode} tp={world}"
    require(native["status"] == "PASS" and marker in (directory / (row["case"] + ".stdout.log")).read_text().splitlines(),
            "native mapping check")
    config = json.loads((model / "config.json").read_text())
    return world, mode, config.get("text_config", config)["vocab_size"]


def fixture(directory, name, row):
    """/** 各卡日志交错，零号 Token 合法。对末卡、根卡或协调器的单条证据分别注入错误。 */"""
    world, mode = DEVICE.get(name, (4, "mixed"))
    replies, lines = [], []
    for rank in range(world):
        (directory / f"rank_{rank}").mkdir()
    for n, item in enumerate(plan(mode)):
        owner, tag, gen, step, index, width, start, count, offset, bits = item
        uid = f"{tag:02x}" + "00" * 15
        token = (owner * 5 + step) % 6
        previous = (owner * 5 + step - 1) % 6 if step > 1 else -1
        slot = (owner - 1) % 3
        replies.append([tag, gen, start + count, token])
        for rank in reversed(range(world)):
            ctx = owner + rank * 100
            record = [MARK, rank, world, uid, gen, ctx, step, index, width, start, count, offset,
                      slot if step > 1 else -1, slot, previous, token, bits if not rank else NO_DRAW]
            lines.append(record)
            head = [uid, gen, ctx, offset, start, count, max(previous, 0)]
            peer = directory / f"rank_{rank}"
            if rank == world - 1 and n == 3:
                if name == "wrong_input":
                    head[-1] += 1
                elif name == "wrong_key":
                    head[0] = "f" * 32
                elif name == "missing_input":
                    continue
                elif name == "extra_input":
                    (peer / "index_0_0.txt").touch()
            (peer / f"index_{ctx}_{start}.txt").write_text(" ".join(map(str, head)) + "\n")

    changes = {"rank": (0, 1, world), "size": (0, 2, 3), "uuid": (0, 3, "b" * 32), "generation": (9, 4, 1),
               "old_context": (9, 5, lines[0][5]), "change_context": (3, 5, 51), "step": (5, 6, 3),
               "row": (3, 7, 1), "batch_size": (3, 8, 3), "offset": (2, 11, 2), "start": (4, 9, 4),
               "count": (3, 10, 2), "alias": (2, 13, 1), "move": (5, 13, 0), "prefill_read": (2, 12, 2),
               "cross_read": (3, 12, 1), "stale_read": (9, 12, 0), "host_id": (4, 14, 2),
               "output": (3, 15, 99), "peer_draw": (1, 16, 0)}
    if name in changes:
        n, field, value = changes[name]
        lines[n * world][field] = value
    elif name == "root_draw":
        lines[world - 1][-1] = 0
    elif name == "short":
        lines[0].pop()
    elif name == "missing":
        lines.pop()
    elif name == "extra":
        lines.append(lines[-1])
    elif name == "missing_rank":
        (directory / "rank_0").rename(directory / "other")
    elif name == "missing_reply":
        replies.pop()
    elif name == "bad_reply":
        replies[2][2] += 1
    elif name == "bad_token":
        replies[1][-1] = 32
    elif name == "stale_result":
        replies[9][1] = 1
    for path, data in (("results.txt", replies), (name + ".stderr.log", lines)):
        (directory / path).write_text("".join(" ".join(map(str, line)) + "\n" for line in data))
    try:
        audit(directory, world, mode, 32, row)
    except ValueError as error:
        if not FIXTURES[name] or FIXTURES[name] not in str(error):
            raise
        row["detected"] = str(error)
        return
    require(not FIXTURES[name] and len(row["forward"]) == 13 * world, "unexpected mapping verdict")


if __name__ == "__main__":
    sys.exit(run_suite("稠密多卡设备槽位与实际 Decode 输入", FIXTURES, (), DEVICE, fixture, audit,
                       probe=probe, device_backend="process/TP2/TP4"))

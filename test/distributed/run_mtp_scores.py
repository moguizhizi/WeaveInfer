#!/usr/bin/env python3
"""从三请求批次逐卡核对 MTP 验证位置的 FP16 投影到 FP32 采样行的转换与排列。"""

import struct

import numpy as np

import run_mtp_rounds as rounds
from run_generation_rounds import collect_device
from run_qwen35_batch import run_suite
from run_qwen35_graph import require

HEADER = struct.Struct("=5Q")
ITEM = struct.Struct("=6Q")
NO_SLOT = (1 << 64) - 1
DEVICE = {f"tp{world}_tokens{budget}": (world, budget) for world in (1, 2, 4) for budget in (5, 15)}
FIXTURES = {"one": "", "two": "", "four": "", "mixed": "", "trailing": "length", "short": "length",
            "absent": "coverage", "extra": "coverage", "wrong_rank": "partition", "gap": "partition",
            "rows": "partition", "owner": "identity", "step": "identity", "generation": "identity",
            "stale": "identity", "width": "identity", "slot": "identity", "swapped": "row mapping", "overwritten": "row mapping",
            "nonfinite": "nonfinite", "missing_input": "projection", "wrong_cast": "WARNING"}


STAGES = {"staged_tp1": "", "staged_tp4": "", "staged_mixed": "", "staged_late": "order",
          "staged_dup": "order", "staged_absent": "order", "staged_extra": "order",
          "staged_swapped": "order", "staged_generation": "order", "staged_step": "order",
          "staged_context": "order", "staged_width": "order", "staged_size": "order",
          "staged_rank": "rank", "staged_no_triple": "triple"}


def verify_stages(log, row):
    """/**
     * 核对等长多请求按提交顺序先全部预测再开始验证，各卡分别检查。
     * @param log 本次会话原始日志，允许跨卡交错。
     * @param row 由调度记录还原的等长批次及预算，保留每张卡实际执行顺序。
     */"""
    batches = row["equal_verifications"]
    if row["budget"] == 15:
        require(any(len(batch) == 3 for batch in batches), "missing equal triple")
    expected = [(stage, ctx, 1, step, width, len(batch))
                for batch in batches for stage in ("predict", "verify") for ctx, step, width in batch]
    by_rank = row["verification_stages"] = [[] for _ in range(row["world"])]
    for line in log.splitlines():
        if not line.startswith("QWEN35_VERIFY_STAGE "):
            continue
        _, rank, stage, *data = line.split()
        rank = int(rank)
        require(0 <= rank < len(by_rank), "unknown stage rank")
        by_rank[rank].append((stage, *map(int, data)))
    for rank, actual in enumerate(by_rank):
        require(actual == expected, f"verification stage order rank {rank}")


def stage_fixture(directory, name, row):
    """/** 两批请求发生换序和退出，第二张卡的日志允许先到。仅篡改最后一张卡。 */"""
    world = {"staged_tp1": 1, "staged_tp4": 4}.get(name, 2)
    mixed = name in ("staged_mixed", "staged_extra")
    batches = [[(3, 2, 5), (1, 4, 5), (2, 8, 5)], [(2, 9, 2), (1, 6, 2)]]
    row.update(world=world, budget=5 if mixed else 15, equal_verifications=[] if mixed else batches)
    events = [["predict", 3, 1, 2, 5, 3], ["predict", 1, 1, 4, 5, 3], ["predict", 2, 1, 8, 5, 3],
              ["verify", 3, 1, 2, 5, 3], ["verify", 1, 1, 4, 5, 3], ["verify", 2, 1, 8, 5, 3],
              ["predict", 2, 1, 9, 2, 2], ["predict", 1, 1, 6, 2, 2],
              ["verify", 2, 1, 9, 2, 2], ["verify", 1, 1, 6, 2, 2]]
    if name == "staged_no_triple":
        row["equal_verifications"] = batches[1:]
    lines = []
    for i, event in enumerate(events):
        for rank in reversed(range(world)):
            if mixed and not (name == "staged_extra" and rank == world - 1 and i == 0):
                continue
            values = list(event)
            if rank == world - 1:
                if name == "staged_absent" and i == 9:
                    continue
                if name == "staged_late" and i in (2, 3):
                    values = events[5 - i]
                if name == "staged_swapped" and i in (8, 9):
                    values = events[17 - i]
                if i == 6:
                    for pos, field in enumerate(("context", "generation", "step", "width", "size"), 1):
                        if name == "staged_" + field:
                            values[pos] += 1
                    if name == "staged_rank":
                        rank = world
            lines.append(f"QWEN35_VERIFY_STAGE {rank} " + " ".join(map(str, values)))
            if name == "staged_dup" and i == 4 and rank == world - 1:
                lines.append(lines[-1])
    log = "\n".join(lines)
    (directory / "stages.log").write_text(log)
    try:
        verify_stages(log, row)
    except ValueError as error:
        require(STAGES[name] and STAGES[name] in str(error), str(error))
        row["expected_error"] = str(error)
    else:
        require(not STAGES[name], "missed staged verification fault")


def verify(directory, world, vocab, contexts, row):
    """/**
     * 按实际提交顺序定位每个请求的分数。普通 Decode 占一行，验证请求占 K+1 行。
     * @param directory 该次运行独占的原始记录目录。
     * @param world 参与本次验证的 TP 进程数。
     * @param vocab 模型有效词表长度。余数归较低编号的 Rank。
     * @param contexts 独立从采样记录读取的本卡句柄到请求 UUID 的映射。
     * @param row 保留实际提交顺序、各卡验证槽与逐段张量判定。
     */"""
    batch = row["score_batch"]
    slots = {(r["uuid"], r["step"]): r["slots"] for r in row["retained"]}
    rows = sum(item["width"] for item in batch)
    require(len(batch) == 3 and rows > 3, "missing competitive batch")
    files = [(directory if world == 1 else directory / f"rank_{rank}") / "verify_scores.bin"
             for rank in range(world)]
    require(set(directory.rglob("verify_scores.bin")) == set(files), "score coverage")
    checked = row["score_checks"] = []
    base, extra = divmod(vocab, world)
    for rank, path in enumerate(files):
        raw = path.read_bytes()
        begin, count = base * rank + min(rank, extra), base + int(rank < extra)
        require(len(raw) >= HEADER.size and HEADER.unpack_from(raw) == (rank, begin, count, rows, 3),
                f"score partition rank {rank}")
        at, offset, projections = HEADER.size, 0, []
        for item in batch:
            ctx, step, width = item["context"], item["step"], item["width"]
            slot = NO_SLOT if width == 1 else slots[contexts[ctx], step][rank][0]
            require(len(raw) >= at + ITEM.size and
                    ITEM.unpack_from(raw, at) == (ctx, 1, step, item["start"], width, slot),
                    f"score identity rank {rank} context {ctx}")
            at += ITEM.size
            if width > 1:
                size = width * count
                require(len(raw) >= at + size * 2, "missing projection")
                source = np.frombuffer(raw, dtype=np.float16, count=size, offset=at).reshape(width, count)
                projections.append((ctx, offset, source.astype(np.float32)))
                at += size * 2
            offset += width

        require(len(raw) == at + 4 * rows * count, "score matrix length")
        scores = np.frombuffer(raw, dtype=np.float32, offset=at).reshape(rows, count)
        for ctx, first, expected in projections:
            actual = scores[first:first + len(expected)]
            require(np.isfinite(expected).all() and np.isfinite(actual).all(), "nonfinite score")
            delta = np.abs(expected - actual)
            failures = int(np.count_nonzero(delta))
            checked.append(dict(rank=rank, context=ctx, first_row=first, shape=expected.shape,
                                vocab_begin=begin, threshold=0, max_abs_error=float(delta.max()),
                                mean_abs_error=float(delta.mean(dtype=np.float64)), failed_elements=failures,
                                numeric_status="WARNING" if failures else "PASS"))
            if failures:
                # 某个出错位置与另一输入位置的整行分数完全相同，单独报告行归属故障。
                for index in np.flatnonzero(np.any(delta != 0, axis=1)):
                    for other, offset, ref in projections:
                        for j, line in enumerate(ref):
                            if first + index != offset + j:
                                require(not np.array_equal(actual[index], line),
                                        f"score row mapping {ctx}/{index} -> {other}/{j}")


def fixture(directory, name, row):
    """/** 使用不等宽词表和独立采样槽，模拟跨请求覆盖、夹入普通行及记录失效。 */"""
    if name in STAGES:
        return stage_fixture(directory, name, row)
    world = {"one": 1, "four": 4}.get(name, 2)
    widths = [2, 1 if name == "mixed" else 3, 2]
    contexts = {i: str(i) for i in (1, 2, 3)}
    row["score_batch"] = [dict(context=i, start=i + 1, width=w, step=i + 2) for i, w in enumerate(widths, 1)]
    row["retained"] = [dict(uuid=str(i), step=i+2, slots=[((i + r) % 3, 1, w-1) for r in range(world)])
                       for i, w in enumerate(widths, 1) if w > 1]
    for rank in range(world):
        root = directory if world == 1 else directory / f"rank_{rank}"
        root.mkdir(exist_ok=True)
        begin, count = {1: [(0, 11)], 2: [(0, 6), (6, 5)], 4: [(0, 3), (3, 3), (6, 3), (9, 2)]}[world][rank]
        rows = sum(widths)
        src = np.arange(rows * count, dtype=np.float16).reshape(rows, count) / 8 - 4
        scores = src.astype(np.float32)
        if name == "swapped":
            scores[:2] = scores[-2:]
        if name == "overwritten":
            scores[1] = scores[2]
        if name == "wrong_cast":
            scores[1, 1] += 0.0001
        if name == "nonfinite":
            scores[-1, 0] = np.nan
        raw = HEADER.pack(rank + int(name == "wrong_rank"), begin + int(name == "gap"), count,
                          rows + int(name == "rows"), 3)
        first = 0
        for i, width in enumerate(widths, 1):
            fields = [i, 1, i+2, i+1, width, (i+rank) % 3 if width > 1 else NO_SLOT]
            for n, mode in enumerate(("owner", "generation", "step", "stale", "width", "slot")):
                if mode == name:
                    fields[n] += 1
            raw += ITEM.pack(*fields)
            if width > 1:
                raw += src[first:first + width].tobytes()
            first += width
        raw += scores.tobytes()
        if name != "absent" or not rank:
            end = HEADER.size + ITEM.size if name == "missing_input" else len(raw) - int(name == "short")
            (root / "verify_scores.bin").write_bytes(raw[:end] + (b"x" if name == "trailing" else b""))
    if name == "extra":
        (directory / "verify_scores.bin").touch()
    try:
        verify(directory, world, 11, contexts, row)
    except ValueError as error:
        require(FIXTURES[name] and FIXTURES[name] in str(error), str(error))
        row["expected_error"] = str(error)
    else:
        warned = any(item["numeric_status"] == "WARNING" for item in row["score_checks"])
        require(FIXTURES[name] == ("WARNING" if warned else ""), "missed score fault")


def probe(args, directory, row, *, peer=False):
    """/** 独立和并发生成共用进程入口，只为此套件开启原始分数导出。 */"""
    world, budget = DEVICE[row["case"]]
    row.update(world=world, budget=budget)
    return collect_device(args, directory, row, world=world, mtp=4, budget=budget, trace_scores=True)


def device(directory, vocab, tokenizer, row):
    """/** 独立核对令牌生成与分片转换，不将数值对照追加到生成三级验收。 */"""
    contexts = rounds.device(directory, vocab, tokenizer, row)
    verify_stages((directory / "session" / "native.stderr.log").read_text(), row)
    verify(directory, row["world"], vocab, contexts, row)


if __name__ == "__main__":
    raise SystemExit(run_suite("MTP 等长预测顺序、验证分数转换与批次行排列", {**FIXTURES, **STAGES},
                               (), DEVICE, fixture, device,
                               probe=probe, device_backend="process/TP1,TP2,TP4"))

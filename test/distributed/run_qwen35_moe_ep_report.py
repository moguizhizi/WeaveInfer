#!/usr/bin/env python3
"""将压缩 EP 回执展开到每个专家矩阵，独立对照合成模型的实际文件索引。"""
import re

from run_process_tp import run_case
from run_qwen35_batch import run_suite
from run_qwen35_moe_generate import intervals
from run_qwen35_moe_shards import expected, setup

VALID = {"packed": ("packed_ep4_rank0", 4), "split": ("split_ep4_rank0", 4),
         "mixed": ("mixed", 2), "empty": ("empty_rank", 8), "uneven": ("single", 3)}
BAD = ("stride", "foreign", "count", "copy", "missing", "duplicate", "extra", "column", "rank", "end")
FAULTS = ("capability", "foreign", "copy", "missing", "expert", "shortage", "both")
MARK = ".mlp.experts."


def expand(lines, world):
    """/** 在确认归属、源布局和行数后才允许展开。专家总数取测试模型固定的 7 个。 */"""
    result = []
    for line in lines:
        rank, source, start, end, lo, hi = line.split()
        rank, start, end, lo, hi = map(int, (rank, start, end, lo, hi))
        if not 0 <= rank < world:
            raise ValueError("unexpected EP rank")
        if MARK not in source:
            result.append((rank, source, start, end, lo, hi))
            continue
        base, suffix = source.split(MARK)
        match = re.fullmatch(r"\[(\d+):(\d+):(\d+)\]\.(.+)", suffix)
        if not match or tuple(map(int, match.groups()[:3])) != (rank, 7, world):
            raise ValueError("incorrect expert selection")
        ids = range(rank, 7, world)
        projection = match[4]
        packed = not projection.endswith(".weight")
        if not ids or (packed and (start, end) != (0, len(ids))):
            raise ValueError("invalid packed rows or empty owner")
        for expert in ids:
            name = base + MARK + ("" if packed else f"{expert}.") + projection
            first, last = (expert, expert + 1) if packed else (start, end)
            result.append((rank, name, first, last, lo, hi))
    return sorted(result)


def audit(directory, world, lines, row):
    """/** 每个 Rank 从原始文件独立提取全部本地源区间，不按集合去重。 */"""
    row["receipts"] = lines
    wanted = []
    for rank in range(world):
        model, _ = expected(directory / "model", world, rank, True)
        for item in model["tensors"]:
            for part in item["slices"]:
                wanted.append((rank, part["source"], part["row_begin"], part["row_end"],
                               part["column_begin"], part["column_end"]))
    if expand(lines, world) != sorted(wanted):
        raise ValueError("EP source intervals differ")
    row["verified_tensors"] = len(wanted)


def fixture(directory, name, row):
    """/** 仅测试区间判读。非法记录必须被拒绝，不将模拟生成的数据当作 C++ 回执。 */"""
    layout, world = VALID.get(name, VALID["packed"])
    setup(directory, layout)
    lines = []
    for rank in range(world):
        owners = range(rank, 7, world)
        for line in intervals(directory):
            if MARK in line:
                if not owners:
                    continue
                selector = f"[{rank}:7:{world}]"
                if "[0,7)" in line:
                    line = line.replace("[0,7)", selector)
                else:
                    line = line.replace(MARK, MARK + selector + ".").replace(" 0 7 0 ", f" 0 {len(owners)} 0 ")
            lines.append(f"{rank} {line}")
    target = next(i for i, line in enumerate(lines) if "[0:7:" in line)
    if name == "stride":
        lines[target] = lines[target].replace(":4]", ":3]")
    elif name == "end":
        lines[target] = lines[target].replace(":7:", ":8:")
    elif name == "foreign":
        lines[target] = lines[target].replace("[0:", "[1:")
    elif name == "count":
        lines[target] = lines[target].replace(" 0 2 0 ", " 0 3 0 ")
    elif name == "copy":
        lines.pop(next(i for i, line in enumerate(lines) if MARK not in line))
    elif name == "missing":
        lines.pop(target)
    elif name == "duplicate":
        lines.append(lines[target])
    elif name == "extra":
        lines.append("2 extra 0 1 0 1")
    elif name == "column":
        lines[target] += "1"
    elif name == "rank":
        lines[target] = "9" + lines[target][1:]
    try:
        audit(directory, world, lines, row)
    except ValueError as error:
        reasons = {"stride": "incorrect expert selection", "end": "incorrect expert selection",
                   "foreign": "incorrect expert selection", "rank": "unexpected EP rank",
                   "count": "invalid packed rows or empty owner"}
        if name not in BAD or str(error) != reasons.get(name, "EP source intervals differ"):
            raise
        row["detected"] = str(error)
        return
    if name in BAD:
        raise ValueError("bad EP receipt accepted")


def probe(args, directory, row, *, peer=False):
    """/** 以已有主机检查器执行真实编码和整组校验，缺卡禁止发起整组卸载。 */"""
    name = row["case"]
    layout, world = VALID.get(name, VALID["packed"])
    setup(directory, layout)
    mode = "valid" if name in VALID else name
    command = [str(args.build.resolve() / "weaveinfer_qwen35_moe_report_check"),
               str(directory / "model"), mode, str(world)]
    result = row["native"] = run_case(name, command, directory, 60, parse_json=False)
    if result["status"] != "PASS":
        raise ValueError("EP confirmation failed")
    lines = (directory / f"{name}.stdout.log").read_text().splitlines()
    if mode == "valid":
        audit(directory, world, lines, row)
    elif lines != (["CAPACITY 0"] if mode == "shortage" else [f"REJECTED {mode} {int(mode != 'both')}"]):
        raise ValueError("unexpected EP error or rollback")
    return ()


if __name__ == "__main__":
    raise SystemExit(run_suite("Qwen3.5 MoE 专家并行加载回执", (*VALID, *BAD), (*VALID, *FAULTS), (),
                               fixture, None, probe=probe))

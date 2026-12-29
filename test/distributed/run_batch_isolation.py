#!/usr/bin/env python3
"""独立核对采样故障的批次证据，主机模式使用正式 Worker 完成入口、协议与请求调度器。"""

import struct

from run_process_tp import run_case
from run_qwen35_batch import run_suite

HOST = ("first", "middle", "last", "device_error", "bad_id", "disabled", "prefix", "guard", "worker_pages",
        "changed", "worker_bytes", "wire_valid", "wire_generation", "wire_disagree", "wire_position", "wire_pages",
        "wire_success", "wire_mixed", "wire_rank", "wire_short", "wire_suffix", "wire_window", "wire_missing",
        "round", "round_missing")
FIXTURES = ("single", "tp2", "tp4", "tag", "rank", "count", "zero", "over", "no_sample", "disagree", "vocab",
            "uuid", "generation", "phase", "start", "length", "step", "trace", "position", "pages", "slots",
            "missing", "suffix", "short", "window")
HEADER = struct.Struct("<4sIIII")
ROW = struct.Struct("<16sQIIIQIIQQQ")
# 实际计划依次为跨页中间分块、首个采样、已有上一步结果的 Decode。
PLANS = ((bytes([1]) + bytes(15), 7, 0, 127, 2, 0, 0),
         (bytes([2]) + bytes(15), 8, 0, 0, 1, 1, 0),
         (bytes([3]) + bytes(15), 9, 1, 128, 1, 2, 0))


def inspect(frames, world, standalone):
    """/** 只接受全组同位置、逐行身份及占用完整、无结果尾部的回执。 */"""
    if not standalone or len(frames) != world:
        raise ValueError("context or rank count")
    usage = []
    for rank, frame in enumerate(frames):
        if len(frame) != HEADER.size + ROW.size * len(PLANS):
            raise ValueError("size")
        tag, owner, count, failed, vocab = HEADER.unpack_from(frame)
        if (tag, owner, count, vocab) != (b"BSF1", rank, len(PLANS), 8):
            raise ValueError("origin or model")
        if not 1 <= failed <= count or not PLANS[failed - 1][5] or (rank and failed != usage[0][0]):
            raise ValueError("failed sample")
        ranks = []
        for index, plan in enumerate(PLANS):
            fields = ROW.unpack_from(frame, HEADER.size + ROW.size * index)
            tokens = plan[3] + plan[4]
            if fields[:7] != plan or fields[7:10] != (tokens, (tokens + 127) // 128, 1):
                raise ValueError("identity or occupancy")
            ranks.append(fields[-1])
        usage.append((failed, ranks))
    return usage


def fixture(directory, name, row):
    """/** 构造并保存逐卡原始帧，故障只注入末卡，不执行设备计算。 */"""
    world = {"single": 1, "tp4": 4}.get(name, 2)
    frames = []
    for rank in range(world):
        fault = name if rank + 1 == world else ""
        header = [b"BSF1", rank, 3, 2, 8]
        changes = {"tag": (0, b"BAD1"), "rank": (1, 0), "count": (2, 2), "zero": (3, 0),
                   "over": (3, 4), "no_sample": (3, 1), "disagree": (3, 3), "vocab": (4, 7)}
        if fault in changes:
            index, value = changes[fault]
            header[index] = value
        data = HEADER.pack(*header)
        for i, plan in enumerate(PLANS):
            fields = [*plan, (129, 1, 129)[i], (2, 1, 2)[i], 1, 64 * rank + i]
            keys = ("uuid", "generation", "phase", "start", "length", "step", "trace", "position", "pages", "slots")
            if i == 2 and fault in keys:
                pos = keys.index(fault)
                fields[pos] = bytes(16) if pos == 0 else fields[pos] ^ 1
            data += ROW.pack(*fields)
        if fault == "missing":
            continue
        if fault == "suffix":
            data += bytes(4)
        if fault == "short":
            data = data[:-1]
        (directory / f"rank{rank}.bin").write_bytes(data)
        frames.append(data)
    row.update(world=world, sizes=list(map(len, frames)))
    valid = name in ("single", "tp2", "tp4")
    try:
        rows = inspect(frames, world, name != "window")
    except ValueError as error:
        if valid:
            raise
        row["rejected"] = str(error)
        return
    if not valid or rows != [(2, [64 * r + i for i in range(3)]) for r in range(world)]:
        raise ValueError("unexpected isolation evidence")
    row.update(failed_row=2, rank_bytes=[r[1] for r in rows])


def probe(args, directory, row, *, peer=False):
    """/** 调用已构建的主机检查器，按名称核对实际完成的用例。 */"""
    name = row["case"]
    command = [str(args.build.resolve() / "weaveinfer_batch_isolation_check"), name]
    native = row["native"] = run_case(name, command, directory, 30, parse_json=False)
    if native["status"] != "PASS" or (directory / f"{name}.stdout.log").read_text() != f"CHECKED {name}\n":
        raise ValueError(f"unexpected C++ result for {name}")


if __name__ == "__main__":
    raise SystemExit(run_suite("采样失败的批次隔离与独立请求续算", FIXTURES, HOST, (), fixture, None, probe=probe))

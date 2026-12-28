#!/usr/bin/env python3
"""连接稠密模型的实际加载区间、本卡输出行、完整词表和逐请求采样记录。"""

import json
import os
import struct
from unittest.mock import patch

import numpy as np

from qwen35_batch import SAMPLE
from run_generation_rounds import audit_device, collect_device, require
from run_qwen35_batch import run_suite
from run_qwen35_dp_native import TAG, partitions
from weaveinfer.qwen3_process_chat import text_config

# UUID、分配代次、上下文、生成步、Rank、词表起点、有效列、物理步长、本卡采样结果。
HEADER = struct.Struct("<16sQQQIIIII")
VALID = {"tp2_equal": (2, 16), "tp2_odd": (2, 17), "tp4_equal": (4, 16), "tp4_tied": (4, 17),
         "tp4_two": (4, 18), "tp4_three": (4, 19), "one_column": (4, 4)}
BAD = {"no_load": "receipt count", "wrong_width": "wrong worker", "load_gap": "wrong vocabulary rows",
       "load_overlap": "wrong vocabulary rows", "load_binding": "wrong binding", "bad_total": "wrong worker",
       "missing_file": "missing shard", "extra_file": "shard name", "truncated": "shard size",
       "padding": "shard size", "stride": "shard layout", "rank": "shard name", "shift": "shard layout",
       "size": "shard layout", "uuid": "shard identity", "step": "shard name", "generation": "shard name",
       "context": "context changed", "token": "broadcast token", "nonfinite": "nonfinite",
       "first": "column mismatch", "last": "column mismatch", "interior": "column mismatch",
       "negative_zero": "column mismatch", "root_moved": "root context", "duplicate": "duplicate shard",
       "sample_short": "sample size", "sample_uuid": "shard identity", "sample_nan": "nonfinite",
       "sample_duplicate": "duplicate sample", "sample_range": "sample token", "no_samples": "missing samples",
       "missing_first": "sample step gap", "empty_uuid": "invalid UUID"}
DEVICE = {"tp2": 2, "tp4": 4}


def verify(directory, log, world, vocab, hidden, tied, row):
    """/**
     * 从加载回执取得真实区间，按全局编号逐位核对每个 Worker 的分数和 Rank 0 采样输入。
     * @param directory 本会话独占的设备诊断目录。
     * @param log 含权重区间的协调器日志。
     * @param world 预期 TP 规模。
     * @param vocab 模型配置中的有效词表大小。
     * @param hidden 完整隐藏维度。
     * @param tied 配置是否允许共享输入权重。
     * @param row 记录边界和真实比较量，保留首次错位的全局 ID。
     */"""
    partitions([log], world, vocab, hidden, tied, row, replicas=1)
    loaded = row["shards"][0]
    roots = {}
    for file in sorted(directory.glob("sample_*.bin")):
        context, generation, step = map(int, file.stem.split("_")[1:])
        require(context > 0 and generation == 1 and step > 0, "sample identity")
        require(file.stat().st_size == SAMPLE.size + vocab * 4, "sample size")
        with file.open("rb") as stream:
            uuid, token = SAMPLE.unpack(stream.read(SAMPLE.size))
        key = uuid, generation, step
        require(any(uuid), "invalid UUID")
        require(key not in roots, "duplicate sample")
        require(token < vocab, "sample token")
        roots[key] = (file, token, context)
    require(roots, "missing samples")
    for uuid in {key[0] for key in roots}:
        steps = sorted(step for owner, _, step in roots if owner == uuid)
        require(steps == list(range(1, len(steps) + 1)), "sample step gap")

    files = {}
    contexts = {}
    for file in sorted(directory.glob("vocab_*.bin")):
        with file.open("rb") as stream:
            raw = stream.read(HEADER.size)
        require(len(raw) == HEADER.size, "shard size")
        uuid, generation, context, step, rank, begin, count, stride, token = HEADER.unpack(raw)
        require(rank < world and file.name == f"vocab_{rank}_{context}_{generation}_{step}.bin", "shard name")
        key = uuid, generation, step
        require(key in roots and context > 0, "shard identity")
        require((key, rank) not in files, "duplicate shard")
        require(token == roots[key][1], "broadcast token")
        require(rank or context == roots[key][2], "root context")
        require(contexts.setdefault((rank, uuid, generation), context) == context, "context changed")
        require([begin, begin + count] == loaded[rank][6:8] and stride >= count, "shard layout")
        require(file.stat().st_size == HEADER.size + count * 4, "shard size")
        files[key, rank] = file
    require(len(files) == len(roots) * world, "missing shard")

    # 汇总操作只搬运数据。即使浮点值相同，符号位变化也说明传输或列归属有误。
    boundaries = row["boundaries"] = []
    total, different, absolute, peak = 0, 0, 0., 0.
    for key, (sample, token, _) in roots.items():
        scores = np.fromfile(sample, dtype="<f4", offset=SAMPLE.size)
        require(np.isfinite(scores).all(), "nonfinite root")
        for rank, fields in enumerate(loaded):
            start, end = fields[6:8]
            local = np.fromfile(files[key, rank], dtype="<f4", offset=HEADER.size)
            require(np.isfinite(local).all(), "nonfinite shard")
            reference = scores[start:end]
            mismatch = np.flatnonzero(local.view("<u4") != reference.view("<u4"))
            errors = np.abs(local.astype(np.float64) - reference)
            total += local.size
            different += mismatch.size
            peak = max(peak, float(errors.max()))
            absolute += float(errors.sum())
            if mismatch.size and "first_difference" not in row:
                index = int(mismatch[0])
                row["first_difference"] = dict(uuid=key[0].hex(), step=key[2], rank=rank, local_column=index,
                                               global_id=start + index, local=float(local[index]),
                                               gathered=float(reference[index]))
            boundaries.append(dict(uuid=key[0].hex(), step=key[2], rank=rank, first=start, last=end - 1,
                                   left=float(local[0]), right=float(local[-1]), token=token))
    row.update(compared_elements=total, failed_elements=different, max_abs_error=peak, mean_abs_error=absolute / total,
               threshold=0, numeric_status="WARNING" if different else "PASS")
    require(not different, "column mismatch")


def fixture(directory, name, row):
    """/** 独立逐列分配完整词表，故障只修改一份证据，确保拒绝原因可归因。 */"""
    world, vocab = VALID.get(name, (4, 19))
    tied = name == "tp4_tied"
    uuid = bytes(range(16))
    receipts = []
    first = 0
    for rank in range(world):
        count = len(range(rank, vocab, world))
        end = first + count
        fields = [rank, rank, vocab, 32, first, end, first, end, int(tied), 10]
        if rank == 1:
            for case, index, delta in (("load_gap", 6, 1), ("load_overlap", 6, -1), ("wrong_width", 3, 1),
                                       ("load_binding", 8, 1), ("bad_total", 2, 1)):
                if name == case:
                    fields[index] += delta
        receipts.append(TAG + " " + " ".join(map(str, fields)))
        for step in (1, 2):
            values = np.arange(vocab, dtype="<f4") + step
            values[0] = 0.
            if rank == 0 and name != "no_samples":
                data = SAMPLE.pack(uuid, vocab - 1) + values.tobytes()
                if name == "empty_uuid":
                    data = bytes(16) + data[16:]
                if name == "sample_nan":
                    data = data[:SAMPLE.size] + struct.pack("<f", float("nan")) + data[SAMPLE.size + 4:]
                if name == "sample_short":
                    data = data[:-1]
                if name == "sample_uuid":
                    data = b"\xff" + data[1:]
                if name == "sample_range":
                    data = SAMPLE.pack(uuid, vocab) + data[SAMPLE.size:]
                (directory / f"sample_1_1_{step}.bin").write_bytes(data)
                if name == "sample_duplicate":
                    (directory / f"sample_2_1_{step}.bin").write_bytes(data)

            local = values[first:end].copy()
            header = [uuid, 1, rank + 1, step, rank, first, count, count + 3, vocab - 1]
            if step == 2 and rank == 1:
                if name == "missing_file":
                    continue
                if name == "uuid":
                    header[0] = bytes(16)
                for case, index, value in (("generation", 1, 3), ("step", 3, 3), ("rank", 4, 2), ("stride", 7, 0),
                                           ("shift", 5, first + 1), ("size", 6, count - 1), ("token", 8, 0)):
                    if name == case:
                        header[index] = value
                if name in ("first", "last", "interior", "nonfinite"):
                    local[dict(first=0, last=-1, interior=2, nonfinite=0)[name]] = np.inf if name == "nonfinite" else -1.
                if name in ("context", "duplicate"):
                    if name == "duplicate":
                        (directory / "vocab_1_2_1_2.bin").write_bytes(HEADER.pack(*header) + local.tobytes())
                    header[2] = 7
            if rank == 0 and name == "negative_zero":
                local[0] = -0.
            if rank == 0 and name == "root_moved":
                header[2] = 9
            data = HEADER.pack(*header) + local.tobytes()
            if rank == 1 and name == "padding":
                data += bytes(4)
            if rank == 1 and name == "truncated":
                data = data[:-1]
            if rank == 1 and name == "extra_file":
                (directory / "vocab_extra.bin").write_bytes(data)
            (directory / f"vocab_{rank}_{header[2]}_1_{step}.bin").write_bytes(data)
        first = end

    if name == "missing_first":
        (directory / "sample_1_1_1.bin").unlink()
    log = "\n".join(receipts[1:] if name == "no_load" else receipts)
    (directory / "native.stderr.log").write_text(log)
    try:
        verify(directory, log, world, vocab, 32, tied, row)
    except AssertionError as error:
        require(name in BAD and BAD[name] in str(error), f"{name}: {error}")
        row["detected"] = str(error)
        return
    require(name in VALID, "accepted damaged evidence")


def probe(args, directory, row, *, peer=False):
    """/** 使用常驻进程的实际单请求和多请求生成，诊断只改变观测范围。 */"""
    world = DEVICE[row["case"]]
    config = json.loads((args.model / "config.json").read_text())
    text = text_config(config)
    tied = text.get("tie_word_embeddings", config.get("tie_word_embeddings", False))
    with patch.dict(os.environ, WEAVEINFER_TRACE_VOCAB_SHARDS="1"):
        vocab, tokenizer = collect_device(args, directory, row, world=world)
    return vocab, tokenizer, world, text["hidden_size"], tied


def device(directory, vocab, tokenizer, world, hidden, tied, row):
    """/** 先核对分片和物理拷贝，再按请求独立验证流式输出和生成结论。 */"""
    require([(w["rank"], w["device"]) for w in row["ready"]["workers"]] == [(i, i) for i in range(world)],
            "wrong workers")
    log = (directory / "session" / "native.stderr.log").read_text()
    verify(directory, log, world, vocab, hidden, tied, row)
    audit_device(directory, vocab, tokenizer, row)


if __name__ == "__main__":
    raise SystemExit(run_suite("稠密输出词表的有效行与全局编号", (*VALID, *BAD), (), DEVICE, fixture, device,
                               probe=probe, device_backend="process/TP2,TP4"))

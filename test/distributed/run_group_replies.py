#!/usr/bin/env python3
"""独立构造普通 TP 回执，验证组内只有根卡上传采样结果。"""

import struct

from run_process_tp import run_case
from run_qwen35_batch import run_suite


IDENTITY = "executor reply identity mismatch"
PROGRESS = "invalid executor progress or usage"
MISSING = "incomplete TP batch replies"
MISMATCH = "inconsistent TP batch progress at rank 1"
TAIL = "unexpected executor message suffix"
SHORT = "truncated process TP integer"

# 每项只注入一种错误。每个输入分别用于 Python 帧检查和正式 C++ 主机检查。
CASES = {
    "tp1": (1, "single", None), "tp1_trace": (1, "trace", None),
    "tp2_zero": (2, "single", None), "tp4_trace": (4, "trace", None),
    "tp4_mixed": (4, "mixed", None), "tp1_mixed": (1, "mixed", None),
    "missing_rank": (4, "mixed", MISSING), "extra_rank": (2, "single", MISSING),
    "missing_root": (2, "single", SHORT), "extra_token": (2, "single", PROGRESS),
    "peer_scores": (4, "trace", TAIL), "bad_token": (2, "single", PROGRESS),
    "missing_scores": (2, "trace", PROGRESS), "zero_step_id": (4, "mixed", PROGRESS),
    "bad_uuid": (4, "single", IDENTITY), "bad_generation": (2, "single", IDENTITY),
    "bad_step": (2, "single", IDENTITY), "bad_computed": (2, "single", PROGRESS),
    "bad_slots": (2, "single", PROGRESS), "bad_pages": (2, "single", PROGRESS),
    "all_short_page": (4, "mixed", PROGRESS),
    "bad_vocab": (2, "single", MISMATCH), "wrong_order": (4, "mixed", IDENTITY),
    "bad_count": (4, "mixed", "batch reply count mismatch"), "short_peer": (2, "single", SHORT),
}
ROWS = ((1, 2, 1, 4, 0, 1), (2, 3, 7, 129, 3, 2), (3, 4, 0, 32, 0, 1))
SCORES = (3.0, -1.5, 0.0, -2.0)


def wire(name, directory):
    """/**
     * 生成各卡独立的小端应答，混合批次的末行没有采样。
     * @param name 选择单一异常或合法输入。
     * @param directory 保存各连接原始文件的独立目录。
     * @return 按连接顺序排列的文件路径。
     */"""
    world, shape, _ = CASES[name]
    files = []
    for rank in range(world + int(name == "extra_rank") - int(name == "missing_rank")):
        frames = []
        for i, (uid, generation, step, computed, token, pages) in enumerate(ROWS if shape == "mixed" else ROWS[:1]):
            vocab, slots = 4, 1
            if rank == 1:
                uid += int(name == "bad_uuid")
                generation += int(name == "bad_generation")
                step += int(name == "bad_step")
                computed += int(name == "bad_computed")
                vocab += int(name == "bad_vocab")
                slots -= int(name == "bad_slots")
                pages += int(name == "bad_pages")
            if name == "all_short_page" and i == 1:
                # 第 129 个位置已跨页，即便四卡一致报告一页也必须在解码时拒绝。
                pages -= 1
            if name == "bad_token":
                token = vocab
            if i == 2 and name == "zero_step_id":
                token = 1

            root = (rank == 0 and name != "missing_root") or (rank == 1 and name == "extra_token")
            frame = struct.pack("<I16sQQII", 3, bytes([uid]), generation, step, vocab, computed)
            if root:
                frame += struct.pack("<I", token)
            frame += struct.pack("<QQQ", pages, slots, 512 + rank * 16 + i)
            if root or (rank == 3 and name == "peer_scores"):
                scores = SCORES if shape == "trace" and name != "missing_scores" else ()
                frame += struct.pack(f"<I{len(scores)}f", len(scores), *scores)
            frames.append(frame)

        if rank == 3 and name == "wrong_order":
            frames.reverse()
        if len(frames) > 1:
            raw = struct.pack("<I", len(frames) - int(rank == 3 and name == "bad_count"))
            raw += b"".join(struct.pack("<I", len(f)) + f for f in frames)
        else:
            raw = frames[0]
        path = directory / f"rank{rank}.bin"
        path.write_bytes(raw[:-1] if rank == 1 and name == "short_peer" else raw)
        files.append(path)
    return files


def inspect(files, world, shape):
    """/**
     * 以固定布局和已知结果核对合成输入，不调用被测 C++ 编码器。
     * @param files 逐卡帧文件。
     * @param world 预期卡数。
     * @param shape 单步、诊断或混合批次。
     * @return 完整回执的字节数，字段或边界异常抛出 ValueError。
     */"""
    if len(files) != world:
        raise ValueError("missing or extra rank")
    sizes = []
    for rank, path in enumerate(files):
        raw = path.read_bytes()
        sizes.append(len(raw))
        if shape == "mixed" and raw[:4] != b"\x03\x00\x00\x00":
            raise ValueError("batch count")
        cursor = 4 if shape == "mixed" else 0
        for i, (uid, generation, step, computed, token, pages) in enumerate(ROWS if shape == "mixed" else ROWS[:1]):
            fmt = "<I16sQQIIQQQ" if rank else ("<I16sQQIIIQQQI4f" if shape == "trace" else "<I16sQQIIIQQQI")
            size = struct.calcsize(fmt)
            if shape == "mixed":
                if int.from_bytes(raw[cursor:cursor+4], "little") != size:
                    raise ValueError("item length")
                cursor += 4
            values = (3, uid.to_bytes(16, "little"), generation, step, 4, computed)
            if not rank:
                values += (token,)
            values += (pages, 1, 512 + rank * 16 + i)
            if not rank:
                values += (4, *SCORES) if shape == "trace" else (0,)
            if len(raw) < cursor + size or struct.unpack_from(fmt, raw, cursor) != values:
                raise ValueError(f"rank {rank} row {i} fields")
            cursor += size
        if cursor != len(raw):
            raise ValueError("trailing data")
    return sizes


def fixture(directory, name, row):
    """/** 验证独立的帧布局与异常输入，保留错误位置，不运行原生程序。 */"""
    world, shape, error = CASES[name]
    files = wire(name, directory)
    try:
        row["bytes_per_rank"] = inspect(files, world, shape)
    except ValueError as exc:
        if not error:
            raise
        row["rejected"] = str(exc)
    else:
        if error:
            raise AssertionError(f"accepted {name}")


def probe(args, directory, row, *, peer=False):
    """/** 仅执行已有检查器，核对返回码和完整拒绝原因，检查器故障不能算作预期拒绝。 */"""
    name = row["case"]
    world, shape, error = CASES[name]
    cmd = [str(args.build.resolve() / "weaveinfer_group_replies_check"), str(world), shape]
    cmd.extend(map(str, wire(name, directory)))
    result = row["native"] = run_case(name, cmd, directory, 30, parse_json=False)
    result["backend"] = "C++/group-replies"
    actual = (directory / f"{name}.stdout.log").read_text()
    expected = f"REJECTED {error}" if error else f"ACCEPTED {3 if shape == 'mixed' else 1}"
    if result["status"] != "PASS" or actual != expected + "\n":
        raise ValueError(f"{name} TP{world} {shape}: {actual!r} expected {expected!r}")


if __name__ == "__main__":
    raise SystemExit(run_suite("普通 TP 回执与采样结果归属", CASES, tuple(CASES), (), fixture, None, probe=probe))

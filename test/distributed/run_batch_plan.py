#!/usr/bin/env python3
"""逐行核对单项、混排与 MTP 下发帧。Python 只负责构造独立证据和判读报告。"""

from struct import Struct, pack

from run_process_tp import run_case
from run_qwen35_batch import run_suite

ROW = Struct("<16sQIIIQI")
PREFILL = (bytes(range(16)), (1 << 35) + 1, 0, 128, 7, 0, 0)
DECODE = (bytes(range(31, 15, -1)), 3, 1, 130, 1, 7, 0)
END = (b"Z" * 16, 2, 0, 256, 5, 1, 0)
LOCAL = ("prompt", "capacity", "slots", "directory", "model", "reason", "owner",
         "local_position", "local_first", "local_width")
WIRE = {
    "single": "", "mixed": "", "reverse": "", "verify": "",
    "repeat": "invalid or duplicate batch item", "empty_id": "missing batch identity",
    "empty_generation": "missing batch identity", "phase": "invalid executor plan",
    "step_zero": "invalid executor plan", "step_first": "invalid executor plan",
    "position_zero": "invalid executor plan", "overrun": "invalid executor plan",
    "different_width": "inconsistent decode verification count", "missing_extension": "inconsistent decode verification count",
    "suffix": "unexpected executor message suffix", "partial": "truncated process TP integer",
}


def sample(directory, name, row):
    """/**
     * 构造独立二进制证据，按完整 UUID 和 64 位代次记录现场。
     * @param directory 单例输出目录。
     * @param name 合法排序或单个错误。
     * @param row 保存逐行字段及扩展。
     * @return 下发文件和正确解析时应见的逐行输出，拒绝例由调用方单独核对。
     */"""
    rows = [list(item) for item in (PREFILL, DECODE, END)]
    drafts = [0, 0, 0]
    if name == "single":
        rows = [rows[1]]
        drafts = [0]
    elif name == "reverse":
        rows.reverse()
    elif name in ("verify", "missing_extension"):
        rows[1][4] = 4
        if name == "verify":
            drafts[1] = 3
    elif name == "repeat":
        rows[1][0] = PREFILL[0]
    elif name == "empty_id":
        rows[1][0] = bytes(16)
    elif name == "empty_generation":
        rows[1][1] = 0
    elif name == "phase":
        rows[1][2] = 2
    elif name == "position_zero":
        rows[1][3] = 0
    elif name == "overrun":
        rows[0][4] = (1 << 32) - 1
    elif name in ("step_zero", "step_first"):
        rows[1][5] = int(name == "step_first")
    elif name == "different_width":
        rows[1][4], drafts[1] = 4, 2

    body = pack("<II", 3, len(rows)) + b"".join(ROW.pack(*item) for item in rows)
    if any(drafts):
        body += b"MVR1" + pack("<3I", *drafts)
    if name == "partial":
        body = body[:-1]
    if name == "suffix":
        body += b"PROMPT"
    path = directory / "batch.bin"
    path.write_bytes(body)
    row.update(fields=[[item[0].hex(), *item[1:]] for item in rows], drafts=drafts, bytes=len(body))
    expected = "".join(" ".join(map(str, (*item[0], *item[1:], k))) + "\n" for item, k in zip(rows, drafts))
    return path, expected


def fixture(directory, name, row):
    """/**
     * 核对合法样本的固定偏移及扩展，不调用 C++，不计入主机验收。
     * @param directory 原始输入保存位置。
     * @param name 合法样本名称。
     * @param row 保存逐位置证据。
     */"""
    path, _ = sample(directory, name, row)
    data = path.read_bytes()
    items = [DECODE] if name == "single" else [PREFILL, DECODE, END]
    if name == "reverse":
        items.reverse()
    if data[:8] != pack("<II", 3, len(items)):
        raise ValueError("bad prefix")
    cursor = 8
    for identity, generation, phase, start, count, step, trace in items:
        if name == "verify" and phase:
            count = 4
        chunk = data[cursor:cursor + 48]
        values = [int.from_bytes(chunk[a:b], "little") for a, b in
                  ((16, 24), (24, 28), (28, 32), (32, 36), (36, 44), (44, 48))]
        if chunk[:16] != identity or values != [generation, phase, start, count, step, trace]:
            raise ValueError(f"row at offset {cursor}")
        cursor += 48
    if data[cursor:] != (pack("<4I", 0x3152564D, 0, 3, 0) if name == "verify" else b""):
        raise ValueError("unexpected extension")


def probe(args, directory, row, *, peer=False):
    """/**
     * 执行已有主机检查器，逐字段核对完整输出或预期拒绝原因。
     * @param args 已有构建目录。
     * @param directory 用例独占目录。
     * @param row 保留命令、结果及原始输入。
     * @param peer 公共驱动保留参数。
     */"""
    name = row["case"]
    cmd = [str(args.build.resolve() / "weaveinfer_group_replies_check")]
    if name in LOCAL:
        cmd.extend(("--local-plan", name))
        expected = f"BLOCKED {name}\n"
    else:
        path, expected = sample(directory, name, row)
        cmd.extend(("--wire-plan", str(path)))
        if WIRE[name]:
            expected = f"REJECTED {WIRE[name]}\n"
    result = row["native"] = run_case(name, cmd, directory, 30, parse_json=False)
    actual = (directory / f"{name}.stdout.log").read_text()
    if result["status"] != "PASS" or actual != expected:
        raise ValueError(f"{name} {actual!r} expected {expected!r}")


if __name__ == "__main__":
    fixtures = tuple(key for key, error in WIRE.items() if not error)
    raise SystemExit(run_suite("批次下发与计算行归属", fixtures, (*WIRE, *LOCAL), (), fixture, None, probe=probe))

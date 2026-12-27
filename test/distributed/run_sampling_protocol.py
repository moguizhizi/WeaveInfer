#!/usr/bin/env python3
"""以独立的小端帧核对进程采样协议。合成模式不调用编译器、检查器或设备。"""

import math
import struct

from run_process_tp import run_case
from run_qwen35_batch import run_suite


def begin(resume=False):
    """/**
     * 按协议独立生成到输入 ID 结束的帧头，不含已接受步数。
     * @param resume 是否携带第二代已接受的输出零。
     * @return BeginRequest 的二进制前缀。
     */"""
    prompt = (4, 5, 6, 0) if resume else (4, 5, 6)
    return struct.pack("<I16sQII", 2, bytes([1]), 2 if resume else 1, 6, len(prompt)) + struct.pack(
        f"<{len(prompt)}I", *prompt)


def sampling(temperature=0.0, top_k=3, top_p=math.nextafter(0.5, 1.0), seed=2**32 - 1):
    """/** 编码 SMP1 段，温度与累计阈值均保留完整 FP64 位模式。 */"""
    return struct.pack("<4sdIdI", b"SMP1", temperature, top_k, top_p, seed)


FIRST = begin() + struct.pack("<Q", 0)
RESUMED = begin(True) + struct.pack("<Q", 1)
GUARD = struct.pack("<4sQIII", b"GRD1", 500, 2, 0, 9)
EXT = sampling()
INVALID = "invalid sampling extension"
TAIL = "unexpected executor message suffix"
BAD_GUARD = "invalid continuation guard"
BAD_INPUT = "invalid request sampling parameters"
MAX_EOS = (2**20 - len(FIRST) - 16 - len(EXT)) // 4
# 字节表示成功应答，错误字符串表示预期拒绝。所有交接按二进制比较，不做浮点容差转换。
ENCODE = {"begin": FIRST + EXT, "resume": RESUMED + EXT, "negative": BAD_INPUT, "nonfinite": BAD_INPUT,
          "full": FIRST + struct.pack("<4sQI", b"GRD1", 0, MAX_EOS) + bytes(4 * MAX_EOS) + EXT,
          "misplaced": BAD_INPUT, "oversized": "oversized continuation guard",
          "batch": "invalid or duplicate batch item", "ahead": "invalid or duplicate batch item"}
DECODE = {
    "legacy": (begin(), None), "legacy_resume": (RESUMED, None), "legacy_guard": (FIRST + GUARD, None),
    "seed_only": (FIRST + sampling(0, 0, 1, 1), None), "guard": (FIRST + GUARD + EXT, None),
    "guard_resume": (RESUMED + GUARD + EXT, None), "positive": (FIRST + sampling(1e-300), None),
    "limits": (FIRST + sampling(1, 2**32 - 1, 1, 0), None),
    "nan": (FIRST + sampling(math.nan), INVALID), "infinite": (FIRST + sampling(math.inf), INVALID),
    "negative_value": (FIRST + sampling(-1), INVALID), "zero_p": (FIRST + sampling(top_p=0), INVALID),
    "large_p": (FIRST + sampling(top_p=math.nextafter(1.0, 2.0)), INVALID),
    "nan_p": (FIRST + sampling(top_p=math.nan), INVALID), "default": (FIRST + sampling(0, 0, 1, 0), INVALID),
    "unknown_tag": (FIRST + b"BAD1", BAD_GUARD), "repeat_guard": (FIRST + GUARD * 2, BAD_GUARD),
    "repeat": (FIRST + EXT * 2, TAIL), "reversed": (FIRST + EXT + GUARD, TAIL),
    "trailing": (FIRST + EXT + bytes(1), TAIL), "short": (FIRST + EXT[:-1], "truncated process TP integer"),
    "short_p": (FIRST + GUARD + EXT[:23], "truncated process TP integer"),
}
FIXTURES = ("exact", "rejected", "seed_lost", "p_rounded", "missing_guard", "wrong_history",
            "accepted_error", "wrong_error", "unexpected_error", "nonzero_exit")


def verify(result, actual, expected):
    """/**
     * 只接受完整匹配的帧或明确指定的拒绝。程序失败不能充当预期拒绝。
     * @param result 已记录退出状态的进程报告。
     * @param actual 原始标准输出。
     * @param expected 独立编码的完整二进制帧或拒绝原因。
     */"""
    if result.get("status") != "PASS":
        raise ValueError("probe execution failed")
    message = expected.hex() if isinstance(expected, bytes) else "REJECTED " + expected
    if actual != message + "\n":
        raise ValueError(f"wire output ({len(actual)} chars) {actual[:160]!r} "
                         f"expected ({len(message) + 1} chars) {message[:160]!r}")


def fixture(directory, name, row):
    """/** 只核对判定逻辑及独立帧边界，保留原始合成输出。 */"""
    if (len(FIRST) != 56 or len(RESUMED) != 60 or len(GUARD) != 24 or len(EXT) != 28
            or len(ENCODE["full"]) != 2**20):
        raise ValueError("fixture frame sizes")
    expected = RESUMED + GUARD + EXT
    actual = expected.hex()
    result = {"status": "PASS"}
    if name in ("rejected", "accepted_error", "wrong_error", "nonzero_exit"):
        expected = INVALID
        if name != "accepted_error":
            actual = "REJECTED " + (TAIL if name == "wrong_error" else expected)
        if name == "nonzero_exit":
            result["status"] = "FAIL"
    elif name == "seed_lost":
        actual = (RESUMED + GUARD + sampling(seed=0)).hex()
    elif name == "p_rounded":
        actual = (RESUMED + GUARD + sampling(top_p=0.5)).hex()
    elif name == "missing_guard":
        actual = (RESUMED + EXT).hex()
    elif name == "wrong_history":
        actual = (FIRST + GUARD + EXT).hex()
    elif name == "unexpected_error":
        actual = "REJECTED " + INVALID
    (directory / "stdout.txt").write_text(actual + "\n")
    try:
        verify(result, actual + "\n", expected)
    except ValueError as error:
        if name in ("exact", "rejected"):
            raise
        row["rejected"] = str(error)
    else:
        if name not in ("exact", "rejected"):
            raise AssertionError(f"accepted {name}")


def probe(args, directory, row, *, peer=False):
    """/** 向已有主机产物提供单个输入，逐字节核对正式编码或解码再编码的结果。 */"""
    name = row["case"]
    cmd = [str(args.build.resolve() / "weaveinfer_sampling_protocol_check")]
    if name in ENCODE:
        cmd.extend(["encode", name])
        expected = ENCODE[name]
    else:
        raw, error = DECODE[name]
        path = directory / "input.bin"
        path.write_bytes(raw)
        cmd.extend(["decode", str(path)])
        expected = error or raw
    result = row["native"] = run_case(name, cmd, directory, 30, parse_json=False)
    result["backend"] = "C++/sampling-protocol"
    verify(result, (directory / f"{name}.stdout.log").read_text(), expected)


if __name__ == "__main__":
    raise SystemExit(run_suite("固定采样参数的初始化帧", FIXTURES, (*ENCODE, *DECODE), (), fixture, None, probe=probe))

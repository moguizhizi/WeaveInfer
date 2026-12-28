#!/usr/bin/env python3
"""独立构造公共执行错误报文，核对身份、可选证据、字段边界和 C++ 拒绝原因。"""

import struct

from run_process_tp import run_case
from run_qwen35_batch import run_suite

FRAME = "invalid executor failure frame"
SOURCE = "invalid executor failure source"
STATUS = "invalid executor failure status"
IDENTITY = "invalid executor failure identity"
MISMATCH = "executor failure command mismatch"
SUFFIX = "unexpected executor message suffix"
SHORT = "invalid model string length"
CODES = (
    "invalid_argument", "unsupported", "model_not_registered", "load_failed", "not_ready",
    "request_exists", "request_not_found", "generation_mismatch", "busy", "resource_exhausted",
    "restore_failed", "invalid_state", "compute_failed", "collective_failed", "release_failed",
    "resource_unknown", "internal_error",
)
CASES = {name: (code, None) for code, name in enumerate(CODES, 1)}
CASES.update({
    "stale_sequence": (2, FRAME), "other_rank": (2, SOURCE), "unknown_code": (2, STATUS),
    "missing_request": (2, IDENTITY), "stale_generation": (2, MISMATCH), "wrong_op": (2, MISMATCH),
    "trailing_byte": (2, SUFFIX), "short_message": (2, SHORT),
})


def wire(name, directory):
    """/**
     * 在每个独立目录保存会话号、指令序号及原始小端错误正文。
     * @param name 单帧用例，负例每次只改变一个条件。
     * @param directory 该用例的证据目录。
     * @return 提交给检查器的文件路径。
     */"""
    code, _ = CASES[name]
    key = code != 1 and name != "missing_request"
    native, usage = code % 2 == 0, code % 3 == 0
    flags = int(key) | (native << 1) | (usage << 2)
    data = struct.pack("<QQ4s5I", 17, 8 if name == "stale_sequence" else 9, b"EFR1",
                       2 if name == "other_rank" else 1, 4 if name == "wrong_op" else 3,
                       18 if name == "unknown_code" else code, (code-1) % 5 + 1, flags)
    if key:
        data += struct.pack("<16sQ", b"\x01", 1 if name == "stale_generation" else 2)
    if native:
        data += struct.pack("<i", -(1 << 31) if code == 2 else -code)
    if usage:
        data += bytes(24) if code == 3 else struct.pack("<3Q", 9, 0, (1 << 64)-1)

    text = b"" if code == 1 else b"m" * (4096-52) if code == 17 else b"diagnostic"
    data += struct.pack("<I", len(text)) + text
    if name == "trailing_byte":
        data += b"\0"
    if name == "short_message":
        data = data[:-1]
    path = directory / "failure.bin"
    path.write_bytes(data)
    return path


def inspect(data, expected):
    """/**
     * 按固定偏移验证独立报文，保留已知为零和完全未知两种资源证据。
     * @param data 从用例文件读取的字节。
     * @param expected 正常帧的错误编号。
     * @return 可导出的结构字段，身份或正文不符合要求时报告具体原因。
     */"""
    if data[:16] != struct.pack("<QQ", 17, 9) or len(data) > 4112:
        raise ValueError(FRAME)
    if data[16:24] != b"EFR1\x01\0\0\0":
        raise ValueError(SOURCE)
    op, code, scope, flags = struct.unpack_from("<4I", data, 24)
    if not (1 <= op <= 7 and 1 <= code <= 17 and 1 <= scope <= 5 and flags <= 7):
        raise ValueError(STATUS)
    if scope == 2 and not flags & 1:
        raise ValueError(IDENTITY)
    offset = 40
    if op != 3:
        raise ValueError(MISMATCH)
    if flags & 1:
        uid, generation = struct.unpack_from("<16sQ", data, offset)
        if uid != bytes([1]) + bytes(15) or generation != 2:
            raise ValueError(MISMATCH)
        offset += 24
    native = usage = None
    if flags & 2:
        native, = struct.unpack_from("<i", data, offset)
        offset += 4
    if flags & 4:
        usage = struct.unpack_from("<3Q", data, offset)
        offset += 24

    size, = struct.unpack_from("<I", data, offset)
    text = data[offset+4:]
    if len(text) < size:
        raise ValueError(SHORT)
    if len(text) > size:
        raise ValueError(SUFFIX)
    if code != expected or scope != ((expected-1) % 5)+1 or bool(flags & 1) != (expected > 1):
        raise AssertionError("incorrect category, scope or identity")
    if native != (None if code % 2 else -2147483648 if code == 2 else -code):
        raise AssertionError("incorrect native code")
    if usage != (None if code % 3 else (0, 0, 0) if code == 3 else (9, 0, 18446744073709551615)):
        raise AssertionError("incorrect resource evidence")
    if text != (b"" if code == 1 else b"m"*4044 if code == 17 else b"diagnostic"):
        raise AssertionError("incorrect diagnostic text")
    return dict(code=code, scope=scope, flags=flags, native_code=native, usage=usage, text_bytes=size)


def fixture(directory, name, row):
    """/** 只核对合成报文和拒绝原因，保存原始输入，不加载原生程序。 */"""
    code, error = CASES[name]
    path = wire(name, directory)
    try:
        row["evidence"] = inspect(path.read_bytes(), code)
    except ValueError as exc:
        if str(exc) != error:
            raise
        row["rejected"] = str(exc)
    else:
        if error:
            raise AssertionError(f"accepted {name}")


def probe(args, directory, row, *, peer=False):
    """/** 用预先构建的检查器核对正式编解码与原始计划，进程异常不能计作协议拒绝。 */"""
    name = row["case"]
    code, error = CASES[name]
    cmd = [str(args.build.resolve() / "weaveinfer_executor_failure_check"), str(0 if error else code),
           str(wire(name, directory))]
    result = row["native"] = run_case(name, cmd, directory, 30, parse_json=False)
    result["backend"] = "C++/executor-failure"
    actual = (directory / f"{name}.stdout.log").read_text()
    expected = f"REJECTED {error}" if error else f"PRESERVED {code}"
    if result["status"] != "PASS" or actual != expected + "\n":
        raise ValueError(f"{name}: {actual!r} expected {expected!r}")


if __name__ == "__main__":
    raise SystemExit(run_suite("公共执行错误回执", CASES, tuple(CASES), (), fixture, None, probe=probe))

#!/usr/bin/env python3
"""单卡请求级输入拒绝的线格式、完成顺序、正式调度和 GPU 续算验证。"""

import struct

from run_process_tp import run_case, worker_result_lines
from run_qwen35_batch import run_suite

HOST = ("middle", "tail", "all", "unproven", "scope", "generation", "written", "native", "unknown",
        "changed", "guarded", "wrong_row", "wire_generation", "wire_count", "wire_step", "wire_pages", "wire_slots",
        "wire_suffix", "wire_short", "wire_tp", "wire_window", "round", "round_bad_usage")
FIXTURES = ("valid", "last", "limit", "tag", "uuid", "epoch", "phase", "start", "count", "step", "trace",
            "vocab", "pages", "slots", "size", "empty", "long", "nul", "short", "suffix", "early", "ready",
            "tp", "window")
DEVICE = ("device", "dense_early", "dense_missing")
HEADER = struct.Struct("<4s16sQIIIQIIQQQI")
PLAN = (b"BRI1", bytes([2]) + bytes(15), 7, 0, 128, 2, 1, 0)
READY = struct.Struct("<4sI")


def inspect(data, *, last, world, ordinary):
    """/** 独立按列检查拒绝帧与原始计划。只有原末行允许追加整批空闲页数。 */"""
    if world != 1 or not ordinary or len(data) < HEADER.size:
        raise ValueError("context or size")
    fields = HEADER.unpack_from(data)
    if fields[:8] != PLAN or fields[8:12] != (8, 1, 1, 0):
        raise ValueError("identity or occupancy")
    size = fields[-1]
    message = data[HEADER.size:HEADER.size + size]
    if not 1 <= size <= 4096 or len(message) != size or b"\x00" in message:
        raise ValueError("diagnostic")
    suffix = data[HEADER.size + size:]
    if suffix and (not last or len(suffix) != READY.size or READY.unpack(suffix) != (b"KVR1", 5)):
        raise ValueError("batch balance")
    return len(message), bool(suffix)


def fixture(directory, name, row):
    """/** 只核对独立构造的二进制证据。保留每个变异的原始帧，不调用编译器或设备。 */"""
    message = {"limit": b"a" * 4096, "empty": b"", "long": b"a" * 4097, "nul": b"a\x00b"}.get(name, b"bad input")
    changes = {"tag": (0, b"BAD1"), "uuid": (1, bytes(16)), "epoch": (2, 8), "phase": (3, 1),
               "start": (4, 129), "count": (5, 1), "step": (6, 2), "trace": (7, 1),
               "vocab": (8, 0), "pages": (9, 2), "slots": (10, 0), "size": (12, 1024)}
    fields = [*PLAN, 8, 1, 1, 0, len(message)]
    if name in changes:
        index, value = changes[name]
        fields[index] = value
    data = HEADER.pack(*fields) + message
    if name in ("last", "early", "ready"):
        data += READY.pack(b"KVR1", 5 if name != "ready" else 2**32 - 1)
    if name == "short":
        data = data[:HEADER.size - 1]
    if name == "suffix":
        data += b"\x00"
    (directory / "rejected.bin").write_bytes(data)
    row.update(bytes=len(data), world=4 if name == "tp" else 1)
    valid = name in ("valid", "last", "limit")
    try:
        size, balance = inspect(data, last=name in ("last", "ready"), world=row["world"], ordinary=name != "window")
    except ValueError as error:
        if valid:
            raise
        row["rejected"] = str(error)
        return
    if not valid or size != len(message) or balance != (name == "last"):
        raise ValueError("unexpected input rejection evidence")


def probe(args, directory, row, *, peer=False):
    """/** 调用已有检查器，主机与单卡模式分别记录原始命令和返回码。 */"""
    name = row["case"]
    build = args.build.resolve()
    command = [str(build / "weaveinfer_input_rejection_check"), name]
    if name in DEVICE:
        command += [str(build / "weaveinfer_tp_worker"), str(args.model.resolve())]
    native = row["native"] = run_case(name, command, directory, 900 if name in DEVICE else 30, parse_json=False)
    if native["status"] != "PASS":
        raise ValueError(f"{name} {row['backend']} failed")
    output = (directory / f"{name}.stdout.log").read_text()
    if name in DEVICE:
        return name, output
    if output != f"CHECKED {name}\n":
        raise ValueError(f"unexpected evidence {output!r}")


def verify_device(directory, name, output, row):
    """/** 只接受未受影响的两个请求各一次续算。检查器已对照各自实际分数的贪心 ID。 */"""
    lines = worker_result_lines(output.splitlines())
    if len(lines) != 3 or lines[-1] != f"CHECKED {name}":
        raise ValueError("missing release or shutdown")
    results = {}
    for owner, line in zip((1, 3), lines):
        label, seq, first, second, vocab = line.split()
        if label != "CONTINUE" or int(seq) != owner or not 0 <= int(first) < int(vocab) or not 0 <= int(second) < int(vocab):
            raise ValueError("unexpected continuation or token")
        results[seq] = [int(first), int(second)]
    row.update(tokens=results, rejected_request=2)


if __name__ == "__main__":
    raise SystemExit(run_suite("单卡批内输入拒绝与独立续算", FIXTURES, HOST, DEVICE, fixture,
                               verify_device, probe=probe, device_warmup=0))

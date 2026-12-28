#!/usr/bin/env python3
"""跨卡按需查询、共享引用核对和独立请求退出后的继续生成。"""

import struct

from run_process_tp import run_case
from run_qwen35_batch import run_suite


INCOMPLETE = "invalid request reference query"
IDENTITY = "executor reply identity mismatch"
STALE = "process TP session/sequence mismatch"
PROGRESS = "invalid executor progress or usage"
CASES = {
    "absent": (1, "A", ""), "still_held": (2, "HH", ""), "partial": (4, "AAHA", ""),
    "other": (2, "AD", ""), "empty": (1, "H", ""), "clean": (4, "AAAA", ""),
    "missing": (2, "A", INCOMPLETE), "extra": (1, "AA", INCOMPLETE),
    "uuid": (2, "AA", IDENTITY), "generation": (2, "AH", IDENTITY), "step": (1, "D", IDENTITY),
    "slots": (2, "AH", PROGRESS), "token": (1, "H", PROGRESS),
    "reason": (2, "AA", "unexpected query error"), "tail": (2, "AD", "unexpected executor message suffix"),
    "truncated": (2, "AA", "truncated process TP integer"), "session": (2, "AH", STALE),
    "sequence": (2, "AD", STALE), "kind": (2, "AA", "unexpected process TP response"),
}
PAGES = ("both", "peer", "cached", "residual", "orphan", "evict_live")
HOST = (*CASES, *PAGES)
DEVICE = {"shared_tp1": 1, "shared_tp2": 2, "shared_tp4": 4}
HEAD = struct.Struct("<I16sQQ")
USAGE = struct.Struct("<IIIQQQI")
ERROR = struct.Struct("<4sI")
UUID = b"\x01" + bytes(15)


def wire(directory, name):
    """/** 构造独立的逐卡消息体，连接顺序不随就绪时间改变。 */"""
    paths = []
    states = CASES[name][1]
    for rank, state in enumerate(states):
        fault = name if rank == len(states) - 1 else ""
        data = HEAD.pack(5, bytes(16) if fault == "uuid" else UUID, 8 if fault == "generation" else 7,
                         int(fault == "step"))
        if state == "H":
            empty = fault == "empty"
            data += USAGE.pack(32, 0 if empty else 129, int(fault == "token"), 0 if empty else 2,
                               int(fault != "slots"), 8 + rank, 0)
        else:
            data += ERROR.pack(b"QER1", 3 if fault == "reason" else 1 if state == "A" else 2)
        if fault == "tail":
            data += b"\x00"
        if fault == "truncated":
            data = data[:-1]
        path = directory / f"rank_{rank}.bin"
        path.write_bytes(data)
        paths.append(path)
    return paths


def inspect(paths, name, world):
    """/** 缺失或损坏的消息不能解释成目标请求已退出。 */"""
    if len(paths) != world:
        raise ValueError(INCOMPLETE)
    states = [""] * world
    for rank in reversed(range(world)):
        if rank == world - 1 and name in ("session", "sequence", "kind"):
            raise ValueError("unexpected process TP response" if name == "kind" else STALE)
        data = paths[rank].read_bytes()
        if HEAD.unpack_from(data) != (5, UUID, 7, 0):
            raise ValueError(IDENTITY)
        body = data[HEAD.size:]
        if body.startswith(b"QER1"):
            if len(body) < ERROR.size:
                raise ValueError("truncated process TP integer")
            if len(body) > ERROR.size:
                raise ValueError("unexpected executor message suffix")
            code = ERROR.unpack(body)[1]
            if code not in (1, 2):
                raise ValueError("unexpected query error")
            states[rank] = "A" if code == 1 else "D"
        else:
            vocab, tokens, token, pages, slots, workspace, count = USAGE.unpack(body)
            if (vocab, token, slots, workspace, count) != (32, 0, 1, 8 + rank, 0) or (tokens, pages) not in ((0, 0), (129, 2)):
                raise ValueError(PROGRESS)
            states[rank] = "H"
    return "".join(states)


def fixture(directory, name, row):
    """/** 只验收合成证据，记录每卡结果或拒绝依据。 */"""
    world, expected, error = CASES[name]
    paths = wire(directory, name)
    row.update(world=world, expected=expected, expected_error=error)
    try:
        row["presence"] = inspect(paths, name, world)
    except ValueError as failure:
        if str(failure) != error:
            raise
        row["rejected"] = str(failure)
        return
    if error or row["presence"] != expected:
        raise ValueError("unexpected per-rank result")


def probe(args, directory, row, *, peer=False):
    """/** 已有主机检查器消费同一批独立二进制输入。设备用例从进程组入口加载。 */"""
    build = args.build.resolve()
    name = row["case"]
    command = [str(build / "weaveinfer_request_references_check")]
    if name in DEVICE:
        row.update(world=DEVICE[name], backend=f"process/TP{DEVICE[name]}")
        command.extend(["device", str(build / "weaveinfer_tp_worker"), str(args.model.resolve()), str(DEVICE[name])])
    elif name in PAGES:
        command.extend(["pages", name])
        expected = f"CHECKED {name}"
    else:
        world, states, error = CASES[name]
        command.extend([name, str(world), *map(str, wire(directory, name))])
        expected = "REJECTED " + error if error else "REFERENCES " + states
    native = row["native"] = run_case(name, command, directory, 900 if name in DEVICE else 30, parse_json=False)
    if native["status"] != "PASS":
        raise ValueError(f"{name} {row['backend']} failed")
    output = (directory / f"{name}.stdout.log").read_text()
    if name in DEVICE:
        return name, output
    if output != expected + "\n":
        raise ValueError(f"{name} {output!r} expected {expected!r}")


def device(directory, name, output, row):
    """/** 逐阶段核对所有卡。释放 A 后 B 继续解码，随后全新请求能再次领取缓存。 */"""
    expected = []
    for owner, generation, presence, position in ((1, 1, "H", 129), (1, 2, "D", 0), (1, 1, "A", 0),
                                                  (2, 1, "H", 130), (2, 1, "A", 0), (4, 1, "H", 128)):
        for rank in range(DEVICE[name]):
            expected.append(f"REF {rank} {owner} {generation} {presence} {position} {(position + 127) // 128}")
    lines = output.splitlines()
    if len(lines) != len(expected) + 1:
        raise ValueError(f"{name} missing or duplicate evidence")
    label, first, second, vocab = lines.pop(4 * DEVICE[name]).split()
    if lines != expected or label != "SAMPLE" or not 0 <= int(first) < int(vocab) or not 0 <= int(second) < int(vocab):
        raise ValueError(f"{name} incorrect release, continuation or restored prefix")
    row.update(evidence=lines, peer_tokens=[int(first), int(second)], vocab=int(vocab))


if __name__ == "__main__":
    raise SystemExit(run_suite("按请求代次检查各卡引用", CASES, HOST, tuple(DEVICE), fixture, device,
                               probe=probe, device_backend="process/TP1-TP4", device_warmup=0))

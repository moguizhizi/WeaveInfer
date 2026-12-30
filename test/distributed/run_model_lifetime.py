#!/usr/bin/env python3
"""分别核对模型变更的合成证据、主机控制帧和原进程设备重载。"""

import struct

from run_process_tp import run_case, worker_result_lines
from run_qwen35_batch import run_suite


BAD_FRAME = "ISOLATE invalid executor failure frame"
CONFLICT = "ISOLATE inconsistent model busy response"
NO_BODY = "REJECT unexpected unload body"
FIELDS = ("target", "path", "identity", "slots", "reason", "prompt")
HOST = {
    "empty": "UNLOAD 0", **dict.fromkeys(FIELDS, "REJECT unload accepts no parameters"),
    "outbound": NO_BODY, "inbound": NO_BODY,
    "busy_single": "BUSY 1", "busy_load": "BUSY 4", "busy_unload": "BUSY 4",
    "busy_missing": "ISOLATE incomplete model busy response",
    "busy_success": BAD_FRAME, "busy_fatal": BAD_FRAME, "busy_stale": BAD_FRAME,
    "busy_rank": "ISOLATE invalid executor failure source",
    "busy_op": CONFLICT, "busy_scope": CONFLICT, "busy_code": CONFLICT,
}
DEVICE = {"reload_tp1": 1, "reload_tp2": 2}
EVIDENCE = ("ok", "missing", "pid", "rank", "token", "vocab", "stop", "interleaved")
CASES = (*HOST, *(f"evidence_{key}" for key in EVIDENCE))


def inspect(op, world, replies):
    """/**
     * 独立解析忙碌拒绝，只接受当前操作且没有资源变化的逐卡证据。
     * @param op 原控制指令号。
     * @param world 参与操作的卡数。
     * @param replies 按连接顺序记录的头字段和十六进制正文。
     * @return 经核对的拒绝卡数或隔离原因。
     */"""
    if len(replies) != world:
        return "ISOLATE incomplete model busy response"
    for rank, (kind, session, sequence, payload) in enumerate(replies):
        if (kind, session, sequence) != ("reject", 17, 9):
            return BAD_FRAME
        body = bytes.fromhex(payload)
        tag, source, operation, code, scope, mask, length = struct.unpack_from("<4s6I", body)
        if source != rank or tag != b"EFR1":
            return "ISOLATE invalid executor failure source"
        if (operation, code, scope, mask) != (op, 9, 1, 0) or not length or length != len(body) - 28:
            return CONFLICT
    return f"BUSY {world}"


def verify_device(directory, name, output, row):
    """/** 逐轮检查原进程身份、词表、实际采样次序及独立关闭，缺失或多余行均失败。 */"""
    world = DEVICE[name]
    lines = worker_result_lines(output.splitlines())
    if len(lines) != 2 * (world + 2) + 1 or lines[-1] != "STOPPED":
        raise ValueError("incomplete shutdown evidence")
    vocab = None
    cycles = row["cycles"] = []
    for cycle in range(2):
        start = cycle * (world + 2)
        tokens, pids = [], []
        cycles.append(dict(tokens=tokens, pids=pids))
        for index in range(2):
            prefix, run, step, token, size = lines[start + index].split()
            if (prefix, int(run), int(step)) != ("SAMPLE", cycle, index + 1):
                raise ValueError("wrong generation order")
            if vocab is None:
                vocab = row["vocab"] = int(size)
            if int(size) != vocab or vocab <= 1002 or not 0 <= int(token) < vocab:
                raise ValueError("invalid sampling evidence")
            tokens.append(int(token))
        for rank in range(world):
            prefix, run, source, pid = lines[start + 2 + rank].split()
            if (prefix, int(run), int(source)) != ("ALIVE", cycle, rank) or int(pid) <= 0 or int(pid) in pids:
                raise ValueError("invalid worker identity")
            pids.append(int(pid))
        if pids != cycles[0]["pids"]:
            raise ValueError("worker replaced")


def fixture(directory, name, row):
    """/** 合成实验不启动 Worker，每项改变一个字段，保留异常帧或不完整的重载证据。 */"""
    if name.startswith("evidence_"):
        lines = [line for i in range(2) for line in (f"SAMPLE {i} 1 0 2048", f"SAMPLE {i} 2 2047 2048",
                                                     f"ALIVE {i} 0 11", f"ALIVE {i} 1 12")] + ["STOPPED"]
        changes = {"pid": (6, "ALIVE 1 0 21"), "rank": (7, "ALIVE 1 0 12"),
                   "token": (1, "SAMPLE 0 2 2048 2048"), "vocab": (4, "SAMPLE 1 1 0 4096")}
        kind = name.removeprefix("evidence_")
        if kind in changes:
            pos, line = changes[kind]
            lines[pos] = line
        elif kind in ("missing", "stop"):
            lines.pop(2 if kind == "missing" else -1)
        elif kind == "ok":
            lines[:0] = ["CPU Instruction Info: [AVX2: ON] [AMX: OFF] ", "Warmup...",
                         "[Fastllm] Batch limit: 1.", "finish.", "Warmup..."]
        elif kind == "interleaved":
            lines.insert(1, "Warmup...")
        row["evidence"] = lines
        try:
            verify_device(directory, "reload_tp2", "\n".join(lines), row)
        except ValueError as error:
            if kind == "ok":
                raise
            row["rejected"] = str(error)
            return
        if kind != "ok":
            raise ValueError(f"{name}: corrupt evidence accepted")
        return

    if name.startswith("busy_"):
        op = 1 if name == "busy_load" else 7
        world = 1 if name == "busy_single" else 4
        replies = [["reject", 17, 9, struct.pack("<4s6I6s", b"EFR1", i, op, 9, 1, 0, 6, b"in use").hex()]
                   for i in range(world)]
        changes = {"busy_rank": (4, 0), "busy_op": (8, 1), "busy_code": (12, 15), "busy_scope": (16, 4)}
        if name in changes:
            pos, value = changes[name]
            data = bytearray.fromhex(replies[-1][-1])
            data[pos] = value
            replies[-1][-1] = data.hex()
        elif name == "busy_missing":
            replies.pop()
        elif name == "busy_stale":
            replies[-1][2] -= 1
        elif name in ("busy_success", "busy_fatal"):
            replies[-1][0] = name
        row.update(op=op, world=world, replies=replies)
        result = inspect(op, world, replies)
    else:
        fields = {name: 1} if name in FIELDS else {}
        body = b"\0" if name in ("outbound", "inbound") else b""
        row.update(fields=fields, body=body.hex())
        result = "REJECT unload accepts no parameters" if fields else (NO_BODY if body else "UNLOAD 0")
    row["verdict"] = result
    if result != HOST[name]:
        raise ValueError(f"{name} {result!r} expected {HOST[name]!r}")


def probe(args, directory, row, *, peer=False):
    """/** 仅运行已有检查器，主机协议和设备重载分别核对真实进程输出。 */"""
    name = row["case"]
    build = args.build.resolve()
    command = [str(build / "weaveinfer_model_lifetime_check")]
    if name in DEVICE:
        command += ["device", str(build / "weaveinfer_tp_worker"), str(args.model.resolve()), str(DEVICE[name])]
        row.update(world=DEVICE[name], backend=f"process/TP{DEVICE[name]}")
    else:
        command.append(name)
    native = row["native"] = run_case(name, command, directory, 900 if name in DEVICE else 30, parse_json=False)
    output = (directory / f"{name}.stdout.log").read_text()
    if native["status"] != "PASS":
        raise ValueError(f"{name} {row['backend']}: native check failed")
    if name in DEVICE:
        return name, output
    if output != HOST[name] + "\n":
        raise ValueError(f"{name} host: {output!r} expected {HOST[name]!r}")


if __name__ == "__main__":
    raise SystemExit(run_suite("独立卸载与原进程重载", CASES, tuple(HOST), tuple(DEVICE), fixture,
                               verify_device, probe=probe, device_backend="process/TP1-TP2", device_warmup=0))

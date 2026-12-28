#!/usr/bin/env python3
"""按 Worker 分离前向完成证据，分别核对缓存位置、真实提交及两次重载的采样。"""

import os

from run_model_lifetime import DEVICE, verify_device as verify_generation
from run_process_tp import run_case
from run_qwen35_batch import run_suite, workspace_evidence


HOST = ("empty", "incomplete", "submit_error", "overlap", "resume", "restore", "wrong_end",
        "old_end", "device_error", "complete", "duplicate", "segments",
        "ws_bounds", "ws_serial", "ws_isolated", "ws_completion", "ws_alias", "ws_old", "ws_best", "ws_grow",
        "ws_failure", "ws_local")
FIXTURES = ("immediate", "delayed", "interleaved", "missing", "extra", "rank", "slot", "generation",
            "start", "segment", "end", "invalid_wait", "order", "short", "malformed",
            "ws_valid", "ws_missing", "ws_extra", "ws_rank", "ws_context", "ws_position", "ws_rows", "ws_vocab",
            "ws_uninitialized", "ws_reallocated")
PREFIX = "QWEN35_COMPLETED"


def inspect(text, world, row):
    """/**
     * 每卡分开核对两轮独立加载，每轮先处理两个输入位置，再输入一个设备 Token。
     * @param text Worker 的完整标准错误记录。
     * @param world 参与本轮的卡数。
     * @param row 保留原始诊断及实际观察到的延迟次数。
     */"""
    ranks = [[] for _ in range(world)]
    lines = row["traces"] = [line for line in text.splitlines() if line.startswith(PREFIX)]
    for line in lines:
        tag, source, context, generation, start, segment, end, waited = line.split()
        rank = int(source)
        if tag != PREFIX or not 0 <= rank < world or waited not in ("0", "1"):
            raise ValueError("invalid completion source or wait flag")
        ranks[rank].append(tuple(map(int, (context, generation, start, segment, end))))

    expected = [(1, 1, 0, 0, 2), (1, 1, 2, 2, 3)] * 2
    if any(items != expected for items in ranks):
        raise ValueError("missing, stale or out-of-order completion")
    row["delayed"] = sum(line.split()[-1] == "1" for line in lines)


def fixture(directory, name, row):
    """/** 合成逐卡记录，只核对证据识别。每个反例独立改变一项输入。 */"""
    if name.startswith("ws_"):
        lines = ["QWEN35_WORKSPACE 0 1 128 2 128 0", "QWEN35_WORKSPACE 0 2 129 2 128 1"]
        if name == "ws_missing":
            lines.pop()
        elif name == "ws_extra":
            lines.append(lines[1])
        elif name != "ws_valid":
            index, column, value = {"ws_rank": (1, 1, 1), "ws_context": (1, 2, 1), "ws_position": (1, 3, 128),
                                    "ws_rows": (0, 4, 1), "ws_vocab": (1, 5, 127),
                                    "ws_uninitialized": (0, 6, 1), "ws_reallocated": (1, 6, 0)}[name]
            fields = lines[index].split()
            fields[column] = str(value)
            lines[index] = " ".join(fields)
        try:
            workspace_evidence("\n".join(lines), 128, row)
        except ValueError as error:
            if name == "ws_valid":
                raise
            row["rejected"] = str(error)
            return
        if name != "ws_valid":
            raise ValueError("missed invalid workspace trace")
        return

    entries = [[PREFIX, rank, 1, 1, start, start, end, int(name != "immediate")]
               for start, end in [(0, 2), (2, 3)] * 2 for rank in (1, 0)]
    changes = {"rank": (1, -1), "slot": (2, 3), "generation": (3, 2), "start": (4, 1),
               "segment": (5, 2), "end": (6, 0), "invalid_wait": (7, 2), "malformed": (4, "-")}
    if name in changes:
        index, value = changes[name]
        entries[0][index] = value
    elif name == "missing":
        entries.pop()
    elif name == "extra":
        entries.append(entries[-1])
    elif name == "order":
        entries[0], entries[2] = entries[2], entries[0]
    elif name == "short":
        entries[1].pop()
    elif name == "interleaved":
        entries = entries[1::2] + entries[::2]
        for entry in entries[:4]:
            entry[-1] = 0

    evidence = "\n".join(" ".join(map(str, entry)) for entry in entries)
    (directory / "trace.log").write_text(evidence)
    valid = {"immediate": 0, "delayed": 8, "interleaved": 4}
    try:
        inspect(evidence, 2, row)
    except ValueError as error:
        if name in valid:
            raise
        row["rejected"] = str(error)
        return
    if name not in valid or row["delayed"] != valid[name]:
        raise ValueError("unexpected completion evidence")


def probe(args, directory, row, *, peer=False):
    """/** 主机调用缓存位置检查器，设备复用原进程重载用例，均只使用指定已有产物。 */"""
    name = row["case"]
    build = args.build.resolve()
    env = os.environ.copy()
    if name in DEVICE:
        command = [str(build / "weaveinfer_model_lifetime_check"), "device",
                   str(build / "weaveinfer_tp_worker"), str(args.model.resolve()), str(DEVICE[name])]
        env["WEAVEINFER_QWEN35_COMPLETION_TRACE"] = "1"
        row.update(world=DEVICE[name], backend=f"process/TP{DEVICE[name]}", completion_trace=1)
    else:
        command = [str(build / "weaveinfer_forward_completion_check"), name]
    native = row["native"] = run_case(name, command, directory, 900 if name in DEVICE else 30,
                                      parse_json=False, environment=env)
    if native["status"] != "PASS":
        raise ValueError(f"{name} {row['backend']}: native check failed")
    output = (directory / f"{name}.stdout.log").read_text()
    if name in DEVICE:
        inspect((directory / f"{name}.stderr.log").read_text(), DEVICE[name], row)
        return name, output
    if output != f"CHECKED {name}\n":
        raise ValueError(f"{name} host: unexpected evidence {output!r}")


if __name__ == "__main__":
    raise SystemExit(run_suite("稠密批次末段完成与三类缓存进度", FIXTURES, HOST, tuple(DEVICE), fixture,
                               verify_generation, probe=probe, device_backend="process/TP1-TP2", device_warmup=0))

#!/usr/bin/env python3
"""按请求独立计算 Qwen3.5 MoE 单卡统一执行器的分数，区分记录故障和数值告警。"""
import math
import struct

from run_process_tp import run_case
from run_qwen35_batch import run_suite
from run_qwen35_moe_forward import forward, weights

WIDE = ("padded", "exact")
VALID = ("single", "packed", "mixed", "split", "graph", *WIDE)
BAD = ("samples", "capacity", "pages", "slots", "duplicate", "missing", "nan", "extra",
       "padding_row", "padded_replay", "exact_replay")
RECORD = struct.Struct("<64f")
GRAPH_RECORD = struct.Struct("<144f")
WIDE_RECORD = struct.Struct("<672f")  # 8 行 Prefill 和 34 行真实 Decode，全词表宽度 16。


def graph_events(name):
    """/** 按实际开关核对捕获与设备完成后的回放次数。关闭补齐时只有首尾两个八行批次回放。 */"""
    shapes = {1: 0, 2: 0, 3: 0, 4: 0, 8: 5 if name == "padded" else 2}
    return ([f"QWEN35_MOE_GRAPH ready rows={n}" for n in shapes] +
            [f"QWEN35_MOE_GRAPH unloaded rows={n} replays={calls}" for n, calls in shapes.items()])


def build(directory, name):
    """/** 独立重算 B 首步、B 续步和 A 首步换序、A 抢占后新代次的下一步。 */"""
    model = weights(directory, name)
    expected = []
    prompts = [(4,), (4, 9), (2, 5, 7), (2, 5, 7, 3)]
    if name == "graph":
        a, b = prompts[3], prompts[1]
        prompts.extend([b + (9,), a + (9,), a + (9, 6), b + (9, 6), a + (9, 6, 6)])
    if name in WIDE:
        prompts = [(i + 1,) for i in range(8)]
        active = list(prompts)
        for step, size in enumerate((8, 5, 6, 7, 8)):
            for pos in range(size):
                index = (pos + step) % 8
                active[index] += ((index + step + 3) % 16,)
                prompts.append(active[index])
    for prompt in prompts:
        history = ([], [])
        for token in prompt:
            scores = forward(token, history, model)
        expected.extend(scores)
    layout = WIDE_RECORD if name in WIDE else GRAPH_RECORD if name == "graph" else RECORD
    (directory / "executor.expected").write_bytes(layout.pack(*expected))


def audit(directory, name, row):
    """/** 检查最终回执及全部真实行的 FP32 全词表张量，数值偏差仅计 WARNING。 */"""
    lines = [line.split() for line in (directory / f"{name}.stdout.log").read_text().splitlines()
             if line.startswith("MOE_EXECUTOR_OK ")]
    if len(lines) != 1 or len(lines[0]) != 5:
        raise ValueError("missing or duplicate completion")
    samples, capacity, pages, slots = map(int, lines[0][1:])
    if samples < 3 or (capacity, pages, slots) != (32, 0, 0):
        raise ValueError("invalid warmup, page budget or remaining ownership")
    if name in WIDE:
        log = (directory / f"{name}.stderr.log").read_text().splitlines()
        events = row["graph_events"] = [line for line in log if line.startswith("QWEN35_MOE_GRAPH ")]
        if events != graph_events(name):
            raise ValueError("unexpected MoE wide graph replay")
    data = (directory / "executor.logits").read_bytes()
    layout = WIDE_RECORD if name in WIDE else GRAPH_RECORD if name == "graph" else RECORD
    if len(data) != layout.size:
        raise ValueError(f"invalid score shape, expected [{layout.size // 64},16]")
    actual = layout.unpack(data)
    expected = layout.unpack((directory / "executor.expected").read_bytes())
    errors = [abs(x - y) for x, y in zip(actual, expected)]
    if not all(map(math.isfinite, errors)):
        raise ValueError("nonfinite MoE scores")
    threshold = 0.005
    count = sum(error > threshold for error in errors)
    row.update(warmup_samples=samples, capacity=capacity, pages=pages, slots=slots,
               compared_elements=len(errors), max_abs=max(errors), mean_abs=sum(errors) / len(errors),
               failed_elements=count, threshold=threshold, numeric_status="WARNING" if count else "PASS")


def fixture(directory, case, row):
    """/** 仅模拟可观察的检查器记录，不模拟 GPU 执行。 */"""
    name = {"padding_row": "padded", "padded_replay": "padded", "exact_replay": "exact"}.get(case, case)
    build(directory, name if name in VALID else "packed")
    if name in WIDE:
        events = graph_events(name)
        if case.endswith("_replay"):
            events[-1] = graph_events("exact" if name == "padded" else "padded")[-1]
        (directory / f"{name}.stderr.log").write_text("\n".join(events) + "\n")
    stats = [3, 32, 0, 0]
    if case in BAD[:4]:
        stats[BAD.index(case)] = 1
    line = "MOE_EXECUTOR_OK " + " ".join(map(str, stats)) + "\n"
    (directory / f"{name}.stdout.log").write_text(line * (2 if case == "duplicate" else 1))
    data = bytearray((directory / "executor.expected").read_bytes())
    if case == "padding_row":
        data.extend(bytes(64))
    elif case == "extra":
        data.append(0)
    elif case == "missing":
        del data[-64:]
    elif case in ("nan", "warning"):
        struct.pack_into("<f", data, 76, math.nan if case == "nan" else 8.)
    (directory / "executor.logits").write_bytes(data)
    try:
        audit(directory, name, row)
    except ValueError as error:
        if case not in BAD:
            raise
        row["detected"] = str(error)
        return
    if case in BAD or row["failed_elements"] != int(case == "warning"):
        raise ValueError("incorrect MoE fixture verdict")


def probe(args, directory, row, *, peer=False):
    """/** 仅调用事先构建的检查器，原始结果按用例保留。 */"""
    name = row["case"]
    build(directory, name)
    command = [str(args.build.resolve() / "weaveinfer_qwen35_moe_executor_check"), str(directory)]
    if name in ("graph", *WIDE):
        command.append("--" + name)
    native = row["native"] = run_case(name, command, directory, 120, parse_json=False)
    if native["status"] != "PASS":
        raise ValueError(f"{name} MoE executor failed: {native}")
    if name == "graph":
        logs = (directory / f"{name}.stderr.log").read_text().splitlines()
        events = row["graph_events"] = [line for line in logs if line.startswith("QWEN35_MOE_GRAPH ")]
        if events != ["QWEN35_MOE_GRAPH ready rows=1", "QWEN35_MOE_GRAPH ready rows=2",
                      "QWEN35_MOE_GRAPH unloaded rows=1 replays=1", "QWEN35_MOE_GRAPH unloaded rows=2 replays=2"]:
            raise ValueError("missing or unexpected MoE Decode graph replay")
    return (name,)


if __name__ == "__main__":
    raise SystemExit(run_suite("Qwen3.5 MoE 单卡执行器生命周期", (*VALID, *BAD, "warning"), (), VALID,
                               fixture, audit, probe=probe, model_free=True, device_warmup=1,
                               device_backend="C++ 统一执行器 / CUDA C++ FP16 Eager 与 Decode Graph"))

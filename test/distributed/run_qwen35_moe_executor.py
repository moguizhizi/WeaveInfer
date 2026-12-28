#!/usr/bin/env python3
"""按请求独立计算 Qwen3.5 MoE 单卡统一执行器的分数，区分记录故障和数值告警。"""
import math
import struct

from run_process_tp import run_case
from run_qwen35_batch import run_suite
from run_qwen35_moe_forward import forward, weights

VALID = ("single", "packed", "mixed", "split")
BAD = ("samples", "capacity", "pages", "slots", "duplicate", "missing", "nan", "extra")
RECORD = struct.Struct("<64f")


def build(directory, name):
    """/** 独立重算 B 首步、B 续步和 A 首步换序、A 抢占后新代次的下一步。 */"""
    model = weights(directory, name)
    expected = []
    for prompt in ((4,), (4, 9), (2, 5, 7), (2, 5, 7, 3)):
        history = ([], [])
        for token in prompt:
            scores = forward(token, history, model)
        expected.extend(scores)
    (directory / "executor.expected").write_bytes(RECORD.pack(*expected))


def audit(directory, name, row):
    """/** 检查最终回执及四行 FP32 全词表张量，数值偏差仅计 WARNING。 */"""
    lines = [line.split() for line in (directory / f"{name}.stdout.log").read_text().splitlines()
             if line.startswith("MOE_EXECUTOR_OK ")]
    if len(lines) != 1 or len(lines[0]) != 5:
        raise ValueError("missing or duplicate completion")
    samples, capacity, pages, slots = map(int, lines[0][1:])
    if samples < 3 or (capacity, pages, slots) != (32, 0, 0):
        raise ValueError("invalid warmup, page budget or remaining ownership")
    data = (directory / "executor.logits").read_bytes()
    if len(data) != RECORD.size:
        raise ValueError("invalid score shape, expected [4,16]")
    actual = RECORD.unpack(data)
    expected = RECORD.unpack((directory / "executor.expected").read_bytes())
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
    build(directory, case if case in VALID else "packed")
    stats = [3, 32, 0, 0]
    if case in BAD[:4]:
        stats[BAD.index(case)] = 1
    line = "MOE_EXECUTOR_OK " + " ".join(map(str, stats)) + "\n"
    (directory / f"{case}.stdout.log").write_text(line * (2 if case == "duplicate" else 1))
    data = bytearray((directory / "executor.expected").read_bytes())
    if case == "extra":
        data.append(0)
    elif case == "missing":
        del data[-64:]
    elif case in ("nan", "warning"):
        struct.pack_into("<f", data, 76, math.nan if case == "nan" else 8.)
    (directory / "executor.logits").write_bytes(data)
    try:
        audit(directory, case, row)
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
    native = row["native"] = run_case(name, command, directory, 120, parse_json=False)
    if native["status"] != "PASS":
        raise ValueError(f"{name} MoE executor failed: {native}")
    return (name,)


if __name__ == "__main__":
    raise SystemExit(run_suite("Qwen3.5 MoE 单卡执行器生命周期", (*VALID, *BAD, "warning"), (), VALID,
                               fixture, audit, probe=probe, model_free=True, device_warmup=1,
                               device_backend="C++ 统一执行器 / CUDA C++ FP16 Eager"))

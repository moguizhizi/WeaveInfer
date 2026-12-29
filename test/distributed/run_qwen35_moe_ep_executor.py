#!/usr/bin/env python3
"""按卡检查 Qwen3.5 MoE 执行器混排、空闲后续算和抢占重建的五轮输出。"""
import math
import struct

from run_qwen35_batch import run_suite
from run_qwen35_moe_forward import forward, weights
from run_qwen35_moe_routes import group

DEVICES = {"packed": 2, "split": 2, "mixed": 2, "ep4": 4}
BAD = ("missing", "duplicate", "wrong_rank", "rounds", "capacity", "pages", "slots",
       "warmup", "short", "idle_logits", "nan", "no_gate", "wrong_limit", "wrong_source", "no_retry")
THRESHOLD = 0.005


def build(directory, name):
    """/** 按各卡真实请求历史独立生成全词表 FP32 参考，空闲轮不产出分数。 */"""
    model = weights(directory, name)
    world = DEVICES.get(name, 2)
    for rank in range(world):
        b, token = 4 + rank, 9 + rank
        prompts = [(b,), (b, token), (2, 5, 7), (b, token, token)]
        if not rank:
            prompts.append((b, token, token, token))
        prompts.append((2, 5, 7, 3))
        expected = []
        for prompt in prompts:
            history = ([], [])
            for value in prompt:
                scores = forward(value, history, model)
            expected.extend(scores)
        (directory / f"{rank}.expected").write_bytes(struct.pack(f"<{len(expected)}f", *expected))
    return world


def audit(directory, name, row):
    """/** 逐卡检查完成次数、归还结果和输出行形状，保留每卡及全组的数值诊断。 */"""
    world = DEVICES.get(name, 2)
    row.update(world=world, ranks=[], threshold=THRESHOLD)
    errors = []
    for rank in range(world):
        logs = (directory / f"{rank}.stdout.log").read_text().splitlines()
        completed = [line for line in logs if line.startswith("complete ")]
        if completed != [f"complete {rank} {world} 5 executor"]:
            raise ValueError(f"rank {rank} invalid group or round confirmation")
        decisions = [line for line in logs if line.startswith("MOE_PREFLIGHT ")]
        if decisions != [f"MOE_PREFLIGHT {rank} {world - 1} slots workspace slots ready"]:
            raise ValueError(f"rank {rank} invalid EP warmup decision or retry")
        stats = [line.split() for line in logs if line.startswith("MOE_EXECUTOR_OK ")]
        if len(stats) != 1 or len(stats[0]) != 5:
            raise ValueError(f"rank {rank} invalid executor completion")
        samples, pages, used, slots = map(int, stats[0][1:])
        if samples < 3 or (pages, used, slots) != (32, 0, 0):
            raise ValueError(f"rank {rank} invalid startup or remaining resources")

        count = 5 if rank else 6
        record = struct.Struct(f"<{16 * count}f")
        data = (directory / f"{rank}.logits").read_bytes()
        if len(data) != record.size:
            raise ValueError(f"rank {rank} expected logits [{count},16], received {len(data)} bytes")
        expected = record.unpack((directory / f"{rank}.expected").read_bytes())
        delta = [abs(x - y) for x, y in zip(record.unpack(data), expected)]
        if not all(map(math.isfinite, delta)):
            raise ValueError(f"rank {rank} nonfinite scores")
        failed = sum(d > THRESHOLD for d in delta)
        row["ranks"].append(dict(rank=rank, rows=count, warmup_samples=samples, capacity=pages,
                                 preflight=decisions[0],
                                 used_pages=used, slots=slots, max_abs=max(delta),
                                 mean_abs=sum(delta) / len(delta), failed_elements=failed,
                                 numeric_status="WARNING" if failed else "PASS"))
        errors.extend(delta)
    failed = sum(d > THRESHOLD for d in errors)
    row.update(compared_elements=len(errors), max_abs=max(errors), mean_abs=sum(errors) / len(errors),
               failed_elements=failed, numeric_status="WARNING" if failed else "PASS")


def fixture(directory, case, row):
    """/** 生成并破坏非首卡回执，验证单卡故障不能由首卡成功掩盖。 */"""
    world = build(directory, case)
    for rank in range(world):
        log = f"complete {rank} {world} 5 executor\n"
        stats = [3, 32, 0, 0]
        data = bytearray((directory / f"{rank}.expected").read_bytes())
        if rank == world - 1:
            if case in ("capacity", "pages", "slots", "warmup"):
                stats[("warmup", "capacity", "pages", "slots").index(case)] = 1
            elif case in ("short", "idle_logits"):
                data = data[:-64] if case == "short" else data + data[:64]
            elif case in ("nan", "warning"):
                struct.pack_into("<f", data, 192, math.nan if case == "nan" else 8.)
            elif case == "wrong_rank":
                log = f"complete 0 {world} 5 executor\n"
            elif case == "rounds":
                log = log.replace(" 5 executor", " 4 executor")
        receipt = "MOE_EXECUTOR_OK " + " ".join(map(str, stats)) + "\n"
        if rank == world - 1 and case in ("missing", "duplicate"):
            receipt *= 0 if case == "missing" else 2
        gate = f"MOE_PREFLIGHT {rank} {world - 1} slots workspace slots ready\n"
        if rank == 0:
            if case == "no_gate":
                gate = ""
            elif case == "wrong_limit":
                gate = gate.replace("slots ready", "workspace ready")
            elif case == "wrong_source":
                gate = gate.replace(f"0 {world - 1}", "0 0")
            elif case == "no_retry":
                gate = gate.replace(" ready", "")
        (directory / f"{rank}.stdout.log").write_text(gate + receipt + log)
        (directory / f"{rank}.logits").write_bytes(data)
    try:
        audit(directory, case, row)
    except ValueError as error:
        if case not in BAD:
            raise
        row["detected"] = str(error)
        return
    if case in BAD or row["failed_elements"] != int(case == "warning"):
        raise ValueError("incorrect EP executor fixture verdict")


def probe(args, directory, row, *, peer=False):
    """/** 仅在设备模式使用已构建的 C++ 检查器，各进程运行相同轮数和不同请求历史。 */"""
    name = row["case"]
    world = build(directory, name)
    group(args, directory, row, [5] * world, "weaveinfer_qwen35_moe_executor_check")
    return (name,)


if __name__ == "__main__":
    raise SystemExit(run_suite("Qwen3.5 MoE 专家并行执行器", (*DEVICES, *BAD, "warning"), (), tuple(DEVICES),
                               fixture, audit, probe=probe, model_free=True, device_warmup=1,
                               device_backend="C++ 统一执行器 / CUDA C++ FP16 Eager / NCCL EP2、EP4"))

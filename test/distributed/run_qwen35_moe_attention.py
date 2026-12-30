#!/usr/bin/env python3
"""以独立标量公式对照 Qwen3.5 MoE 单层注意力的输出和每轮有效缓存。"""
import json
import math
import shlex
import struct

from run_process_tp import worker_result_lines
from run_qwen35_batch import run_suite
from run_qwen35_moe_shards import setup
from tp_process_utils import isolated_process, wait_case

SCHEDULES = {
    "one": [[(0, 1)]],
    "before_page": [[(0, 3)]],
    "page": [[(0, 4)]],
    "after_page": [[(0, 5)]],
    "whole": [[(0, 9)]],
    "chunk": [[(0, 3)], [(0, 4)], [(0, 2)]],
    "decode": [[(0, 4)]] + [[(0, 1)]] * 5,
    "reorder": [[(0, 3), (1, 4)], [(1, 1), (0, 6)], [(0, 1), (1, 2)]],
    "scaled": [[(1, 7)], [(0, 2), (1, 3)]],
    "full_rotary": [[(0, 5), (1, 4)], [(1, 2), (0, 5)]],
    "max_rows": [[(0, 16)], [(1, 1), (0, 15)]],
}
INVALID = ("truncated", "extra", "nan", "infinite")
WARNINGS = ("output_changed", "cache_changed")


def half(x):
    """/** 只在设备端写入半精度张量的位置舍入。 */"""
    return struct.unpack("<e", struct.pack("<e", x))[0]


def project(x, matrix):
    """/** 以行主序计算无偏置投影，每行按输入列顺序求和。 */"""
    return [half(sum(a * b for a, b in zip(x, line))) for line in matrix]


def weights(directory, name, branch=".self_attn."):
    """/** 构造符号和行顺序均可区分的投影，数值在三种源精度上都能精确表示。 */"""
    setup(directory, "single")
    model = directory / "model"
    path = model / "config.json"
    config = json.loads(path.read_text())
    text = config["text_config"]
    if name == "norm_epsilon":
        text["rms_norm_eps"] = 0.001
    if name == "scaled":
        text["rope_scaling"] = {"rope_type": "linear", "factor": 2.0}
    if name == "full_rotary":
        text.update(partial_rotary_factor=1.0, rope_theta=64)
    path.write_text(json.dumps(config))
    result = {}
    for path in sorted(model.glob("*.safetensors")):
        blob = bytearray(path.read_bytes())
        end = 8 + struct.unpack_from("<Q", blob)[0]
        for key, spec in json.loads(blob[8:end]).items():
            if branch not in key:
                continue
            label = key.split(branch)[1].split(".")[0]
            shape = spec["shape"]
            serial = sum(map(ord, label))
            values = [((j * j * 3 + j * 7 + serial * (j + 1)) % 31 - 15) / 64
                      for j in range(math.prod(shape))]
            if name == "zero_keys" and label == "in_proj_qkv":
                values[32:64] = [0] * 32
            d = shape[-1]
            result[label] = values if len(shape) == 1 else [values[i:i + d] for i in range(0, len(values), d)]
            dtype = spec["dtype"]
            fmt = {"BF16": "<f", "F32": "<f", "F16": "<e"}[dtype]
            lo, hi = spec["data_offsets"]
            data = b"".join(struct.pack(fmt, v)[2 if dtype == "BF16" else 0:] for v in values)
            if len(data) != hi - lo:
                raise ValueError("bad projection shape " + label)
            blob[end + lo:end + hi] = data
        path.write_bytes(blob)
    return result


def full(x, history, w, name):
    """/** 逐 Token 计算部分 RoPE、两查询头共用一 KV 头的因果 Softmax 和门控。 */"""
    pos = len(history)
    rotary = 4 if name == "full_rotary" else 2

    def transform(src, weight):
        inv = 1 / math.sqrt(sum(v * v for v in src) / len(src) + 1e-6)
        out = [v * inv * (1 + gain) for v, gain in zip(src, weight)]
        for j in range(rotary // 2):
            angle = pos / (2 if name == "scaled" else 1) / 64 ** (2 * j / rotary)
            other = j + rotary // 2
            a, b = out[j], out[other]
            out[j] = a * math.cos(angle) - b * math.sin(angle)
            out[other] = a * math.sin(angle) + b * math.cos(angle)
        return list(map(half, out))

    k = transform(project(x, w["k_proj"]), w["k_norm"])
    history.append(k + project(x, w["v_proj"]))
    qg = project(x, w["q_proj"])
    context = []
    for offset in (0, 8):
        q = transform(qg[offset:offset + 4], w["q_norm"])
        scores = [sum(a * b for a, b in zip(q, row[:4])) / 2 for row in history]
        mass = [math.exp(score - max(scores)) for score in scores]
        for j in range(4):
            value = sum(p * row[4 + j] for p, row in zip(mass, history)) / sum(mass)
            context.append(half(value / (1 + math.exp(-qg[offset + 4 + j]))))
    return project(context, w["o_proj"])


def build(directory, name, *, calculate=full, cases=SCHEDULES):
    """/** 固定请求内输入，改变同批顺序和切分位置时仍以同一连续历史为参照。 */"""
    w = weights(directory, name, ".self_attn." if calculate is full else ".linear_attn.")
    history = [[], []]
    expected, batches, inputs = [], [], []
    request_inputs, outputs = [[], []], [[], []]
    for batch in cases[name]:
        batches.append(str(len(batch)) + " " + " ".join(f"{rid} {count}" for rid, count in batch))
        for rid, count in batch:
            for _ in range(count):
                pos = len(request_inputs[rid])
                x = [((pos * 11 + d * 7 + 3 * rid + pos * d) % 23 - 11) / 16 for d in range(8)]
                inputs.extend(x)
                request_inputs[rid].append(x)
                y = calculate(x, history[rid], w, name)
                outputs[rid].extend(y)
                expected.extend(y)
        for rid, _ in batch:
            for entry in history[rid]:
                expected.extend(entry)
    for rid, sequence in enumerate(request_inputs):
        isolated = []
        single = [v for x in sequence for v in calculate(x, isolated, w, name)]
        if single != outputs[rid] or isolated != history[rid]:
            raise ValueError("reference request history changed with batch order")
    (directory / "batches.txt").write_text("\n".join(batches) + "\n")
    (directory / "input.bin").write_bytes(struct.pack(f"<{len(inputs)}e", *inputs))
    (directory / "expected.bin").write_bytes(struct.pack(f"<{len(expected)}e", *expected))


def audit(directory, name, row, *, cases=SCHEDULES):
    """/** 严格区分记录不全、非有限值和有效张量数值差异。 */"""
    expected = (directory / "expected.bin").read_bytes()
    actual = (directory / "observed.bin").read_bytes()
    if not expected or len(actual) != len(expected) or len(actual) % 2:
        raise ValueError("incomplete MoE attention output")
    fmt = f"<{len(expected) // 2}e"
    errors = [abs(x - y) for x, y in zip(struct.unpack(fmt, actual), struct.unpack(fmt, expected))]
    if not all(map(math.isfinite, errors)):
        raise ValueError("nonfinite MoE attention")
    threshold = 0.001
    count = sum(e > threshold for e in errors)
    row.update(schedule=cases[name], threshold=threshold, compared_elements=len(errors),
               max_abs=max(errors), mean_abs=sum(errors) / len(errors), failed_elements=count,
               numeric_status="WARNING" if count else "PASS")


def fixture(directory, case, row, *, calculate=full, cases=SCHEDULES):
    """/** 合成模式不调用 CUDA。异常记录必须被发现，数值超差须保留告警。 */"""
    name = case if case in cases else "reorder"
    build(directory, name, calculate=calculate, cases=cases)
    data = (directory / "expected.bin").read_bytes()
    changes = {"truncated": data[:-2], "extra": data + bytes(2),
               "nan": struct.pack("<e", math.nan) + data[2:], "infinite": data[:-2] + struct.pack("<e", math.inf),
               "output_changed": struct.pack("<e", 7) + data[2:], "cache_changed": data[:-2] + struct.pack("<e", 7)}
    (directory / "observed.bin").write_bytes(changes.get(case, data))
    try:
        audit(directory, name, row, cases=cases)
    except ValueError as e:
        if case not in INVALID:
            raise
        row["detected"] = str(e)
        return
    if case in INVALID or (case in WARNINGS) != (row["numeric_status"] == "WARNING"):
        raise ValueError("wrong attention verdict")


def probe(args, directory, row, *, peer=False, calculate=full, cases=SCHEDULES):
    """/** 使用已有单卡检查程序，保存每个子进程的完整运行记录。 */"""
    name = row["case"]
    build(directory, name, calculate=calculate, cases=cases)
    cmd = [str(args.build.resolve() / "weaveinfer_qwen35_moe_attention_check")]
    if calculate is not full:
        cmd.append("linear")
    row.update(command=shlex.join(cmd), cwd=str(directory))
    with (directory / "stdout.log").open("wb") as out, (directory / "stderr.log").open("wb") as err:
        with isolated_process(cmd, stdout=out, stderr=err, cwd=directory) as proc:
            row["pid"] = proc.pid
            row["exit"] = wait_case(proc, 120)
    lines = worker_result_lines((directory / "stdout.log").read_text().splitlines())
    if row["exit"] or lines != [f"attention rounds {len(cases[name])}"]:
        raise ValueError(f"MoE attention worker failure: exit={row['exit']}, replies={lines[:2]!r}")
    return (name,)


if __name__ == "__main__":
    raise SystemExit(run_suite("Qwen3.5 MoE 分页全注意力", (*SCHEDULES, *INVALID, *WARNINGS), (),
                               tuple(SCHEDULES), fixture, audit, probe=probe, model_free=True, device_warmup=0,
                               device_backend="CUDA C++/cuBLAS 单卡全注意力"))

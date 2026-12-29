#!/usr/bin/env python3
"""按原始单请求参考计算核对 Qwen3.5 MoE 混合模型多轮 EP 前向，仅检查分数和状态。"""
import json
import math
import random
import struct

from run_qwen35_batch import run_suite
from run_qwen35_moe_shards import setup, PREFIX
from run_qwen35_moe_routes import group
from run_qwen35_moe_attention import full, project, half
from run_qwen35_moe_linear import linear

WORLDS = {"single": 1, "packed": 1, "split": 2, "mixed": 2, "idle": 2, "ep4": 4,
          "rotate": 4, "prefill": 2, "all_idle": 2}
BAD = ("missing_round", "sample_count", "progress", "leak", "unused_row", "nan", "extra")
RECORD = struct.Struct("<5I32f")


def weights(directory, name):
    """/** 直接改写源张量并保留同值标量参考，全部数值在三种源精度上精确可表示。 */"""
    setup(directory, name if "mtp" in name else {"split": "split_ep4_rank0", "mixed": "mixed", "single": "single"}.get(name, "packed_ep4_rank0"))
    result = {}
    for path in sorted((directory / "model").glob("*.safetensors")):
        blob = bytearray(path.read_bytes())
        end = 8 + struct.unpack_from("<Q", blob)[0]
        for key, item in json.loads(blob[8:end]).items():
            if key.startswith("model.visual."):
                continue
            short = key[len(PREFIX):] if key.startswith(PREFIX) else key
            rng = random.Random(short)
            shape = item["shape"]
            raw = [rng.randint(-16, 16) / 64 for _ in range(math.prod(shape))]
            if ((name in ("mtp_accept", "mtp_page") and key == "mtp.norm.weight") or
                    (name == "mtp_accept" and short == "norm.weight")):
                # 增量 -1 使对应输出严格全零。平局取词表首项，覆盖全接受及跨页首候选拒绝。
                raw = [-1.] * len(raw)
            size = shape[-1]
            rows = [raw[i:i + size] for i in range(0, len(raw), size)]
            if ".experts." in key and len(shape) == 3:
                prefix, suffix = short.split(".experts.")
                for i in range(shape[0]):
                    result[f"{prefix}.experts.{i}.{suffix}"] = rows[shape[1] * i:shape[1] * (i + 1)]
            else:
                result[short] = raw if len(shape) == 1 else rows
            dtype = item["dtype"]
            fmt = "<e" if dtype == "F16" else "<f"
            payload = b"".join(struct.pack(fmt, x)[2 if dtype == "BF16" else 0:] for x in raw)
            lo, hi = item["data_offsets"]
            if len(payload) != hi - lo:
                raise ValueError("bad shape " + key)
            blob[end + lo:end + hi] = payload
        path.write_bytes(blob)
    return result


def norm(x, weight):
    """/** 模型层前和末层权重均为增量。 */"""
    scale = 1 / math.sqrt(sum(t * t for t in x) / len(x) + 1e-6)
    return [half(t * scale * (w + 1)) for t, w in zip(x, weight)]


def mlp(x, w, root):
    """/** 以逻辑矩阵次序读取独立或合并投影，执行门控前馈。 */"""
    if root + "gate_up_proj" in w:
        joined = w[root + "gate_up_proj"]
        gate, up, down = joined[:3], joined[3:], w[root + "down_proj"]
    else:
        gate, up, down = [w[root + k + "_proj.weight"] for k in ("gate", "up", "down")]
    mid = [half(g / (1 + math.exp(-g)) * u) for g, u in zip(project(x, gate), project(x, up))]
    return project(mid, down)


def feed(x, w, root):
    """/** 直接从所有专家中挑选前两名并加权，参考计算不使用 EP 分配表。 */"""
    if root + "gate.weight" not in w:
        return mlp(x, w, root)
    scores = project(x, w[root + "gate.weight"])
    selected = sorted(range(len(scores)), key=lambda i: -scores[i])[:2]
    probs = [math.exp(scores[i]) for i in selected]
    experts = [mlp(x, w, f"{root}experts.{i}.") for i in selected]
    result = [sum(r * p for r, p in zip(col, probs)) / sum(probs) for col in zip(*experts)]
    if root + "shared_expert_gate.weight" in w:
        scale = project(x, w[root + "shared_expert_gate.weight"])[0]
        shared = mlp(x, w, root + "shared_expert.")
        result = [t + v / (1 + math.exp(-scale)) for t, v in zip(result, shared)]
    return list(map(half, result))


def forward(token, history, w):
    """/** 逐位置计算两层模型的残差、归一化、注意力、前馈和全词表 FP32 分数。 */"""
    x = w["embed_tokens.weight"][token]
    for i, (op, branch) in enumerate(((linear, "linear_attn."), (full, "self_attn."))):
        root = f"layers.{i}."
        local = {k[len(root + branch):].split(".")[0]: v for k, v in w.items() if k.startswith(root + branch)}
        attn = op(norm(x, w[root + "input_layernorm.weight"]), history[i], local, "normal")
        x = [half(a + b) for a, b in zip(x, attn)]
        out = feed(norm(x, w[root + "post_attention_layernorm.weight"]), w, root + "mlp.")
        x = [half(a + b) for a, b in zip(x, out)]
    x = norm(x, w["norm.weight"])
    return [sum(a * b for a, b in zip(x, line)) for line in w.get("lm_head.weight", w["embed_tokens.weight"])]


def batches(name, rank):
    """/** 每项为上下文编号、行数、是否取分数、是否用设备 ID。各卡执行相同轮数。 */"""
    if name == "all_idle" or (name == "idle" and rank == 0):
        return [[], [], []]
    if name == "rotate" and rank % 2:
        return [[], [(0, 2, 1, 0)], []]
    if name == "rotate":
        return [[(1, 2, 1, 0)], [], [(1, 1, 1, 1)]]
    if name == "prefill":
        return [[(0, 2, 0, 0)], [(0, 2, 0, 0)], [(0, 2, 1, 0)]]
    return [[(0, 3, 0, 0), (1, 2 + rank, 1, 0)], [(1, 1, 1, 1), (0, 2, 1, 0)], [(0, 1, 1, 1)]]


def build(directory, name):
    """/** 本卡请求各自独立推进，保存设备检查的逐轮输入和原始参考行。 */"""
    w = weights(directory, name)
    schedules = [batches(name, rank) for rank in range(WORLDS[name])]
    capacities = [max(1, max(sum(item[1] for item in batch) for batch in step)) for step in zip(*schedules)]
    for rank, schedule in enumerate(schedules):
        lengths = [0, 0]
        histories = [([], []), ([], [])]
        plan, records = [], []
        for capacity, batch in zip(capacities, schedule):
            parts = [capacity, len(batch)]
            values = []
            for rid, count, sample, decode in batch:
                parts.extend([rid, count, sample, decode])
                for _ in range(count):
                    token = (rank * 3 + rid * 7 + lengths[rid] * 5) % 16
                    parts.append(token)
                    scores = forward(token, histories[rid], w)
                    lengths[rid] += 1
                if sample:
                    values.extend(scores)
            plan.append(" ".join(map(str, parts)))
            free = 16 - sum((n + 3) // 4 for n in lengths)
            records.append(RECORD.pack(sum(item[1] for item in batch), len(values) // 16, *lengths, free,
                                       *values, *([0.] * (32 - len(values)))))
        (directory / f"{rank}.plan").write_text("\n".join(plan) + "\n")
        (directory / f"{rank}.expected").write_bytes(b"".join(records))
    return [len(items) for items in schedules]


def audit(directory, name, row):
    """/** 校验逐卡逐轮有效行、采样行顺序、缓存推进量和原始词表分数。 */"""
    errors = []
    row["ranks"] = []
    for rank in range(WORLDS[name]):
        actual = (directory / f"{rank}.logits").read_bytes()
        expected = (directory / f"{rank}.expected").read_bytes()
        if len(actual) != len(expected) or len(actual) != len(batches(name, rank)) * RECORD.size:
            raise ValueError(f"rank {rank} incomplete forward records")
        for j, (a, b) in enumerate(zip(RECORD.iter_unpack(actual), RECORD.iter_unpack(expected))):
            stop = 5 + a[1] * 16
            if a[:5] != b[:5] or a[stop:] != b[stop:] or not all(map(math.isfinite, a[5:stop])):
                raise ValueError(f"rank {rank} step {j} invalid progress, padding or scores")
            errors.extend(abs(x - y) for x, y in zip(a[5:stop], b[5:stop]))
            row["ranks"].append(dict(rank=rank, step=j, rows=a[0], samples=a[1], positions=a[2:4], pages=a[4]))
    threshold = 0.005
    count = sum(v > threshold for v in errors)
    row.update(compared_elements=len(errors), threshold=threshold, failed_elements=count,
               max_abs=max(errors, default=0), mean_abs=sum(errors) / max(1, len(errors)),
               numeric_status=("WARNING" if count else "PASS") if errors else "SKIP")


def fixture(directory, case, row):
    """/** 覆盖有效记录、进度与缓存故障、填充写入和有效分数偏差。 */"""
    name = case if case in WORLDS else "ep4"
    build(directory, name)
    for rank in range(WORLDS[name]):
        data = bytearray((directory / f"{rank}.expected").read_bytes())
        if rank == 2:
            if case == "missing_round":
                del data[-RECORD.size:]
            elif case == "extra":
                data.append(0)
            elif case in ("sample_count", "progress", "leak"):
                data[{"sample_count": 4, "progress": 8, "leak": 16}[case]] ^= 1
            elif case in ("unused_row", "nan", "warning"):
                struct.pack_into("<f", data, 84 if case == "unused_row" else 20, math.nan if case == "nan" else 7.)
        (directory / f"{rank}.logits").write_bytes(data)
    try:
        audit(directory, name, row)
    except ValueError as e:
        if case not in BAD:
            raise
        row["detected"] = str(e)
        return
    if case in BAD or (case == "warning") != (row["numeric_status"] == "WARNING"):
        raise ValueError("unexpected model verdict")


def probe(args, directory, row, *, peer=False):
    """/** 通过进程组检查调用整模型前向，按每张卡实际轮数核对结束记录。 */"""
    name = row["case"]
    group(args, directory, row, build(directory, name), "weaveinfer_qwen35_moe_forward_check")
    return (name,)


if __name__ == "__main__":
    raise SystemExit(run_suite("Qwen3.5 MoE 多轮整模型前向", (*WORLDS, *BAD, "warning"), (), tuple(WORLDS),
                               fixture, audit, probe=probe, model_free=True, device_warmup=0,
                               device_backend="CUDA C++/cuBLAS/NCCL EP1、EP2、EP4"))

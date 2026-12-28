#!/usr/bin/env python3
"""Qwen3.5 MoE 线性注意力逐位置对照，输出每轮完整窗口和递归状态。"""
from functools import partial
import math

from run_qwen35_batch import run_suite
from run_qwen35_moe_attention import SCHEDULES, INVALID, WARNINGS, audit, fixture, half, probe, project

CASES = {k: v for k, v in SCHEDULES.items() if k not in ("scaled", "full_rotary")}
CASES.update(norm_epsilon=[[(1, 7)], [(0, 2), (1, 3)]], zero_keys=[[(0, 5), (1, 4)], [(1, 2), (0, 5)]])


def linear(x, history, w, name):
    """/** 按通道卷积，再以显式矩阵计算门控增量更新。状态为 16 个窗口和两个头的 8 个矩阵行。 */"""
    eps = 0.001 if name == "norm_epsilon" else 1e-6
    if not history:
        history.extend([[0.] * 4 for _ in range(24)])
    qkv = []
    for i, v in enumerate(project(x, w["in_proj_qkv"])):
        history[i] = history[i][1:] + [v]
        t = sum(a * b for a, b in zip(history[i], w["conv1d"][i]))
        qkv.append(half(t / (1 + math.exp(-t))))

    def normalize(row):
        inv = 1 / math.sqrt(sum(v * v for v in row) / 4 + eps)
        return [v * inv for v in row]

    q = [v / 4 for v in normalize(qkv[:4])]
    k = [v / 2 for v in normalize(qkv[4:8])]
    z = project(x, w["in_proj_z"])
    a = project(x, w["in_proj_a"])
    b = project(x, w["in_proj_b"])
    result = []
    for h in range(2):
        base = 16 + h * 4
        delta = math.log1p(math.exp(a[h] + w["dt_bias"][h]))
        decay = math.exp(-math.exp(w["A_log"][h]) * delta)
        beta = 1 / (1 + math.exp(-b[h]))
        prior = [[decay * v for v in r] for r in history[base:base + 4]]
        memory = [sum(k[d] * prior[d][j] for d in range(4)) for j in range(4)]
        diff = [beta * (qkv[8 + h * 4 + j] - memory[j]) for j in range(4)]
        state = [[prior[d][j] + k[d] * diff[j] for j in range(4)] for d in range(4)]
        history[base:base + 4] = [list(map(half, r)) for r in state]
        core = [half(sum(q[d] * state[d][j] for d in range(4))) for j in range(4)]
        for j, val in enumerate(normalize(core)):
            g = z[h * 4 + j]
            result.append(half(val * w["norm"][j] * g / (1 + math.exp(-g))))
    return project(result, w["out_proj"])


if __name__ == "__main__":
    raise SystemExit(run_suite("Qwen3.5 MoE 线性注意力", (*CASES, *INVALID, *WARNINGS), (), tuple(CASES),
                               partial(fixture, calculate=linear, cases=CASES), partial(audit, cases=CASES),
                               probe=partial(probe, calculate=linear, cases=CASES), model_free=True,
                               device_warmup=0, device_backend="CUDA C++/cuBLAS 单卡线性注意力"))

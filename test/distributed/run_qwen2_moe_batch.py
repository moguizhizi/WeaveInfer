#!/usr/bin/env python3
"""Qwen2 MoE 普通 TP 常驻会话。分别核对专家能力、加载验证和真实多请求生成。"""

from functools import partial

from run_generation_rounds import audit_device
from run_qwen3_batch import ENTRIES, EP_IDENTITY, EP_SAMPLE, EP_STATE, HOST, fixture, probe
from run_qwen35_batch import run_suite

FIXTURES = tuple("mux_round_qwen2_moe_" + name for name in (
    "tp1", "tp2", "dense", "expert", "ep", "identity", "sampling", "default", "prefix", "graph", *ENTRIES))


if __name__ == "__main__":
    raise SystemExit(run_suite("Qwen2 MoE 普通 TP 常驻批次", FIXTURES, HOST + EP_IDENTITY + EP_SAMPLE + EP_STATE,
                               ("round_mixed_gpu", "round_decode_gpu"), partial(fixture, moe=True), audit_device,
                               probe=partial(probe, moe=True), device_backend="Qwen2 MoE FP16 Eager TP1/TP2",
                               capacity_options=True))

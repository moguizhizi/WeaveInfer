#!/usr/bin/env python3
"""逐项运行已有 C++ 主机检查器的重复惩罚用例，单独核对分数溢出与非法参数。"""
from functools import partial

from run_process_sampling import probe
from run_qwen35_batch import run_suite

GOLDEN = {
    "penalty_positive": 1, "penalty_negative": 1, "penalty_topk": 1, "penalty_window": 0,
    "penalty_zero": "invalid sampling parameters",
    "penalty_mul_overflow": "nonfinite logits", "penalty_div_overflow": "nonfinite logits",
}

if __name__ == "__main__":
    raise SystemExit(run_suite("CPU 参考采样的重复惩罚", {}, tuple(GOLDEN), (), None, None,
                               probe=partial(probe, golden=GOLDEN)))

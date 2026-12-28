#!/usr/bin/env python3
"""普通 TP 前缀协商。入口模拟、主机离散交集和真实 TP2 冷热对照分别运行。"""

from functools import partial
import sys

from run_qwen35_batch import run_suite
from run_qwen35_prefix import GPU, device, fixture, probe


FIXTURES = tuple("resident_prefix_" + key for key in (
    "tp2", "tp4", "default", "pages", "missing", "changed", "unaligned", "over", "absent"))
HOST = ("sparse", "longest", "disjoint", "empty_local", "empty_peer", "all_empty", "four_ranks",
        "collective_failure", "bad_intersection", "bad_bit", "zero_pages", "too_many_pages", "duplicate_pages",
        "tp_receipts", "tp_partial", "tp_different_position", "tp_different_sharing",
        "refs_truncated", "refs_self", "refs_zero_generation", "refs_extra_source", "refs_missing_rank",
        "refs_rank_order", "refs_unknown", "refs_stale", "refs_range", "refs_legacy", "refs_rollback",
        "refs_chain", "refs_readmit", "refs_duplicate")


def check_entry(directory, name, row):
    """/** 设备顺序与默认顺序不同，确认前缀配置与回执始终属于实际启动的 TP 组。 */"""
    devices = (2, 0, 3, 1) if name.endswith("tp4") else (1, 0)
    fixture(directory, name, row, devices=devices)


if __name__ == "__main__":
    sys.exit(run_suite("稠密普通 TP 混合前缀恢复", FIXTURES, HOST, GPU, check_entry,
                       partial(device, devices=(0, 1)), probe=probe, world=2))

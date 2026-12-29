#!/usr/bin/env python3
"""验证 TP 归还期间，等待项是否确实具备准入所需的安全页。"""
from functools import partial

from run_kv_release import fixture, probe
from run_qwen35_batch import run_suite

# 保留一个空槽，分别检查安全页、续算增长、两页首块与不受中间块限制的短尾块。
FLOW = {
    "flow_waiting_blocked": (2, 1, 3, 0, 1),
    "flow_waiting_evictable": (2, 0, 3, 0, 1),
    "flow_waiting_growth": (2, 1, 3, 0, 1),
    "flow_waiting_minimum": (2, 1, 3, 0, 1),
    "flow_waiting_short_tail": (2, 0, 3, 0, 1),
    # 普通 TP 两张卡的归还与计算顺序相反。只有末帧都满足最终占用，才允许交付。
    "flow_split_room": (1, 1, 2, 0, 1),
    "flow_split_over": (1, 1, 0, 1, 1),
    "flow_split_unsafe": (1, 1, 0, 1, 1),
    "flow_batch_over": (1, 0, 0, 0, 0),
    "flow_release_over": (1, 0, 0, 1, 1),
}
BAD = {
    "block_when_no_page": ("flow_waiting_blocked", "paired", 0),
    "bypass_with_room": ("flow_waiting_evictable", "paired", 1),
    "ignored_reservation": ("flow_waiting_growth", "paired", 0),
    "ignored_minimum": ("flow_waiting_minimum", "paired", 0),
    "blocked_short_tail": ("flow_waiting_short_tail", "paired", 1),
    "lost_waiting": ("flow_waiting_blocked", "done", 2),
    "lost_rank": ("flow_waiting_blocked", "partial", None),
    "extra_batch": ("flow_waiting_evictable", "batches", 3),
    "release_failed": ("flow_waiting_evictable", "failures", 1),
    "rejected_old_snapshot": ("flow_split_room", "done", 0),
    "credited_extra_ready": ("flow_split_over", "done", 1),
    "credited_extra_safe": ("flow_split_unsafe", "failures", 0),
    "advanced_after_over": ("flow_batch_over", "paired", 1),
    "delivered_after_over": ("flow_release_over", "done", 1),
}

if __name__ == "__main__":
    raise SystemExit(run_suite(
        "等待项缺页、独立续算与逐卡页余量", (*FLOW, *BAD), tuple(FLOW), (),
        partial(fixture, flow=FLOW, bad=BAD), None, probe=partial(probe, flow=FLOW),
    ))

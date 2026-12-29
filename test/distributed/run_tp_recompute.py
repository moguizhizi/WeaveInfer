#!/usr/bin/env python3
"""四卡重新准入时从零重算。合成报告与实际 C++ 套接字检查分开运行。"""

import sys

from run_process_tp import run_case
from run_qwen35_batch import run_suite


GUARDS = ("guard_prefix", "guard_generation", "guard_position", "guard_sample", "guard_pending")
HOST = tuple("tp_recompute_" + mode for mode in ("ok", "peer", "split", "cancel", "split_cancel", "stale", *GUARDS))
STALE = "rank 2: process TP session/sequence mismatch"


def verify(name, data):
    """/** 核对末卡延迟、重算范围、采样步号和最终输出。失败批次不能同时交付成功证据。 */"""
    if name not in HOST:
        raise AssertionError("未知检查项")
    if name.startswith("tp_recompute_guard_"):
        expected = ("completion", 128) if name.endswith("_pending") else ("submission", 0)
        if (data.get("rejected_at"), data.get("computed")) != expected or "failure" in data:
            raise AssertionError("重算保护触发时机或进度错误")
        return
    for key in ("early_ranks", "progress_ranks"):
        if data.get(key) != [0, 3, 1] or any(type(rank) is not int for rank in data[key]):
            raise AssertionError(f"末卡恢复前缺少逐卡证据 {key}")
    split = "_split" in name
    cancelled = name.endswith("_cancel")
    if (data.get("first_count"), data.get("first_step")) != ((1023, 0) if split else (1025, 3)):
        raise AssertionError("首块起止或生成步错误")
    if name.endswith("_stale"):
        fields = ("output_count", "finish_reason", "restored_tokens", "handoff_verified", "peer_finish", "tail_count")
        if data.get("failure") != STALE or any(k in data for k in fields):
            raise AssertionError("错误序号未隔离")
        return

    if "failure" in data or data.get("handoff_verified") is not True or data.get("restored_tokens") != 0:
        raise AssertionError("从头重算的资源确认错误")
    if data.get("tail_count") != (2 if split and not cancelled else 0):
        raise AssertionError("重算尾块错误")
    if (data.get("output_count"), data.get("finish_reason")) != ((2, "cancelled") if cancelled else (3, "length")):
        raise AssertionError("交付数量或结束原因错误")
    if name.endswith("_peer"):
        if data.get("peer_finish") != "length":
            raise AssertionError("同批请求未按长度结束")
    elif "peer_finish" in data:
        raise AssertionError("同批请求归属错误")


def host(args, directory, row, *, peer=False):
    """/** 在已有检查器上走正式调度和逐卡收发。套接字对端只按提交范围返回模拟结果。 */"""
    name = row["case"]
    data = run_case(name, [str(args.build.resolve() / "weaveinfer_tp_check"), "--control-only",
                           "--case", name], directory, 20)
    row["result"] = data
    if (data.get("status") != "PASS" or data.get("case") != name or data.get("reaped") is not True
            or data.get("backend") != "process/control-only"):
        raise AssertionError("主机检查结果或回收证据缺失")
    verify(name, data)


# 每类独立提供期望结果，再逐项篡改，避免报告检查器在缺失必要证据时误判。
BASE = dict(early_ranks=[0, 3, 1], progress_ranks=[0, 3, 1], first_count=1025, first_step=3)
FULL = dict(BASE, handoff_verified=True, restored_tokens=0, tail_count=0, output_count=3, finish_reason="length")
SPLIT = dict(FULL, first_count=1023, first_step=0, tail_count=2)
CANCEL = dict(FULL, output_count=2, finish_reason="cancelled")
VALID = dict(ok=FULL, peer=dict(FULL, peer_finish="length"), split=SPLIT, cancel=CANCEL,
             split_cancel=dict(CANCEL, first_count=1023, first_step=0), stale=dict(BASE, failure=STALE))
VALID.update({mode: dict(rejected_at="submission", computed=0) for mode in GUARDS})
VALID["guard_pending"] = dict(rejected_at="completion", computed=128)
BAD = {
    "late_rejection": ("guard_prefix", dict(rejected_at="completion")),
    "progress_before_allocation": ("guard_generation", dict(computed=128)),
    "lost_pending_progress": ("guard_pending", dict(computed=0)),
    "wrong_order": ("ok", dict(early_ranks=[0, 1, 3])),
    "early_last_rank": ("ok", dict(early_ranks=[0, 3, 1, 2])),
    "missing_progress": ("split", dict(progress_ranks=[0, 3])),
    "wrong_progress": ("peer", dict(progress_ranks=[0, 3, 2])),
    "duplicate_progress": ("stale", dict(progress_ranks=[0, 3, 1, 1])),
    "boolean_progress": ("cancel", dict(progress_ranks=[0, 3, True])),
    "wrong_generation_step": ("ok", dict(first_step=1)),
    "wrong_prefix": ("ok", dict(restored_tokens=512)),
    "missing_peer": ("peer", dict(peer_finish=None)),
    "unknown_peer": ("ok", dict(peer_finish="length")),
    "partial_sample": ("split", dict(first_step=3)),
    "partial_length": ("split", dict(first_count=1024)),
    "missing_tail": ("split", dict(tail_count=0)),
    "late_tail": ("split_cancel", dict(tail_count=2)),
    "late_token": ("cancel", dict(output_count=3)),
    "stale_delivery": ("stale", dict(output_count=3)),
    "wrong_rank": ("stale", dict(failure="rank 3: process TP session/sequence mismatch")),
    "no_handoff": ("peer", dict(handoff_verified=False)),
}
FIXTURES = tuple(VALID) + tuple(BAD)


def fixture(directory, name, row):
    """/** 逐项验证合成报告的接收和拒绝路径。只接受本模块显式判出的证据错误。 */"""
    mode, patch = BAD.get(name, (name, {}))
    data = dict(VALID[mode], **patch)
    row["result"] = data
    try:
        verify("tp_recompute_" + mode, data)
    except AssertionError as error:
        if name not in BAD:
            raise
        row["rejected"] = str(error)
    else:
        if name in BAD:
            raise AssertionError("错误的重算报告被接受")


if __name__ == "__main__":
    sys.exit(run_suite("TP4 抢占后从零重算", FIXTURES, HOST, (), fixture, None, probe=host))

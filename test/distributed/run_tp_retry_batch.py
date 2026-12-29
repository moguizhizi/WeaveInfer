#!/usr/bin/env python3
"""TP4 同代缩短恢复与独立批次交错。主机套接字执行与合成报告分别验收。"""

import sys

from run_process_tp import run_case
from run_qwen35_batch import run_suite

SUCCESS = dict(early_ranks=[2, 0, 1], retry_limits=[384], restored_tokens=256, resume_count=257,
               remaining_tokens=1790, remaining_pages=10, peer_finish="length",
               finish_reason="length", handoff_verified=True)
CANCEL = dict(SUCCESS, restored_tokens=0, remaining_tokens=2047, remaining_pages=13, finish_reason="cancelled")
del CANCEL["resume_count"]
STALE = "rank 3: process TP session/sequence mismatch"
VALID = {
    "short": SUCCESS,
    "cold": dict(SUCCESS, retry_limits=[384, 128], restored_tokens=0, resume_count=513, remaining_tokens=1534),
    "zero": dict(SUCCESS, retry_limits=[384, 0], restored_tokens=0, resume_count=513,
                 remaining_tokens=1534, retry_safe_pages=[11, 15]),
    "lost_room": dict(early_ranks=[2, 0, 1], retry_limits=[384, 0], failure="missing post-retry KV capacity"),
    "cancel": CANCEL,
    "discard": dict(SUCCESS, peer_finish="cancelled"),
    "shared": dict(SUCCESS, remaining_pages=11, remaining_tokens=1535),
    "batch_stale": dict(early_ranks=[2, 0, 1], failure=STALE),
    "stale": dict(early_ranks=[2, 0, 1], retry_limits=[384], failure=STALE),
    "mismatch": dict(early_ranks=[2, 0, 1], retry_limits=[384], failure="rank=3 inconsistent TP control progress"),
}
for expected in VALID.values():
    expected["progress_ranks"] = [2, 0, 1]
HOST = tuple("tp_retry_" + mode for mode in VALID)
BAD = {
    "old_progress": ("short", dict(restored_tokens=512)),
    "missing_peer": ("short", dict(peer_finish=None)),
    "wrong_order": ("cold", dict(early_ranks=[2, 1, 0])),
    "delayed_progress": ("short", dict(progress_ranks=[2, 0])),
    "retry_duplicate_progress": ("cold", dict(progress_ranks=[2, 0, 1, 2])),
    "foreign_progress": ("stale", dict(progress_ranks=[2, 0, 3])),
    "lost_progress": ("batch_stale", dict(progress_ranks=None)),
    "invalid_rank_type": ("shared", dict(progress_ranks=[2, False, 1])),
    "wrong_tail": ("short", dict(resume_count=1)),
    "lost_retry": ("cold", dict(retry_limits=[384])),
    "wrong_restart": ("cold", dict(resume_count=257)),
    "stale_room": ("zero", dict(remaining_pages=6, retry_safe_pages=[11, 11])),
    "continued_without_room": ("lost_room", dict(resume_count=513)),
    "late_output": ("cancel", dict(resume_count=257)),
    "late_debit": ("cancel", dict(remaining_tokens=1790)),
    "returned_too_soon": ("cancel", dict(remaining_pages=15)),
    "replayed_peer": ("discard", dict(remaining_tokens=1789)),
    "wrong_peer": ("discard", dict(peer_finish="length")),
    "ignored_share": ("shared", dict(remaining_pages=9)),
    "discounted_peer": ("shared", dict(remaining_tokens=1790)),
    "retry_after_stale_batch": ("batch_stale", dict(retry_limits=[384])),
    "stale_commit": ("stale", dict(restored_tokens=256)),
    "delivered_bad_result": ("mismatch", dict(peer_finish="length")),
    "missing_isolation": ("mismatch", dict(failure=None)),
    "false_success": ("mismatch", dict(handoff_verified=True)),
    "wrong_kind": ("short", dict(handoff_verified=1)),
}
FIELDS = set().union(*VALID.values())


def verify(mode, report):
    """/** 逐项核实本次交接证据。失败路径不能同时出现进度、预算或交付记录。 */"""
    expected = VALID[mode]
    if FIELDS.intersection(report) != expected.keys():
        raise AssertionError("遗漏必要证据或在失败后交付")
    for key, value in expected.items():
        if type(report[key]) is not type(value) or report[key] != value:
            raise AssertionError(f"{key} 与本次逐卡恢复不符")
        if isinstance(value, list) and any(type(item) is not int for item in report[key]):
            raise AssertionError(f"{key} 必须为整数序列")


def host(args, directory, row, *, peer=False):
    """/** 调用已有 C++ 主机检查器，要求控制路径、用例身份、资源回收和实际输出全部一致。 */"""
    name = row["case"]
    report = run_case(name, [str(args.build.resolve() / "weaveinfer_tp_check"), "--control-only",
                             "--case", name], directory, 20)
    row["result"] = report
    if (name not in HOST or report.get("case") != name or report.get("status") != "PASS"
            or report.get("backend") != "process/control-only" or report.get("reaped") is not True):
        raise AssertionError("缺少四卡主机收发或回收证据")
    verify(name[len("tp_retry_"):], report)


def fixture(directory, name, row):
    """/** 合成各个交接阶段的证据。负例必须由判定器明确拒绝，不能借助运行异常通过。 */"""
    mode, patch = BAD.get(name, (name, {}))
    report = dict(early_ranks=[2, 0, 1], progress_ranks=[2, 0, 1])
    zero = mode in ("zero", "lost_room")
    if mode != "batch_stale":
        positions = (512, 128) if zero else (512, 256) if mode == "cold" else (512,)
        report["retry_limits"] = [p - 128 for p in positions]
    if mode == "lost_room":
        report["failure"] = "missing post-retry KV capacity"
    elif mode in ("stale", "batch_stale", "mismatch"):
        report["failure"] = ("rank=3 inconsistent TP control progress" if mode == "mismatch" else STALE)
    else:
        cancelled = mode == "cancel"
        prefix = 0 if mode == "cold" or zero else 256
        tail = 0 if cancelled else 513 - prefix
        peer = 256 if mode == "shared" else 1
        unique_pages = (prefix + tail + 127) // 128 + (0 if mode == "shared" else 1)
        report.update(handoff_verified=True, restored_tokens=0 if cancelled else prefix,
                      remaining_tokens=2048 - tail - peer, remaining_pages=16 - unique_pages,
                      peer_finish="cancelled" if mode == "discard" else "length",
                      finish_reason="cancelled" if cancelled else "length")
        if tail:
            report["resume_count"] = tail
        if zero:
            report["retry_safe_pages"] = [16 - 1 - 512 // 128, 16 - 1]
    report.update(patch)
    row["result"] = report
    try:
        verify(mode, report)
    except AssertionError as error:
        if name not in BAD:
            raise
        row["rejected"] = str(error)
    else:
        if name in BAD:
            raise AssertionError("错误的四卡恢复报告被接受")


if __name__ == "__main__":
    sys.exit(run_suite("四卡恢复重试与独立批次交接", (*VALID, *BAD), HOST, (), fixture, None, probe=host))

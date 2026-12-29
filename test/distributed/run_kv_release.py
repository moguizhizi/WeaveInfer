#!/usr/bin/env python3
"""区分独占尾页归还、仍被缓存持有的整页和无需等待的续算。"""
import json

from run_process_tp import run_case
from run_qwen35_batch import run_suite

# 每项分别核对试算长度、可用页、Token 余额。试算不得提前兑现归还。
BUDGET = {
    "boundary": (0, 14, 2048), "tail": (1, 14, 2048), "ready": (128, 14, 2048),
    "full": (1, 14, 2048), "none": (1, 15, 2048), "partial": (0, 13, 2048),
    "two_pages": (129, 14, 2048), "one_short": (0, 14, 2048), "consumed": (0, 12, 2047),
    "legacy": (512, 14, 2048),
}
# 依次为普通批次数、与归还交错的批次数、完成数、清理失败数、A 提前确认的卡数。
FLOW = {
    "flow_single": (2, 0, 2, 0, 0), "flow_tp": (2, 0, 2, 0, 1), "flow_peer": (2, 1, 3, 0, 1),
    "flow_ready": (1, 1, 2, 0, 1), "flow_full": (1, 1, 2, 0, 1), "flow_prefill": (2, 0, 2, 0, 1),
    "flow_empty": (2, 0, 2, 0, 1), "flow_timeout": (1, 0, 0, 1, 1),
}
BAD = {
    "early_credit": ("partial", "pages", 14), "missed_append": ("consumed", "count", 1),
    "wait_full": ("full", "count", 0), "delay_tail": ("tail", "count", 0),
    "useless_wait": ("two_pages", "count", 0), "lose_tokens": ("boundary", "tokens", 2047),
    "block_peer": ("flow_peer", "paired", 0), "lost_peer": ("flow_peer", "done", 2),
    "timeout_success": ("flow_timeout", "done", 1), "missing_rank": ("flow_timeout", "partial", None),
    "charged": ("flow_tp", "paired", 1), "bool": ("flow_tp", "partial", True),
    "wrong_backend": ("flow_single", "backend", "unknown"), "no_retry": ("flow_empty", "batches", 1),
}
HOST = (*BUDGET, *FLOW)


def fields(mode):
    """/** 返回主机报告需要核对的有序字段。 */"""
    if mode in BUDGET:
        return ("count", "pages", "tokens")
    return ("batches", "paired", "done", "failures", "partial")


def verify(mode, result, *, flow=FLOW):
    """/** 缺失字段、错误路径、错误记账和未执行均拒绝。 */"""
    expected = BUDGET[mode] if mode in BUDGET else flow[mode]
    if result.get("status") != "PASS" or result.get("backend") != "scheduler/kv-release":
        raise ValueError(f"{mode} 未取得调度器结果")
    for key, value in zip(fields(mode), expected):
        if type(result.get(key)) is not int or result[key] != value:
            raise ValueError(f"{mode} 字段 {key} 应为 {value}，实际 {result.get(key)!r}")


def fixture(directory, name, row, *, flow=FLOW, bad=BAD):
    """/** 用合成报告验证判定逻辑，不执行 C++ 调度。 */"""
    mode, key, value = bad.get(name, (name, None, None))
    data = dict(zip(fields(mode), BUDGET[mode] if mode in BUDGET else flow[mode]))
    data.update(status="PASS", backend="scheduler/kv-release")
    if key and value is None:
        del data[key]
    elif key:
        data[key] = value
    row["report"] = data
    (directory / "evidence.json").write_text(json.dumps(data))
    try:
        verify(mode, data, flow=flow)
    except ValueError as error:
        if not key:
            raise
        row["detected"] = str(error)
    else:
        if key:
            raise AssertionError(f"{name} 误接受错误证据")


def probe(args, directory, row, *, peer=False, flow=FLOW):
    """/** 仅调用预先构建的主机检查器，验证真实调度器与模拟 Worker 的交互。 */"""
    name = row["case"]
    command = [str(args.build.resolve() / "weaveinfer_kv_release_check"), name]
    row["result"] = run_case(name, command, directory, 15)
    verify(name, row["result"], flow=flow)


if __name__ == "__main__":
    raise SystemExit(run_suite("独占尾页归还与独立续算", (*HOST, *BAD), HOST, (), fixture, None, probe=probe))

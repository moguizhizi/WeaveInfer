#!/usr/bin/env python3
"""核对普通 TP 的请求控制与归还证据。主机检查器仅模拟 Worker 输出，不创建 GPU 进程。"""

import json

from run_process_tp import parse_report, run_case
from run_qwen35_batch import run_suite

ROUNDS = ("round_mix", "round_trace", "round_recompute", "round_end_failure", "round_requeue_cancel",
          "wake_preempt_cancel", "round_cancel")
ERRORS = {
    "missing": "incomplete TP control replies",
    "stale": "executor reply identity mismatch",
    "point": "allocation release progress mismatch",
    "vocab": "inconsistent TP control progress",
    "slot": "invalid executor progress or usage",
    "sample": "invalid executor progress or usage",
    "occupied": "invalid executor progress or usage",
    "query": "expected group control command",
    "round_end_failure": "invalid executor progress or usage",
}
HOST = tuple(f"replica{world}_{mode}" for world in (2, 4)
             for mode in dict.fromkeys((*ROUNDS, *ERRORS, "retained", "duplicate")))
FIXTURES = ("accepted", "isolated", "repeated", "lost_rank", "wrong_rank", "wrong_case", "wrong_error",
            "no_release", "extra_release", "missing_reap", "lost_identity", "broken_run", "generation_advanced")


def verify(name, data):
    """/**
     * 按原始 JSON 核对执行范围、参与卡数和具体异常，不接受通用失败代替预期拒绝。
     * @param name 指定组规模和场景的用例名。
     * @param data 原生程序的完整输出或故障注入样例。
     */"""
    group, mode = name.split("_", 1)
    world = int(group[-1])
    if (data.get("case") != name or data.get("status") != "PASS" or data.get("ranks") != world
            or data.get("backend") != "process/control-only" or data.get("replica_verified") is not True
            or data.get("reaped") is not True):
        raise ValueError("incomplete replica evidence")

    if mode in ERRORS:
        prefix = "" if mode in ("missing", "query") else f"rank={world - 1} "
        if data.get("failure") != prefix + ERRORS[mode]:
            raise ValueError("incorrect rejection")
    elif "failure" in data:
        raise ValueError("unexpected rejection")
    elif mode == "retained":
        if data.get("retained") is not True:
            raise ValueError("released a retained allocation")
    elif mode == "duplicate":
        if data.get("generation") != 2:
            raise ValueError("duplicate release changed generation")
    else:
        preempted = mode in ("round_recompute", "round_requeue_cancel", "wake_preempt_cancel")
        if (data.get("rounds", 0) <= 0 or data.get("submissions", 0) <= 0
                or data.get("releases") != int(preempted)):
            raise ValueError("wrong round or release counts")


def fixture(directory, name, row):
    """/** 保留合成报告，除指定正常输入外要求判定器拒绝每种单独的异常。 */"""
    mode = "round_recompute"
    data = dict(backend="process/control-only", status="PASS", ranks=4, reaped=True, replica_verified=True)
    if name in ("isolated", "wrong_error", "wrong_rank"):
        mode = "occupied"
        data["failure"] = "rank=3 invalid executor progress or usage"
        if name == "wrong_error":
            data["failure"] = "rank=3 executor reply identity mismatch"
        if name == "wrong_rank":
            data["failure"] = "rank=1 invalid executor progress or usage"
    elif name in ("repeated", "generation_advanced"):
        mode = "duplicate"
        data["generation"] = 2 if name == "repeated" else 3
    else:
        data.update(rounds=7, submissions=7, releases=1)
        data.update({"lost_rank": dict(ranks=2), "no_release": dict(releases=0), "extra_release": dict(releases=2),
                     "missing_reap": dict(reaped=False), "lost_identity": dict(replica_verified=False),
                     "broken_run": dict(status="FAIL")}.get(name, {}))
    case = f"replica4_{mode}"
    data["case"] = "replica4_round_trace" if name == "wrong_case" else case
    raw = json.dumps(data)
    (directory / "stdout.txt").write_text(raw)
    valid = name in ("accepted", "isolated", "repeated")
    try:
        verify(case, parse_report(raw))
    except ValueError as error:
        if valid:
            raise
        row["rejected"] = str(error)
    else:
        if not valid:
            raise AssertionError("accepted " + name)


def probe(args, directory, row, *, peer=False):
    """/** 只运行已有主机产物，保留原始输出，非零退出始终失败。 */"""
    name = row["case"]
    command = [str(args.build.resolve() / "weaveinfer_tp_check"), "--control-only", "--case", name]
    result = row["result"] = run_case(name, command, directory, 30)
    if result.get("status") != "PASS":
        raise ValueError(f"host replica check failed: {result}")
    verify(name, parse_report((directory / f"{name}.stdout.log").read_text()))


if __name__ == "__main__":
    raise SystemExit(run_suite("普通 TP 逐卡资源确认与抢占恢复", FIXTURES, HOST, (), fixture, None, probe=probe))

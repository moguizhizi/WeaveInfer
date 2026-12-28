#!/usr/bin/env python3
"""公共图的主机生命周期检查及原进程协议模拟回归，不代替真实设备回放。"""

from run_process_tp import run_case
from run_qwen35_batch import run_suite

FIXTURES = ("eager_session_reports_integer_counters_and_reuses_workers",
            "session_replays_and_cleans_up_each_request", "old_binary_cannot_silently_ignore_graph",
            "fallback_leak_or_stale_counters_fail_and_reap", "decode_graph_lifetime_with_prefill_and_reload")
ORDER = ("warmup", "sync", "begin", "record", "instantiate", "launch", "destroy")
HOST = ("empty", "recapture", "foreign", "warm_score", "inflight", "confirm", "readers", "stale",
        "replay", "rebuild") + tuple(f"fail_{step}" for step in ORDER)


def fixture(directory, name, row):
    """/** 复用已有 Python 假协调器和客户端检查，记录失败而不把跳过当作成功。 */"""
    from test_qwen3_cuda_graph import GraphTests

    verdict = GraphTests("test_" + name).run()
    row["executed"] = verdict.testsRun
    if not verdict.wasSuccessful() or verdict.testsRun != 1 or verdict.skipped:
        raise AssertionError((verdict.failures, verdict.errors, verdict.skipped))


def probe(args, directory, row, *, peer=False):
    """/** 已有 C++ 产物使用模拟运行时。独立检查调用顺序与失败后有无继续提交。 */"""
    name = row["case"]
    command = [str(args.build.resolve() / "weaveinfer_worker_graph_check"), name]
    native = row["native"] = run_case(name, command, directory, 30, parse_json=False)
    steps = ORDER
    if name.startswith("fail_"):
        steps = ORDER[:ORDER.index(name[5:]) + 1]
        if name == "fail_record":
            steps += ("abort",)
    elif name == "empty":
        steps = ()
    elif name in ("replay", "stale"):
        steps = ORDER[:-1] + ("launch", "destroy")
    elif name == "rebuild":
        steps = ORDER * 2
    output = (directory / f"{name}.stdout.log").read_text()
    row.update(trace=output, expected=list(steps))
    if native["status"] != "PASS" or output != " ".join(("GRAPH", name, *steps)) + "\n":
        raise ValueError(f"incorrect graph lifecycle {name}: {output!r}")


if __name__ == "__main__":
    raise SystemExit(run_suite("本卡图生命周期与原会话兼容", FIXTURES, HOST, (), fixture, None, probe=probe))

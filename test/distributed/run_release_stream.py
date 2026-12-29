#!/usr/bin/env python3
"""归还期间逐批续算。独立检查合成报告或已有 C++ 进程调度器主机产物。"""
import json

from run_process_tp import run_case
from run_qwen35_batch import run_suite

HOST = ("stream1", "stream2", "stream4", "stream_prefix", "stream_late", "stream_bad", "stream_cancel")
BAD = ("wrong_peer", "same_budget", "premature_page", "early_slot", "state_slot", "wrong_count", "missing",
       "bad_output", "early_release", "wrong_failure", "missing_rank", "repeated", "bad_type", "invalid_rank",
       "bad_budget_type", "excess_output", "wrong_path")


def verify(mode, report):
    """/** 逐批核对预算及 Token，出错后仍需保留已交付输出和实际清理归属。 */"""
    if mode not in HOST or not isinstance(report, dict) or report.get("backend") != "process/release-batch":
        raise ValueError("wrong release continuation source")
    broken = mode == "stream_bad"
    rounds = 2 if mode in ("stream_cancel", "stream_bad") else 3
    world = {"stream1": 1, "stream4": 4}.get(mode, 2)
    values = dict(world=world, rounds=rounds, paired=1, cleanup=int(broken), done=0 if broken else 2,
                  partial=0 if broken else world - 1)
    for key, value in values.items():
        if type(report.get(key)) is not int or report[key] != value:
            raise ValueError(f"invalid {key}")
    workers = report.get("early_workers")
    expected = (1, 2) if broken else (rounds * (world - 1),)
    if type(workers) is not int or workers not in expected:
        raise ValueError("wrong early worker count")
    if report.get("status") != "PASS" or report.get("order") != ("" if broken else "AB" if mode == "stream_late" else "BA"):
        raise ValueError("wrong delivery order")
    output = report.get("output")
    if output != list(range(7, 8 + rounds - int(broken))) or any(type(t) is not int for t in output):
        raise ValueError("wrong committed tokens")
    budget = report.get("budget")
    if type(budget) is not list or len(budget) != rounds:
        raise ValueError("missing budget evidence")
    for entry in budget:
        if type(entry) is not list or len(entry) != 4 or any(type(n) is not int for n in entry):
            raise ValueError("invalid budget type")
        tokens, pages, slots, states = entry
        if tokens != 2047 or not 0 <= pages <= 14 or slots or states:
            raise ValueError("used unavailable capacity")


def fixture(directory, name, row):
    """/** 按用例保存原始证据，每个反例只破坏一类字段。 */"""
    mode = name if name in HOST else "stream2"
    world = {"stream1": 1, "stream4": 4}.get(mode, 2)
    failed = mode == "stream_bad"
    tokens = [7, 8] if failed else [7, 8, 9] if mode == "stream_cancel" else [7, 8, 9, 10]
    rounds = 2 if len(tokens) < 4 else 3
    report = dict(status="PASS", backend="process/release-batch", order="" if failed else "AB" if mode == "stream_late" else "BA", paired=1,
                  done=0 if failed else 2, cleanup=int(failed), world=world, rounds=rounds, output=tokens,
                  partial=0 if failed else world - 1, early_workers=(world - 1) * rounds,
                  budget=[[2047, 14, 0, 0] for _ in range(rounds)])
    edits = {"wrong_peer": ("world", 4), "wrong_count": ("rounds", 4), "missing": ("budget", None),
             "bad_output": ("output", [7, 9, 8, 10]), "early_release": ("order", "AB"),
             "wrong_failure": ("cleanup", 1), "missing_rank": ("partial", 0), "repeated": ("paired", 2),
             "bad_type": ("paired", True), "invalid_rank": ("early_workers", 4),
             "excess_output": ("output", tokens + [11]), "wrong_path": ("backend", "other")}
    balances = {"same_budget": (0, 2046), "premature_page": (1, 15), "early_slot": (2, 1),
                "state_slot": (3, 1), "bad_budget_type": (2, False)}
    if name in edits:
        key, value = edits[name]
        report[key] = value
    if name in balances:
        index, value = balances[name]
        report["budget"][-1][index] = value
    (directory / "raw.json").write_text(json.dumps(report, indent=2))
    try:
        verify(mode, report)
    except ValueError as error:
        if name not in BAD:
            raise
        row["rejection"] = str(error)
        return
    if name in BAD:
        raise ValueError("invalid release evidence accepted")


def probe(args, directory, row, *, peer=False):
    """/** 调用已有主机检查器，不在本脚本内编译或加载实际模型。 */"""
    name = row["case"]
    program = args.build.resolve() / "weaveinfer_release_batch_check"
    row["native"] = run_case(name, [str(program), name], directory, 15)
    verify(name, row["native"])


if __name__ == "__main__":
    raise SystemExit(run_suite("在途归还期间的连续独立批次", HOST + BAD, HOST, (), fixture, None, probe=probe))

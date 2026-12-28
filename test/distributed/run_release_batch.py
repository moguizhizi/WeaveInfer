#!/usr/bin/env python3
"""分别验证归还期间的独立续算报告和现有 C++ 主机检查产物。"""
import json

from run_process_tp import run_case
from run_qwen35_batch import run_suite

HOST = ("tp1", "tp4", "batch_first", "release_first", "mixed", "retry", "prefill", "prefix", "cancel",
        "budget", "trace", "stale", "forged", "timeout", "bad_batch", "bad_release", "discard",
        "cancel_budget", "prior", "expired", "queued", "two_end")
GOOD = ("tp1", "tp4", "batch_first", "release_first", "mixed", "cancel", "budget", "stale", "bad_batch",
        "bad_release", "prefill", "timeout")
BAD = ("wrong_world", "blocked", "reversed", "no_submit", "double", "no_cleanup", "lost_output",
       "wrong_owner", "extra_token", "ignore_budget", "wrong_path", "bad_status", "missing", "bool", "bad_case", "early_slot")


def verify(mode, data):
    """/** 独立检查两次交付的先后、收尾次数和失败归属。 */"""
    if (mode not in HOST or not isinstance(data, dict) or data.get("status") != "PASS" or
            data.get("backend") != "process/release-batch"):
        raise ValueError("invalid release batch report")
    failure = mode in {"stale", "forged", "timeout", "bad_batch", "bad_release"}
    values = {
        "paired": int(mode not in {"budget", "trace", "cancel_budget"}),
        "world": {"tp1": 1, "tp4": 4}.get(mode, 2),
        "done": int(mode == "bad_batch") if failure else 3 if mode in {"queued", "two_end"} else 2,
        "cleanup": int(failure and mode != "bad_batch"),
        "tokens": 1 if mode in {"prefill", "cancel", "stale", "forged", "bad_batch"} else 2,
    }
    for key, expected in values.items():
        if type(data.get(key)) is not int or data[key] != expected:
            raise ValueError(f"invalid {key}")
    partial = data.get("partial")
    count = 0 if not values["paired"] or mode in {"stale", "forged"} else values["world"] - 1
    draining = 0 if not values["paired"] or mode in {"stale", "forged"} else (
        values["world"] - int(mode in {"mixed", "prefix"}))
    if type(data.get("draining")) is not int or data["draining"] != draining:
        raise ValueError("wrong draining count")
    early = data.get("early_workers")
    if type(early) is not int or early not in ((0, 1) if mode == "bad_batch" else (count,)):
        raise ValueError("wrong worker progress count")
    allowed_counts = (0, 1) if mode == "bad_release" else (count,)
    if type(partial) is not int or partial not in allowed_counts:
        raise ValueError("wrong individual confirmations")
    if mode in {"stale", "forged"}:
        allowed = ("",)
    elif mode in {"bad_batch", "cancel"}:
        allowed = ("A",)
    elif mode in {"timeout", "bad_release"}:
        allowed = ("B",)
    elif mode in {"batch_first", "tp4"}:
        allowed = ("BA",)
    elif mode in {"release_first", "trace", "budget", "cancel_budget"}:
        allowed = ("AB",)
    else:
        allowed = ("AB", "BA")
    if data.get("order") not in allowed:
        raise ValueError("wrong first delivery")


def fixture(directory, name, row):
    """/** 损坏报告只用于检查拒绝逻辑，不能作为真实控制帧与回收时间证据。 */"""
    mode, damage = {
        "wrong_world": ("tp4", {"world": 2}), "blocked": ("batch_first", {"order": "AB"}),
        "reversed": ("release_first", {"order": "BA"}), "no_submit": ("mixed", {"paired": 0}),
        "double": ("mixed", {"paired": 2}), "no_cleanup": ("timeout", {"cleanup": 0}),
        "lost_output": ("batch_first", {"tokens": 1}), "wrong_owner": ("bad_batch", {"cleanup": 1}),
        "extra_token": ("cancel", {"tokens": 2}), "ignore_budget": ("budget", {"paired": 1}),
        "wrong_path": ("prefix", {"backend": "mock"}), "bad_status": ("tp1", {"status": "FAIL"}),
        "early_slot": ("cancel_budget", {"paired": 1, "order": "AB"}),
        "missing": ("mixed", {}), "bool": ("retry", {"early_workers": True}), "bad_case": ("unknown", {}),
    }.get(name, (name, {}))
    data = dict(status="PASS", backend="process/release-batch", order="BA", world=2, paired=1,
                done=2, cleanup=0, tokens=2)
    data.update({
        "tp1": dict(world=1), "tp4": dict(world=4), "release_first": dict(order="AB"),
        "prefill": dict(tokens=1), "cancel": dict(tokens=1, order="A"), "budget": dict(order="AB", paired=0),
        "stale": dict(order="", tokens=1, done=0, cleanup=1), "bad_batch": dict(order="A", done=1, tokens=1),
        "bad_release": dict(order="B", done=0, cleanup=1), "timeout": dict(order="B", done=0, cleanup=1),
    }.get(mode, {}))
    data["partial"] = 0 if not data["paired"] or mode in {"stale", "bad_release"} else data["world"] - 1
    data["draining"] = 0 if not data["paired"] or mode == "stale" else (
        data["world"] - int(mode in {"mixed", "prefix"}))
    data["early_workers"] = 0 if not data["paired"] or mode in {"stale", "bad_batch"} else data["world"] - 1
    data.update(damage)
    if name == "missing":
        del data["draining"]
    row["evidence"] = data
    (directory / "native.json").write_text(json.dumps(data))
    try:
        verify(mode, data)
    except ValueError as error:
        if name in GOOD:
            raise
        row["detected"] = str(error)
    else:
        if name in BAD:
            raise AssertionError("missed broken release batch evidence")


def probe(args, directory, row, *, peer=False):
    """/** 运行已有主机产物，独立验证事件顺序和回收归属。 */"""
    name = row["case"]
    program = args.build.resolve() / "weaveinfer_release_batch_check"
    row["native"] = run_case(name, [str(program), name], directory, 12)
    verify(name, row["native"])


if __name__ == "__main__":
    raise SystemExit(run_suite("独立续算与回收确认交错", (*GOOD, *BAD), HOST, (), fixture, None, probe=probe))

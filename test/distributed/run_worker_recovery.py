#!/usr/bin/env python3
"""验证进程模型工厂和普通副本的组级事件。模拟协调进程会实际更换子进程，不使用 GPU。"""

import json
import time

from run_http_admission import require
from run_qwen35_batch import run_suite
from run_qwen35_dp import environment, request
from run_resident_load import factory
from weaveinfer.process_dp import ReplicaUnavailable
from weaveinfer.worker_recovery import WorkerUnavailable
from weaveinfer.util import make_normal_llm_model

INVALID = {"no_ack": "worker restart handshake mismatch", "zero": "positive", "missing": "positive",
           "overflow": "positive", "negative": "positive"}
BROKEN = {"origin": "unexpected worker recovery origin", "duplicate": "invalid worker failure transition",
          "failed": "worker group failed: load failed", "unsolicited": "invalid worker recovery epoch",
          "epoch": "invalid worker recovery epoch", "bool": "invalid worker recovery epoch",
          "excess": "invalid worker recovery epoch", "stale": "worker process unavailable",
          "foreign": "invalid Qwen3.5 worker identity", "rank": "changed session capabilities",
          "capacity": "changed session capabilities", "history": "changed session capabilities",
          "load": "invalid KV load page counts", "drift": "inconsistent resident KV load",
          "survivor": "old worker still in coordinator group"}
CASES = (*INVALID, *BROKEN, "slow", "skip", "tp1", "tp2", "dp", "all", "old_result", "close")


def wait(predicate, detail):
    """/** 有界等待模拟进程发出指定事件，超时保留对应阶段。 */"""
    deadline = time.monotonic() + 6
    while not predicate():
        if time.monotonic() > deadline:
            raise TimeoutError(detail)
        time.sleep(0.01)


def check_recovery(model, root, name, row):
    """/** 核对故障时停止派发、恢复时新旧身份及负载、原连接上的后续生成。 */"""
    dp = name in ("dp", "all")
    sessions = [r.session for r in model.replicas] if dp else [model.session]
    target = sessions[0]
    before = row["before"] = [s.ready for s in sessions]
    if name == "slow":
        target.load_observer = lambda state: None

        def on_token(token):
            require(token == 3, "wrong old token")
            (root / "trigger").touch()
            wait(lambda: target.worker_recovering, "unavailable during callback")
            (root / "resume").touch()
            wait(lambda: target.ready["worker_epoch"] == 1, "blocked while delivering old result")

        first = row["first"] = model.generate(request(), on_token=on_token)
        require(first["workers"] == before[0]["workers"] and first["token_ids"] == [3], "old output lost")
    else:
        (root / "trigger").touch()
    if name not in BROKEN and name != "slow":
        wait(lambda: target.worker_recovering, "worker unavailable")
        if name == "dp":
            require(model.state == "ready" and model.replica_faults()[0]["scope"] == "workers", "wrong fault scope")
            require(model.generate(request())["dp_rank"] == 1, "routed to unhealthy group")
        else:
            wait(lambda: model.state == "recovering", "service unavailable")
            try:
                model.generate(request())
            except (WorkerUnavailable, ReplicaUnavailable) as error:
                row["rejected"] = str(error)
            else:
                raise AssertionError("submitted during group recovery")
        if name == "close":
            model.close()
            return

    (root / "resume").touch()
    if name in BROKEN:
        wait(lambda: target._responses.failed, "malformed group event")
        row["failure"] = target._responses._error
        require(BROKEN[name] in row["failure"] and model.state == "failed", "wrong failure: " + row["failure"])
        target.discard_failed_group()
        return

    epoch = 2 if name == "skip" else 1
    wait(lambda: all(s.ready["worker_epoch"] == (0 if i and name == "dp" else epoch) and
                     not s.worker_recovering for i, s in enumerate(sessions)), "replacement ready")
    after = row["after"] = [s.ready for s in sessions]
    require(model.state == "ready", "service not restored")
    for i, (old, new) in enumerate(zip(before, after, strict=True)):
        if i and name == "dp":
            require(old == new, "healthy replica replaced")
            continue
        require(new["coordinator_pid"] == old["coordinator_pid"] and old["workers"] == new["initial_workers"]
                and new["workers"] != old["workers"], "wrong worker handoff")
        require(old == json.loads((sessions[i].output / "ready.json").read_text()), "original handshake overwritten")
    if name == "old_result":
        try:
            model.generate(request())
        except RuntimeError as error:
            require("wrong worker generation" in str(error), str(error))
            row["failure"] = str(error)
            return
        raise AssertionError("accepted old workers")

    if dp:
        require(not model.replica_faults() and all(r["ready"] == s.ready for r, s in
                zip(model.ready["replicas"], sessions, strict=True)), "stale DP health")
    outputs = row["outputs"] = [model.generate(request()) for _ in sessions]
    for result in outputs:
        live = after[result.get("dp_rank", 0)]
        require(result["workers"] == live["workers"] and result["token_ids"] == [3], "wrong resumed output")
    if dp:
        require({r["dp_rank"] for r in outputs} == {0, 1}, "worker group never rejoined routing")


def fixture(directory, name, row):
    """/** 逐例建立独立的模拟协调端，核实参数拒绝或新组的首次正式生成。 */"""
    root = directory / ("resident_load_dp_wr_" + name)
    root.mkdir()
    flags = ["--worker-restart-limit", {"zero": "0", "overflow": "2147483648"}.get(name, "2")]
    if name != "missing":
        flags += ["--worker-restart-interval-ms", "-1" if name == "negative" else "0"]
    if name in ("dp", "all"):
        flags += ["--dp", "2"]
    with environment():
        try:
            args = factory(root, 1 if name == "tp1" else 2, *flags)
            model = make_normal_llm_model(args)
        except (SystemExit, ValueError, RuntimeError) as error:
            if name not in INVALID or not (name == "zero" and isinstance(error, SystemExit) and error.code == 2 or
                                           INVALID[name] in str(error)):
                raise
            row["rejected"] = str(error)
            return
        with model:
            require(name not in INVALID, "invalid options accepted")
            check_recovery(model, root, name, row)
        sessions = [r.session for r in model.replicas] if name in ("dp", "all") else [model.session]
        require(all(s.process_group_reaped for s in sessions), "worker group not reaped")


if __name__ == "__main__":
    raise SystemExit(run_suite("服务入口接收 Worker 组故障与重建", CASES, (), (), fixture, None))

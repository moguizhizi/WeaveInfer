#!/usr/bin/env python3
"""复现取得执行位至写入生成帧之间的故障，核对预约归属和实际交付次数。"""

from concurrent.futures import ThreadPoolExecutor
import json
import threading
import time
from unittest.mock import patch

from run_dp_isolation import terminate
from run_http_admission import require
from run_qwen35_batch import run_suite
from run_qwen35_dp import environment, request
from run_resident_load import factory
from run_worker_recovery import wait
from weaveinfer.process_dp import ReplicaUnavailable
from weaveinfer.qwen3_process_session import GenerationCancelled
from weaveinfer.util import make_normal_llm_model
from weaveinfer.worker_recovery import SubmissionUnavailable

CASES = ("before_session", "before_register", "observer_delay", "before_rr", "before_moe", "coordinator", "stream",
         "resume_all", "cancel_all", "timeout_all", "duplicate_all", "write_unknown", "write_late", "single")
WRITES = ("write_unknown", "write_late")
NO_GROUP_EVENT = ("coordinator", "single", *WRITES)


def exercise(model, root, name, row):
    """/** 只控制故障时机。正式入口负责分发和接收，模拟进程记录实际收到的原始生成帧。 */"""
    first = model.replicas[0].session
    link = first._responses
    strands = [r.session for r in model.replicas]
    pending = name.endswith("_all")
    cancel = threading.Event()
    deadline = time.monotonic() + (0.8 if name == "timeout_all" else 6)
    ticket = None if name == "stream" else model._reserve(cancel, deadline, request())
    tokens = row["tokens"] = []
    calls = row["attempts"] = []
    owner, method = ((first, "generate") if name == "before_session" else
                     (link, "_send") if name in WRITES else (link, "submit"))
    original = getattr(owner, method)
    observe = link._observe
    observed, release = threading.Event(), threading.Event()

    def delay_observer(event):
        if name == "observer_delay" and event.get("event") == "worker_group_unavailable":
            observed.set()
            require(release.wait(5), "rerouting blocked on observer")
        return observe(event)

    def intercept(message, *args, **kwargs):
        """/** 确认已选中副本 0 后再隔离。写入后报错的场景必须保留原始接收证据。 */"""
        if calls:
            return original(message, *args, **kwargs)
        calls.append(method)
        if name in WRITES:
            original(message)
            wait(lambda: (root / "dev0-frame-1.json").exists(), "original write")
            if name == "write_late":
                raise SubmissionUnavailable("transport failure after write")
            raise BrokenPipeError("lost acknowledgement after write")
        if name in ("coordinator", "single"):
            terminate(model)
            wait(lambda: link.failed, "reader failure")
        else:
            (root / "trigger").touch()
            if name == "observer_delay":
                require(observed.wait(4) and not first.worker_recovering, "missing observer window")
                require(model.replicas[0].state == "recovering", "isolated replica reported ready")
            else:
                wait(lambda: first.worker_recovering and (not pending or model.state == "recovering"), "isolation")
        return original(message, *args, **kwargs)

    def dispatch():
        if name == "stream":
            return list(model.stream_response("测试", max_length=1))
        return model._generate_reserved(ticket, request(), cancel_event=cancel, _uuid=ticket["uuid"],
                                        _deadline_ns=int(deadline * 1e9),
                                        on_token=None if name in ("before_rr", "single") else tokens.append)

    with patch.object(owner, method, intercept), patch.object(link, "_observe", delay_observer), \
            ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(dispatch)
        try:
            if pending:
                wait(lambda: calls and ticket["state"] == "queued" and not model._busy, "release dispatch slot")
                require(ticket["deadline"] == deadline and ticket["uuid"] in model._reserved_uuids and
                        not ticket["logged"] and not future.done(), "lost reservation")
                if name == "duplicate_all":
                    try:
                        dispatch()
                    except ValueError as error:
                        require("duplicate" in str(error), "wrong duplicate detection")
                    else:
                        raise AssertionError("a different caller consumed an existing ticket")
                    try:
                        model._generate_reserved(ticket, request(), priority="invalid")
                    except ValueError:
                        require(ticket["state"] == "queued", "invalid duplicate withdrew another caller's ticket")
                    else:
                        raise AssertionError("bad priority was accepted")
                if name == "cancel_all":
                    cancel.set()
                elif name != "timeout_all":
                    (root / "resume").touch()

            expected = {"cancel_all": GenerationCancelled, "timeout_all": TimeoutError,
                        "write_unknown": ReplicaUnavailable, "write_late": ReplicaUnavailable}.get(name)
            try:
                result = row["output"] = future.result(7)
            except Exception as error:
                if not expected or not isinstance(error, expected):
                    raise
                row["error"] = str(error)
            else:
                require(not expected, "missing terminal failure")
                if name == "stream":
                    require(result == ["答"], "wrong text or duplicate emission")
                else:
                    require(result["token_ids"] == [3] and result["uuid"] == ticket["uuid"] and
                            result["dp_request_id"] == ticket["id"] and
                            tokens == ([] if name in ("before_rr", "single") else [3]), "changed request identity or output")
                    if name == "single":
                        require(result["dp_rank"] == 0 and model.replicas[0].session is not first and
                                first.process_group_reaped, "single replacement did not isolate original group")
                    elif not pending:
                        require(result["dp_rank"] == 1 and result["dp_routing"]["previous_ranks"] == [0],
                                "wrong reassignment")
        finally:
            release.set()
            (root / "resume").touch()
    if name not in NO_GROUP_EVENT:
        wait(lambda: all(not session.worker_recovering for session in strands), "worker restart")
    frames = row["frames"] = {f.name: json.loads(f.read_text()) for f in root.glob("dev*-frame-*.json")}
    require(len(frames) == int(name not in ("cancel_all", "timeout_all")), "unexpected number of submissions")
    if frames:
        path, frame = next(iter(frames.items()))
        if not pending:
            require(path == ("dev0-frame-1.json" if name in WRITES or name == "single" else "dev1-frame-1.json"),
                    "wrong destination")
        if ticket:
            require(frame["uuid"] == ticket["uuid"] and int(frame["deadline_ns"]) == int(deadline * 1e9),
                    "changed deadline or request")
    logs = list(model.output.glob("dispatch-*.json"))
    require(len(logs) == 1 and not model._reservations and not model._busy and not model._reserved_uuids and
            not any(model._queues), "lost terminal record or leaked ticket")
    record = row["dispatch"] = json.loads(logs[0].read_text())
    require(record["status"] == ("FAIL" if "error" in row else "PASS"), "wrong terminal dispatch")


def fixture(directory, name, row):
    """/** 使用两个独立模拟协调器和各自的 Worker 子进程，不加载模型或访问设备。 */"""
    root = directory / ("resident_load_dp_send" if name in NO_GROUP_EVENT else
                        "resident_load_dp_moe_wr_dp" if name == "before_moe" else
                        "resident_load_dp_wr_all" if name.endswith("_all") else "resident_load_dp_wr_dp")
    root.mkdir()
    flags = ["--dp", "2"]
    if name == "single":
        flags = ["--dp", "1", "--dp-routing", "round_robin", "--dp-restart-limit", "1",
                 "--dp-restart-interval-ms", "0"]
    if name not in NO_GROUP_EVENT:
        flags.extend(["--worker-restart-limit", "2", "--worker-restart-interval-ms", "0"])
    if name == "before_rr":
        flags.extend(["--dp-routing", "round_robin"])
    with environment():
        args = factory(root, 1, *flags, moe=name == "before_moe")
        with make_normal_llm_model(args) as model:
            exercise(model, root, name, row)
        require(all(r.session.process_group_reaped for r in model.replicas), "leaked fixture group")


if __name__ == "__main__":
    raise SystemExit(run_suite("副本隔离与生成帧提交边界", CASES, (), (), fixture, None))

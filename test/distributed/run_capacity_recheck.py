#!/usr/bin/env python3
"""重建后常驻页池容量变化、排队请求复查和历史应答归属。"""

from run_http_admission import require
from run_process_tp import run_case
from run_qwen35_batch import run_suite
from run_qwen35_dp import environment, request
from run_resident_load import factory
from run_worker_recovery import wait
from weaveinfer.qwen3_process_server import error_body
from weaveinfer.qwen3_process_session import GenerationRejected
from weaveinfer.util import make_normal_llm_model

BROKEN = {"missing": "invalid rebuilt KV capacity", "fraction": "invalid rebuilt KV capacity",
          "too_small": "invalid rebuilt KV capacity", "wrong_min": "invalid rebuilt KV capacity",
          "length": "changed session capabilities", "mismatch": "rebuilt KV load does not match"}
INVALID = {"stale": "inconsistent KV rejection evidence", "unmarked": "invalid KV rejection result",
           "leak": "invalid recovered capacity rejection"}
FIXTURES = ("grow", "redistribute", "slow", "waiting", "retry", "old_reject", *BROKEN, *INVALID)
HOST = ("equal", "shrink", "multiple", "grow", "same", "retry", "cancel", "late", "priority", "reversed",
        "shrink_cancel", "shrink_late", "retry_cancel", "retry_late", "both",
        "vocabulary", "minimum", "alignment", "tail", "common", "rank")


def fixture(directory, name, row):
    """/** 通过正式会话的唯一读者和独立模拟协调器复核新旧应答，保留原始事件。 */"""
    root = directory / ("resident_load_dp_wr_resize_" + name)
    root.mkdir()
    with environment(), make_normal_llm_model(factory(root, 2, "--worker-restart-limit", "2",
                                                     "--worker-restart-interval-ms", "0")) as model:
        session = model.session
        before = row["initial"] = session.ready["kv_capacity"]
        events = row["loads"] = []
        slow = name in ("slow", "old_reject")

        def observe(load):
            events.append(load)
            if slow and len(events) == 1:
                (root / "trigger").touch()
                wait(lambda: session.worker_recovering, "group still available")
                (root / "resume").touch()
                wait(lambda: session.ready["worker_epoch"] == 1, "new group blocked by slow delivery")

        session.load_observer = observe
        if not slow:
            (root / "trigger").touch()
            (root / "resume").touch()
        if name in BROKEN:
            wait(lambda: session._responses.failed, "incorrect capacity accepted")
            error = row["rejected"] = session._responses._error
            require(BROKEN[name] in error and session.ready["worker_epoch"] == 0, error)
            session.discard_failed_group()
            return
        if name in INVALID or name in ("waiting", "retry", "old_reject"):
            try:
                session.generate(dict(request(), token_ids=[1] * 2049))
            except GenerationRejected as exc:
                require(name not in INVALID, "malformed rejection accepted")
                response = row["error_body"] = error_body(exc)["error"]
                require(response["code"] == "kv_cache_capacity_exceeded" and response["required_pages"] == 17
                        and response["max_available_pages"] == 16 and response["max_supported_input_tokens"] == 2048
                        and response["input_tokens"] == 2049 and response["retryable"] is False
                        and exc.report["admitted"] is (name == "retry") and not exc.report["steps"]
                        and "_received_capacity" not in exc.report, "incorrect capacity delivery")
            except RuntimeError as exc:
                if name not in INVALID or INVALID[name] not in str(exc):
                    raise
                row["rejected"] = str(exc)
                return
            else:
                raise AssertionError("over-limit prompt accepted")
        if name == "slow":
            first = session.generate(request())
            require(first["token_ids"] == [3] and [s["workers"][0]["total_pages"] for s in events] == [16, 16],
                    "old response lost its capacity")
        wait(lambda: not session.worker_recovering and session.ready["worker_epoch"] == 1, "new snapshot missing")
        after = row["replacement"] = session.ready["kv_capacity"]
        pages = [20, 18] if slow or name == "grow" else [19, 16]
        require(after["rank_pages"] == pages and after["max_available_pages"] == min(pages)
                and "rank_pages" not in before, "capacity or original record changed")
        result = session.generate(request())
        require(result["token_ids"] == [3] and "_received_capacity" not in result
                and [w["total_pages"] for w in events[-1]["workers"]] == pages
                and result["load_samples"][-1]["phase"] == "complete", "new generation or load invalid")
        row["tokens"] = result["token_ids"]


def probe(args, directory, row, *, peer=False):
    """/** 主机执行真实 C++ 调度和恢复交接，核对收尾、入选顺序和输出。 */"""
    name = row["case"]
    command = [str(args.build.resolve() / "weaveinfer_capacity_recheck"), name]
    result = row["native"] = run_case(name, command, directory, 30, parse_json=False)
    require(result["status"] == "PASS", "native capacity recheck failed")
    evidence = (directory / f"{name}.stdout.log").read_text()
    require(evidence == f"CHECKED {name}\n", f"invalid native result {evidence!r}")


if __name__ == "__main__":
    raise SystemExit(run_suite("重建页池后的等待复查", FIXTURES, HOST, (), fixture, None, probe=probe))

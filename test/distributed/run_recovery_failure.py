#!/usr/bin/env python3
"""检查重建最终失败的逐请求反馈，仅使用服务入口与模拟协调器。"""

from concurrent.futures import ThreadPoolExecutor
import json
import threading
import time
import uuid

from run_http_admission import require
from run_qwen35_batch import run_suite
from run_process_tp import run_case
from run_worker_recovery import wait
from weaveinfer.qwen3_process_session import GenerationCancelled, GenerationTimedOut
from run_qwen35_dp import environment, request
from run_resident_load import factory
from weaveinfer.util import make_normal_llm_model
from weaveinfer.worker_recovery import RequestRecoveryFailed

BROKEN = dict(duplicate="invalid worker failure identity", bad_uuid="invalid worker failure identity",
              wrong_id="invalid worker failure identity", bad_count="invalid worker failure progress",
              bad_reason="invalid worker failure progress", bad_generation="invalid interrupted resource generation",
              bad_list="invalid worker failure list", bad_attempt="invalid worker failure transition")
BROKEN.update(dict.fromkeys(("bad_no_eos", "bad_no_stop", "bad_tail", "bad_stop", "bad_overlap", "bad_length",
                             "bad_silent", "bad_interrupted", "bad_group", "bad_eos_silent", "bad_overlap_silent"),
                            "invalid worker failure progress"))
FINISHED = {"end_eos": ("eos", [15]), "end_stop": ("stop", [3, 4]), "end_overlap": ("eos", [15]),
            "end_silent": ("stop", []), "end_eos_silent": ("eos", [])}
BAD_STOPS = dict(early="invalid request deadline receipt", wrong_deadline="invalid request deadline receipt",
                 unsent="invalid request cancellation receipt", output="invalid stop during worker recovery",
                 epoch="invalid stop during worker recovery", unreaped="invalid stop during worker recovery")
STOPS = ("waiting_cancel", "prefill_cancel", "waiting_timeout", "prefill_timeout", *BAD_STOPS)
CASES = ("mixed", "dp", "reap", "unconfirmed", *FINISHED, *BROKEN, *("stop_" + x for x in STOPS))
HOST = {"handoff_stop_cancel": ([2, 3], "cancelled", "length"),
        "handoff_stop_deadline": ([1, 3], "length", "timeout"),
        "handoff_stop_race": ([2, 3], "cancelled", "length")}



def submit(model, name, index):
    """/** 为并发调用预设独立 UUID，检查每一项的原始输出和故障凭据，禁止静默重试。 */"""
    identity = str(index) + "0112233445546778899aabbccddeeff"
    assert uuid.UUID(identity).version == 4
    tokens = []
    payload = dict(request(), max_new_tokens=2)
    if name in ("end_stop", "end_silent", "bad_stop", "bad_length"):
        payload["stop_token_ids"] = [4]
    if name in ("end_overlap", "bad_overlap", "bad_overlap_silent"):
        payload["stop_token_ids"] = [15]
    if name == "bad_eos_silent":
        payload["eos_token_ids"] = []
    stream = not name.endswith("_silent")
    try:
        model.generate(payload, on_token=tokens.append if stream else None, _uuid=identity)
    except RequestRecoveryFailed as error:
        detail = error.report
        require(name not in BROKEN and detail["uuid"] == identity and detail["status"] == "FAIL" and
                detail["reusable"] is False and detail["worker_epoch"] == 0 and
                detail["worker_attempts"] == (0 if name == "reap" else 2) and
                detail["streamed_token_ids"] == tokens and "token_ids" not in detail and
                "cache_after_error" not in detail, "bad terminal identity or fabricated release")
        if name in FINISHED:
            require(detail["kind"] == "cleanup" and (detail["finish_reason"], tokens) == FINISHED[name],
                    "wrong terminal token or reason")
        else:
            require(tokens == {"interrupted": [3], "cleanup": [3, 4]}.get(detail["kind"], []), "lost or repeated output")
            require(detail["finish_reason"] == ("length" if detail["kind"] == "cleanup" else "error"),
                    "overwrote original reason")
        if name == "unconfirmed":
            require(detail["kind"] == "unconfirmed" and "admitted" not in detail, "inferred admission")
        else:
            require(detail["step_count"] == (len(tokens) if stream else 1) and detail["generation"] == "1" and
                    detail["admitted"] == (detail["kind"] != "waiting"), "wrong retained status")
        return detail
    except RuntimeError as error:
        if name not in BROKEN or BROKEN[name] not in str(error):
            raise
        return dict(rejected=str(error), uuid=identity, tokens=tokens)
    raise AssertionError("worker failure returned success")


def stop_fixture(directory, name, row):
    """/** 未放行装载前等到原调用返回，核对取消身份、原始期限与重建后完整生成。 */"""
    root = directory / ("resident_load_dp_wr_stop_" + name)
    root.mkdir()
    timeout = name.endswith("timeout") or name in ("early", "wrong_deadline")
    cancel = threading.Event()
    identity = "10112233445546778899aabbccddeeff"
    with environment():
        config = factory(root, 1, "--worker-restart-limit", "2", "--worker-restart-interval-ms", "0")
        with make_normal_llm_model(config) as model, ThreadPoolExecutor(max_workers=1) as pool:
            session = model.session
            loads = row["loads"] = []
            session.load_observer = loads.append
            until = time.monotonic_ns() + (5_000_000_000 if name == "early" else 200_000_000) if timeout else None
            (root / "trigger").touch()
            task = pool.submit(model.generate, request(), _uuid=identity, cancel_event=cancel, _deadline_ns=until)
            try:
                if not timeout and name != "unsent":
                    wait(lambda: session.worker_recovering, "waiting for group isolation")
                    cancel.set()
                task.result(timeout=6)
            except (GenerationCancelled, GenerationTimedOut) as error:
                result = row["result"] = error.report
                require(name not in BAD_STOPS and model.state == "recovering" and result["uuid"] == identity and
                        result["admitted"] == name.startswith("prefill") and not result["steps"] and
                        len(loads) == int(name.startswith("prefill")), "invalid recovery stop receipt")
                require(isinstance(error, GenerationTimedOut) == timeout, "wrong recovery stop reason")
                if timeout:
                    require(time.monotonic_ns() >= until and result["deadline_ns"] == str(until), "extended deadline")
            except RuntimeError as error:
                if name not in BAD_STOPS or BAD_STOPS[name] not in str(error) or model.state != "failed":
                    raise
                row["rejected"] = str(error)
                return
            else:
                raise AssertionError("stopped submission returned success")
            finally:
                (root / "resume").touch()
            wait(lambda: model.state == "ready", "waiting for replacement")
            result = row["after"] = model.generate(request())
            require(result["token_ids"] == [3] and result["uuid"] != identity and session.ready["worker_epoch"] == 1,
                    "new request was not independent")
        require(session.process_group_reaped, "unreaped recovery coordinator")


def probe(args, directory, row, *, peer=False):
    """/** 用既有控制检查器在重建等待期间注入取消与到期，无需加载模型。 */"""
    name = row["case"]
    binary = args.build.resolve() / "weaveinfer_tp_check"
    data = row["result"] = run_case(name, [str(binary), "--control-only", "--case", name], directory, 20)
    require(data.get("case") == name and data.get("status") == "PASS" and
            data.get("backend") == "process/control-only" and data.get("deliveries") == 3 and
            data.get("before_load") == 1 and
            (data["order"], data["first_reason"], data["second_reason"]) == HOST[name], "invalid rebuild stops")
    return ()


def fixture(directory, name, row):
    """/** 使用正式模型工厂与会话读者，验证每个等待者被唤醒、错误整帧拒绝及其他副本仍可服务。 */"""
    if name.startswith("stop_"):
        return stop_fixture(directory, name.removeprefix("stop_"), row)
    root = directory / ("resident_load_dp_final_" + name)
    root.mkdir()
    dp = 2 if name == "dp" else 1
    count = 4 if name in ("mixed", "duplicate", "bad_group") else 1
    with environment():
        config = factory(root, 1, "--dp", str(dp), "--worker-restart-limit", "2", "--worker-restart-interval-ms", "0")
        with make_normal_llm_model(config) as model:
            target = model.session if dp == 1 else model.replicas[0].session
            with ThreadPoolExecutor(max_workers=count) as pool:
                tasks = [pool.submit(submit, model, name, index + 1) for index in range(count)]
                results = row["results"] = [task.result(timeout=15) for task in tasks]
            require(len({entry["uuid"] for entry in results}) == count, "duplicate terminal delivery")
            if name == "mixed":
                require({r["id"]: r["kind"] for r in results} ==
                        {1: "waiting", 2: "prefill", 3: "interrupted", 4: "cleanup"}, "wrong progress mapping")
            if name == "dp":
                require(results[0]["dp_rank"] == 0, "wrong failed replica")
                next_result = row["healthy"] = model.generate(request())
                require(next_result["dp_rank"] == 1 and next_result["token_ids"] == [3], "healthy route lost")
            if dp == 1:
                require(model.state == "failed", "terminal connection reused")
            events = row["events"] = [json.loads(line) for line in
                                      (target.output / "worker-events.jsonl").read_text().splitlines()]
            require([e["event"] for e in events] == ["worker_group_unavailable", "worker_group_failed"],
                    "unexpected terminal event order")
        require(target.process_group_reaped, "test coordinator not reaped")


if __name__ == "__main__":
    raise SystemExit(run_suite("重建期间的停止与最终失败", CASES, HOST, (), fixture, None, probe=probe))

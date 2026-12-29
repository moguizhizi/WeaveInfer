#!/usr/bin/env python3
"""通过常驻会话入口验证并发提交、交错应答、取消及断连。主机模式只调用已有 C++ 检查器。"""

from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import sys
import threading
import time

from run_process_tp import run_case
from run_qwen35_batch import run_suite
from weaveinfer.qwen3_process_session import (
    GenerationCancelled, GenerationObserverError, GenerationRejected, Qwen3ProcessSession,
)

BROKEN = dict(mux_wrong_id="ID or UUID mismatch", mux_wrong_uuid="ID or UUID mismatch",
              mux_bad_index="out-of-order token", mux_bad_result="ID or UUID mismatch",
              mux_bad_step="generation steps", mux_missing_step="generation steps", mux_not_admitted="admission",
              mux_vocab_stream="invalid or out-of-order token event", mux_vocab_final="invalid session generated output",
              mux_disconnect="session disconnected")
REJECTED = dict(mux_cancel=GenerationCancelled, mux_observer=GenerationObserverError, mux_reject=GenerationRejected)
FIXTURES = (*BROKEN, *REJECTED, "mux_reorder", "mux_slow", "mux_duplicate", "mux_bad_capability")
QUEUE = ("queue_fcfs", "queue_wait_cancel", "queue_active_cancel", "queue_malformed", "queue_invalid", "queue_clear")
WAKE = ("wake_early", "wake_wrong_group", "wake_spurious", "wake_barrier", "wake_protection",
        "wake_cancel", "wake_incoming", "wake_disconnect", "wake_compute", "wake_release",
        "wake_preempt_cancel", "wake_failed_release", "wake_isolation", "wake_replacement")
MONITOR = ("monitor_idle_exit_first", "monitor_idle_exit_last", "monitor_heartbeat_timeout", "monitor_group_isolation")
HOST = (*MONITOR, *WAKE, *QUEUE, "session_cancel", "session_legacy", "session_partial", "session_bad_uuid", "session_duplicate",
        "session_truncated", "session_bad_id", "session_pressure")


def fixture(directory, name, row, *, broken=BROKEN, rejected=REJECTED):
    """/**
     * 向真实 Python 客户端提交两个请求并检查各自的 Token 和最终应答。
     * @param directory 每例独立的模拟模型与会话日志目录。
     * @param name 夹具的成功或故障模式。
     * @param row 记录实际事件、错误和回收状态。
     * @param broken 必须隔离连接的应答与预期报错。
     * @param rejected 允许会话继续使用的请求级异常。
     */"""
    rejection = name.startswith("mux_round_reject_")
    config = dict(model_type="qwen3_5", text_config=dict(model_type="qwen3_5_text", vocab_size=16))
    (directory / "config.json").write_text(json.dumps(config))
    binary = Path(__file__).with_name("qwen35_entry_fixture.py").resolve()
    session = Qwen3ProcessSession(binary, binary, directory, "0", directory / "logs", timeout=8, online=rejection,
                                  environment=dict(os.environ, CUDA_VISIBLE_DEVICES="0"))
    if name == "mux_bad_capability":
        try:
            session.start().wait_ready()
        except RuntimeError as exc:
            if "multiplex capability" not in str(exc) or not session.process_group_reaped:
                raise
            row["error"] = str(exc)
            return
        session.close()
        raise AssertionError("accepted boolean capability")

    a, b = "00112233445546778899aabbccddeeff", "10112233445546778899aabbccddeeff"
    released = threading.Event()
    cancel = threading.Event()
    if name == "mux_cancel":
        cancel.set()
    events = row["events"] = [[], []]

    def observe_a(token):
        events[0].append(token)
        if name == "mux_slow" and not released.wait(4):
            raise AssertionError("A blocked B")

    def observe_b(token):
        events[1].append(token)
        if name == "mux_observer":
            raise ValueError("stop B")

    with session, ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(session.generate, dict(token_ids=[1], max_new_tokens=1), on_token=observe_a, _uuid=a)
        deadline = time.monotonic() + 4
        while not (directory / "first").exists():
            if first.done() or time.monotonic() > deadline:
                raise AssertionError("did not receive A")
            time.sleep(0.01)
        if name == "mux_duplicate":
            try:
                session.generate(dict(token_ids=[1], max_new_tokens=1), _uuid=a)
            except ValueError as exc:
                if "duplicate active" not in str(exc):
                    raise
            else:
                raise AssertionError("active UUID reused")
        other = dict(token_ids=[3], max_new_tokens=2 if rejection else 1)
        if name == "mux_large_sampling":
            other.update(temperature=10**18 - 1, repeat_penalty=10**18 + 1)
        if name == "mux_round_reject_waiting":
            other["max_new_tokens"] = None  # 原生入队校验失败时，不能再用非法上限解释空步骤。
        silent = name in ("mux_round_reject_bad_steps", "mux_round_reject_outside_vocab", "mux_vocab_final")
        second = pool.submit(session.generate, other,
                             on_token=None if silent else observe_b, _uuid=b,
                             cancel_event=cancel if name == "mux_cancel" else None)
        if name in broken:
            errors = []
            for future in (second, first):
                try:
                    future.result(timeout=12)
                except RuntimeError as exc:
                    errors.append(str(exc))
            row["errors"] = errors
            if name == "mux_vocab_stream" and events[1]:
                raise AssertionError("out-of-vocabulary token reached the callback")
            if len(errors) != 2 or broken[name] not in errors[0] or session.state != "failed":
                raise AssertionError(f"unexpected disconnect evidence {errors}")
        else:
            try:
                result = second.result(timeout=6)
            except (GenerationRejected, GenerationObserverError) as exc:
                if (type(exc) != rejected.get(name) or exc.report["uuid"] != b or
                        exc.report["id"] != 2 or exc.report["error"] != name):
                    raise
                row["failure_b"] = type(exc).__name__
                if rejection:
                    steps = [dict(token_id=4)] if name == "mux_round_reject_partial" else []
                    if exc.report["steps"] != steps or exc.report["admitted"] != (name != "mux_round_reject_waiting"):
                        raise AssertionError("lost rejection progress")
            else:
                if name in REJECTED or (result["id"], result["uuid"], result["token_ids"]) != (2, b, [4]):
                    raise AssertionError("incorrect B result")
                if name == "mux_large_sampling":
                    echo = row["echo"] = result["request"]
                    if (echo["temperature"] != 10**18 - 1 or echo["repeat_penalty"] != 1e18
                            or other["repeat_penalty"] != 10**18 + 1):
                        raise AssertionError("changed caller input or sampling parameters")
            finally:
                released.set()
            result = first.result(timeout=6)
            if (result["id"], result["uuid"], result["token_ids"]) != (1, a, [2]):
                raise AssertionError("incorrect A result")
            silent = name in ("mux_cancel", "mux_reject", "mux_round_reject_waiting", "mux_round_reject_active")
            if events != [[2], [] if silent else [4]]:
                raise AssertionError("token callbacks crossed")
    if not session.process_group_reaped or session.state != ("failed" if name in broken else "closed"):
        raise AssertionError("session not reaped")
    row["reaped"] = True


def verify_monitor(name, result):
    """/**
     * 检查控制模式下的正式组故障、空闲唤醒和重建边界，不把模拟输出当作设备恢复。
     * @param name 退出、失联或隔离场景，只有首卡用例在 Rank 0 注入退出。
     * @param result 本次主机程序输出，任何缺失、退出异常或归属冲突都要报错。
     */"""
    fields = ("service_woken", "late_watch_ready", "fresh_watch_clean", "workers_reaped",
              "isolation_seen", "old_group_reaped")
    if (result.get("status") != "PASS" or result.get("backend") != "process/control-only" or
            any(result.get(key) is not True for key in fields) or result.get("failure_phase") != "idle_monitor" or
            result.get("fault_rank") != int(name != "monitor_idle_exit_first") or
            not result.get("observed_error") or result["fd_count_before"] != result["fd_count_after"]):
        raise AssertionError(f"incomplete worker failure evidence: {result}")
    for key in ("old_workers", "workers"):
        if [(w["rank"], w["device"]) for w in result[key]] != [(0, 0), (1, 1)]:
            raise AssertionError(f"wrong {key} identity")
    if name == "monitor_group_isolation":
        if len(result["healthy_workers"]) != 2 or result["healthy_workers"] != result["healthy_after"]:
            raise AssertionError("unrelated group replaced")


def probe(args, directory, row, *, peer=False):
    """/** 验证已有 C++ 程序的连接收发和资源释放证据，不启动 GPU。 */"""
    name = row["case"]
    command = [str(args.build.resolve() / "weaveinfer_tp_check"), "--control-only", "--case", name]
    if name in MONITOR:
        command.extend(["--worker", str(args.build.resolve() / "weaveinfer_tp_worker"), "--devices", "0,1"])
    result = run_case(name, command, directory, 20)
    row["result"] = result
    if name in MONITOR:
        verify_monitor(name, result)
        return
    if name in QUEUE:
        started = [1, 2] if name == "queue_clear" else (
            [1, 3] if name in ("queue_wait_cancel", "queue_invalid", "queue_malformed") else [1, 2, 3])
        if (result.get("started") != started or result.get("ended") != len(started)
                or result.get("steps") != 2 * len(started) - int(name == "queue_active_cancel")):
            raise AssertionError(f"incorrect queue execution: {result}")
    if name in ("wake_compute", "wake_release") and (result.get("order") != [2, 1] or result.get("token") != 1):
        raise AssertionError(f"wrong in-flight outcome: {result}")
    if name == "wake_isolation" and result.get("original_receipt") is not True:
        raise AssertionError(f"isolation replaced transaction evidence: {result}")
    if name == "wake_replacement" and (type(result.get("replacement_id")) is not int or result["replacement_id"] != 2):
        raise AssertionError(f"queue not handed to new group: {result}")
    if name == "wake_failed_release" and result.get("failure") != "injected cleanup failure":
        raise AssertionError(f"lost cleanup failure: {result}")
    verified = "wake_verified" if name in WAKE else "queue_verified" if name in QUEUE else "session_verified"
    if (result.get("status") != "PASS" or result.get("case") != name or result.get("reaped") is not True
            or result.get("backend") != "process/control-only" or result.get(verified) is not True):
        raise AssertionError(f"missing service I/O evidence: {result}")


if __name__ == "__main__":
    if any(arg == "--model" or arg.startswith("--model=") for arg in sys.argv[1:]):
        sys.exit("仅支持会话模拟和主机检查")
    sys.exit(run_suite("常驻会话并发收发与取消", FIXTURES, HOST, (), fixture, None, probe=probe))

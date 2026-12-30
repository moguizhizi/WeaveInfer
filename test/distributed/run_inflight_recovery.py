#!/usr/bin/env python3
"""对检查器独占的 Qwen3.5 会话注入在途 Worker 故障，独立核对重算、中断和重建后生成。"""

import json
import os
from unittest.mock import patch

from generation_alignment import compare_generation_top5
from run_http_admission import require
from run_qwen35_batch import run_suite
from run_qwen35_dp import environment, request
from run_resident_load import factory
from run_worker_recovery import stop_test_worker, verify_stops
from weaveinfer.qwen3_process_session import GenerationInterrupted
from weaveinfer.util import make_normal_llm_model, make_normal_parser

DEVICE = ("prefill_tp1", "prefill_tp2", "decode_tp1", "decode_tp2")
LONG_PREFILL = ("prefill_4096_tp1", "prefill_4096_tp2")
FAULT_POSITION = 4096
TERMINAL = ("interrupt_silent", "interrupt_length", "interrupt_eos", "interrupt_stop",
            "cleanup_length", "cleanup_eos", "cleanup_stop")
TRACE = ("restart", "interruption", "no_chunk", "late", "skip_begin", "wrong_generation", "replay")
STOPS = {"stop_session": "mixed worker sessions", "stop_pid": "incomplete termination evidence",
         "stop_extra": "mixed worker sessions", "stop_duplicate": "incomplete termination evidence",
         "stop_rank": "wrong stopped member", "stop_wait": "missing or contradictory wait evidence",
         "stop_unreaped": "unconfirmed child cleanup", "stop_timeout": "unconfirmed child cleanup",
         "stop_healthy": "unrelated replica stopped", "stop_victim": "incorrect injected exit",
         "stop_signal_only": "missing or contradictory wait evidence", "stop_bool": "bad signal evidence"}
TAG = "WEAVEINFER_GENERATION_PROGRESS"


def check_trace(events, decode, tokens, length):
    """/**
     * 用原生调度日志核实故障位置和新代起点。只核对当前 UUID 的调度证据。
     * @param events 事件序列，各项依次为代次、事件、阶段、起点、数量、已确认位置和采样值。
     * @param decode 是否在至少两个采样步后注入故障。
     * @param tokens 流式交付的完整或中断前缀。
     * @param length 本次原始输入长度。
     */"""
    require(events and events[0][:4] == (1, "submit", "prefill", 0), "missing first submission")
    first = [e for e in events if e[0] == 1]
    second = events[len(first):]
    require(first + second == events and all(e[0] == 2 for e in second), "wrong execution generation")
    samples = [e[6] for e in events if e[1] == "sample"]
    require(samples == tokens, "lost, reordered or repeated tokens")
    if decode:
        require(not second and len(samples) >= 2 and any(e[1:3] == ("sample", "decode") for e in first),
                "no interrupted decode or unexpected replay")
        return
    require(any(e[1:3] == ("forward", "prefill") and 0 < e[5] < length for e in first) and
            not any(e[1] == "sample" or e[2] != "prefill" or e[5] >= length for e in first),
            "fault outside chunked Prefill")
    require(second and second[0][:4] == (2, "submit", "prefill", 0), "stale prefix during recovery")
    position = 0
    for _, event, phase, start, count, end, _ in second:
        if event == "forward" and phase == "prefill":
            require(start == position and count > 0 and end == position + count, "missing recompute interval")
            position = end
    require(position == length and samples, "incomplete prompt reconstruction")


def exercise(config, tp, decode, row, fixture_root=None):
    """/** 在正式入口完成对照后，仅对本次专用协调器的直接子进程注入一次退出。 */"""
    length = 129 if decode else 1025
    if row["case"] in LONG_PREFILL:
        # 留出第二块供在途注入。实际故障点由首代前向完成记录判定。
        length = 2 * FAULT_POSITION
    prompt = dict(token_ids=[1 + i % 12 for i in range(length)],
                  max_new_tokens=16 if decode else 4, seed=0, temperature=0, top_k=0, top_p=1,
                  eos_token_ids=[], trace_top5=True)
    with make_normal_llm_model(config) as model:
        session = model.session
        before = row["before"] = session.ready
        require(before["backend"] == f"qwen35_process_tp{tp}_eager" and
                [w["device"] for w in before["workers"]] == list(range(tp)), "wrong device path")
        session.load_observer = lambda state: None

        def generate(label):
            stream = row[label + "_stream"] = []
            data = row[label] = model.generate(prompt, on_token=stream.append)
            require(data["token_ids"] == stream, "stream differs from full response")
            data["text"] = model.hf_tokenizer.decode(data["token_ids"], skip_special_tokens=False)

        generate("reference")
        tokens = row["stream"] = []

        def inject():
            require(not session.worker_recovering and not session.coordinator_fault(), "unhealthy before injection")
            row["victim"] = stop_test_worker(session)
            if fixture_root:
                (fixture_root / "resume").touch()

        def observe_load(state):
            if not decode and "victim" not in row:
                require(not tokens and state["kv_cache_usage"] > 0, "missing active Prefill")
                inject()

        def observe_token(token):
            tokens.append(token)
            if decode and len(tokens) == 2:
                inject()

        session.load_observer = observe_load
        try:
            data = row["target"] = model.generate(prompt, on_token=observe_token)
            require(not decode and data["token_ids"] == tokens, "partial output returned as success")
            data["text"] = model.hf_tokenizer.decode(tokens, skip_special_tokens=False)
        except GenerationInterrupted as error:
            data = row["target"] = error.report
            require(decode and "token_ids" not in data and 2 <= len(tokens) < prompt["max_new_tokens"] and
                    tokens == [s["token_id"] for s in data["steps"]] and
                    data["worker_recovery"] == dict(kind="interrupted", generation="1", worker_epoch=1),
                    "wrong interrupted prefix")
        require(row.get("victim") == before["workers"][-1] and model.state == "ready", "missed worker fault")
        row["after"] = session.ready
        session.load_observer = lambda state: None
        generate("resumed")
        row["events"] = [json.loads(line) for line in (session.output / "worker-events.jsonl").read_text().splitlines()]
        if fixture_root is None:
            progress = row["progress"] = []
            for line in (session.output / "native.stderr.log").read_text(errors="replace").splitlines():
                if not line.startswith(f'{TAG} {data["uuid"]} '):
                    continue
                _, _, gen, event, phase, start, count, _, _, position, _, token = line.split()
                progress.append((int(gen), event, phase, int(start), int(count), int(position), int(token)))
            check_trace(progress, decode, tokens, len(prompt["token_ids"]))
            if row["case"] in LONG_PREFILL:
                completed = [e[3:6] for e in progress if e[:3] == (1, "forward", "prefill")]
                require(completed == [(0, FAULT_POSITION, FAULT_POSITION)],
                        f"wrong confirmed Prefill range before failure: {completed}")
    row["forced_stops"] = verify_stops(session.output, before["workers"], row["victim"])
    row["shutdown"] = session.shutdown
    require(session.process_group_reaped and session.shutdown["shutdown_complete"] and
            session.shutdown["workers"] == row["after"]["workers"], "new group not cleanly stopped")


def audit(directory, row):
    """/** 把完整输出和无故障对照逐请求比较。中断片段只验证交付，不能参与完整生成验收。 */"""
    decode = row["case"].startswith("decode")
    old, new = row["before"], row["after"]
    require(old["coordinator_pid"] == new["coordinator_pid"] and new["worker_epoch"] == 1 and
            new["initial_workers"] == old["workers"] and
            {w["pid"] for w in old["workers"]}.isdisjoint(w["pid"] for w in new["workers"]), "wrong group")
    expected = ["worker_group_unavailable", "worker_group_ready"] + (["request_recovery"] if decode else [])
    require([e["event"] for e in row["events"]] == expected, "wrong recovery order")
    if decode:
        require(row["events"][-1]["uuid"] == row["target"]["uuid"], "wrong interruption identity")
    require(row["reference"]["workers"] == old["workers"] and
            row["target"]["request"] == row["reference"]["request"] == row["resumed"]["request"],
            "request changed between generations")
    require(len({row[k]["uuid"] for k in ("reference", "target", "resumed")}) == 3 and
            row["reference"]["id"] < row["target"]["id"] < row["resumed"]["id"] and
            all(row[k]["workers"] == new["workers"] for k in ("target", "resumed")), "bad delivery identity")
    comparisons = row["comparisons"] = {}
    for label in (("resumed",) if decode else ("target", "resumed")):
        comparisons[label] = compare_generation_top5(row[label], row["reference"])
    require(all(c["status"] == "PASS" for c in comparisons.values()), "generated output divergence")


def synthetic(name, row):
    """/** 单独构造小规模调度事件验证判定器，合成轨迹不写入原生日志。 */"""
    decode = name in ("interruption", "replay")
    events = [(1, "submit", "prefill", 0, 1, 0, -1), (1, "forward", "prefill", 0, 1, 1, -1)]
    if decode or name == "late":
        events += [(1, "sample", "prefill", 1, 1, 2, 3), (1, "sample", "decode", 2, 1, 3, 4)]
    if not decode or name == "replay":
        events += [(3 if name == "wrong_generation" else 2, "submit", "prefill", int(name == "skip_begin"), 2, 0, -1),
                   (2, "forward", "prefill", 0, 2, 2, -1), (2, "sample", "prefill", 0, 2, 2, 3)]
    if name == "no_chunk":
        del events[1]
    row["synthetic"] = events
    try:
        check_trace(events, decode, [e[6] for e in events if e[1] == "sample"], 2)
    except AssertionError as error:
        if name in ("restart", "interruption"):
            raise
        row["rejected"] = str(error)
        return
    require(name in ("restart", "interruption"), "malformed trace accepted")


def invalid_stops(directory, name, row):
    """/** 只注入一处非法退出证据，必须按指定原因拒绝。合成 PID 不参与实际进程操作。 */"""
    members = [dict(pid=i + 100, rank=i, device=i) for i in (0, 1)]
    events = [dict(w, session="123", reaped=True, timed_out=False, signal=9) for w in members]
    first = events[0]
    if name == "stop_session":
        first["session"] = "124"
    elif name == "stop_pid":
        first["pid"] = 200
    elif name == "stop_extra":
        events.append(dict(first, pid=200))
    elif name == "stop_duplicate":
        events.append(first)
    elif name == "stop_rank":
        first["rank"] = 1
    elif name == "stop_wait":
        first["exit_code"] = 0
    elif name == "stop_unreaped":
        first["reaped"] = False
    elif name == "stop_timeout":
        first["timed_out"] = True
    elif name == "stop_victim":
        events[1]["signal"] = 15
    elif name == "stop_signal_only":
        first.pop("signal")
        first["signal_errno"] = 0
    elif name == "stop_bool":
        first["signal_errno"] = False
    (directory / "native.stderr.log").write_text("".join("WEAVEINFER_WORKER_STOP " + json.dumps(e) + "\n"
                                                        for e in events))
    row["synthetic_stops"] = events
    try:
        verify_stops(directory, members, None if name == "stop_healthy" else members[-1])
    except AssertionError as error:
        row["rejected"] = str(error)
        require(str(error) == STOPS[name], "unexpected rejection")
        return
    raise AssertionError("accepted unconfirmed stop")


def terminal_handoff(directory, name, row):
    """/**
     * 首步固定输出 3。对同一结束条件分别发送中断和收尾回执，验证常驻会话的复用边界。
     * @param directory 本次后台运行目录。
     * @param name 交接类型与停止条件，silent 为仍能继续生成的非流式对照。
     * @param row 保存交付片段及最终回执或隔离原因。
     */"""
    root = directory / ("resident_load_dp_wr_terminal_" + name)
    root.mkdir()
    (root / "trigger").touch()
    (root / "resume").touch()
    kind, reason = name.split("_")
    prompt = request()
    if reason != "length":
        prompt["max_new_tokens"] = 2
    if reason in ("eos", "stop"):
        prompt[reason + "_token_ids"] = [3]
    stream = reason in ("length", "eos")
    tokens = row["tokens"] = []
    loads = row["loads"] = []

    with environment():
        config = factory(root, 2, "--worker-restart-limit", "1", "--worker-restart-interval-ms", "0")
        with make_normal_llm_model(config) as model:
            model.session.load_observer = loads.append
            try:
                result = row["result"] = model.generate(prompt, on_token=tokens.append if stream else None)
                require(kind == "cleanup" and result["finish_reason"] == reason and result["token_ids"] == [3],
                        "lost confirmed finish reason")
            except GenerationInterrupted as error:
                row["result"] = error.report
                require(reason == "silent" and error.report["steps"] == [{"token_id": 3}],
                        "completed request accepted as interrupted")
            except RuntimeError as error:
                require(kind == "interrupt" and reason != "silent" and model.state == "failed" and
                        "invalid interrupted generation progress" in str(error), f"unexpected rejection: {error}")
                row["rejected"] = str(error)

            require(tokens == ([3] if stream else []) and len(loads) == 2, "wrong output before handoff")
            if "rejected" not in row:
                require(model.state == "ready" and model.generate(request())["token_ids"] == [3],
                        "valid handoff broke the next request")
        require(model.session.process_group_reaped, "worker group not reaped")


def stale_prefill(directory, row):
    """/** 同一次非流式提交跨组重算后，只改变结果中的 Worker 身份，旧组终帧不得交付。 */"""
    root = directory / "resident_load_dp_wr_retry_stale"
    root.mkdir()
    (root / "trigger").touch()
    (root / "resume").touch()
    with environment():
        config = factory(root, 2, "--worker-restart-limit", "1", "--worker-restart-interval-ms", "0")
        with make_normal_llm_model(config) as model:
            session = model.session
            row["before"] = session.ready
            row["loads"] = []
            session.load_observer = row["loads"].append
            try:
                model.generate(request())
            except RuntimeError as error:
                row["after"] = session.ready
                row["rejected"] = str(error)
                require(session.ready["worker_epoch"] == 1 and row["before"]["workers"] != session.ready["workers"]
                        and "wrong worker generation in response" in str(error) and model.state == "failed",
                        f"unexpected recovery failure: {error}")
            else:
                raise AssertionError("delivered stale result for recomputed request")
        require(session.process_group_reaped, "stale group not reaped")


def fixture(directory, name, row):
    """/** 模拟服务路径使用独立的子进程和模型工厂，不加载模型或运行设备检查。 */"""
    if name == "retry_stale":
        return stale_prefill(directory, row)
    if name in TERMINAL:
        return terminal_handoff(directory, name, row)
    if name in STOPS:
        return invalid_stops(directory, name, row)
    if name in TRACE:
        return synthetic(name, row)
    root = directory / ("resident_load_dp_wr_flight_" + name + "_probe")
    root.mkdir()
    tp = int(name[-1])
    with environment():
        config = factory(root, tp, "--worker-restart-limit", "1", "--worker-restart-interval-ms", "0")
        exercise(config, tp, name.startswith("decode"), row, root)
    audit(directory, row)


def probe(args, directory, row, *, peer=False):
    """/** 显式设备模式使用已有构建产物。只启用进度诊断，不改变前向和恢复逻辑。 */"""
    tp = int(row["case"][-1])
    build = args.build.resolve()
    budget, chunk = (FAULT_POSITION, FAULT_POSITION) if row["case"] in LONG_PREFILL else (128, 32)
    config = make_normal_parser("process").parse_args([
        str(args.model.resolve()), "--tp-backend", "process", "--tp", str(tp),
        "--tp-output", str(directory / "logs"), "--tp-binary", str(build / "weaveinfer_tp_generate"),
        "--tp-worker", str(build / "weaveinfer_tp_worker"), "--tp-timeout", "600",
        "--max_batch", "2", "--max_batched_tokens", str(budget), "--chunked_prefill_size", str(chunk),
        "--prefix-cache", "false", "--worker-restart-limit", "1", "--worker-restart-interval-ms", "1000"])
    config.command = "serve"
    row["backend"] = f"process/TP{tp}/eager"
    with patch.dict(os.environ, USE_TORCH="0", WEAVEINFER_SKIP_WARMUP="0", WEAVEINFER_PREFIX_CACHE="0",
                    WEAVEINFER_CUDA_GRAPH="0", WEAVEINFER_QWEN35_ENABLE_MTP="0", WEAVEINFER_GENERATION_PROGRESS_TRACE="1"):
        os.environ.pop("WEAVEINFER_EXECUTOR_SAMPLE_TRACE_DIR", None)
        exercise(config, tp, row["case"].startswith("decode"), row)
    return ()


if __name__ == "__main__":
    raise SystemExit(run_suite("分块输入与解码中的工作组恢复", (*DEVICE, *TRACE, *STOPS, *TERMINAL, "retry_stale"), (),
                               (*DEVICE, *LONG_PREFILL), fixture, audit,
                               probe=probe, device_backend="process/TP1、TP2"))

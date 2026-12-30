#!/usr/bin/env python3
"""验证进程模型工厂和普通副本的组级事件。设备模式只对本脚本自建的空闲组注入故障。"""

import json
import os
from pathlib import Path
import signal
import time
from unittest.mock import patch

from generation_alignment import compare_generation_top5

from run_http_admission import require
from run_qwen35_batch import run_suite
from run_process_tp import run_case
from run_qwen35_dp import check_pool, environment, request
from run_resident_load import factory
from weaveinfer.process_dp import ReplicaUnavailable
from weaveinfer.qwen3_process_session import GenerationInterrupted
from weaveinfer.worker_recovery import INTERRUPTED, WorkerUnavailable
from weaveinfer.util import make_normal_llm_model, make_normal_parser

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
MIDFLIGHT = ("retry", "cleanup", "interrupt", "bad_epoch", "bad_generation", "bad_output")
CASES = (*INVALID, *BROKEN, *MIDFLIGHT, "probe_tp1", "probe_tp2", "probe_dp2", "slow", "skip", "tp1", "tp2", "dp", "all", "old_result", "close")


def wait(predicate, detail, timeout=6):
    """/** 有界等待模拟进程发出指定事件，超时保留对应阶段。 */"""
    deadline = time.monotonic() + timeout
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
    if dp:
        # 直接在通知时读取提交状态，避免监督线程较晚运行或健康查询补刷使竞态被掩盖。
        changes = row["notifications"] = [[] for _ in sessions]
        for rank, session in enumerate(sessions):
            def observe(rank=rank, session=session, wake=session.worker_observer):
                changes[rank].append((session.ready["worker_epoch"], session.generation_suspended))
                wake()

            session.worker_observer = observe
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
                     not s.generation_suspended for i, s in enumerate(sessions)), "replacement ready")
    after = row["after"] = [s.ready for s in sessions]
    if dp:
        changed = 1 if name == "dp" else len(sessions)
        wait(lambda: all(len(events) >= 2 for events in changes[:changed]), "missing recovery notification")
        require(changes == [[(0, True), (epoch, False)]] * changed + [[]] * (len(sessions) - changed),
                "worker notification precedes admission state change")
        # 不触发模型状态查询或生成。监督线程只能依靠原有唤醒主动更新已发布的身份。
        wait(lambda: [r["ready"] for r in model.ready["replicas"]] == after, "stale idle replica identity")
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


def midflight(model, root, name, row):
    """/** 在正式读者和调用者间验证流式片段、负载序号和恢复后的请求可用性。 */"""
    session = model.session
    loads = row["loads"] = []
    session.load_observer = loads.append
    tokens = row["tokens"] = []
    (root / "trigger").touch()
    (root / "resume").touch()
    job = request()
    if name not in ("retry", "cleanup"):
        job["max_new_tokens"] = 2
    bad = dict(bad_epoch="invalid worker recovery outcome",
               bad_generation="invalid interrupted resource generation", bad_output="invalid interrupted generation progress")
    try:
        result = row["result"] = model.generate(job, on_token=tokens.append)
        require(name in ("retry", "cleanup") and result["token_ids"] == [3] and result["finish_reason"] == "length",
                "unexpected completed result")
    except GenerationInterrupted as error:
        row["result"] = error.report
        require(name == "interrupt" and "token_ids" not in error.report, "invalid interruption")
    except RuntimeError as error:
        if name not in bad or bad[name] not in str(error) or model.state != "failed":
            raise
        row["rejected"] = str(error)
        return
    require(len(loads) == (3 if name == "retry" else 2) and tokens == [3], "lost or duplicated output")
    require(model.state == "ready" and session.ready["worker_epoch"] == 1, "failed restored connection")
    history = [json.loads(line) for line in (session.output / "worker-events.jsonl").read_text().splitlines()]
    details = [e for e in history if e["event"] == "request_recovery"]
    if name == "retry":
        require(not details, "replayed request reported interruption")
    else:
        require(len(details) == 1 and details[0]["uuid"] == row["result"]["uuid"] and
                details[0]["finish_reason"] == row["result"]["finish_reason"], "lost recovery record")
    require(model.generate(request())["token_ids"] == [3], "next generation failed")


def fixture(directory, name, row):
    """/** 逐例建立独立的模拟协调端，核实参数拒绝或新组的首次正式生成。 */"""
    if name.startswith("probe_"):
        root = directory / "resident_load_dp_wr_probe"
        root.mkdir()
        tp, dp = {"probe_tp1": (1, 1), "probe_tp2": (2, 1), "probe_dp2": (1, 2)}[name]
        with environment():
            config = factory(root, tp, "--dp", str(dp), "--worker-restart-limit", "1",
                             "--worker-restart-interval-ms", "0")
            exercise(config, tp, dp, row, fixture_root=root)
        audit(directory, row)
        return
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
            if name in MIDFLIGHT:
                midflight(model, root, name, row)
            else:
                check_recovery(model, root, name, row)
        sessions = [r.session for r in model.replicas] if name in ("dp", "all") else [model.session]
        require(all(s.process_group_reaped for s in sessions), "worker group not reaped")


HOST = {"handoff_prefill": ([1, 2, 3], "length", "length", 1),
        "handoff_begin": ([1, 2, 3], "length", "length", 1),
        "handoff_priority": ([1, 3, 2], "length", "length", 1),
        "handoff_cancel": ([2, 3], "cancelled", "length", 0),
        "handoff_timeout": ([1, 3], "length", "timeout", 1),
        "handoff_decode": ([2, 3], "error", "length", 1),
        "handoff_unknown": ([2, 3], "error", "length", 0),
        "handoff_cleanup": ([2, 3], "length", "length", 1)}
EVIDENCE = {"handoff_input": (4096, 0), "handoff_result": (8192, 1)}
DEVICE = ("restart_tp1", "restart_tp2", "route_dp2")


def stop_test_worker(session):
    """/**
     * 仅对本用例刚启动的协调进程的直接子进程注入退出。先固定 pidfd，再复核父进程和进程组。
     * @param session 故障前已完成一次生成的独立会话。
     * @return 记录故障卡身份。平台不支持 pidfd 或无法确认归属时直接失败，不按裸 PID 发信号。
     */"""
    owner = session._process
    worker = session.ready["workers"][-1]
    pid = worker["pid"]
    handle = os.pidfd_open(pid)
    try:
        status = Path(f"/proc/{pid}/status").read_text()
        parent = next(int(line.split()[1]) for line in status.splitlines() if line.startswith("PPid:"))
        require(owner.poll() is None and owner.pid == parent == os.getpgid(pid) == session.ready["coordinator_pid"]
                and os.getpgid(os.getpid()) != parent and pid != parent, "not a dedicated test worker")
        signal.pidfd_send_signal(handle, signal.SIGKILL)
    finally:
        os.close(handle)
    return worker


def verify_stops(output, old, victim=None, *, expect_timeout=False):
    """/**
     * 按受测旧组 PID 定位故障会话，区分启动阶段可能已结束的试探组。
     * @param output 已停止的本次独立协调器的日志目录。
     * @param old 注入故障前已核验的成员表，健康副本不能有本组强制回收记录。
     * @param victim 受测目标。空值表示不应受故障影响。
     * @param expect_timeout 仅回收期限专项要求超时证据。退出状态缺失时还须由上层确认最终清理。
     * @return 与本次受测组匹配的完整逐卡记录，信号已发送不能替代实际退出证据。
     */"""
    tag = "WEAVEINFER_WORKER_STOP "
    events = [json.loads(line[len(tag):]) for line in
              (output / "native.stderr.log").read_text(errors="replace").splitlines() if line.startswith(tag)]
    group = {item["pid"] for item in old}
    matched = [event for event in events if event["pid"] in group]
    if victim is None:
        require(not matched, "unrelated replica stopped")
        return []

    require(len(matched) == len(old) and len(group) == len(old), "incomplete termination evidence")
    key = matched[0]["session"]
    require(type(key) is str and key.isascii() and key.isdecimal() and 0 < int(key) < 2 ** 64 and
            matched == [event for event in events if event["session"] == key], "mixed worker sessions")
    require(any(item["timed_out"] is True for item in matched) == expect_timeout, "unconfirmed child cleanup")
    for event, member in zip(matched, old, strict=True):
        require(all(type(event[k]) is int and event[k] == member[k] for k in ("pid", "device", "rank")),
                "wrong stopped member")
        require(type(event["timed_out"]) is bool and type(event["reaped"]) is bool, "invalid stop flags")
        require("signal_errno" not in event or
                (type(event["signal_errno"]) is int and event["signal_errno"] >= 0), "bad signal evidence")
        if not event["reaped"]:
            require(expect_timeout and event["timed_out"] and "signal" not in event and "exit_code" not in event,
                    "unconfirmed child cleanup")
            continue
        require(("exit_code" in event) != ("signal" in event), "missing or contradictory wait evidence")
        if "signal" in event:
            require(type(event["signal"]) is int and 0 < event["signal"] < signal.NSIG, "bad exit signal")
        else:
            require(type(event["exit_code"]) is int and 0 <= event["exit_code"] <= 255, "bad exit code")
        if member == victim:
            require(event.get("signal") == signal.SIGKILL, "incorrect injected exit")
    require(victim in old, "victim was not a member")
    return matched


def exercise(config, tp, dp, row, *, fixture_root=None):
    """/**
     * 通过正式模型入口执行故障前后相同输入。独立副本必须在故障组恢复前接单。
     * @param config 本用例专用的模型工厂参数，显式允许一次整组重建。
     * @param tp 每个副本的物理卡数，普通 TP 与专家组都使末卡退出。
     * @param dp 独立副本数，DP2 额外验证健康组及恢复后再次路由。
     * @param row 逐步保存进程身份、原始生成结果及退出记录。
     * @param fixture_root 模拟协调器的控制目录，设备路径为空。
     */"""
    prompt = dict(token_ids=[1 + i % 12 for i in range(129)], max_new_tokens=1 if fixture_root else 8,
                  seed=0, temperature=0, top_k=0, top_p=1, eos_token_ids=[], trace_top5=True)
    with make_normal_llm_model(config) as model:
        sessions = [r.session for r in model.replicas] if dp > 1 else [model.session]
        target = sessions[0]
        if dp > 1:
            check_pool(model, dp, tp, "load", row)
        else:
            target.load_observer = lambda state: None
        before = row["before"] = [s.ready for s in sessions]
        expert = getattr(config, "ep", 1) > 1
        expected = f"qwen35_moe_process_ep{tp}_eager" if expert else f"qwen35_process_tp{tp}_eager"
        require(target.ready["backend"] == expected and
                [w["device"] for w in target.ready["workers"]] == list(range(tp)), "wrong device path")
        if expert:
            require(dp == 1 and config.ep == tp == target.ready["ep"] == target.ready["attention_dp"],
                    "wrong expert topology")

        def generate(label, rank):
            tokens = row[label + "_stream"] = []
            data = row[label] = model.generate(prompt, on_token=tokens.append)
            require(data.get("dp_rank", 0) == rank and data["workers"] == sessions[rank].ready["workers"] and
                    data["token_ids"] == tokens and len(tokens) == prompt["max_new_tokens"], "wrong route or stream")
            data["text"] = model.hf_tokenizer.decode(tokens, skip_special_tokens=False)

        generate("reference", 0)
        require(model.state == "ready" and not target.coordinator_fault() and not target.worker_recovering,
                "lost target before injection")
        row["victim"] = stop_test_worker(target)
        wait(lambda: target.worker_recovering or target.coordinator_fault(), "isolation", 30)
        require(target.worker_recovering and not target.coordinator_fault(), "coordinator lost")
        if dp > 1:
            require(model.state == "ready" and model.replica_faults()[0]["scope"] == "workers", "bad isolation")
            generate("independent", 1)
            require(target.worker_recovering, "no evidence of independent service during recovery")
        else:
            require(model.state == "recovering", "faulty group still in service")
            try:
                model.generate(prompt)
            except WorkerUnavailable as error:
                row["unavailable"] = str(error)
            else:
                raise AssertionError("faulty group accepted a request")

        if fixture_root:
            (fixture_root / "resume").touch()
        wait(lambda: not target.generation_suspended or target.coordinator_fault(), "reload", 600 if not fixture_root else 6)
        require(model.state == "ready" and not target.coordinator_fault(), "recovery failed")
        require(json.loads((target.output / "ready.json").read_text()) == before[0], "overwritten startup evidence")
        after = row["after"] = [s.ready for s in sessions]
        if dp > 1:
            check_pool(model, dp, tp, "load", row)
            require(not model.replica_faults() and before[1:] == after[1:], "unrelated group changed")
        generate("resumed", 0)
        row["events"] = [json.loads(line) for line in (target.output / "worker-events.jsonl").read_text().splitlines()]

    row["forced_stops"] = [verify_stops(s.output, before[i]["workers"], row["victim"] if not i else None)
                           for i, s in enumerate(sessions)]
    if not fixture_root:
        # 将旧组退出与设备检查按故障会话关联，排除预热降档期间的其他组。
        tag = "WEAVEINFER_REBUILD_DEVICES "
        expected = row["forced_stops"][0][0]["session"]
        checks = row["device_checks"] = [line[len(tag):].split() for line in
                                           (target.output / "native.stderr.log").read_text(errors="replace").splitlines()
                                           if line.startswith(tag)]
        require([entry for entry in checks if entry and entry[0] == expected] == [[expected, str(tp)]],
                "missing or incomplete pre-rebuild CUDA device checks")
    row["shutdown"] = [s.shutdown for s in sessions]
    require(all(r["shutdown_complete"] and r["workers"] == s.ready["workers"]
                for s, r in zip(sessions, row["shutdown"], strict=True)), "missing shutdown evidence")
    row["reaped"] = [s.process_group_reaped for s in sessions]
    require(all(row["reaped"]), "test process group not reaped")


def audit(directory, row):
    """/** 检查全组替换、事件顺序和原会话内再次生成。三个生成等级之外的协议错误独立判失败。 */"""
    old, new = row["before"][0], row["after"][0]
    require(old["coordinator_pid"] == new["coordinator_pid"] and new["worker_epoch"] == 1 and
            new["initial_workers"] == old["workers"] and
            {w["pid"] for w in old["workers"]}.isdisjoint(w["pid"] for w in new["workers"]), "partial replacement")
    require([e["event"] for e in row["events"]] == ["worker_group_unavailable", "worker_group_ready"] and
            row["events"][-1]["workers"] == new["workers"], "missing recovery evidence")
    require(row["reference"]["uuid"] != row["resumed"]["uuid"] and
            row["reference"]["id"] < row["resumed"]["id"], "request identity reused")
    row["comparisons"] = {}
    for label in ("independent", "resumed"):
        if label in row:
            outcome = compare_generation_top5(row[label], row["reference"])
            row["comparisons"][label] = outcome
    require(all(c["status"] == "PASS" for c in row["comparisons"].values()), "changed generated output")


def probe(args, directory, row, *, peer=False):
    """/** 主机模式核实 C++ 调度证据。仅在显式设备模式启动独立的正式协调器和 Worker。 */"""
    name = row["case"]
    if name in HOST or name in EVIDENCE:
        binary = args.build.resolve() / "weaveinfer_tp_check"
        data = row["result"] = run_case(name, [str(binary), "--control-only", "--case", name], directory, 20)
        require(data.get("case") == name and data.get("status") == "PASS" and
                data.get("backend") == "process/control-only", "wrong handoff test or backend")
        if name in EVIDENCE:
            require(data.get("computed") == 4096 and data.get("intact") is True and
                    data.get("restart_allowed") is False and data.get("interruption") == INTERRUPTED and
                    (data["retained_input"], data["local_output"]) == EVIDENCE[name], "unsafe Prefill recovery")
            return ()
        require(data.get("deliveries") == 3 and
                (data["order"], data["first_reason"], data["second_reason"], data["first_output_count"]) == HOST[name],
                "unexpected scheduler handoff")
        return ()
    tp = 2 if row["case"] == "restart_tp2" else 1
    dp = 2 if row["case"] == "route_dp2" else 1
    build = args.build.resolve()
    config = make_normal_parser("process").parse_args([
        str(args.model.resolve()), "--tp-backend", "process", "--dp", str(dp), "--tp", str(tp),
        "--tp-output", str(directory / "logs"), "--tp-binary", str(build / "weaveinfer_tp_generate"),
        "--tp-worker", str(build / "weaveinfer_tp_worker"), "--tp-timeout", "600",
        "--max_batch", "2", "--max_batched_tokens", "128", "--chunked_prefill_size", "64",
        "--prefix-cache", "false", "--worker-restart-limit", "1",
        "--worker-restart-interval-ms", "15000" if dp == 2 else "2000"])
    config.command = "serve"
    row["backend"] = f"process/DP{dp}/TP{tp}/eager"
    with patch.dict(os.environ, USE_TORCH="0", WEAVEINFER_SKIP_WARMUP="0",
                    WEAVEINFER_PREFIX_CACHE="0", WEAVEINFER_CUDA_GRAPH="0", WEAVEINFER_QWEN35_ENABLE_MTP="0"):
        os.environ.pop("WEAVEINFER_EXECUTOR_SAMPLE_TRACE_DIR", None)
        exercise(config, tp, dp, row)
    return ()


if __name__ == "__main__":
    raise SystemExit(run_suite("服务入口接收 Worker 组故障与重建", CASES, (*HOST, *EVIDENCE), DEVICE, fixture, audit,
                               probe=probe, device_backend="process/TP1、TP2、DP2"))

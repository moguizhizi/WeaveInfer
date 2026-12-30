#!/usr/bin/env python3
"""在独立测试组内缩短真实回收期限或限制设备探针可见性，检查进程后端拒绝复用原卡。"""

from contextlib import contextmanager, nullcontext
import json
import os
from pathlib import Path
import shlex
from unittest.mock import patch

from run_expert_coordinator import stop_coordinator
from run_http_admission import require
from run_qwen35_batch import run_suite
from run_worker_recovery import stop_test_worker, verify_stops, wait
from weaveinfer import tp_process_utils
from weaveinfer.util import make_normal_llm_model, make_normal_parser


def guarded_worker(directory, worker, short):
    """/**
     * 原样执行正式 Worker，仅在重建探针检查第 0 张卡时隐藏设备。保持 PID、控制 FD 和父子关系。
     * @param directory 本次用例独占的临时目录。
     * @param worker 已编译的真实 Worker，启动和 CUDA 检查均由它完成。
     * @param short 回收期限测试不更改任何探针的设备可见性。
     * @return 供正式服务使用的启动路径。每次执行单独记录，便于确认没有启动替代组。
     */"""
    path = directory / "launch"
    path.write_text("""#!/bin/bash
set -eu
device=-1
kind=worker
for ((i=1; i<=$#; i++)); do
    if [[ ${!i} == --device ]]; then j=$((i+1)); device=${!j}; fi
    if [[ ${!i} == --check-device-low ]]; then kind=check; fi
done
if [[ $kind == check && $device == 0 && """ + ("0" if short else "1") + """ == 1 ]]; then
    kind=restricted
    export CUDA_VISIBLE_DEVICES=""
    exec 2>"$0.stderr"
fi
printf '%s %s %s %s\\n' "$kind" "$device" "$$" "$PPID" >>"$0.events"
exec """ + shlex.quote(str(worker)) + ' "$@"\n')
    path.chmod(0o700)
    return path


@contextmanager
def checked_model(config, coordinator, short, row):
    """/**
     * 仅为当前试验组设置 1 毫秒的真实回收期限。服务仍执行原有的信号、退出检查及重建决定。
     * @param config 本例独立服务配置。
     * @param coordinator 选择 Python 对协调器组的监督，或 C++ 对 Worker 的监督。
     * @param short 关闭时使用正常期限，测试旧组回收后的设备检查失败。
     * @param row 记录超时、故障关停及测试进程最终接管的退出状态。
     */"""
    if not (coordinator and short):
        deadline = patch.dict(os.environ, WEAVEINFER_TEST_SHORT_WORKER_REAP="1") if short else nullcontext()
        with deadline, make_normal_llm_model(config) as model:
            yield model
        return

    cleanup = tp_process_utils.cleanup_process_group
    model = make_normal_llm_model(config)
    session = model.replicas[0].session
    owner = session._process
    workers = {w["pid"] for w in session.ready["workers"]}

    def bounded(process, timeout=5):
        if process is not owner:
            return cleanup(process, timeout)
        try:
            return cleanup(process, timeout=0.001)
        except tp_process_utils.GroupCleanupTimeout:
            row["pending_at_timeout"] = sorted(pid for pid in workers if Path(f"/proc/{pid}").exists())
            raise

    try:
        with patch.object(tp_process_utils, "cleanup_process_group", bounded):
            try:
                yield model
            finally:
                try:
                    model.close()
                except RuntimeError as error:
                    row["shutdown_error"] = str(error)
                    require(str(error).startswith("DP cleanup failed:") and "cleanup timed out" in str(error)
                            and "could not confirm coordinator group cleanup" in str(error), "wrong shutdown failure")
                else:
                    raise AssertionError("unconfirmed cleanup reported as clean shutdown")
    finally:
        # 测试兜底只回收本组迟到后代。若仍能收取任一退出状态，则服务未收干净，必须判失败。
        if "pending_at_timeout" in row:
            require(owner.returncode is not None, "group leader was not collected")
            exits = row["late_exits"] = {}

            def finished():
                while True:
                    try:
                        pid, status = os.waitpid(-owner.pid, os.WNOHANG)
                    except ChildProcessError:
                        return True
                    if not pid:
                        return False
                    exits[str(pid)] = os.waitstatus_to_exitcode(status)

            wait(finished, "test descendants not collected", 15)
    require(row["pending_at_timeout"] and not row["late_exits"] and "late reap failed" not in row["shutdown_error"],
            "service did not collect late worker exits")


def probe(args, directory, row, *, peer=False):
    """/**
     * 先生成真实结果，核实归属后仅中断该用例的 Worker 或协调器，检查旧组回收与拒绝替换。
     * @param args 正式模型及已编译的进程后端目录。
     * @param directory 单个用例的证据目录。
     * @param row 保存加载映射、生成结果、退出证明与服务反馈。
     * @param peer 本专项不向其他副本发送请求。
     * @return 原会话及故障前启动记录，交由审计核实进程身份。
     */"""
    coordinator = row["case"].startswith("coordinator_")
    short = row["case"].endswith("_timeout")
    tp = 4 if coordinator else 2
    build = args.build.resolve()
    launch = guarded_worker(directory, build / "weaveinfer_tp_worker", short)
    options = row["options"] = [
        str(args.model.resolve()), "--tp-backend", "process", "--tp", str(tp), "--dp", "1",
        "--tp-output", str(directory / "logs"), "--tp-binary", str(build / "weaveinfer_tp_generate"),
        "--tp-worker", str(launch), "--tp-timeout", "180", "--max_batch", "2",
        "--max_batched_tokens", "128", "--chunked_prefill_size", "64", "--prefix-cache", "false"]
    options.extend(["--dp-restart-limit", "1", "--dp-restart-interval-ms", "0"] if coordinator else
                   ["--worker-restart-limit", "1", "--worker-restart-interval-ms", "200"])
    config = make_normal_parser("process").parse_args(options)
    config.command = "serve"
    row["backend"] = f"process/TP{tp}/eager"

    row["short_reap_ms"] = 1 if short else None
    with checked_model(config, coordinator, short, row) as model:
        session = model.replicas[0].session if coordinator else model.session
        before = row["before"] = session.ready
        require(before["backend"] == f"qwen35_process_tp{tp}_eager" and
                [w["device"] for w in before["workers"]] == list(range(tp)), "unexpected group")
        payload = dict(token_ids=[1 + i % 12 for i in range(129)], max_new_tokens=8, seed=0,
                       temperature=0, top_k=0, top_p=1, eos_token_ids=[])
        streamed = row["streamed"] = []
        data = model.generate(payload, on_token=streamed.append)
        require(data["workers"] == before["workers"] and data["token_ids"] == streamed and
                len(streamed) == 8 and data["finish_reason"] == "length", "bad initial generation")
        started = (directory / "launch.events").read_text().splitlines()

        if coordinator:
            stop_coordinator(session)
            errors = model._cleanup_errors if short else model._recovery_errors
            wait(lambda: bool(errors), "missing recovery error", 90)
            wait(lambda: not model.replica_faults()[0]["recovering"], "cleanup not finished", 15)
            fault, = row["faults"] = model.replica_faults()
            row["error"] = errors[0]
            reason = (f"process group {before['coordinator_pid']} cleanup timed out" if short else
                      "rebuild device check failed on logical GPU 0")
            require(fault["reaped"] == (not short) and fault["restart_failed"] == (not short) and
                    fault["cleanup_failed"] == short and fault["attempts"] == 0 and
                    model.replicas[0].session is session and reason in row["error"], "replacement allowed")
        else:
            row["victim"] = stop_test_worker(session)
            wait(lambda: session.coordinator_fault(), "unconfirmed worker replacement", 90)
            # Worker 预热也写标准输出。等协调器真正退出后读取完整记录，保留组长供原会话收尾。
            row["native_exit"] = tp_process_utils.wait_case(session._process, 15)
            require(row["native_exit"] == 1, "unexpected coordinator exit")
            events = row["events"] = [json.loads(line) for line in
                                      (session.output / "worker-events.jsonl").read_text().splitlines()]
            require([e["event"] for e in events] == ["worker_group_unavailable", "worker_group_failed"] and
                    ("worker reap timeout" if short else "device check failed at rank 0") in events[-1]["reason"],
                    "missing terminal rejection")
            if short:
                require(events[-1]["worker_attempts"] == 0, "restart despite worker timeout")
            row["stops"] = verify_stops(session.output, before["workers"], row["victim"], expect_timeout=short)
        require(model.state == "failed", "unsafe group remains available")
    require(session.process_group_reaped == (not (short and coordinator)), "wrong cleanup status")
    return started, coordinator


def audit(directory, started, coordinator, row):
    """/**
     * 分开检查回收超时与设备不可见，核实真正的退出事件和本例的全部进程身份。
     */"""
    records = (directory / "launch.events").read_text().splitlines()
    owner = row["before"]["coordinator_pid"]
    members = row["before"]["workers"]
    row["launches"] = records
    require(records[:len(started)] == started and
            all(f"worker {w['device']} {w['pid']} {owner}" in started for w in members), "initial PID mismatch")
    checks = [line.split() for line in records[len(started):]]
    if row["short_reap_ms"]:
        require(not checks, "new probe or worker despite cleanup timeout")
        require(all(not Path(f"/proc/{pid}").exists() for pid in [owner] + [w["pid"] for w in members]),
                "lingering process after timeout")
        return
    blocked = [entry for entry in checks if entry[:2] == ["restricted", "0"]]
    require(len(blocked) == 1 and all(kind in ("restricted", "check") and
            int(parent) == (os.getpid() if coordinator else owner) for kind, _, _, parent in checks),
            "wrong probe or worker restart")
    error = row["probe_error"] = (directory / "launch.stderr").read_text()
    require("no CUDA-capable device" in error or "invalid device ordinal" in error,
            "missing real CUDA error: " + error)
    pids = [owner] + [w["pid"] for w in members] + [int(entry[2]) for entry in checks]
    require(all(not Path(f"/proc/{pid}").exists() for pid in pids), "old group or device check still alive")


if __name__ == "__main__":
    worlds = {"worker_tp2": 2, "coordinator_tp4": 4, "worker_tp2_timeout": 2, "coordinator_tp4_timeout": 4}
    raise SystemExit(run_suite("回收超时或设备无法核实后禁止启动替代组", (), (), tuple(worlds),
                               None, audit, probe=probe, world=2, device_worlds=worlds,
                               device_backend="process/TP2+TP4/Eager"))

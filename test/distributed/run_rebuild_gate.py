#!/usr/bin/env python3
"""在独立测试进程中限制重建探针的设备可见性，检查真实进程后端拒绝复用原卡。"""

import json
import os
from pathlib import Path
import shlex

from run_expert_coordinator import stop_coordinator
from run_http_admission import require
from run_qwen35_batch import run_suite
from run_worker_recovery import stop_test_worker, verify_stops, wait
from weaveinfer.util import make_normal_llm_model, make_normal_parser


def guarded_worker(directory, worker):
    """/**
     * 原样执行正式 Worker，仅在重建探针检查第 0 张卡时隐藏设备。保持 PID、控制 FD 和父子关系。
     * @param directory 本次用例独占的临时目录。
     * @param worker 已编译的真实 Worker，启动和 CUDA 检查均由它完成。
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
if [[ $kind == check && $device == 0 ]]; then
    kind=restricted
    export CUDA_VISIBLE_DEVICES=""
    exec 2>"$0.stderr"
fi
printf '%s %s %s %s\\n' "$kind" "$device" "$$" "$PPID" >>"$0.events"
exec """ + shlex.quote(str(worker)) + ' "$@"\n')
    path.chmod(0o700)
    return path


def probe(args, directory, row, *, peer=False):
    """/**
     * 先生成真实结果，核实归属后仅中断该用例的 Worker 或协调器，检查旧组回收与拒绝替换。
     * @param args 正式模型及已编译的进程后端目录。
     * @param directory 单个用例的证据目录。
     * @param row 保存加载映射、生成结果、退出证明与服务反馈。
     * @param peer 本专项不向其他副本发送请求。
     * @return 原会话及故障前启动记录，交由审计核实进程身份。
     */"""
    coordinator = row["case"] == "coordinator_tp4"
    tp = 4 if coordinator else 2
    build = args.build.resolve()
    launch = guarded_worker(directory, build / "weaveinfer_tp_worker")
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

    with make_normal_llm_model(config) as model:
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
            wait(lambda: bool(model._recovery_errors), "device probe did not fail", 90)
            wait(lambda: not model.replica_faults()[0]["recovering"], "cleanup not finished", 15)
            fault, = row["faults"] = model.replica_faults()
            row["error"] = model._recovery_errors[0]
            require(fault["reaped"] and fault["restart_failed"] and not fault["cleanup_failed"] and
                    fault["attempts"] == 0 and model.replicas[0].session is session and
                    "rebuild device check failed on logical GPU 0" in row["error"], "replacement allowed")
        else:
            row["victim"] = stop_test_worker(session)
            wait(lambda: session.coordinator_fault(), "unconfirmed worker replacement", 90)
            events = row["events"] = [json.loads(line) for line in
                                      (session.output / "worker-events.jsonl").read_text().splitlines()]
            require([e["event"] for e in events] == ["worker_group_unavailable", "worker_group_failed"] and
                    "device check failed at rank 0" in events[-1]["reason"], "missing terminal rejection")
            row["stops"] = verify_stops(session.output, before["workers"], row["victim"])
        require(model.state == "failed", "unsafe group remains available")
    require(session.process_group_reaped, "old group not reaped")
    return started, coordinator


def audit(directory, started, coordinator, row):
    """/**
     * 以进程记录和 CUDA 实际错误核实拒绝原因，不将设备不可见扩展为物理设备故障或回收超时。
     */"""
    records = (directory / "launch.events").read_text().splitlines()
    owner = row["before"]["coordinator_pid"]
    members = row["before"]["workers"]
    row["launches"] = records
    require(records[:len(started)] == started and
            all(f"worker {w['device']} {w['pid']} {owner}" in started for w in members), "initial PID mismatch")
    checks = [line.split() for line in records[len(started):]]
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
    raise SystemExit(run_suite("设备无法核实后禁止启动替代组", (), (), ("worker_tp2", "coordinator_tp4"),
                               None, audit, probe=probe, world=2, device_worlds={"worker_tp2": 2, "coordinator_tp4": 4},
                               device_backend="process/TP2+TP4/Eager"))

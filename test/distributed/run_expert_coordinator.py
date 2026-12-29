#!/usr/bin/env python3
"""验证单副本 HTTP 在 Qwen3.5 MoE 专家组协调进程失联后的隔离、重建和恢复生成。"""

from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import signal
import sys
from types import SimpleNamespace
from unittest.mock import patch

from generation_alignment import compare_generation_top5
from run_http_admission import call, payload, require, serving
from run_qwen35_batch import run_suite
from run_qwen35_dp import environment
from run_qwen35_moe_entry import probe
from run_resident_load import factory
from run_worker_recovery import wait
from weaveinfer import parallel_config
from weaveinfer.util import make_normal_llm_model, make_normal_parser

INVALID = {"legacy": "expert coordinator restart", "dense": "expert coordinator restart",
           "non_http": "coordinator restart", "missing": "set positive --dp-restart-limit"}
FIXTURES = (*INVALID, "ep2", "ep4", "tier_disk", "combined", "busy", "identity", "limit")
DEVICE = ("supervised_ep2", "supervised_ep4")


def stop_coordinator(session):
    """/**
     * 只向本用例原生会话的独立组长注入退出。先固定进程句柄，再核对父进程、组号和握手。
     * @param session 已就绪的监督组会话。不能核实所有权时立即失败，不使用裸 PID 发送信号。
     */"""
    process = session._process
    pid = process.pid
    handle = os.pidfd_open(pid)
    try:
        status = Path(f"/proc/{pid}/status").read_text()
        parent = int(next(line.split()[1] for line in status.splitlines() if line.startswith("PPid:")))
        require(process.poll() is None and parent == os.getpid() and os.getpgrp() != pid and
                pid == os.getpgid(pid) == session.ready["coordinator_pid"], "not the owned coordinator")
        signal.pidfd_send_signal(handle, signal.SIGKILL)
    finally:
        os.close(handle)


def options(size, name):
    """/** 通过正式参数限制协调进程重建次数。四卡显式轮转，两卡沿用默认负载策略。 */"""
    flags = ["--ep", str(size), "--attention-dp", str(size), "--dp-restart-limit", "1"]
    if name != "missing":
        flags += ["--dp-restart-interval-ms", "0"]
    if size == 4:
        flags += ["--dp-routing", "round_robin"]
    if name == "combined":
        flags += ["--worker-restart-limit", "2", "--worker-restart-interval-ms", "0"]
    return flags


def check_group(pool, size, row, key):
    """/** 核对整个 EP 组只归一个协调器，逐卡设备与原计划一致，路由策略由 C++ 就绪帧确认。 */"""
    report = row[key] = pool.ready
    policy = "round_robin" if size == 4 else "load"
    require(report["dp_size"] == report["tp_size"] == report["model_load_count"] ==
            len(report["replicas"]) == len(pool.replicas) == 1, "expert ranks became TP or DP replicas")
    group = report["replicas"][0]["ready"]
    require(report["ep_size"] == report["attention_dp_size"] == group["attention_dp"] == group["ep"] == size and
            group["dp_routing"] == report["dp_routing"] == policy and group["load_stats"] == 2 and
            group["backend"] == f"qwen35_moe_process_ep{size}_eager", "incorrect EP topology")
    require([(w["rank"], w["device"]) for w in group["workers"]] == [(i, i) for i in range(size)] and
            all(os.getpgid(w["pid"]) == group["coordinator_pid"] for w in group["workers"]),
            "worker detached or moved")
    if row["case"] == "tier_disk":
        require(group["prefix_cache"] == dict(snapshot_tokens=128, snapshot_pages=0) and
                all({"prefix_cache", "host_prefix", "disk_prefix"}.issubset(rank)
                    for rank in group["model_features"]["ranks"]), "lost tier configuration")
    if row["case"] == "combined":
        require(group["worker_restart_limit"] == 2 and group["worker_epoch"] == int(key == "workers_rebuilt"),
                "mixed restart counters")
    return pool.replicas[0].session


def exercise(pool, size, row, *, simulated):
    """/**
     * 使用同一服务的提交入口。限制失联请求自动重放，检查最后一张卡也通过身份验证才恢复。
     * @param pool 只含一个专家组的正式副本池。
     * @param size 实际专家卡数，取 2 或 4。
     * @param row 保存原始组快照、交付记录和验证结果。
     * @param simulated 仅模拟进程支持确定的提交暂停点和伪造设备清单。
     */"""
    name = row["case"]
    old = check_group(pool, size, row, "initial")
    root = pool.model_path
    if name == "identity":
        pool.plan["replicas"][0]["devices"][-1]["uuid"] = "00000000-0000-0000-0000-000000000099"

    if simulated:
        with serving(root, pool, 3) as (_, server):
            status, health = call(server, "health", method="GET")
            require(status == 200 and health["ep_size"] == size and health["attention_dp_size"] == size and
                    health["dp_size"] == 1 and health["direct_submission"], "wrong HTTP readiness")
            if name == "combined":
                (root / "trigger").touch()
                wait(lambda: old.worker_recovering, "worker failure ignored")
                (root / "resume").touch()
                wait(lambda: pool.ready["replicas"][0]["ready"]["worker_epoch"] == 1, "worker recovery not published")
                same = check_group(pool, size, row, "workers_rebuilt")
                require(same is old and pool._attempts == [0] and
                        all(not Path(f"/proc/{w['pid']}").exists() for w in row["initial"]["workers"]),
                        "worker-only restart changed coordinator or leaked workers")
            if name == "busy":
                gate = root / "hold-submission"
                gate.touch()
                with ThreadPoolExecutor(max_workers=1) as executor:
                    pending = executor.submit(call, server, "lost", payload())
                    record = root / f"submitted-{old._process.pid}"
                    wait(lambda: record.exists() and record.read_text(), "not submitted")
                    stop_coordinator(old)
                    gate.unlink()
                    status, row["lost"] = pending.result(timeout=10)
                    require(status == 503, "ambiguous submission acknowledged")
            else:
                stop_coordinator(old)
            if name == "identity":
                wait(lambda: pool.state == "failed", "mismatched GPU allowed")
                require(old.process_group_reaped and pool._attempts == [0] and
                        "device check failed on logical GPU 1" in pool._recovery_errors[0],
                        "incorrect probe failure")
                require(call(server, "new", payload())[0] == 503, "unverified group accepted traffic")
                return
            fresh = replacement(pool, old, size, row, 8)
            if name == "tier_disk":
                row["cleared"] = pool.clear_prefix_cache()
            status, health = call(server, "health", method="GET")
            require(status == 200 and health["replicas"] == pool.ready["replicas"] and not health["replica_faults"],
                    "stale HTTP group")
            status, row["output"] = call(server, "resumed", payload())
            require(status == 200 and row["output"]["choices"][0]["message"]["content"] == "3", "wrong HTTP output")
            if name == "busy":
                before = record.read_text().splitlines()
                after = (root / f"submitted-{fresh._process.pid}").read_text().splitlines()
                require(len(before) == len(after) == 1 and before != after, "submission replayed")
                row["submitted"] = before + after
            if name == "limit":
                stop_coordinator(fresh)
                wait(lambda: pool.state == "failed", "coordinator counter reset")
                require(pool._attempts == [1], "restart limit exceeded")
    else:
        request = dict(token_ids=[1 + i % 12 for i in range(129)], max_new_tokens=8, temperature=0, seed=0,
                       top_k=0, top_p=1, eos_token_ids=[], trace_top5=True)
        for label in ("reference", "resumed"):
            data = row[label] = pool.generate(request)
            require(len(data["token_ids"]) == 8 and data["workers"] == pool.replicas[0].ready["workers"],
                    "incomplete or misdirected generation")
            data["text"] = pool.hf_tokenizer.decode(data["token_ids"], skip_special_tokens=False)
            if label == "reference":
                stop_coordinator(old)
                replacement(pool, old, size, row, 600)
        row["comparison"] = compare_generation_top5(row["resumed"], row["reference"])
        require(row["comparison"]["status"] == "PASS", "changed expert output after coordinator restart")


def replacement(pool, old, size, row, timeout):
    """/** 新组发布后，核实旧组全部退出，复查每张卡的握手及唯一一次重建记录。 */"""
    wait(lambda: pool.replicas[0].session is not old or pool.state == "failed", "no replacement", timeout)
    require(old.process_group_reaped and pool.state == "ready" and pool._attempts == [1],
            f"failed to recover {pool.replica_faults()}")
    fresh = check_group(pool, size, row, "replacement")
    require(fresh._process.pid != old._process.pid and fresh.devices == old.devices and
            all(not Path(f"/proc/{w['pid']}").exists() for w in old.ready["workers"]), "old group survived")
    return fresh


def fixture(directory, name, row):
    """/** 复用本地模拟协调器和真实进程监督流程，只在首次规划时允许查询设备清单。 */"""
    suffix = "wr_supervised" if name == "combined" else "supervise_" + name
    root = directory / ("resident_load_moe_ep_" + suffix)
    root.mkdir()
    size = 4 if name == "ep4" else 2
    flags = options(size, name)
    if name == "tier_disk":
        flags.extend(["--prefix-cache", "true", "--prefix-cache-snapshot-interval-tokens", "128",
                      "--enable-hierarchical-cache", "--hicache-disk-dir", str(root.resolve()),
                      "--hicache-disk-bytes", "1048576"])
    args = factory(root, 1, *flags, moe=name != "dense")
    if name == "legacy":
        (root / "config.json").write_text(json.dumps(dict(model_type="qwen2_moe")))
    if name == "non_http":
        args.command = "run"
    with environment(), patch("weaveinfer.hicache.available_host_bytes", side_effect=[64 << 30]):
        if name in INVALID:
            try:
                with make_normal_llm_model(args):
                    raise AssertionError("invalid EP configuration accepted")
            except ValueError as error:
                row["error"] = str(error)
                require(INVALID[name] in row["error"] and not (root / "started.json").exists(), "unrelated failure")
            return
        with make_normal_llm_model(args) as pool, patch.object(
                parallel_config, "cuda_inventory", side_effect=AssertionError("unexpected device remapping")):
            args.dp_routing = "prefix"
            exercise(pool, size, row, simulated=True)
        require(pool.replicas[0].session.process_group_reaped, "leaked expert workers")


def audit(directory, model, build, row):
    """/** 使用现成二进制和真实设备。只对本用例专属进程注入协调器退出，不接触常驻服务。 */"""
    size = int(row["case"][-1])
    args = make_normal_parser("process").parse_args([
        str(model), "--tp-backend", "process", "--tp", "1", *options(size, row["case"]),
        "--tp-output", str(directory / "logs"), "--tp-binary", str(build / "weaveinfer_tp_generate"),
        "--tp-worker", str(build / "weaveinfer_tp_worker"), "--tp-timeout", "600", "--max_batch", "2",
        "--max_batched_tokens", "128", "--chunked_prefill_size", "64", "--prefix-cache", "false"])
    args.command = "serve"
    # 微型模型只有固定词表和权重。逐个保留实际 Token ID，避免将不同输出解码成同一字符串。
    tokenizer = SimpleNamespace(decode=lambda ids, **kwargs: " ".join(map(str, ids)), eos_token_id=15)
    transformers = SimpleNamespace(AutoTokenizer=SimpleNamespace(from_pretrained=lambda *a, **k: tokenizer))
    with patch.dict(sys.modules, transformers=transformers), patch.dict(
            os.environ, USE_TORCH="0", WEAVEINFER_PREFIX_CACHE="0", WEAVEINFER_CUDA_GRAPH="0",
            WEAVEINFER_QWEN35_ENABLE_MTP="0", WEAVEINFER_SKIP_WARMUP="0"), make_normal_llm_model(args) as pool:
        exercise(pool, size, row, simulated=False)
    require(pool.replicas[0].session.process_group_reaped, "leaked replacement")


if __name__ == "__main__":
    raise SystemExit(run_suite("Qwen3.5 MoE 专家组协调进程重建", FIXTURES, (), DEVICE, fixture, audit, probe=probe,
                               model_free=True, device_backend="Python 服务 / C++ 专家组协调器 / CUDA C++ EP2、EP4"))

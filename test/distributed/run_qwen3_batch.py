#!/usr/bin/env python3
"""稠密 Qwen3 公共常驻入口，分开检查会话协商和实际 TP1、TP2 设备生成。"""

from concurrent.futures import ThreadPoolExecutor
import json
import os
import subprocess
import sys
import uuid
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from run_generation_rounds import audit_device, collect_device
from run_http_admission import require
from run_qwen35_batch import run_suite
from weaveinfer.qwen3_process_session import Qwen3ProcessSession

ENTRIES = ("factory", "http", "supervised", "thread", "unselected", "wrongmodel", "readers", "epmode", "prefixed")
FIXTURES = ("mux_round_qwen3_tp1", "mux_round_qwen3_tp2", "mux_round_qwen3_legacy", "mux_round_qwen3_sampling",
            "mux_round_qwen3_missing", "mux_round_qwen3_identity", "mux_round_qwen3_graph",
            "mux_round_qwen3_prefix", "mux_round_qwen3_moe", "mux_round_qwen3_default",
            *("mux_round_qwen3_" + name for name in ENTRIES))


def service_fixture(directory, binary, target, case, row):
    """/**
     * 经过正式模型工厂或独立 HTTP 参数入口，在监听前并发提交两个请求。
     * 以模拟分词器、设备清单和协调器隔离外部依赖，不创建网络监听或加载 CUDA。
     * @param directory 用例独占的本地模型目录。
     * @param binary 模拟协调器及工作进程入口。
     * @param target 预期的模型架构。
     * @param case 服务入口或需拒绝的配置。
     * @param row 记录模型身份、实际输出或预期拒绝。
     */"""
    from weaveinfer import parallel_config, qwen3_process_server as http, util

    sessions = []

    def submit(model, *_args, **_kwargs):
        if case == "supervised":
            from run_dp_recovery import wait_replacement

            old = model.replicas[0]
            row["initial"] = old.ready
            (directory / "disconnect").touch()
            wait_replacement(model, old)
            current = model.replicas[0]
            require(current.ready["coordinator_pid"] != old.ready["coordinator_pid"] and
                    current.session.devices == old.session.devices == [0, 1] and
                    current.session.max_batch == 2 and current.session.max_batched_tokens == 7 and
                    current.ready["model_features"] == old.ready["model_features"],
                    "replacement lost topology, budget or executor capabilities")
        sessions.append(model.replicas[0].session if hasattr(model, "replicas") else getattr(model, "session", model))
        row["ready"] = model.ready
        require(model.backend == f"{target}_batch_process_tp2_eager" and model.ready.get("session_multiplex") == 1,
                "incorrect model binding or missing multiplex")
        with ThreadPoolExecutor(max_workers=2) as pool:
            settings = dict(max_new_tokens=1, top_k=0, top_p=1.0, temperature=0.0, seed=0, eos_token_ids=[15])
            jobs = [pool.submit(model.generate, dict(token_ids=[token], **settings)) for token in (1, 5)]
            row["outputs"] = [job.result(timeout=10)["token_ids"] for job in jobs]
        require(row["outputs"] == [[2], [6]], "service returned the wrong result")
        return 0

    inventory = dict(driver_cuda_version=12060, devices=[dict(logical_id=i, uuid=str(uuid.UUID(int=4 - i))) for i in range(2)])
    fake = SimpleNamespace(AutoTokenizer=SimpleNamespace(from_pretrained=lambda *a, **kw: SimpleNamespace()))
    common = ["--tp-compat-batch", "--max-batch", "2", "--max-batched-tokens", "7"]
    output = str(directory / "logs")
    with patch.dict(sys.modules, transformers=fake), patch.dict(os.environ, CUDA_VISIBLE_DEVICES="0,1"), \
            patch.object(parallel_config, "cuda_inventory", return_value=inventory):
        if case in ("http", "supervised"):
            argv = ["http", "--model", str(directory), "--devices", "0,1", "--binary", str(binary),
                    "--worker", str(binary), "--output", output, "--session-timeout", "8", "--request-timeout", "6",
                    *common]
            if case == "supervised":
                argv.extend(["--dp-restart-limit", "1", "--dp-restart-interval-ms", "0"])
            with patch.object(sys, "argv", argv), patch.object(http, "serve_model", submit):
                require(http.main() == 0, "service initialization failed")
        else:
            argv = [str(directory), "--tp-backend", "thread" if case == "thread" else "process", "--tp", "2",
                    "--tp-binary", str(binary), "--tp-worker", str(binary), "--tp-output", output,
                    "--tp-timeout", "8", "--tp-request-timeout", "6", *common]
            if case == "unselected":
                argv.remove("--tp-compat-batch")
                argv.extend(["--moe-parallel-mode", "tp"])
            if case == "readers":
                argv.extend(["--threads", "3"])
            if case == "epmode":
                argv.extend(["--attention-dp", "2", "--ep", "2"])
            if case == "prefixed":
                argv.extend(["--prefix-cache", "true"])
            args = util.make_normal_parser("test").parse_args(argv)
            args.command = "serve"
            expected = dict(thread="ordinary process TP", unselected="max_batch", readers="default readers",
                            epmode="ordinary process TP", wrongmodel="requires dense Qwen3", prefixed="requires Eager")
            try:
                with util.make_normal_llm_model(args) as model:
                    require(case == "factory", "invalid configuration reached the coordinator")
                    submit(model)
            except ValueError as error:
                if case not in expected or expected[case] not in str(error):
                    raise
                require(not Path(output).exists(), "service started before rejection")
                row["rejected"] = str(error)
                return
    require(len(sessions) == 1 and sessions[0].process_group_reaped, "service failed to release the process group")


def fixture(directory, name, row, *, moe=False):
    """/**
     * 正式会话连接模拟协调器，两个请求反序返回。错误能力必须在首个请求前拒绝。
     * @param directory 本次用例的模型配置及通信证据目录。
     * @param name 指定设备拓扑或单一拒绝场景。
     * @param row 保存实际启动应答、拒绝原因和输出。
     */"""
    case = name.rsplit("_", 1)[-1]
    target = "qwen2_moe" if moe else "qwen3"
    model = "qwen3" if case == "dense" else "qwen2_moe" if case == "moe" else target
    if case == "wrongmodel":
        model = "qwen3_5"
    (directory / "config.json").write_text(json.dumps(dict(model_type=model, vocab_size=16)))
    binary = Path(__file__).with_name("qwen35_entry_fixture.py").resolve()
    if case in ENTRIES:
        return service_fixture(directory, binary, target, case, row)
    world = 1 if case == "tp1" else 2
    devices = ",".join(map(str, range(world)))
    capability = f"invalid scheduled {target} capability"
    expected = {"legacy": capability, "missing": f"incomplete scheduled {target}",
                "sampling": capability, "expert": capability, "ep": "expert capabilities",
                "identity": f"unexpected scheduled {target} executor", "graph": "requires Eager",
                "prefix": "requires Eager", "moe": "dense Qwen3", "dense": "Qwen2 MoE model",
                "default": "schedule limits require"}.get(case)
    session = None
    try:
        session = Qwen3ProcessSession(binary, binary, directory, devices, directory / "session", timeout=8,
                                       environment=dict(os.environ, CUDA_VISIBLE_DEVICES=devices), online=True,
                                       qwen3_batch=not moe and case != "default", qwen2_moe_batch=moe and case != "default",
                                       max_batch=2, max_batched_tokens=7,
                                       cuda_graph=case == "graph", prefix_cache=case == "prefix")
        with session, ThreadPoolExecutor(max_workers=2) as pool:
            row["ready"] = session.ready
            require(not expected and session.ready["backend"] == f"{target}_batch_process_tp{world}_eager",
                    "unexpected process backend")
            jobs = [pool.submit(session.generate, dict(token_ids=[token], max_new_tokens=1)) for token in (1, 5)]
            row["outputs"] = [job.result(timeout=10)["token_ids"] for job in jobs]
            require(row["outputs"] == [[2], [6]], "cross-request result mismatch")
    except (ValueError, RuntimeError) as error:
        if not expected or expected not in str(error):
            raise
        row["rejected"] = str(error)
    else:
        require(not expected, "expected startup rejection")
    if session is not None:
        require(session.process_group_reaped, "session still alive")


EP_IDENTITY = ("ep_legacy", "ep_reuse", "ep_missing", "ep_swap", "ep_end")
EP_SAMPLE = tuple("ep_gpu_" + case for case in (
    "load", "vocab", "begin", "slot", "forced", "host_input", "truncated", "late", "token", "missing_trace", "wrong_id"))
EP_STATE = tuple("ep_state_" + case for case in (
    "inline", "limit", "split", "short", "omitted", "stale", "capacity", "end"))
HOST = ("load_valid", "load_weight", "load_pool", "load_identity", "load_feature")


def probe(args, directory, row, *, peer=False, moe=False):
    """/** 调用正式常驻入口。单卡与双卡分别对照同一实例的独立生成和并发生成。 */"""
    if row["case"] in HOST or (moe and row["case"] in EP_IDENTITY + EP_SAMPLE + EP_STATE):
        from qwen_moe_reference import fixture as expert_model
        from run_qwen3_shards import fixture as dense_model

        model = directory / "model"
        if row["case"] in HOST:
            (expert_model if moe else dense_model)(model, indexed=True)
        mode = row["case"].removeprefix("load_")
        cmd = [str(args.build.resolve() / "weaveinfer_compat_batch_check"), str(model),
               "qwen2_moe" if moe else "qwen3", mode]
        row["command"] = cmd
        with (directory / "stdout.log").open("w") as out, (directory / "stderr.log").open("w") as err:
            row["exit_code"] = subprocess.run(cmd, stdout=out, stderr=err, timeout=30).returncode
        row["result"] = (directory / "stdout.log").read_text().strip()
        require(row["exit_code"] == 0 and row["result"] == f"PASS {mode}", f"host contract failed: {mode}")
        return
    world = 2 if row["case"] == "round_mixed_gpu" else 1
    row["world"] = world
    return collect_device(args, directory, row, world=world, qwen3_batch=not moe, qwen2_moe_batch=moe)


if __name__ == "__main__":
    raise SystemExit(run_suite("稠密 Qwen3 常驻批次、历史隔离与采样", FIXTURES, HOST,
                               ("round_mixed_gpu", "round_decode_gpu"), fixture, audit_device,
                               probe=probe, device_backend="Qwen3 FP16 Eager TP1/TP2"))

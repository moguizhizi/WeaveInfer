#!/usr/bin/env python3
"""稠密 Qwen3 公共常驻入口，分开检查会话协商和实际 TP1、TP2 设备生成。"""

from concurrent.futures import ThreadPoolExecutor
import json
import os
import subprocess
from pathlib import Path

from run_generation_rounds import audit_device, collect_device
from run_http_admission import require
from run_qwen35_batch import run_suite
from weaveinfer.qwen3_process_session import Qwen3ProcessSession

FIXTURES = ("mux_round_qwen3_tp1", "mux_round_qwen3_tp2", "mux_round_qwen3_legacy", "mux_round_qwen3_sampling",
            "mux_round_qwen3_missing", "mux_round_qwen3_identity", "mux_round_qwen3_graph",
            "mux_round_qwen3_prefix", "mux_round_qwen3_moe", "mux_round_qwen3_default")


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
    (directory / "config.json").write_text(json.dumps(dict(model_type=model, vocab_size=16)))
    binary = Path(__file__).with_name("qwen35_entry_fixture.py").resolve()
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


HOST = ("load_valid", "load_weight", "load_pool", "load_identity", "load_feature")


def probe(args, directory, row, *, peer=False, moe=False):
    """/** 调用正式常驻入口。单卡与双卡分别对照同一实例的独立生成和并发生成。 */"""
    if row["case"] in HOST:
        from qwen_moe_reference import fixture as expert_model
        from run_qwen3_shards import fixture as dense_model

        model = directory / "model"
        (expert_model if moe else dense_model)(model, indexed=True)
        mode = row["case"].removeprefix("load_")
        cmd = [str(args.build.resolve() / "weaveinfer_compat_batch_check"), str(model),
               "qwen2_moe" if moe else "qwen3", mode]
        row["command"] = cmd
        with (directory / "stdout.log").open("w") as out, (directory / "stderr.log").open("w") as err:
            row["exit_code"] = subprocess.run(cmd, stdout=out, stderr=err, timeout=30).returncode
        row["result"] = (directory / "stdout.log").read_text().strip()
        require(row["exit_code"] == 0 and row["result"] == f"PASS {mode}", "weight validation contract")
        return
    world = 2 if row["case"] == "round_mixed_gpu" else 1
    row["world"] = world
    return collect_device(args, directory, row, world=world, qwen3_batch=not moe, qwen2_moe_batch=moe)


if __name__ == "__main__":
    raise SystemExit(run_suite("稠密 Qwen3 常驻批次、历史隔离与采样", FIXTURES, HOST,
                               ("round_mixed_gpu", "round_decode_gpu"), fixture, audit_device,
                               probe=probe, device_backend="Qwen3 FP16 Eager TP1/TP2"))

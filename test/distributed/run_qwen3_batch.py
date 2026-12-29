#!/usr/bin/env python3
"""稠密 Qwen3 公共常驻入口，分开检查会话协商和实际 TP1、TP2 设备生成。"""

from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path

from run_generation_rounds import audit_device, collect_device
from run_http_admission import require
from run_qwen35_batch import run_suite
from weaveinfer.qwen3_process_session import Qwen3ProcessSession

FIXTURES = ("mux_round_qwen3_tp1", "mux_round_qwen3_tp2", "mux_round_qwen3_legacy", "mux_round_qwen3_sampling",
            "mux_round_qwen3_missing", "mux_round_qwen3_identity", "mux_round_qwen3_graph",
            "mux_round_qwen3_prefix", "mux_round_qwen3_moe", "mux_round_qwen3_default")


def fixture(directory, name, row):
    """/**
     * 正式会话连接模拟协调器，两个请求反序返回。错误能力必须在首个请求前拒绝。
     * @param directory 本次用例的模型配置及通信证据目录。
     * @param name 指定设备拓扑或单一拒绝场景。
     * @param row 保存实际启动应答、拒绝原因和输出。
     */"""
    case = name.rsplit("_", 1)[-1]
    model = "qwen2_moe" if case == "moe" else "qwen3"
    (directory / "config.json").write_text(json.dumps(dict(model_type=model, vocab_size=16)))
    binary = Path(__file__).with_name("qwen35_entry_fixture.py").resolve()
    world = 1 if case == "tp1" else 2
    devices = ",".join(map(str, range(world)))
    expected = {"legacy": "invalid scheduled Qwen3 capability", "missing": "incomplete scheduled Qwen3",
                "sampling": "invalid scheduled Qwen3 capability",
                "identity": "unexpected scheduled Qwen3 executor", "graph": "requires Eager",
                "prefix": "requires Eager", "moe": "dense Qwen3", "default": "schedule limits require"}.get(case)
    session = None
    try:
        session = Qwen3ProcessSession(binary, binary, directory, devices, directory / "session", timeout=8,
                                       environment=dict(os.environ, CUDA_VISIBLE_DEVICES=devices), online=True,
                                       qwen3_batch=case != "default", max_batch=2, max_batched_tokens=7,
                                       cuda_graph=case == "graph", prefix_cache=case == "prefix")
        with session, ThreadPoolExecutor(max_workers=2) as pool:
            row["ready"] = session.ready
            require(not expected and session.ready["backend"] == f"qwen3_batch_process_tp{world}_eager",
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


def probe(args, directory, row, *, peer=False):
    """/** 调用正式常驻入口。单卡与双卡分别对照同一实例的独立生成和并发生成。 */"""
    world = 2 if row["case"] == "round_mixed_gpu" else 1
    row["world"] = world
    return collect_device(args, directory, row, world=world, qwen3_batch=True)


if __name__ == "__main__":
    raise SystemExit(run_suite("稠密 Qwen3 常驻批次、历史隔离与采样", FIXTURES, (),
                               ("round_mixed_gpu", "round_decode_gpu"), fixture, audit_device,
                               probe=probe, device_backend="Qwen3 FP16 Eager TP1/TP2"))

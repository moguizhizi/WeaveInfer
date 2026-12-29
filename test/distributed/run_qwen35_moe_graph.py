#!/usr/bin/env python3
"""通过正式单请求生成入口对比 Qwen3.5 MoE Eager 与 Decode 图。"""
import os

from generation_alignment import compare_generation_all
from run_process_tp import run_case
from run_qwen35_batch import run_suite
from run_qwen35_moe_generate import reference, audit

GRAPH = {"graph_short": (3, 5), "graph_page": (127, 6), "graph_prefill": (129, 1)}
FIXTURES = ("decode", "prefill", "missing_capture", "false_replay", "eager_replay", "missing_unload")


def events(lines, count, enabled):
    """/** 仅在无 EOS、单请求且所有普通解码都符合捕获条件时，预期每次追加对应一次回放。 */"""
    observed = [line for line in lines if line.startswith("QWEN35_MOE_GRAPH ")]
    expected = ["QWEN35_MOE_GRAPH ready rows=1", f"QWEN35_MOE_GRAPH unloaded rows=1 replays={count - 1}"]
    if observed != (expected if enabled else []):
        raise ValueError("unexpected MoE graph lifecycle")
    return observed


def fixture(directory, name, row):
    """/** 仅使用合成生命周期记录，分别注入错误并核对拒绝结果。 */"""
    count = 1 if name == "prefill" else 4
    calls = 0 if name in ("prefill", "false_replay") else 3
    lines = ["QWEN35_MOE_GRAPH ready rows=1", f"QWEN35_MOE_GRAPH unloaded rows=1 replays={calls}"]
    if name == "missing_capture":
        lines.pop(0)
    elif name == "missing_unload":
        lines.pop()
    row.update(lines=lines, generated=count)
    try:
        events(lines, count, name != "eager_replay")
    except ValueError as error:
        if name in ("decode", "prefill"):
            raise
        row["detected"] = str(error)
        return
    if name not in ("decode", "prefill"):
        raise ValueError("undetected graph lifecycle error")


def probe(args, directory, row, *, peer=False):
    """/** 以单请求正式生成对比相同权重、输入和缓存配置。按实际回放计数识别静默回退。 */"""
    from run_qwen35_graph import sample_output
    build, model = args.build.resolve(), directory / "model"
    request = reference(directory, "packed", shape=GRAPH[row["case"]])["request"]
    command = [str(build / "weaveinfer_tp_generate"), "--worker", str(build / "weaveinfer_tp_worker"),
               "--devices", "0", "--model-type", "qwen3_5_moe", "--model", str(model),
               "--request", str(directory / "request.json"), "--max-batch", "1", "--chunked-prefill-size", "2"]
    for flag, label in enumerate(("eager", "graph")):
        path = directory / label
        path.mkdir()
        env = dict(os.environ, WEAVEINFER_EXECUTOR_SAMPLE_TRACE_DIR=str(path))
        native = row[label] = run_case(label, [*command, "--cuda-graph", str(flag)], path, 300, environment=env)
        if native["status"] != "PASS" or native.get("trace_logits") is not False or native["request"] != request:
            raise ValueError(f"invalid MoE graph request or execution for {label}")
        sample_output(path, native, 16, lambda ids: " ".join(map(str, ids)))
        lines = (path / f"{label}.stderr.log").read_text().splitlines()
        native["graph_events"] = events(lines, request["max_new_tokens"], bool(flag))
        audit(directory, native, row, graph=bool(flag))
        row[label + "_reference"] = row.pop("comparison")
    return ()


def compare(directory, row):
    """/** 每个输出都通过独立参考检查后，再对比同一请求在两种执行模式的结果。 */"""
    row["graph_alignment"] = compare_generation_all(row["graph"], row["eager"])
    if row["graph_alignment"]["status"] != "PASS":
        raise ValueError("MoE graph output differs from Eager")


if __name__ == "__main__":
    raise SystemExit(run_suite("Qwen3.5 MoE 单卡 Decode 图生成", FIXTURES, (), GRAPH,
                               fixture, compare, probe=probe, model_free=True, device_warmup=1,
                               device_backend="C++ 进程协调器 / CUDA C++ 单卡 MoE Eager 与 Graph"))

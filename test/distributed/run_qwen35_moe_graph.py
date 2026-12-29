#!/usr/bin/env python3
"""通过正式单请求及连续批处理入口对比 Qwen3.5 MoE 普通解码、MTP 验证的 Eager 和图路径。"""
import os

from generation_alignment import compare_generation_all
from run_process_tp import run_case
from run_qwen35_batch import run_suite
from run_qwen35_moe_generate import MTP, reference, audit, verify_history

GRAPH = {"graph_short": (3, 5), "graph_page": (127, 6), "graph_prefill": (129, 1)}
FIXTURES = ("decode", "prefill", "missing_capture", "false_replay", "eager_replay", "missing_unload")

BATCH = {"verify_pair": 2, "verify_three": 3, "verify_four": 4}
MULTI = ("pair_events", "lost_replay", "mixed_width", "duplicate_ready")
VERIFY = ("verify", "verify_short", "wrong_width", "wrong_rows", "double_replay", "wrong_decode", "missing_verify")


def events(lines, count, enabled, limit=0, retained=()):
    """/** 无 EOS 单请求。按实际保留的步数扣除验证输出，仅完整宽度可回放验证图。 */"""
    observed = [line for line in lines if line.startswith(("QWEN35_MOE_GRAPH ", "QWEN35_MOE_VERIFY_GRAPH "))]
    ordinary = count - 1 - sum(r["end"] - r["start"] for r in retained)
    calls = sum(len(r["candidates"]) == limit for r in retained)
    if ordinary < 0 or (not limit and retained):
        raise ValueError("invalid graph output accounting")
    expected = ["QWEN35_MOE_GRAPH ready rows=1"]
    if limit:
        expected.append(f"QWEN35_MOE_VERIFY_GRAPH ready rows=1 width={limit + 1}")
    expected.append(f"QWEN35_MOE_GRAPH unloaded rows=1 replays={ordinary}")
    if limit:
        expected.append(f"QWEN35_MOE_VERIFY_GRAPH unloaded rows=1 width={limit + 1} replays={calls}")
    if observed != (expected if enabled else []):
        raise ValueError("unexpected MoE graph lifecycle")
    return observed


def fixture(directory, name, row):
    """/** 仅使用合成生命周期记录，分别注入错误并核对拒绝结果。 */"""
    if name in MULTI:
        return batch_fixture(name, row)
    count = 1 if name == "prefill" else 4
    calls = 0 if name in ("prefill", "false_replay") else 3
    lines = ["QWEN35_MOE_GRAPH ready rows=1", f"QWEN35_MOE_GRAPH unloaded rows=1 replays={calls}"]
    if name == "missing_capture":
        lines.pop(0)
    elif name == "missing_unload":
        lines.pop()
    limit, retained = 0, []
    if name in VERIFY:
        # 第一次验证四个候选，只保留两个位置。第二次仅剩两个候选，走 Eager，最后一步普通解码。
        limit, count = 4, 6
        retained = [dict(start=127, end=129, candidates=[2, 3, 4, 5]), dict(start=129, end=131, candidates=[1, 2])]
        if name == "verify_short":
            count, retained = 2, []
        rows, width = (2 if name == "wrong_rows" else 1), (4 if name == "wrong_width" else 5)
        calls = 2 if name == "double_replay" else int(bool(retained))
        lines = [lines[0], f"QWEN35_MOE_VERIFY_GRAPH ready rows={rows} width={width}",
                 f"QWEN35_MOE_GRAPH unloaded rows=1 replays={2 if name == 'wrong_decode' else 1}",
                 f"QWEN35_MOE_VERIFY_GRAPH unloaded rows={rows} width={width} replays={calls}"]
        if name == "missing_verify":
            lines.pop()
    row.update(lines=lines, generated=count, retained=retained)
    try:
        events(lines, count, name != "eager_replay", limit, retained)
    except ValueError as error:
        if name in ("decode", "prefill", "verify", "verify_short"):
            raise
        row["detected"] = str(error)
        return
    if name not in ("decode", "prefill", "verify", "verify_short"):
        raise ValueError("undetected graph lifecycle error")


def batch_fixture(name, row):
    """/** 双请求的普通解码、变长和等长验证按提交边界组织。分别注入遗漏、重复和错误回放。 */"""
    shapes = [(1, 5, 0), (2, 3, 1), (2, 5, 1)]
    row["ready"] = dict(model_features=dict(common=[f"mtp_graph_{n}_{w}" for n, w, _ in shapes]))
    log = [f"QWEN35_MOE_VERIFY_GRAPH ready rows={n} width={w}" for n, w, _ in shapes]
    if name == "duplicate_ready":
        log.append(log[-1])
    for widths in ((1, 1), (3, 5), (3, 3), (5, 5)):
        for i, width in enumerate(widths):
            log.append(f"WEAVEINFER_GENERATION_PROGRESS {i} 1 submit decode 1 {width} 2 {1+width} 1 1 0")
        log.append("WEAVEINFER_GENERATION_BUDGET submit 2")
    for n, width, calls in shapes:
        if name == "lost_replay" and width == 3:
            calls = 0
        if name == "mixed_width" and width == 3:
            calls = 2
        log.append(f"QWEN35_MOE_VERIFY_GRAPH unloaded rows={n} width={width} replays={calls}")
    row["lines"] = log
    try:
        batch_events(log, 2, row)
    except ValueError as error:
        if name == "pair_events" or str(error) != "missing batch widths or incorrect MoE replay count":
            raise
        row["detected"] = str(error)
        return
    if name != "pair_events":
        raise ValueError("undetected batch graph error")


def probe(args, directory, row, *, peer=False):
    """/** 以单请求正式生成对比相同权重、输入和缓存配置。按实际回放计数识别静默回退。 */"""
    from run_qwen35_graph import sample_output
    build, model = args.build.resolve(), directory / "model"
    from weaveinfer.qwen3_process_chat import check_mtp_report
    name = row["case"]
    if name in BATCH:
        from run_generation_rounds import collect_device
        from run_qwen35_moe_forward import weights
        weights(directory, "mtp_packed")
        return collect_device(args, directory, row, mtp=4, budget=20, verification_batch=BATCH[name], moe_fixture=True)
    requested = MTP[name][2] if name in MTP else 0
    request = reference(directory, name if requested else "packed", shape=GRAPH.get(name))["request"]
    command = [str(build / "weaveinfer_tp_generate"), "--worker", str(build / "weaveinfer_tp_worker"),
               "--devices", "0", "--model-type", "qwen3_5_moe", "--model", str(model),
               "--request", str(directory / "request.json"), "--max-batch", "1", "--chunked-prefill-size", "2"]
    if requested:
        command.extend(["--mtp", str(requested)])
    for flag, label in enumerate(("eager", "graph")):
        path = directory / label
        path.mkdir()
        env = dict(os.environ, WEAVEINFER_QWEN35_MTP_TRACE="1", WEAVEINFER_EXECUTOR_SAMPLE_TRACE_DIR=str(path))
        native = row[label] = run_case(label, [*command, "--cuda-graph", str(flag)], path, 300, environment=env)
        if native["status"] != "PASS" or native.get("trace_logits") is not False or native["request"] != request:
            raise ValueError(f"invalid MoE graph request or execution for {label}")
        check_mtp_report(native, requested)
        context = int(sample_output(path, native, 16, lambda ids: " ".join(map(str, ids))))
        logs = (path / f"{label}.stderr.log").read_text()
        if requested:
            verify_history(name, logs, request, native, context, native)
        elif "QWEN35_MTP " in logs:
            raise ValueError("unexpected candidate verification")
        limit = min(requested, 4)
        shapes = [v for v in native["model_features"]["common"] if v.startswith("mtp_graph_")]
        if shapes != ([f"mtp_graph_1_{limit + 1}"] if flag and limit else []):
            raise ValueError("unexpected verification graph capability")
        native["graph_events"] = events(logs.splitlines(), request["max_new_tokens"], bool(flag),
                                        limit, native.get("retention", ()))
        audit(directory, native, row, graph=bool(flag))
        row[label + "_reference"] = row.pop("comparison")
    return None, None


def audit_batch(directory, vocab, tokenizer, row):
    """/** 用调度器提交记录独立重建每种验证规格的执行次数，同时核对并发和单独生成的每个采样行。 */"""
    from run_generation_rounds import audit_samples
    from weaveinfer.qwen3_process_chat import check_mtp_report
    check_mtp_report(row["ready"], 4)
    audit_samples(directory, vocab, tokenizer, row)
    log = (directory / "session" / "native.stderr.log").read_text().splitlines()
    batch_events(log, BATCH[row["case"]], row)


def batch_events(log, size, row):
    """/** 按真实提交的等长批次计数，混排和变长批次不应触发验证图。 */"""
    from run_generation_budget import TAG
    from run_mtp_rounds import PROGRESS
    counts = {(n, width): 0 for n in range(1, size + 1) for width in ((3, 5) if n > 1 else (5,))}
    reported = {s for s in row["ready"]["model_features"]["common"] if s.startswith("mtp_graph_")}
    if reported != {f"mtp_graph_{n}_{w}" for n, w in counts}:
        raise ValueError("unexpected MoE batch graph capabilities")
    batch = []
    for line in log:
        if line.startswith(PROGRESS + " "):
            _, key, generation, event, phase, *data = line.split()
            if event == "submit":
                batch.append((phase, int(data[1])))
        elif line.startswith(TAG + " submit "):
            if not batch:
                raise ValueError("missing MoE submission")
            shape = len(batch), batch[0][1]
            if shape in counts and set(batch) == {("decode", shape[1])}:
                counts[shape] += 1
            batch.clear()
    observed = row["verification_events"] = [s for s in log if s.startswith("QWEN35_MOE_VERIFY_GRAPH ")]
    expected = [f"QWEN35_MOE_VERIFY_GRAPH ready rows={n} width={w}" for n, w in counts]
    expected.extend(f"QWEN35_MOE_VERIFY_GRAPH unloaded rows={n} width={w} replays={calls}"
                    for (n, w), calls in counts.items())
    if batch or not counts[size, 3] or not counts[size, 5] or observed != expected:
        raise ValueError("missing batch widths or incorrect MoE replay count")


def compare(directory, vocab, tokenizer, row):
    """/** 多请求逐项核对采样，单请求通过独立参考检查后再对比两种模式。 */"""
    if row["case"] in BATCH:
        return audit_batch(directory, vocab, tokenizer, row)
    row["graph_alignment"] = compare_generation_all(row["graph"], row["eager"])
    if row["graph_alignment"]["status"] != "PASS":
        raise ValueError("MoE graph output differs from Eager")


if __name__ == "__main__":
    raise SystemExit(run_suite("Qwen3.5 MoE 单卡解码及验证图生成", (*FIXTURES, *VERIFY, *MULTI), (), (*GRAPH, *MTP, *BATCH),
                               fixture, compare, probe=probe, model_free=True, device_warmup=1,
                               device_backend="C++ 进程协调器 / CUDA C++ 单卡 MoE Eager 与 Graph"))

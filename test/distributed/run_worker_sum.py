#!/usr/bin/env python3
"""复算稠密模型正式 TP2 / TP4 路径的层内归约，分别保存张量和生成结论。"""

import json
import os
from unittest.mock import patch

import numpy as np

from generation_alignment import compare_generation_top5
from run_communicator_shutdown import verify_close
from run_http_admission import require
from run_qwen35_batch import run_suite
from weaveinfer.qwen3_process_chat import run_native, text_config


FIXTURES = ("fp16", "fp32", "warning", "missing", "extra", "stale", "truncated", "shape", "precision",
            "call_order", "extra_call", "kind", "wrong_backend", "nan", "missing_rank", "different_step")
LENGTHS = (3, 1, 1)


def check_sums(root, workers, family, layers, hidden, lengths=LENGTHS):
    """/**
     * 按相同控制指令序号和层内提交次序复算每个位置的所有参与卡求和。
     * @param root 由各卡本地记录的独立目录。
     * @param workers 正式入口核对过的本组身份。
     * @param family 当前模型注册名。
     * @param layers 原始模型层数，每层两次稠密输出归约。
     * @param hidden 各卡共享的完整隐藏宽度。
     * @param lengths 各次实际前向的 Token 数量。
     * @return 逐次及整体张量误差。缺帧、非有限、错序、错形状属于功能故障。
     */"""
    require(family in ("qwen3", "qwen3_5") and hidden > 0 and layers > 0, "unsupported model")
    first = family == "qwen3_5"
    width = 2 if first else 4
    calls = 2 * layers + int(first)
    dtype = np.dtype("<f" + str(width))
    world = len(workers)
    require(world in (2, 4) and [w["rank"] for w in workers] == list(range(world)), "invalid rank order")
    names = [str(w["pid"]) for w in workers]
    require(len(set(names)) == world and set(names) == {p.name for p in root.iterdir()}, "wrong member directory")
    dirs = [root / name for name in names]
    sequences = sorted(int(p.name) for p in dirs[0].iterdir())
    require(len(sequences) == len(lengths) and min(sequences) > 0 and
            all({p.name for p in folder.iterdir()} == set(map(str, sequences)) for folder in dirs),
            "unexpected batch count or sequence")

    rows = []
    for index, (sequence, tokens) in enumerate(zip(sequences, lengths)):
        kind = "batch" if first else ("decode" if index else "prefill")
        elements = tokens * hidden
        expected = [kind] + [f"{op} {width} {elements} nccl" for op in ("in", "out")] * calls
        values = []
        for folder in dirs:
            path = folder / str(sequence)
            require((path / "layout.txt").read_text().splitlines() == expected, "wrong layout/order/backend")
            raw = path / "data.bin"
            require(raw.stat().st_size == width * calls * 2 * elements, "wrong byte length")
            tensor = np.fromfile(raw, dtype).reshape(calls, 2, elements)
            require(np.isfinite(tensor).all(), "nonfinite SUM evidence")
            values.append(tensor)

        # 双卡保留原加法。四卡按 Rank 顺序用 FP64 累加后一次舍入，另记各卡和首卡的实际输出差异。
        if world == 2:
            ref = np.add(values[0][:, 0], values[1][:, 0], dtype=dtype)
        else:
            ref = np.sum([t[:, 0] for t in values], axis=0, dtype=np.float64).astype(dtype)
        require(np.isfinite(ref).all(), "nonfinite reference")
        for rank, tensor in enumerate(values):
            difference = np.abs(tensor[:, 1].astype(np.float64) - ref)
            for slot, delta in enumerate(difference):
                failed = int(np.count_nonzero(delta))
                mismatches = np.count_nonzero(tensor[slot, 1] != values[0][slot, 1])
                rows.append(dict(rank=rank, sequence=sequence, slot=slot, count=elements,
                                 different_from_rank0=int(mismatches),
                                 max_abs_error=float(delta.max()), mean_abs_error=float(delta.mean()),
                                 failed_elements=failed, numeric_status="WARNING" if failed else "PASS"))
    failed = sum(x["failed_elements"] for x in rows)
    compared = sum(x["count"] for x in rows)
    return dict(tensors=rows, compared_elements=compared, failed_elements=failed,
                reference_sum="pair" if world == 2 else "fp64_then_cast",
                different_from_rank0=sum(x["different_from_rank0"] for x in rows),
                max_abs_error=max(x["max_abs_error"] for x in rows),
                mean_abs_error=sum(x["mean_abs_error"] * x["count"] for x in rows) / compared,
                numeric_status="WARNING" if failed else "PASS", sequences=sequences)


def fixture(directory, name, row):
    """/** 合成两卡独立贡献、结果及单项故障，验证缺失证据与数值告警分别处理。 */"""
    workers = [dict(rank=i, pid=i + 50) for i in range(2)]
    half = name != "fp32"
    width = 2 if half else 4
    calls = 4 + int(half)
    for rank in (0, 1):
        if rank and name == "missing_rank":
            continue
        folder = directory / str(workers[rank]["pid"])
        folder.mkdir()
        for index, length in enumerate(LENGTHS):
            changed = rank == 1 and index == 1
            if changed and name == "missing":
                continue
            path = folder / str(4 + index + (10 if changed and name == "different_step" else 0))
            path.mkdir()
            kind = "batch" if half else ("decode" if index else "prefill")
            layout = [kind] + [f"{op} {width} {length * 4} nccl" for op in ("in", "out")] * calls
            raw = np.empty((calls, 2, length * 4), dtype="<f" + str(width))
            raw[:, 0] = rank + 1
            raw[:, 1] = 3
            if changed:
                if name == "extra":
                    (folder / "8").mkdir()
                if name == "warning":
                    raw[3, 1, 0] = 4
                if name == "nan":
                    raw[1, 0, 0] = np.nan
                if name == "extra_call":
                    layout += layout[-2:]
                if name == "kind":
                    layout[0] = "decode"
                if name == "call_order":
                    layout[1], layout[2] = layout[2], layout[1]
                for case, line in (("shape", "in 2 3 nccl"), ("precision", "in 4 4 nccl"),
                                   ("wrong_backend", "in 2 4 ipc")):
                    if name == case:
                        layout[1] = line
            (path / "layout.txt").write_text("\n".join(layout) + "\n")
            data = raw.tobytes()
            (path / "data.bin").write_bytes(data[:-1] if changed and name == "truncated" else data)
    if name == "stale":
        workers[1]["pid"] = 99
    valid = name in ("fp16", "fp32", "warning")
    try:
        metrics = check_sums(directory, workers, "qwen3_5" if half else "qwen3", 2, 4)
    except AssertionError as error:
        if valid:
            raise
        row["rejection"] = str(error)
    else:
        require(valid, "invalid trace accepted")
        row.update(metrics)
        require(metrics["failed_elements"] == int(name == "warning") and metrics["compared_elements"] == calls * 40 and
                metrics["numeric_status"] == ("WARNING" if name == "warning" else "PASS"), "incorrect SUM metrics")


def probe(args, directory, row, *, peer=False, prompt_size=3, trace_mlp=False, trace_norm=False, trace_heads=False):
    """/** 同一模型、输入及采样设置分别执行 TP1 对照和 TP2 或 TP4 诊断。 */"""
    from transformers import AutoTokenizer

    model, build = args.model.resolve(), args.build.resolve()
    config = json.loads((model / "config.json").read_text())
    family = config["model_type"]
    require(family in ("qwen3_5", "qwen3"), "requires dense Qwen3.5 or Qwen3")
    text = text_config(config)
    limits = dict(max_batch=1, max_batched_tokens=128) if family == "qwen3_5" else {}
    row.update(family=family, hidden=text["hidden_size"], layers=text["num_hidden_layers"])
    row["lengths"] = [prompt_size, 1, 1]
    request = dict(token_ids=list(range(1, prompt_size + 1)), max_new_tokens=3, temperature=0, top_k=0, top_p=1, seed=0,
                   eos_token_ids=[], trace_top5=True)
    tokenizer = AutoTokenizer.from_pretrained(str(model), trust_remote_code=False, local_files_only=True)
    root = directory / "sums"
    root.mkdir()
    world = 4 if row["case"] == "tp4_eager" else 2
    for key, devices in (("reference", "0"), ("result", ",".join(map(str, range(world))))):
        target = directory / key
        target.mkdir()
        trace = str(root) if key == "result" else ""
        with patch.dict(os.environ, WEAVEINFER_WORKER_SUM_TRACE_DIR=trace, WEAVEINFER_WEIGHT_OFFLOAD_TRACE="1",
                        WEAVEINFER_WORKER_MLP_TRACE="1" if trace_mlp and trace else "0",
                        WEAVEINFER_WORKER_NORM_TRACE="1" if trace_norm and trace else "0",
                        WEAVEINFER_WORKER_HEAD_TRACE="1" if trace_heads and trace else "0",
                        WEAVEINFER_PREFIX_CACHE="0", WEAVEINFER_CUDA_GRAPH="0", WEAVEINFER_SKIP_WARMUP="0",
                        WEAVEINFER_QWEN35_ENABLE_MTP="0", USE_TORCH="0"):
            native = row[key] = run_native(build / "weaveinfer_tp_generate", build / "weaveinfer_tp_worker",
                                          model, request, devices, target, **limits)
        require(native["execution"] == "eager" and "prefix_cache" not in native, "unexpected execution mode")
        native["text"] = tokenizer.decode(native["token_ids"], skip_special_tokens=False)
    return ()


def audit(directory, row):
    """/** 先检查本卡张量和关闭凭据，再按正式生成三级规则检查请求。 */"""
    workers = row["result"]["workers"]
    require(len(workers) == (4 if row["case"] == "tp4_eager" else 2), "unexpected TP group size")
    log = (directory / "result" / "native.stderr.log").read_text(errors="replace")
    row["close"] = verify_close(log, workers, False, check_sum=False)
    row.update(check_sums(directory / "sums", workers, row["family"], row["layers"], row["hidden"], row["lengths"]))
    alignment = row["generation"] = compare_generation_top5(row["result"], row["reference"])
    for key in ("exact_status", "top5_status", "top5_near_tie_status", "accepted_by", "first_divergence_token_1based"):
        row[key] = alignment.get(key)
    require(alignment["status"] == "PASS", "generation mismatch")


if __name__ == "__main__":
    worlds = {"tp2_eager": 2, "tp4_eager": 4}
    raise SystemExit(run_suite("普通 TP 跨卡归约", FIXTURES, (), tuple(worlds), fixture, audit, probe=probe,
                               world=2, device_worlds=worlds))

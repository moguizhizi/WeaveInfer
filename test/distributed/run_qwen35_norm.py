"""Qwen3.5 稠密 TP2 本卡归一化与权重、归约依赖检查。"""
import json
import sys

import numpy as np

from run_forward_plan import audit as audit_forward, layer_order
from run_http_admission import require
from run_qwen35_batch import run_suite
from run_qwen35_mlp import checkpoint, compare
from run_worker_sum import probe as generate
from weaveinfer.qwen3_process_chat import text_config

FIXTURES = ("multi", "single", "fp16", "bf16", "fp32", "roundoff", "wrong_embedding", "extra_sum", "early_sum",
            "missing", "extra", "truncated", "bad_type", "invalid_hidden", "nan", "inf", "wrong_weight",
            "shift_twice", "shift_value", "swap_qk", "missing_final", "all_final", "wrong_residual", "wrong_last",
            "bad_eps", "bad_shape")
DEVICE = ("prefill_7", "prefill_8", "prefill_9")


def layout(config, rows):
    """/** 按原始层序和前置 SUM 数量展开一个稠密前向的逐卡记录，末层只需要最后一个位置。 */"""
    text = text_config(config)
    hidden = text["hidden_size"]
    layers = text["num_hidden_layers"]

    def block(i, stage, count, n, key):
        yield i, stage+"_in", count, n, hidden, "f16", None
        yield i, stage+"_weight", count, 1, hidden, "f32", key
        yield i, stage+"_out", count, n, hidden, "f16", None

    for i, kind in enumerate(layer_order(config).split(",")):
        root = f"layers.{i}."
        yield from block(i, "attention", 2*i+1, rows, root+"input_layernorm.weight")
        if kind.endswith("F"):
            for stage, short in (("query", "q"), ("key", "k")):
                key = root + f"self_attn.{short}_norm.weight"
                yield i, stage+"_weight", 2*i+1, 1, text["head_dim"], "f32", key
        else:
            yield i, "value_weight", 2*i+1, 1, text["linear_value_head_dim"], "f32", root+"linear_attn.norm.weight"
        yield from block(i, "mlp", 2*i+2, rows, root+"post_attention_layernorm.weight")
    yield from block(layers, "final", 2*layers+1, 1, "norm.weight")


def verify(path, config, rows, read, reference, checks, rank, sequence):
    """/**
     * 从本卡文件按提交顺序取完整向量，用独立读取的权重复算归一化。
     * @param path 单个 Worker 本条指令的独占目录。
     * @param config 模型配置，含两类头宽度、层序和归一化常数。
     * @param rows 本次实际输入位置数。
     * @param read 原始权重读取入口，保留 FP32 精度。
     * @param reference 单卡或合成输入的独立 RMSNorm 实现。
     * @param checks 累积当前用例的逐卡逐层报告，异常时保留已完成部分。
     * @param rank 本卡在 TP2 组内的序号。
     * @param sequence 本次计算指令序号。
     * @return 供另一卡核对归约后输入的实际张量。
     */"""
    text = text_config(config)
    eps = text.get("rms_norm_eps", config.get("rms_norm_eps", 1e-6))
    require(np.isfinite(eps) and eps > 0, "invalid RMS epsilon")
    plan = list(layout(config, rows))
    lines = [f"{i} {name} {count} {n} {width} {kind}" for i, name, count, n, width, kind, _ in plan]
    require((path / "norms.txt").read_text().splitlines() == lines, "unexpected normalization order or layout")
    hidden = text["hidden_size"]
    layers = text["num_hidden_layers"]
    require((path / "data.bin").stat().st_size == (2*layers+1)*4*rows*hidden, "missing SUM")
    sums = np.fromfile(path / "data.bin", "<f2").reshape(-1, 2, rows, hidden)[:, 1]
    require(np.isfinite(sums).all(), "invalid reduction")

    inputs = []
    expected = sums[0]
    with (path / "norms.bin").open("rb") as f:
        for i, name, count, n, width, kind, key in plan:
            location = f"rank={rank} seq={sequence} layer={i} {name}"
            tensor = np.fromfile(f, "<f4" if kind == "f32" else "<f2", count=n*width)
            require(tensor.size == n*width and np.isfinite(tensor).all(), "invalid tensor " + location)
            if key:
                original = read(key, (width,))
                weight = original if name == "value_weight" else original + np.float32(1)
                require(np.array_equal(tensor, weight), "wrong local weight " + location)
                checks.append(dict(rank=rank, sequence=sequence, layer=i, name=name, sums=count,
                                   **compare(tensor, weight)))
                continue

            tensor = tensor.reshape(n, width)
            if name.endswith("_in"):
                if name == "final_in":
                    expected = expected[-1:]
                require(np.array_equal(tensor, expected), "wrong upstream activation " + location)
                inputs.append(tensor)
                continue

            baseline = reference(inputs[-1], weight, eps)
            baseline.tofile(path / f"reference_{i}_{name}.bin")
            checks.append(dict(rank=rank, sequence=sequence, layer=i, name=name, sums=count,
                               **compare(tensor, baseline)))
            if name != "final_out":
                expected = np.add(inputs[-1], sums[count], dtype=np.float16)
        require(not f.read(1), "trailing normalization data")
    return inputs


def numpy_norm(x, weight, eps):
    """/** 合成数据参照，单独按行计算均方根。 */"""
    v = x.astype(np.float32)
    return (v / np.sqrt(np.mean(v*v, axis=1, keepdims=True) + eps) * weight).astype(np.float16)


def fixture(directory, name, row):
    """/** 构造两层、三种归一化位置及独立的 Q/K 和线性 V 向量，不依赖 torch。 */"""
    rows = 1 if name == "single" else 3
    config = dict(model_type="qwen3_5", vocab_size=64, num_hidden_layers=2, hidden_size=4, head_dim=2, linear_value_head_dim=3,
                  full_attention_interval=2, rms_norm_eps=1e-6)
    prefix = "model.language_model."
    records, vectors = [], {}
    row.update(shape=[1, rows, 4], layers=2, rank=1)
    values = np.arange(rows*4, dtype=np.float16).reshape(rows, 4) / 4
    sums = np.zeros((5, 2, rows, 4), "<f2")
    sums[0, 1] = values
    sums[1:, 1] = np.arange(1, 5, dtype="<f2")[:, None, None] / 8
    sums.tofile(directory / "data.bin")
    for i, stage, count, n, width, kind, key in layout(config, rows):
        if key:
            w = (np.arange(width, dtype=np.float32) + len(vectors)) / 32
            if name == "fp32":
                w += np.float32(0.000013)
            vectors[prefix+key] = w
            effective = w if stage == "value_weight" else w + 1
            data = effective
        elif stage.endswith("_in"):
            data = values[-n:]
            source = data
        else:
            data = numpy_norm(source, effective, config["rms_norm_eps"])
            if stage != "final_out":
                values = values + sums[count, 1]
        records.append([f"{i} {stage} {count} {n} {width} {kind}", data.copy()])

    info = {prefix+"layers.0.mlp.gate_proj.weight": {}}
    blob = bytearray()
    for key, vector in vectors.items():
        begin = len(blob)
        dtype = {"fp16": "F16", "bf16": "BF16"}.get(name, "F32")
        if dtype == "BF16":
            blob.extend((vector.view("<u4") >> 16).astype("<u2").tobytes())
        else:
            blob.extend(vector.astype("<f2" if dtype == "F16" else "<f4").tobytes())
        info[key] = dict(shape=list(vector.shape), dtype=dtype, data_offsets=[begin, len(blob)])
    if name == "bad_shape":
        info[prefix+"norm.weight"]["shape"] = [1, 4]
    header = json.dumps(info).encode()
    (directory / "model.safetensors").write_bytes(len(header).to_bytes(8, "little") + header + blob)
    read = checkpoint(directory)
    if name == "extra_sum":
        records[2][0] = "0 attention_out 2 3 4 f16"
    elif name == "early_sum":
        records[4][0] = "0 mlp_in 1 3 4 f16"
    elif name == "missing":
        records.pop(3)
    elif name == "bad_type":
        records[1][0] = records[1][0].replace("f32", "f16")
    elif name == "invalid_hidden":
        records[0][0] = "0 attention_in 1 3 5 f16"
    elif name == "nan":
        records[3][1][0] = np.nan
    elif name == "inf":
        records[2][1][0, 0] = np.inf
    elif name == "wrong_weight":
        records[-2][1][0] += 0.5
    elif name == "shift_twice":
        records[1][1] += 1
    elif name == "shift_value":
        records[3][1] += 1
    elif name == "swap_qk":
        records[10][1], records[11][1] = records[11][1], records[10][1]
    elif name == "missing_final":
        records.pop()
    elif name == "all_final":
        records[-1][0] = "2 final_out 5 3 4 f16"
    elif name == "wrong_embedding":
        records[0][1][0, 0] += 1
    elif name == "wrong_residual":
        records[4][1] += 1
    elif name == "wrong_last":
        records[-3][1] = values[:1]
    elif name == "bad_eps":
        config["rms_norm_eps"] = 0
    elif name == "roundoff":
        records[-1][1][0, 0] += 0.5
    (directory / "norms.txt").write_text("".join(line+"\n" for line, _ in records))
    raw = b"".join(tensor.tobytes() for _, tensor in records)
    (directory / "norms.bin").write_bytes(raw[:-1] if name == "truncated" else raw + (b"x" if name == "extra" else b""))
    checks = row["checks"] = []
    valid = name in ("single", "multi", "fp16", "fp32", "bf16", "roundoff")
    try:
        verify(directory, config, rows, read, numpy_norm, checks, 1, 2)
    except AssertionError as exc:
        if valid:
            raise
        reason = {
            "wrong_embedding": "wrong upstream", "wrong_residual": "wrong upstream", "wrong_last": "wrong upstream",
            "wrong_weight": "wrong local weight", "shift_twice": "wrong local weight", "shift_value": "wrong local weight",
            "swap_qk": "wrong local weight", "bad_eps": "invalid RMS", "bad_shape": "invalid matrix",
            "extra": "trailing", "nan": "invalid tensor", "inf": "invalid tensor", "truncated": "invalid tensor",
        }.get(name, "unexpected normalization")
        require(str(exc).startswith(reason), f"{name} rejected for unexpected reason: {exc}")
        row["rejected"] = str(exc)
        return
    require(valid and len(checks) == 13 and sum(c["numeric_status"] == "WARNING" for c in checks) ==
            int(name == "roundoff"), "wrong normalization classification")


def probe(args, directory, row, *, peer=False):
    """/** 仅给正式双卡进程启用本卡归一化记录。 */"""
    config = json.loads((args.model / "config.json").read_text())
    require(config["model_type"] == "qwen3_5", "requires dense Qwen3.5")
    generate(args, directory, row, prompt_size=int(row["case"].split("_")[1]), trace_norm=True)
    return args.model.resolve(), config


def audit(directory, model, config, row):
    """/** 正式进程退出后，单卡 FP32 复算各位置的 RMSNorm，使用同一输入与原始参数。 */"""
    import torch

    def reference(x, weight, eps):
        v = torch.from_numpy(x).to("cuda:0", torch.float32)
        w = torch.from_numpy(weight).to("cuda:0")
        return (v * torch.rsqrt(v.square().mean(-1, keepdim=True) + eps) * w).half().cpu().numpy()

    audit_forward(directory, config, row)
    read = checkpoint(model)
    checks = row["normalization"] = []
    row.update(reference_device="cuda:0", reference_backend="PyTorch FP32", torch=torch.__version__)
    for seq, rows in zip(row["sequences"], row["lengths"]):
        inputs = []
        for worker in row["result"]["workers"]:
            path = directory / "sums" / str(worker["pid"]) / str(seq)
            inputs.append(verify(path, config, rows, read, reference, checks, worker["rank"], seq))
        require(all(np.array_equal(a, b) for a, b in zip(*inputs)), f"inconsistent TP2 inputs sequence={seq}")
    row["normalization_status"] = "WARNING" if any(c["numeric_status"] == "WARNING" for c in checks) else "PASS"


if __name__ == "__main__":
    sys.exit(run_suite("普通 TP 本卡归一化", FIXTURES, (), DEVICE, fixture, audit, probe=probe, world=2))

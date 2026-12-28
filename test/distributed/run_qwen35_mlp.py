"""Qwen3.5 稠密双卡 Gate/Up 实际路径与独立投影对照。"""
import json
import math
import struct
import sys
from pathlib import Path

import numpy as np

from run_forward_plan import audit as audit_forward
from run_http_admission import require
from run_process_tp import run_case
from run_qwen35_batch import run_suite
from run_worker_sum import probe as generate
from weaveinfer.qwen3_process_chat import text_config

FIXTURES = ("one", "seven", "eight", "nine", "warning", "uneven", "missing", "extra", "truncated",
            "nan", "wrong_sum", "wrong_channel", "wrong_tokens", "wrong_backend", "wrong_hidden",
            "different_input", "wrong_weight", "missing_weight", "bad_file", "unexpected_fusion")
REJECT = ("reject_odd", "reject_fp32", "reject_bias", "reject_stride", "reject_shape", "reject_input",
          "reject_workspace")
DEVICE = ("prefill_7", "prefill_8", "prefill_9") + REJECT


def checkpoint(model):
    """/** 按需映射本地 HF 权重，保留归一化向量的原始精度。 */"""
    index = model / "model.safetensors.index.json"
    mapping = json.loads(index.read_text())["weight_map"] if index.exists() else {}
    headers = {}

    def header(filename):
        require(filename and Path(filename).name == filename and filename.endswith(".safetensors"), "invalid file")
        if filename not in headers:
            with (model / filename).open("rb") as f:
                n = int.from_bytes(f.read(8), "little")
                require(0 < n <= 64 << 20, "invalid tensor header")
                headers[filename] = (8 + n, json.loads(f.read(n)))
        return headers[filename]

    names = mapping or header("model.safetensors")[1]
    prefixes = [p for p in ("model.language_model.", "model.") if p + "layers.0.mlp.gate_proj.weight" in names]
    require(len(prefixes) == 1, "unknown or mixed checkpoint prefixes")

    def get(name, shape, *, half=False):
        key = prefixes[0] + name
        filename = mapping[key] if mapping else "model.safetensors"
        offset, info = header(filename)
        spec = info[key]
        start, end = spec["data_offsets"]
        dtype = {"BF16": "<u2", "F16": "<f2", "F32": "<f4"}[spec["dtype"]]
        require(tuple(spec["shape"]) == shape and start >= 0 and
                end - start == math.prod(shape) * np.dtype(dtype).itemsize, f"invalid matrix: {key}")
        raw = np.memmap(model / filename, mode="r", dtype=dtype, shape=shape, offset=offset + start)
        if dtype == "<u2":
            raw = (raw.astype(np.uint32) << 16).view(np.float32)
        if half:
            raw = raw.astype(np.float16, copy=False)
        result = raw.astype(np.float32)
        require(np.isfinite(result).all(), f"nonfinite weight: {key}")
        return result
    return get


def sources(model):
    """/** 按正式权重加载精度将门控及输出矩阵先舍入为 FP16，参考投影用 FP32 累加。 */"""
    read = checkpoint(model)

    def get(layer, part, shape):
        return read(f"layers.{layer}.mlp.{part}_proj.weight", shape, half=True)
    return get


def compare(actual, reference):
    """/** 仅对照张量数值，逐元素报告舍入差异，不改变生成验收等级。 */"""
    require(actual.shape == reference.shape and np.isfinite(reference).all() and
            np.isfinite(actual).all(), "missing or nonfinite tensor")
    diff = np.abs(actual.astype(np.float64) - reference)
    misses = int(np.count_nonzero(diff))
    return dict(elements=diff.size, max_abs_error=float(diff.max()), mean_abs_error=float(diff.mean()),
                threshold=0.0, failed_elements=misses, numeric_status="WARNING" if misses else "PASS")


def read_steps(root, config, workers, sequences, lengths):
    """/**
     * 根据每层两次输出归约与首个嵌入归约，核对两卡门控实际位置和融合路径。
     * @param root 同次运行各卡归约与门控原始记录目录。
     * @param config 全局文本模型维度。
     * @param workers 按 Rank 排列的两个进程身份。
     * @param sequences 本次前向所用控制序号，与归约检查共用。
     * @param lengths 各次实际执行位置数。
     * @return 依照指令顺序保存的两卡门控前后张量及实际路径。
     */"""
    h, k, layers = (config[key] for key in ("hidden_size", "intermediate_size", "num_hidden_layers"))
    require(len(workers) == 2 and len(lengths) == len(sequences) > 0 and k >= 2 and h > 0 and layers > 0,
            "invalid TP2 model")
    split = (k + 1) // 2
    width = (split, k - split)
    steps = []
    for seq, rows in zip(sequences, lengths):
        current = []
        for rank, local in enumerate(width):
            path = root / str(workers[rank]["pid"]) / str(seq)
            backend = "fused" if rows < 8 else "separate"
            expected = [f"{2 + 2*i} {rows} {h} {local} {backend}" for i in range(layers)]
            lines = (path / "mlp.txt").read_text().splitlines()
            require(lines == expected, f"wrong Gate/Up layout or backend rank={rank} seq={seq}: {lines}")
            file = path / "mlp.bin"
            require(file.stat().st_size == layers * (h + local) * rows * 2, "truncated or extra MLP data")
            # 同一命令的层从页锁定区尾部依次向前写。每层先连续存储全部输入，再存全部输出。
            raw = np.fromfile(file, "<f2").reshape(layers, -1)[::-1]
            require(np.isfinite(raw).all(), "nonfinite Gate/Up")
            current.append((raw[:, :rows*h].reshape(layers, rows, h),
                            raw[:, rows*h:].reshape(layers, rows, local)))
        steps.append((seq, backend, current))

    return steps


def inspect(root, model, config, workers, sequences, lengths):
    """/** 按每条指令在两卡上的实际输入，以独立的全宽权重分别复算各卡门控。 */"""
    steps = read_steps(root, config, workers, sequences, lengths)
    h, k, layers = (config[key] for key in ("hidden_size", "intermediate_size", "num_hidden_layers"))
    split = (k + 1) // 2
    width = (split, k - split)
    get = sources(model)
    checks = []
    for layer in range(layers):
        gate = get(layer, "gate", (k, h))
        up = get(layer, "up", (k, h))
        for seq, backend, current in steps:
            shared = compare(current[0][0][layer], current[1][0][layer])
            for rank, (inputs, outputs) in enumerate(current):
                part = slice(0, split) if rank == 0 else slice(split, k)
                x = inputs[layer].astype(np.float32)
                g, u = x @ gate[part].T, x @ up[part].T
                if backend == "separate":
                    g, u = g.astype(np.float16).astype(np.float32), u.astype(np.float16).astype(np.float32)
                with np.errstate(over="ignore"):
                    y = (g / (1 + np.exp(-g)) * u).astype(np.float16)
                checks.append(dict(layer=layer, rank=rank, sequence=seq, backend=backend, channels=width[rank],
                                   shared_input=shared, **compare(outputs[layer], y)))
        del gate, up
    return checks


def fixture(directory, name, row):
    """/** 小型分片文件与手工逐行点积，独立构造两层、两卡、不等宽及路径异常。 */"""
    rows = {"seven": 7, "eight": 8, "nine": 9, "unexpected_fusion": 8}.get(name, 1)
    k = 5 if name == "uneven" else 4
    h = 3
    config = dict(hidden_size=h, intermediate_size=k, num_hidden_layers=2)
    workers = [dict(pid=20+i, rank=i) for i in (0, 1)]
    row.update(input=config, rows=rows)
    valid = name in ("one", "seven", "eight", "nine", "warning", "uneven", "different_input")
    weights = []
    mapping = {}
    for layer in range(2):
        header, data = {}, bytearray()
        filename = f"layer{layer}.safetensors"
        local = {}
        for part, dtype in (("gate", "BF16"), ("up", "F32" if layer else "F16")):
            key = f"model.layers.{layer}.mlp.{part}_proj.weight"
            w = (np.arange(k*h).reshape(k, h) - 4 + layer) / (16 if part == "gate" else 32)
            if part == "up":
                w = w[::-1]
            local[part] = w
            start = len(data)
            if dtype == "BF16":
                data.extend((w.astype("<f4").view("<u4") >> 16).astype("<u2").tobytes())
            else:
                data.extend(w.astype("<f4" if dtype == "F32" else "<f2").tobytes())
            header[key] = dict(dtype=dtype, shape=[k, h], data_offsets=[start, len(data)])
            mapping[key] = filename
            if layer and part == "up":
                if name == "wrong_weight":
                    header[key]["shape"] = [h, k]
                elif name == "missing_weight":
                    del header[key]
                elif name == "bad_file":
                    mapping[key] = "../x.safetensors"
        meta = json.dumps(header).encode()
        (directory / filename).write_bytes(struct.pack("<Q", len(meta)) + meta + data)
        weights.append(local)
    (directory / "model.safetensors.index.json").write_text(json.dumps(dict(weight_map=mapping)))

    split = (k + 1) // 2
    for rank, (first, end) in enumerate(((0, split), (split, k))):
        path = directory / str(workers[rank]["pid"]) / "12"
        path.mkdir(parents=True)
        lines, chunks = [], []
        for layer, w in enumerate(weights):
            scheme = "fused" if rows < 8 else "separate"
            x = (np.arange(rows*h).reshape(rows, h) + layer + 1) / 16
            if rank and layer and name == "different_input":
                x[0, 0] += 1
            y = []
            for sample in x:
                for i in range(first, end):
                    g = sum(sample * w["gate"][i])
                    u = sum(sample * w["up"][i])
                    y.append(g * u / (1 + math.exp(-g)))
            line = [2 + layer*2, rows, h, end-first, scheme]
            if rank and layer:
                if name in ("warning", "nan"):
                    y[-1] = math.nan if name == "nan" else y[-1] + 1
                for index, field in enumerate(("wrong_sum", "wrong_tokens", "wrong_hidden", "wrong_channel")):
                    if name == field:
                        line[index] += 1
                if name == "wrong_backend":
                    line[-1] = "separate"
                if name == "unexpected_fusion":
                    line[-1] = "fused"
            lines.append(" ".join(map(str, line)))
            chunks.append(x.astype("<f2").tobytes() + np.asarray(y, "<f2").tobytes())

        data = b"".join(reversed(chunks))
        if rank and name == "missing":
            lines.pop()
        if rank and name == "extra":
            data += b"\0"
        if rank and name == "truncated":
            data = data[:-1]
        (path / "mlp.bin").write_bytes(data)
        (path / "mlp.txt").write_text("\n".join(lines) + "\n")

    try:
        checks = inspect(directory, directory, config, workers, [12], [rows])
    except (AssertionError, KeyError) as error:
        if valid:
            raise
        row["rejected"] = str(error)
        return
    row["checks"] = checks
    require(valid and sum(c["failed_elements"] for c in checks) == int(name == "warning") and
            any(c["shared_input"]["failed_elements"] for c in checks) == (name == "different_input"),
            "unexpected Gate/Up comparison")


def probe(args, directory, row, *, peer=False):
    """/** 每个边界用例经正式 TP1 和 TP2 入口生成三个 Token，禁用前缀复用与图回放。 */"""
    if row["case"] in REJECT:
        name = row["case"]
        weight_rows = 3 if name == "reject_odd" else 4
        row.update(backend="process/reject-gate-up", warmup=0, input_shape=[1, 1, 8], weight_shape=[weight_rows, 8])
        np.arange(8, dtype="<f4" if name == "reject_fp32" else "<f2").tofile(directory / "input.bin")
        np.arange(weight_rows*8, dtype="<f2").tofile(directory / "weight.bin")
        cmd = [str(args.build.resolve() / "weaveinfer_qwen35_projection_check"), "--reject-gate-up", str(directory), name]
        result = row["native"] = run_case(name, cmd, directory, 30)
        require(result["status"] == "PASS" and result["backend"] == row["backend"] and
                result.get("reason") == "invalid Qwen3.5 process Gate/Up layout", "missing layout rejection")
        return None, None

    config = json.loads((args.model / "config.json").read_text())
    require(config["model_type"] == "qwen3_5", "requires dense Qwen3.5")
    generate(args, directory, row, prompt_size=int(row["case"].split("_")[1]), trace_mlp=True)
    return args.model.resolve(), config


def audit(directory, model, config, row):
    """/** 分别保留生成验收、逐次归约、指令顺序和门控投影的判定。 */"""
    if row["case"] in REJECT:
        require((directory / "after.bin").read_bytes() == (directory / "input.bin").read_bytes(), "modified input")
        return
    audit_forward(directory, config, row)
    checks = row["gate_up"] = inspect(directory / "sums", model, text_config(config), row["result"]["workers"],
                                      row["sequences"], row["lengths"])
    row["gate_up_status"] = "WARNING" if any(c["failed_elements"] for c in checks) else "PASS"
    row["shared_input_status"] = "WARNING" if any(c["shared_input"]["failed_elements"] for c in checks) else "PASS"


if __name__ == "__main__":
    sys.exit(run_suite("Qwen3.5 稠密 Gate/Up 逐通道对照", FIXTURES, (), DEVICE, fixture, audit, probe=probe, world=2))

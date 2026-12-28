"""在相同激活上核对普通 TP2 的 Down 部分和、单卡完整 MLP 与残差写入。"""
import sys

import numpy as np

from run_forward_plan import audit as audit_forward
from run_http_admission import require
from run_qwen35_batch import run_suite
from run_qwen35_mlp import compare, probe, read_steps, sources
from weaveinfer.qwen3_process_chat import text_config

FIXTURES = ("single", "multi", "uneven", "roundoff", "missing_sum", "missing_state", "partial_row",
            "reversed", "extra_sum", "stale_stage", "double", "omitted", "mismatched_rank", "nonfinite",
            "nonfinite_sum", "bad_reference", "wrong_layer", "no_stage", "wrong_shape", "wrong_rank")
DEVICE = ("prefill_7", "prefill_8", "prefill_9")


def read_projection(path, layers, rows, hidden):
    """/** 依据实际归约计数核对 Down 区间，再按层读取部分和、全组结果、残差输入和输出。 */"""
    expected = []
    for i in range(layers):
        expected.extend([f"{i} before_down {2*i+2} {rows} {hidden}", f"{i} after_down {2*i+3} {rows} {hidden}"])
    require((path / "activations.txt").read_text().splitlines() == expected, "unexpected projection order")

    def load(name, count):
        f = path / name
        require(f.stat().st_size == count * rows * hidden * 4, f"wrong size for {name}")
        data = np.fromfile(f, "<f2").reshape(count, 2, rows, hidden)
        require(np.isfinite(data).all(), f"nonfinite tensor in {name}")
        return data

    states = load("activations.bin", layers)
    sums = load("data.bin", 1 + 2*layers)
    return states, sums[2::2]


def verify_layer(layer, seq, current, data, down, reference):
    """/**
     * 用对应列的 Down 权重核对本卡部分和，单独检查跨卡复制和实际残差关系。
     * @param layer 当前模型层编号。
     * @param seq 两卡已经核对的前向指令编号。
     * @param current 两卡逐层输入和门控后激活。
     * @param data 两卡对应的残差与原始归约记录。
     * @param down 原始 FP16[H,K] 权重提升为 FP32 的矩阵。
     * @param reference 使用同一份归一化输入得到的完整 MLP 结果，不含残差。
     * @return 两卡本层各对照位置的误差，遗漏或重复写入按功能故障处理。
     */"""
    result = []
    begin = 0
    for rank, ((_, activation), (states, sums)) in enumerate(zip(current, data)):
        residual, after = states[layer]
        partial, merged = sums[layer]
        local = activation[layer].astype(np.float32)
        end = begin + local.shape[1]
        expected = (local @ down[:, begin:end].T).astype(np.float16)
        require(np.array_equal(after, np.add(residual, merged, dtype=np.float16)),
                f"invalid residual update rank={rank} layer={layer} sequence={seq}")
        require(np.array_equal(merged, data[0][1][layer, 1]) and np.array_equal(residual, data[0][0][layer, 0]),
                f"rank mismatch layer={layer} sequence={seq}")
        metrics = dict(local=compare(partial, expected), merged=compare(merged, reference),
                       after=compare(after, np.add(residual, reference, dtype=np.float16)))
        status = "WARNING" if any(x["failed_elements"] for x in metrics.values()) else "PASS"
        result.append(dict(layer=layer, sequence=seq, rank=rank, first_column=begin, end=end,
                           numeric_status=status, **metrics))
        begin = end
    require(len(current) == len(data) == len(result) == 2 and begin == down.shape[1], "incomplete TP2 matrix")
    return result


def fixture(directory, name, row):
    """/** 两层独立的二进制分数输入，按全宽矩阵一次相乘获得合成对照。 */"""
    rows = 3 if name == "multi" else 1
    hidden, layers = 4, 2
    widths = [3 if name == "uneven" else 2, 2]
    down = np.arange(hidden*sum(widths), dtype=np.float32).reshape(hidden, -1) / 8
    activations = np.arange(1, 1+layers*rows*sum(widths), dtype=np.float16).reshape(layers, rows, -1) / 16
    full = (activations.astype(np.float32) @ down.T).astype(np.float16)
    records, current = [], []
    np.save(directory / "down.npy", down)
    np.save(directory / "inputs.npy", activations)
    for rank, local in enumerate(np.split(activations, [widths[0]], axis=-1)):
        begin = sum(widths[:rank])
        partial = (local.astype(np.float32) @ down[:, begin:begin+widths[rank]].T).astype(np.float16)
        sums = np.zeros((1 + 2*layers, 2, rows, hidden), "<f2")
        sums[2::2, 0] = partial
        sums[2::2, 1] = full
        states = np.full((layers, 2, rows, hidden), 0.5, "<f2")
        states[:, 1] += full
        lines = ["0 before_down 2", "0 after_down 3", "1 before_down 4", "1 after_down 5"]
        if rank:
            if name == "double":
                states[1, 1] += states[1, 0]
            elif name == "omitted":
                states[1, 1] = full[1]
            elif name == "nonfinite":
                states[1, 1, 0, 0] = np.nan
            elif name == "nonfinite_sum":
                sums[2, 0, 0, 0] = np.inf
            elif name == "mismatched_rank":
                sums[2, 1] += 1
                states[0, 1] += 1
            elif name == "reversed":
                lines.reverse()
            elif name == "extra_sum":
                lines[-1] = "1 after_down 6"
            elif name == "stale_stage":
                lines[-1] = "1 before_down 5"
            elif name == "wrong_layer":
                lines[-1] = "0 after_down 5"
            elif name == "no_stage":
                lines.pop()

        path = directory / str(rank)
        path.mkdir()
        columns = hidden + int(bool(rank and name == "wrong_shape"))
        (path / "activations.txt").write_text("".join(f"{x} {rows} {columns}\n" for x in lines))
        if rank and name == "missing_sum":
            sums = sums[:-1]
        if rank and name == "missing_state":
            states = states[:-1]
        sums.tofile(path / "data.bin")
        raw = states.tobytes()
        (path / "activations.bin").write_bytes(raw[:-1] if rank and name == "partial_row" else raw)
        current.append((None, local))
        records.append(path)
    row.update(shape=[rows, hidden], widths=widths)
    if name == "roundoff":
        full[1, 0, 0] += 1
    if name == "bad_reference":
        full[1, 0, 0] = np.inf
    if name == "wrong_rank":
        records.pop()
    valid = name in ("single", "multi", "uneven", "roundoff")
    try:
        data = [read_projection(path, layers, rows, hidden) for path in records]
        checks = [item for i in range(layers) for item in verify_layer(i, 2, current, data, down, full[i])]
    except AssertionError as error:
        if valid:
            raise
        row["rejected"] = str(error)
        return
    row["checks"] = checks
    require(valid and sum(c["numeric_status"] == "WARNING" for c in checks) == (2 if name == "roundoff" else 0),
            "wrong projection classification")


def audit(directory, model, config, row):
    """/** 正式进程结束后，用一张卡按完整通道单独计算 FP32 对照，保留门控和 Down 的 FP16 边界。 */"""
    import torch

    audit_forward(directory, config, row)
    config = text_config(config)
    h, k, layers = (config[key] for key in ("hidden_size", "intermediate_size", "num_hidden_layers"))
    workers = row["result"]["workers"]
    root = directory / "sums"
    steps = read_steps(root, config, workers, row["sequences"], row["lengths"])
    data = {seq: [read_projection(root / str(w["pid"]) / str(seq), layers, rows, h) for w in workers]
            for seq, rows in zip(row["sequences"], row["lengths"])}
    get = sources(model)
    checks = row["projection"] = []
    row.update(reference_device="cuda:0", reference_backend="PyTorch FP32, TF32 disabled", torch=torch.__version__)
    torch.set_float32_matmul_precision("highest")
    for layer in range(layers):
        gate = torch.from_numpy(get(layer, "gate", (k, h))).to("cuda:0")
        up = torch.from_numpy(get(layer, "up", (k, h))).to("cuda:0")
        down = get(layer, "down", (h, k))
        matrix = torch.from_numpy(down).to("cuda:0")
        for seq, backend, current in steps:
            x = torch.from_numpy(current[0][0][layer].copy()).to("cuda:0", torch.float32)
            g, u = x @ gate.T, x @ up.T
            if backend == "separate":
                g, u = g.half().float(), u.half().float()
            act = (torch.nn.functional.silu(g) * u).half()
            result = (act.float() @ matrix.T).half().cpu().numpy()
            result.tofile(directory / f"reference_down_{seq}_{layer}.bin")
            checks.extend(verify_layer(layer, seq, current, data[seq], down, result))
        del gate, up, matrix, down
    row["projection_status"] = "WARNING" if any(x["numeric_status"] == "WARNING" for x in checks) else "PASS"


if __name__ == "__main__":
    sys.exit(run_suite("双卡 MLP 输出投影、合并与残差", FIXTURES, (), DEVICE, fixture, audit, probe=probe, world=2))

#!/usr/bin/env python3
"""按本地行与路由序号核对 Qwen3.5 MoE 的专家选择、原卡回传和共享分支。"""
from contextlib import ExitStack
import json
import math
import shlex
import struct

from run_qwen35_batch import run_suite
from run_qwen35_moe_shards import setup
from tp_process_utils import isolated_process, wait_case

ACTIVE = {"single": (3,), "split": (3, 2), "packed": (1, 3), "idle": (0, 3), "idle_last": (1, 0),
          "uneven": (3, 0, 1, 2), "remote": (0, 0, 0, 2), "tied": (2, 3), "raw": (1, 2),
          "all_idle": (0, 0), "fault": (1, 2), "mixed": (1, 3), "repeat": (1, 2)}
BAD = ("state_index", "layer_kind", "feed_forward", "owner", "duplicate", "invalid", "padding", "write", "input", "missing", "extra", "error", "nonfinite",
       "slot_alias", "changed_state", "stale_state", "page_leak", "failed_progress", "overbudget")
WARN = ("probability", "expert_value", "merged")
FORMAT = struct.Struct("<I6i6f48e24e48s")


def f16(x):
    """/** 模拟每次矩阵乘法输出到半精度张量的舍入。 */"""
    return struct.unpack("<e", struct.pack("<e", x))[0]


def column(rank, pos):
    """/** 不同卡、不同位置构造独热输入，覆盖跨卡专家和末位专家回绕。 */"""
    return (rank * 3 + pos * 2) % 7


def values(key, shape, tied):
    """/** 构造可手算的稀疏投影矩阵。中间张量仅首通道非零。 */"""
    if key == "gate.weight":
        return [0 if tied else (2 if row == col else int(row == (col + 1) % 7))
                for row in range(7) for col in range(8)]
    if key == "shared_expert_gate.weight":
        return [0.5] * 8
    if len(shape) == 3:
        return [v for expert in range(7)
                for v in values(f"experts.{expert}." + key.split(".")[-1], shape[1:], tied)]
    shared = key.startswith("shared_expert.")
    expert = 0 if shared else int(key.split(".")[1])
    rows, cols = shape
    if "down_proj" in key:
        return [((j + 1) / 8 if shared else (expert + 1) * (j + 1) / 64) if i == 0 else 0
                for j in range(rows) for i in range(cols)]
    up = [0.5 if shared else (i + 1) / 8 for i in range(8)]
    data = [0.0] * (rows * cols)
    if "gate_up_proj" in key:
        data[:8], data[24:32] = [1.0] * 8, up
    else:
        data[:8] = up if "up_proj" in key else [1.0] * 8
    return data


def build(directory, name):
    """/** 改写测试夹具第一层的稀疏权重，保留两类保存格式、真实字节宽度和原始分片索引。 */"""
    setup(directory, {"single": "single", "mixed": "mixed", "split": "split_ep4_rank0"}.get(name, "packed_ep4_rank0"))
    model = directory / "model"
    path = model / "config.json"
    config = json.loads(path.read_text())
    config["text_config"]["norm_topk_prob"] = name != "raw"
    if name == "repeat":
        config["text_config"].update(num_hidden_layers=4, layer_types=["linear_attention", "full_attention"] * 2)
    path.write_text(json.dumps(config))
    for path in model.glob("*.safetensors"):
        blob = bytearray(path.read_bytes())
        end = 8 + struct.unpack_from("<Q", blob)[0]
        for key, part in json.loads(blob[8:end]).items():
            if ".layers.0.mlp." not in key:
                continue
            data = values(key.split(".mlp.")[1], part["shape"], name == "tied")
            fmt = {"F32": "<f", "F16": "<e", "BF16": "<f"}[part["dtype"]]
            start, stop = part["data_offsets"]
            payload = b"".join(struct.pack(fmt, x)[-2 if part["dtype"] == "BF16" else 0:] for x in data)
            if len(payload) != stop - start:
                raise ValueError("bad matrix " + key)
            blob[end + start:end + stop] = payload
        path.write_bytes(blob)
    if name == "repeat":
        index = model / "model.safetensors.index.json"
        mapping = json.loads(index.read_text())
        for part in set(mapping["weight_map"].values()):
            path = model / part
            blob = path.read_bytes()
            end = 8 + struct.unpack_from("<Q", blob)[0]
            header = json.loads(blob[8:end])
            data = bytearray(blob[end:])
            for key, tensor in list(header.items()):
                if ".layers." not in key:
                    continue
                extra = key.replace(".layers.0.", ".layers.2.").replace(".layers.1.", ".layers.3.")
                lo, hi = tensor["data_offsets"]
                header[extra] = dict(tensor, data_offsets=[len(data), len(data) + hi - lo])
                data.extend(data[lo:hi])
                mapping["weight_map"][extra] = part
            encoded = json.dumps(header).encode()
            encoded += b" " * (-len(encoded) % 8)
            path.write_bytes(struct.pack("<Q", len(encoded)) + encoded + data)
        index.write_text(json.dumps(mapping))
    for rank, n in enumerate(ACTIVE[name]):
        data = [float(i == column(rank, pos)) if pos < n else math.nan for pos in range(3) for i in range(8)]
        if name == "fault" and rank == 0:
            data[0] = math.inf
        (directory / f"{rank}.input").write_bytes(struct.pack("<24e", *data))


def reference(directory, name, rank, n):
    """/** 直接由独热位置计算目标路由及专家结果，不读取设备选择或加载顺序。 */"""
    fault = name == "fault" and rank == 0
    ids, scores, experts = [-1] * 6, [0.0] * 6, [0.0] * 48
    output = [struct.unpack("<e", b"ZZ")[0]] * 24
    sigmoid = lambda a: 1 / (1 + math.exp(-a))
    for pos in range(n):
        col = column(rank, pos)
        mixed = [0.0] * 8
        if not fault:
            chosen = [0, 1] if name == "tied" else [col, (col + 1) % 7]
            mass = [1.0, 1.0] if name == "tied" else [math.exp(2), math.exp(1)]
            denominator = sum(mass) + (5 if name == "raw" else 0)
            activation = f16(sigmoid(1) * (col + 1) / 8)
            for j, expert in enumerate(chosen):
                slot = 2 * pos + j
                ids[slot], scores[slot] = expert, mass[j] / denominator
                for i in range(8):
                    value = f16(activation * (expert + 1) * (i + 1) / 64)
                    experts[slot * 8 + i] = value
                    mixed[i] += scores[slot] * value
        for i in range(8):
            shared = 0 if name == "single" else sigmoid(0.5) * f16(f16(sigmoid(1) * 0.5) * (i + 1) / 8)
            output[pos * 8 + i] = f16(mixed[i] + shared) if not fault else math.nan
    return [int(fault), *ids, *scores, *experts, *output, (directory / f"{rank}.input").read_bytes()]


def bindings(name):
    """/** 固定四层示例中两类缓存分别计数，混合示例仅第二层采用稠密前馈。 */"""
    lines = ["0 L 0 0 S", "1 F 0 12 D" if name == "mixed" else "1 F 0 0 S"]
    return lines + (["2 L 1 0 S", "3 F 1 0 S"] if name == "repeat" else [])


def cache_trace(name, rank):
    """/** 独立推算每卡的常驻字节、槽位和页数。换序前后均按 B、A 检查各层的 K、V、窗口和矩阵。 */"""
    layers = 2 if name == "repeat" else 1
    data = [8192 * layers, 384 * layers, 192 * layers, 4, 0, 127, 1, 1, 1, 1]
    for _ in range(2):
        for tag in (32 + rank, 16 + rank):
            for first in (0, 2):
                for i in range(layers):
                    data.extend((tag + 4 * i + first, tag + 4 * i + first + 1))
    data.extend((1, 2, 1, 0, 129, 2, 1))
    data.extend([0] * (2 * layers))
    data.extend((0, 0, 1, 4))
    return data


def audit(directory, name, row):
    """/** 将位置错误、越界写和缺失记录判为功能故障，单独统计有效张量误差。 */"""
    samples = []
    row["ranks"] = []
    for rank, active in enumerate(ACTIVE[name]):
        if (directory / f"{rank}.layers").read_text().splitlines() != bindings(name):
            raise ValueError("invalid MoE layer binding")
        trace = list(map(int, (directory / f"{rank}.cache").read_text().split()))
        if trace != cache_trace(name, rank):
            raise ValueError(f"rank {rank} invalid MoE cache {trace}")
        data = (directory / f"{rank}.output").read_bytes()
        if len(data) != FORMAT.size:
            raise ValueError("wrong result length")
        observed = list(FORMAT.unpack(data))
        target = reference(directory, name, rank, active)
        if observed[:7] != target[:7] or observed[-1] != target[-1]:
            raise ValueError("rank identity, input, routes or error flag")
        if observed[7 + 2 * active:13] != target[7 + 2 * active:13] or observed[13 + 16 * active:61] != target[13 + 16 * active:61]:
            raise ValueError("nonzero padding")
        if observed[61 + 8 * active:-1] != target[61 + 8 * active:-1]:
            raise ValueError("write outside active rows")
        for start, width in ((7, 2), (13, 16), (61, 8)):
            if observed[0] and start == 61:
                continue
            for index in range(start, start + active * width):
                if not math.isfinite(observed[index]):
                    raise ValueError("nonfinite output")
                samples.append(abs(observed[index] - target[index]))
        row["ranks"].append(dict(rank=rank, active=active, ids=observed[1:7], scores=observed[7:13],
                                 failure=observed[0], cache=trace))
    threshold = 0.0005
    failures = sum(v > threshold for v in samples)
    row.update(compared_elements=len(samples), max_abs=max(samples, default=0), mean_abs=sum(samples) / max(1, len(samples)), threshold=threshold,
               failed_elements=failures, numeric_status="WARNING" if failures else "PASS")


def fixture(directory, case, row):
    """/** 用完整交换记录和单点损坏记录验证判读，保留每张卡的输入和输出。 */"""
    name = "uneven" if case in BAD + WARN else case
    build(directory, name)
    for rank, active in enumerate(ACTIVE[name]):
        lines = bindings(name)
        if rank == 2:
            lines[1] = {"state_index": "1 F 1 0 S", "layer_kind": "1 L 0 0 S",
                        "feed_forward": "1 F 0 0 D"}.get(case, lines[1])
        (directory / f"{rank}.layers").write_text("\n".join(lines) + "\n")
        trace = cache_trace(name, rank)
        if rank == 2:
            damage = {"slot_alias": 7, "changed_state": 21, "stale_state": -5, "page_leak": -1,
                      "failed_progress": -3, "overbudget": 0}
            if case in damage:
                trace[damage[case]] ^= 1
        (directory / f"{rank}.cache").write_text(" ".join(map(str, trace)) + "\n")
        result = reference(directory, name, rank, active)
        if rank == 2:
            changes = {"owner": (1, 3), "duplicate": (2, result[1]), "invalid": (1, 7), "padding": (9, 1),
                       "write": (69, 1), "input": (-1, bytes(48)), "error": (0, 1), "nonfinite": (61, math.inf),
                       "probability": (7, 0.5), "expert_value": (13, 9), "merged": (61, 8)}
            if case in changes:
                index, value = changes[case]
                result[index] = value
        payload = FORMAT.pack(*result)
        if rank == 2 and case in ("missing", "extra"):
            payload = payload[:-1] if case == "missing" else payload + b"x"
        (directory / f"{rank}.output").write_bytes(payload)
    try:
        audit(directory, name, row)
    except ValueError as error:
        if case not in BAD:
            raise
        row["detected"] = str(error)
        return
    if case in BAD or (case in WARN) != (row["numeric_status"] == "WARNING"):
        raise ValueError("unexpected decision " + case)


def probe(args, directory, row, *, peer=False):
    """/** 启动独立的各卡进程，任何超时或失败都保留日志并回收本次所有进程组。 */"""
    name = row["case"]
    build(directory, name)
    group(args, directory, row, ACTIVE[name], "weaveinfer_qwen35_moe_routes_check")
    return (name,)


def group(args, directory, row, workers, binary):
    """/** 各卡共享当前用例目录进行组初始化，逐进程记录工作量、返回码和完成凭据。 */"""
    row["workers"] = []
    with ExitStack() as stack:
        processes = []
        for rank, n in enumerate(workers):
            cmd = [str(args.build.resolve() / binary), str(rank), str(len(workers)), str(n)]
            out = stack.enter_context((directory / f"{rank}.stdout.log").open("wb"))
            err = stack.enter_context((directory / f"{rank}.stderr.log").open("wb"))
            proc = stack.enter_context(isolated_process(cmd, stdout=out, stderr=err, cwd=directory))
            processes.append(proc)
            row["workers"].append(dict(rank=rank, pid=proc.pid, command=shlex.join(cmd), cwd=str(directory)))
        for rank, proc in enumerate(processes):
            row["workers"][rank]["exit"] = wait_case(proc, 120)
        if any(w["exit"] for w in row["workers"]):
            raise ValueError("EP worker failure")
    for rank, n in enumerate(workers):
        if f"complete {rank} {len(workers)} {n} " not in (directory / f"{rank}.stdout.log").read_text():
            raise ValueError("missing worker evidence")


if __name__ == "__main__":
    raise SystemExit(run_suite("Qwen3.5 MoE 多进程专家路由与回传", (*ACTIVE, *BAD, *WARN), (), tuple(ACTIVE),
                               fixture, audit, probe=probe, model_free=True, device_warmup=0,
                               device_backend="CUDA C++/NCCL EP1、EP2、EP4"))

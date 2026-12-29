#!/usr/bin/env python3
"""逐次复算单行解码的多卡 FP16 归约，对照相同输入的图回放与普通前向。"""

import json
import re
import struct
import sys

import numpy as np

from run_qwen35_batch import run_suite
from run_qwen35_graph import generate, require
from run_qwen35_tp_graph import audit as audit_generation, build_tp_fixture

HEADER = struct.Struct("=8Q16s")
DEVICE = {f"tp{world}_{name}": (world, length, count) for world in (2, 4)
          for name, length, count in (("short", 1, 4), ("page", 127, 4), ("chunk", 257, 4))}
FIXTURES = {"tp2": "", "tp4": "", "missing": "file set", "unrequested": "file set", "lost_eager": "file set",
            "wrong_rank": "identity", "short_group": "identity", "wrong_epoch": "identity",
            "early_capture": "identity", "false_eager": "identity", "old_context": "identity",
            "old_generation": "identity", "wrong_step": "identity", "short_width": "identity",
            "missing_layer": "identity", "stale_owner": "identity", "truncated": "shape",
            "extra": "shape", "nan_input": "nonfinite", "missing_copy": "nonfinite",
            "warning_output": "", "warning_input": "", "warning_order": "", "wrong_path": "file set",
            "duplicate_root": "file set", "bad_report": "exit", "mismatched_prefix": "no common",
            "different_tail": ""}


def tensor_stats(actual, reference):
    """/** 对连续 FP16 隐藏向量进行精确张量比较，偏差仅作告警，原值保留在二进制证据中。 */"""
    delta = np.abs(actual.astype(np.float64) - reference.astype(np.float64))
    failed = int(np.count_nonzero(delta))
    return dict(max_abs_error=float(delta.max()), mean_abs_error=float(delta.mean()), failed_elements=failed,
                elements=delta.size, threshold=0, numeric_status="WARNING" if failed else "PASS")


def read_step(path, rank, world, epoch, context, position, hidden, calls, owner):
    """/** 核对本地捕获代次和请求身份，按实际提交顺序还原连续的 FP16[次数,输入输出,H]。 */"""
    require(path.stat().st_size == HEADER.size + calls * 4 * hidden, "shape")
    with path.open("rb") as stream:
        header = HEADER.unpack(stream.read(HEADER.size))
        require(header == (rank, world, epoch, context, 1, position, hidden, calls, owner), "identity")
        values = np.fromfile(stream, dtype=np.float16).reshape(calls, 2, hidden)
    require(np.isfinite(values).all(), "nonfinite")
    return values


def read_run(path, world, positions, hidden, calls, side):
    """/** 要求每个真实 Decode 位置恰有一份证据，各卡捕获次数与预热收敛轮数一致。 */"""
    sample, = path.glob("sample_*_1_1.bin")
    match = re.fullmatch(r"sample_(\d+)_1_1.bin", sample.name)
    require(match, "context")
    context = int(match[1])
    with sample.open("rb") as stream:
        owner = stream.read(16)
    epoch = len(side["warmup"][0]) if path.name == "graph" else 0
    expected = {f"sums_{context}_1_{position}.bin" for position in positions}
    require(not any(path.glob("sums_*")), "file set")
    peers = [path / f"rank_{rank}" for rank in range(world)]
    for peer in peers:
        require({f.name for f in peer.glob("sums_*")} == expected, "file set")
    for position in positions:
        yield np.stack([read_step(peer / f"sums_{context}_1_{position}.bin", rank, world, epoch, context,
                                  position, hidden, calls, owner) for rank, peer in enumerate(peers)])


def compare_sums(directory, row, world, positions, layers, hidden):
    """/** 复算每卡 SUM 并逐序对照。任一输入前缀分歧后，后续两条路径的隐藏向量不再直接比较。 */"""
    require(world in (2, 4) and layers > 0 and hidden > 0 and positions, "shape")
    stages = ["embedding"] + [f"{i}_{part}" for i in range(layers) for part in ("attention", "mlp")]
    runs = [read_run(directory / label, world, positions, hidden, len(stages), row[label])
            for label in ("eager", "graph")]
    results = row["tensors"] = []
    row["skipped_positions"] = []
    for step, (position, eager, graph) in enumerate(zip(positions, *runs, strict=True), 1):
        same = row["eager"]["token_ids"][:step] == row["graph"]["token_ids"][:step]
        if not same:
            row["skipped_positions"].append(position)
        for stage, name in enumerate(stages):
            metadata = dict(stage=name, position=position, index=stage, shape=[1, 1, hidden])
            for mode, values in (("eager", eager), ("graph", graph)):
                # FP64 精确累加再转回 FP16。多卡 NCCL 归约顺序允许产生数值告警。
                reference = values[:, stage, 0].sum(axis=0, dtype=np.float64).astype(np.float16)
                require(np.isfinite(reference).all(), "nonfinite reference")
                for rank in range(world):
                    results.append(dict(**metadata, kind=mode + "_sum", rank=rank,
                                        **tensor_stats(values[rank, stage, 1], reference)))
            if same:
                for rank in range(world):
                    for index, kind in enumerate(("contribution", "result")):
                        results.append(dict(**metadata, kind=kind, rank=rank,
                                            **tensor_stats(graph[rank, stage, index], eager[rank, stage, index])))
    require(len(row["skipped_positions"]) < len(positions), "no common decode input")
    row["numeric_status"] = "WARNING" if any(r["failed_elements"] for r in results) else "PASS"


def audit(directory, request, world, vocab, decode, layers, hidden, row):
    """/** 保留独立的生成三级结论和归约张量检查。路径与进度核验始终先于张量比较。 */"""
    audit_generation(directory, request, world, vocab, decode, row)
    start = len(request["token_ids"])
    positions = range(start, start + request["max_new_tokens"] - 1)
    compare_sums(directory, row, world, positions, layers, hidden)


def probe(args, directory, row, *, peer=False):
    """/** 同组设备运行原生生成入口，两次运行只切换图模式。 */"""
    world, length, count = DEVICE[row["case"]]
    request, vocab, decode = generate(args, directory, row, (length, count), ",".join(map(str, range(world))), sums=True)
    config = json.loads((args.model / "config.json").read_text())
    text = config.get("text_config", config)
    row["world"] = world
    return request, world, vocab, decode, text["num_hidden_layers"], text["hidden_size"]


def build_sums(directory, world, name):
    """/** 模拟两层的 5 次求和。只改动一张卡的一步，数值偏差和证据缺失分开判断。 */"""
    for label in ("eager", "graph"):
        path = directory / label
        graph = label == "graph"
        epoch = 2 if graph else 0
        for position in (1, 2):
            local = np.arange(world * 5 * 8, dtype=np.float16).reshape(world, 5, 8) + position
            for rank in range(world):
                peer = path / f"rank_{rank}"
                target = peer / f"sums_1_1_{position}.bin"
                values = np.stack((local[rank], local.sum(axis=0)), axis=1)
                header = [rank, world, epoch, 1, 1, position, 8, 5, bytes([1]) * 16]
                fault = name if rank and position == 2 and graph == (name not in ("false_eager", "lost_eager")) else ""
                if fault in ("missing", "lost_eager"):
                    continue
                if fault in ("unrequested", "duplicate_root"):
                    ((path if fault == "duplicate_root" else peer) / "sums_1_1_3.bin").touch()
                if fault == "wrong_path":
                    target = peer / "sums_1_2_2.bin"
                invalid = {"wrong_rank": (0, 0), "short_group": (1, 1), "wrong_epoch": (2, 0), "early_capture": (2, 1),
                           "false_eager": (2, 1), "old_context": (3, 2), "old_generation": (4, 3),
                           "wrong_step": (5, 1), "short_width": (6, 7), "missing_layer": (7, 4),
                           "stale_owner": (8, bytes(16))}
                if fault in invalid:
                    index, value = invalid[fault]
                    header[index] = value
                if fault in ("nan_input", "missing_copy"):
                    values[-1, int(fault == "missing_copy")] = np.nan
                if fault in ("warning_input", "warning_output"):
                    values[2, int(fault == "warning_output"), 0] += 1
                if fault == "warning_order":
                    values[[1, 2]] = values[[2, 1]]
                raw = HEADER.pack(*header) + values.tobytes()
                target.write_bytes(raw[:-1] if fault == "truncated" else raw + bytes(int(fault == "extra")))


def fixture(directory, name, row):
    """/** 在完整的进程组模拟记录上检查路径、张量异常和告警保留。 */"""
    request, world = build_tp_fixture(directory, "tp4" if name == "tp4" else "tp2", row)
    build_sums(directory, world, name)
    try:
        if name == "bad_report":
            row["graph"]["exit_code"] = 1
        audit(directory, request, world, 8, str, 2, 8, row)
        if name in ("mismatched_prefix", "different_tail"):
            row["graph"]["token_ids"][int(name == "different_tail")] = 1
            compare_sums(directory, row, world, (1, 2), 2, 8)
    except ValueError as exc:
        if not FIXTURES[name] or FIXTURES[name] not in str(exc):
            raise
        row["expected_error"] = str(exc)
    else:
        require(not FIXTURES[name], "unexpected acceptance")
        require((row["numeric_status"] == "WARNING") == name.startswith("warning_"), "numeric verdict")
        require(row["skipped_positions"] == ([2] if name == "different_tail" else []), "prefix coverage")
        require(len(row["tensors"]) == (30 if name == "different_tail" else 40) * world, "comparison coverage")


if __name__ == "__main__":
    sys.exit(run_suite("稠密 TP 单行解码的图内归约", FIXTURES, (), DEVICE, fixture, audit, probe=probe,
                       device_backend="process/TP2,TP4 eager + graph NCCL"))

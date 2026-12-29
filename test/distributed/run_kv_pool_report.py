#!/usr/bin/env python3
"""独立核对同页长的 K/V 容量扩展，主机模式另走正式加载和调度器。"""
import json
import struct

from run_http_admission import require
from run_process_tp import run_case
from run_qwen35_batch import run_suite
from run_qwen35_validation import check_fixture, fixture as checkpoint

FAULTS = {"linear": "layout", "extra": "layout", "repeat": "order", "mixed": "mixed",
          "empty": "length", "count": "length", "short": "length", "min": "minimum", "huge": "overflow"}
CASES = tuple(f"{name}_tp{world}" for name in ("keys", "values") for world in (1, 2, 4)) + tuple(
    f"{name}_tp2" for name in FAULTS)
LAYER = struct.Struct("<IQQ")


def inspect(payload, layers):
    """/** 解码单卡独立容量证据，验证长度、层号、池上限与卡内最小值。 */"""
    tag, limit = struct.unpack_from("<4sQ", payload)
    require(tag == b"KVP1", "unexpected common capacity")
    if len(payload) == 12:
        return None
    tag, count = struct.unpack_from("<4sI", payload, 12)
    require(tag == b"KPL1", "unexpected pool extension")
    if not count or len(payload) != 20 + count * LAYER.size:
        raise ValueError("length")
    pairs = list(LAYER.iter_unpack(payload[20:]))
    indices = [x[0] for x in pairs]
    if indices != sorted(set(indices)):
        raise ValueError("order")
    if indices != layers:
        raise ValueError("layout")
    values = [v for _, k, value in pairs for v in (k, value)]
    if max(values) > (2**31 - 1) // 128:
        raise ValueError("overflow")
    if min(values) != limit:
        raise ValueError("minimum")
    return pairs


def fixture(directory, name, row):
    """/** 使用实际测试权重的层配置构造模拟明细。按单个池判断边界，不合并其他池余量。 */"""
    mode, world = name.split("_tp")
    world = int(world)
    model = directory / "model"
    checkpoint(model, world, "valid")
    row.update(check_fixture(model, world, "valid"))
    config = json.loads((model / "config.json").read_text())["text_config"]
    layers = [i for i, kind in enumerate(config["layer_types"]) if kind == "full_attention"]
    require(layers == [1], "fixture layer mismatch")
    frames = []
    for rank in range(world):
        last = rank + 1 == world
        limit = 16 if last else 21
        common = struct.pack("<4sQ", b"KVP1", limit)
        pairs = [(1, limit, limit + 2)] if mode == "keys" else [(1, limit + 2, limit)]
        fault = mode if last else ""
        if fault == "linear":
            pairs = [(0, 18, 16)]
        if fault in ("extra", "repeat"):
            pairs.append((2 if fault == "extra" else 1, 16, 16))
        if fault == "min":
            pairs = [(1, 18, 15)]
        if fault == "huge":
            pairs = [(1, 2**56, 16)]
        count = {"empty": 0, "count": 2**31 - 1}.get(fault, len(pairs))
        data = common + struct.pack("<4sI", b"KPL1", count) + b"".join(LAYER.pack(*pair) for pair in pairs)
        if fault == "mixed":
            data = common
        if fault == "short":
            data = data[:-1]
        (directory / f"rank{rank}.bin").write_bytes(data)
        frames.append(data)
    try:
        decoded = [inspect(data, layers) for data in frames]
        if any(item is None for item in decoded):
            raise ValueError("mixed")
    except ValueError as error:
        require(FAULTS.get(mode) == str(error), f"unexpected error {error}")
        row["detected"] = str(error)
        return
    require(mode not in FAULTS, "invalid evidence accepted")
    row["pools"] = decoded
    for tokens, allowed in ((2048, True), (2049, False)):
        need = (tokens + 127) // 128
        require(all(k >= need and v >= need for report in decoded for _, k, v in report) == allowed,
                f"wrong page limit at {tokens}")


def probe(args, directory, row, *, peer=False):
    """/** 使用已有主机检查器执行真实分片读取、协议解码、回滚以及入队前核算。 */"""
    mode, world = row["case"].split("_tp")
    model = directory / "model"
    checkpoint(model, int(world), "valid")
    row.update(check_fixture(model, int(world), "valid"))
    cmd = [str(args.build.resolve() / "weaveinfer_qwen35_validation_check"), str(model), world, "pool_" + mode]
    result = row["native"] = run_case(row["case"], cmd, directory, 30)
    require(result["status"] == "PASS" and result.get("backend") == "process/host-validation",
            result.get("reason", "wrong validation path"))


if __name__ == "__main__":
    raise SystemExit(run_suite("逐层 K/V 容量回执", CASES, CASES, (), fixture, None, probe=probe))

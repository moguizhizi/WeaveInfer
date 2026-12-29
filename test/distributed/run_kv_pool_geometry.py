#!/usr/bin/env python3
"""独立核对逐层页长回执和逻辑记账边界，主机模式另走 C++ 协议、调度及模型加载校验。"""
import struct

from run_http_admission import require
from run_process_tp import run_case
from run_qwen35_batch import run_suite
from run_qwen35_moe_forward import weights
from run_qwen35_validation import check_fixture, fixture as checkpoint

HEADER = struct.Struct("<4sQ4sI")
LEGACY = struct.Struct("<IQQ")
SIZED = struct.Struct("<IQQII")
FAULTS = dict(zero="zero", odd="width", oversize="width", short="length", count="length", repeat="order",
              overflow="overflow", inexact="minimum", shortage="minimum", partial="zero")
CASES = tuple(f"{kind}_tp{world}" for kind in ("keys", "values", "legacy") for world in (1, 2, 4)
              if kind != "legacy" or world > 1) + tuple(f"{kind}_tp2" for kind in FAULTS)
HOST = (*CASES, "dense_tp2", "moe_tp1")


def frame(kind, last):
    """/** 生成单卡容量段。较小的物理页需要更多页才能覆盖同一份历史。 */"""
    pages = 16 if last else 21
    if kind == "legacy" and not last:
        return (HEADER.pack(b"KVP1", pages, b"KPL1", 2) + LEGACY.pack(1, pages, pages + 1) +
                LEGACY.pack(3, pages + 2, pages))
    first = [1, pages * 4 + 1, pages * 2 + 1, 32, 64]
    second = [3, pages * 2, pages + 1, 64, 128]
    if not last:
        first = [1, pages * 8, pages * 4, 16, 32]
    if kind == "values":
        second = [3, pages + 1, pages * 8, 128, 16]
    if last:
        if kind == "zero":
            first[4] = 0
        if kind == "odd":
            first[3] = 3
        if kind == "oversize":
            first[3] = 256
        if kind == "repeat":
            second[0] = 1
        if kind == "overflow":
            first[1] = (2**31 - 1) // first[3] + 1
        if kind == "inexact":
            second[1] += 1
        if kind == "shortage":
            first[2] -= 2
        if kind == "partial":
            first[3] = 0
    count = 255 if last and kind == "count" else 2
    data = HEADER.pack(b"KVP1", pages, b"KPL2", count) + SIZED.pack(*first) + SIZED.pack(*second)
    return data[:-1] if last and kind == "short" else data


def inspect(data):
    """/** 用独立的大整数乘法检查真实 Token 上限，避免与 C++ 整数商判定共用同一算法。 */"""
    name, pages, tag, count = HEADER.unpack_from(data)
    require(name == b"KVP1" and tag in (b"KPL1", b"KPL2"), "tag")
    fmt = LEGACY if tag == b"KPL1" else SIZED
    if not count or len(data) != HEADER.size + fmt.size * count:
        raise ValueError("length")
    previous, pools = -1, []
    for layer, k, v, *sizes in fmt.iter_unpack(data[HEADER.size:]):
        if layer <= previous:
            raise ValueError("order")
        previous = layer
        for label, limit, width in zip(("K", "V"), (k, v), sizes or (128, 128)):
            if not width:
                raise ValueError("zero")
            if 128 % width:
                raise ValueError("width")
            if limit * width > 2**31 - 1:
                raise ValueError("overflow")
            pools.append(dict(layer=layer, part=label, limit=limit, width=width))
    if min(p["limit"] * p["width"] for p in pools) != pages * 128:
        raise ValueError("minimum")
    return pools


def fixture(directory, name, row):
    """/** 检查 TP 全卡约束和 EP 单一归属卡约束，任一池不足都不能借用另一池的余量。 */"""
    kind, world = name.split("_tp")
    world = int(world)
    cards = row["cards"] = []
    for rank in range(world):
        data = frame(kind, rank + 1 == world)
        (directory / f"rank_{rank}.bin").write_bytes(data)
        try:
            cards.append(inspect(data))
        except ValueError as error:
            require(rank + 1 == world and str(error) == FAULTS.get(kind), f"unexpected rejection {error}")
            row["detected"] = str(error)
            return
    require(kind not in FAULTS, "accepted invalid report")
    for tokens in (2047, 2048, 2049, 2688, 2689):
        fits = [all((tokens + p["width"] - 1) // p["width"] <= p["limit"] for p in card) for card in cards]
        require(all(fits) == (tokens <= 2048), "TP capacity")
        require(any(fits) == (tokens <= (2688 if world > 1 else 2048)), "EP capacity")
        row[str(tokens)] = fits


def probe(args, directory, row, *, peer=False):
    """/** 公共路径调用正式协议和入队检查。两类模型的反例另用真实主机分片校验及卸载回调。 */"""
    kind, world = row["case"].split("_tp")
    model = directory / "model"
    mode = "sized_" + kind
    if kind == "moe":
        weights(directory, "packed")
        command = [str(args.build.resolve() / "weaveinfer_qwen35_moe_report_check"), str(model), "physical_pages"]
        result = row["native"] = run_case(row["case"], command, directory, 30, parse_json=False)
        stdout = (directory / f"{row['case']}.stdout.log").read_text()
        require(result["status"] == "PASS" and stdout.splitlines() == ["REJECTED physical_pages 1"],
                "MoE page length mismatch or wrong unload count")
        return
    if kind == "dense":
        checkpoint(model, int(world), "valid")
        row.update(check_fixture(model, int(world), "valid"))
        mode = "pool_sized_dense"
    command = [str(args.build.resolve() / "weaveinfer_qwen35_validation_check"), str(model), world, mode]
    result = row["native"] = run_case(row["case"], command, directory, 30)
    require(result["status"] == "PASS" and result.get("backend") == "process/host-validation",
            result.get("reason", "wrong validation path"))


if __name__ == "__main__":
    raise SystemExit(run_suite("逐层物理页长与常驻预算", CASES, HOST, (), fixture, None, probe=probe))

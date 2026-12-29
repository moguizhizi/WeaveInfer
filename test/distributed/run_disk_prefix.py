#!/usr/bin/env python3
"""稠密进程的磁盘前缀配置、原生读写保护与 TP2 目标页归属分别验收。"""

import argparse
import sys
from unittest.mock import patch

from generation_alignment import compare_generation_top5
from run_host_prefix import audit, capture, compare_state
from run_process_tp import run_case
from run_qwen35_batch import run_suite
from run_qwen35_prefix import fixture as entry
from run_qwen35_tp_session import require
from weaveinfer import hicache

ENTRY = tuple("resident_prefix_host_disk_" + name for name in ("single", "tp2", "missing", "partial"))
BAD = {
    "missing_dir": "disk-dir", "relative": "disk-dir", "unknown": "disk-dir", "nul": "disk-dir",
    "missing_bytes": "disk-bytes", "negative": "disk-bytes", "zero": "disk-bytes", "overflow": "disk-bytes",
    "boolean": "disk-bytes", "disabled": "write-through", "write_back": "write-through",
    "off": "requires prefix", "too_small": "all local workers", "unsupported": "Qwen3.5 dense TP or single-GPU MoE",
}
HOST = ("roundtrip", "collision", "position", "missing", "state", "layout", "wrapped", "oversize",
        "short_read", "corrupt", "clear", "pinned", "released", "quota", "zero_host", "invalid_path")
DEVICE = ("full", "partial", "different")
DAMAGED = ("absent", "extra", "uuid", "generation", "handle", "boundary", "targets", "source", "snapshot")


def receipts(root, row):
    """/** 核对实际已提交的回载，磁盘页数必须是缺失页数的子集，不能额外计入目标页。 */"""
    for source in row["sources"]:
        folder = root / ("rank_%d" % source["rank"])
        expected = {"disk_3.txt"} if source["host_state"] else set()
        if {p.name for p in folder.glob("disk_*")} != expected:
            raise ValueError("unexpected disk receipt set")
        if expected:
            fields = (folder / "disk_3.txt").read_text().split()
            pages = str(source["reloaded"])
            if fields != [row["result"]["uuid"], "1", "3", "256", pages, pages, "1"]:
                raise ValueError("wrong disk receipt")
            source.update(disk_pages=int(fields[5]), disk_snapshot=True)


def fixture(directory, name, row):
    """/** 先走服务参数和逐卡能力核对，另用合成文件验证证据损坏的拒绝。 */"""
    if name in ENTRY:
        devices = (0,) if name.endswith("single") else (1, 0)
        invalid = {f"host_disk_{key}": "invalid model features" for key in ("missing", "partial")}
        with patch.object(hicache, "available_host_bytes", return_value=64 << 30):
            entry(directory, name, row, devices=devices, invalid=invalid)
        return

    if name in DAMAGED or name == "accepted":
        key = "a" * 32
        row.update(result=dict(uuid=key), sources=[dict(rank=0, reloaded=1, host_state=True),
                                                  dict(rank=1, reloaded=0, host_state=False)])
        for rank in range(2):
            (directory / f"rank_{rank}").mkdir()
        fields = [key, "1", "3", "256", "1", "1", "1"]
        if name in DAMAGED[2:]:
            fields[DAMAGED.index(name) - 2] = "0"
        if name != "absent":
            (directory / "rank_0/disk_3.txt").write_text(" ".join(fields))
        if name == "extra":
            (directory / "rank_1/disk_3.txt").write_text(" ".join(fields))
        try:
            receipts(directory, row)
        except ValueError as error:
            require(name != "accepted" and "disk receipt" in str(error), "unexpected disk verdict")
            row["detected"] = str(error)
            return
        require(name == "accepted", "damaged disk evidence accepted")
        return

    parser = argparse.ArgumentParser()
    hicache.add_arguments(parser)
    args = parser.parse_args(["--enable-hierarchical-cache", "--hicache-disk-dir", str(directory.resolve()),
                              "--hicache-disk-bytes", "4294967297"])
    args.hicache_disk_dir = dict(missing_dir=None, relative=".", unknown=str(directory / "absent"),
                                 nul="/a\0b").get(name, args.hicache_disk_dir)
    args.hicache_disk_bytes = dict(missing_bytes=None, negative=-1, zero=0, overflow=1 << 63,
                                   boolean=True, too_small=1).get(name, args.hicache_disk_bytes)
    if name == "disabled":
        args.enable_hierarchical_cache = False
    if name == "off":
        args.prefix_cache = "false"
    if name == "write_back":
        args.hicache_write_policy = "write_back"
    try:
        hicache.startup_config(args, 2, allow_disk=name != "unsupported")
    except ValueError as error:
        require(BAD[name] in str(error), "unexpected rejection")
        row["detected"] = str(error)
        return
    raise AssertionError("accepted invalid disk configuration")


def probe(args, directory, row, *, peer=False):
    """/** 用已经存在的 C++ 主机产物执行单项检查，不触发构建。 */"""
    if args.model:
        return (args,)
    name = row["case"]
    command = [str(args.build.resolve() / "weaveinfer_disk_prefix_check"), name, str(directory.resolve())]
    result = run_case(name, command, directory, 30, parse_json=False)
    row["native"] = result
    require(result["status"] == "PASS" and "DISK_PASS " + name in
            (directory / f"{name}.stdout.log").read_text().splitlines(), "missing disk verdict")


def device(directory, args, row):
    """/** 以 TP2 正式回载和清理后的冷请求对照，除生成外还须逐字节一致地恢复三类缓存。 */"""
    name = row["case"]
    layers = capture(directory, args, row, name, disk=True)
    require("disk_prefix" in row["ready"]["model_features"]["common"], "inactive disk backend")
    root = directory / "trace"
    audit(root, row, layers, name)
    receipts(root, row)
    for source in row["sources"]:
        source["compared_snapshot_bytes"] = compare_state(root / ("rank_%d" % source["rank"]), row)
    row["comparison"] = compare_generation_top5(row["result"], row["reference"])
    require(row["comparison"]["status"] == "PASS", "generation mismatch")


if __name__ == "__main__":
    sys.exit(run_suite("磁盘前缀回载和目标页预算", (*ENTRY, *BAD, *DAMAGED, "accepted"), HOST, DEVICE,
                       fixture, device, probe=probe, world=2))

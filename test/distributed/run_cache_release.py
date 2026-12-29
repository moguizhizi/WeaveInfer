#!/usr/bin/env python3
"""分别检查卸载记录判读、主机归还规则和原进程内两次实际显存归还。"""

import json
import re

import run_model_lifetime as lifetime
from run_process_tp import run_case
from run_qwen35_batch import run_suite


HOST = tuple("release_" + key for key in (
    "ok", "other", "empty", "duplicate", "null", "zero", "overflow", "mode", "short", "busy",
    "device", "failed", "repeat", "repeat_pool", "missing"))
HELD = re.compile(r"QWEN35_CACHE_HELD cycle=(\d+) rank=(\d+) kv=(\d+) conv=(\d+) recurrent=(\d+)")
RELEASE = re.compile(r"QWEN35_CACHE_RELEASE rank=(\d+) kv=(\d+) conv=(\d+) recurrent=(\d+) "
                     r"direct=(\d+) pooled=(\d+) allocations=(\d+)")
FIXTURES = {
    "one": "", "two": "", "missing": "incomplete", "extra": "incomplete", "rank": "rank",
    "duplicate": "rank", "cycle": "cycle", "wrong_order": "held", "truncated": "release",
    "old": "held", "kv": "inventory", "conv": "inventory", "recurrent": "inventory",
    "direct": "accounting", "pooled": "accounting", "count": "accounting", "no_pool": "accounting",
    "zero": "empty", "overflow": "overflow", "cross_rank": "inventory", "lost_cycle": "incomplete",
}


def check_release(components, held, expected_count):
    """/**
     * 按缓存类型分别对账，直接释放和池内归还不能互相抵消。
     * @param components 去掉卡号后的实际归还记录。
     * @param held 卸载前查询的三种缓存容量，单位字节。
     * @param expected_count 按层数和常驻槽位推算出的独立分配数。
     * @return 返回已验证的分类字节和地址数量。
     */"""
    kv, conv, recurrent, direct, pooled, count = components
    if [kv, conv, recurrent] != held:
        raise ValueError("inventory mismatch")
    if direct != kv or pooled != conv + recurrent or count != expected_count:
        raise ValueError("wrong cache accounting")
    return dict(direct=direct, pooled=pooled, allocations=count)


def audit(lines, world, layers, row):
    """/**
     * 按两次卸载的时间窗口关联各卡记录，同一窗口允许任意归还顺序。
     * @param lines 检查器和 Worker 共用的标准错误日志。
     * @param world 单卡或双卡 TP。
     * @param layers 读取自稠密模型配置的层数，本用例只使用一个状态槽且不发布前缀。
     * @param row 保存原始审计行和逐轮逐卡的核对结果。
     */"""
    logs = row["cache_events"] = [line for line in lines if "QWEN35_CACHE_" in line]
    if len(logs) != 4 * world:
        raise ValueError("incomplete cache records")
    cycles = row["releases"] = []
    for cycle in range(2):
        current = {}
        cycles.append(current)
        start = cycle * world * 2
        for i in range(world):
            match = HELD.fullmatch(logs[start + i])
            if not match:
                raise ValueError("invalid held record")
            step, rank, *sizes = map(int, match.groups())
            if step != cycle:
                raise ValueError("wrong cycle")
            if rank >= world or rank in current:
                raise ValueError("bad held rank")
            if not all(sizes):
                raise ValueError("empty cache")
            if sum(sizes) > 2**64 - 1:
                raise ValueError("cache overflow")
            current[rank] = {"bytes": sizes}
        for i in range(world):
            match = RELEASE.fullmatch(logs[start + world + i])
            if not match:
                raise ValueError("invalid release record")
            rank, *components = map(int, match.groups())
            if rank not in current or "direct" in current[rank]:
                raise ValueError("bad release rank")
            current[rank].update(check_release(components, current[rank]["bytes"], 2 * layers))


def fixture(directory, name, row):
    """/** 单独破坏一处证据，两轮使用不同容量以检出过期记录。 */"""
    world = 1 if name == "one" else 2
    logs = []
    for step in range(2):
        for rank in range(world):
            logs.append(f"QWEN35_CACHE_HELD cycle={step} rank={rank} kv={100+step} conv={20+rank} recurrent=80")
        for rank in reversed(range(world)):
            logs.append(f"QWEN35_CACHE_RELEASE rank={rank} kv={100+step} conv={20+rank} recurrent=80 "
                        f"direct={100+step} pooled={100+rank} allocations=8")
    changes = {
        "rank": (0, "rank=0", "rank=2"), "duplicate": (3, "rank=0", "rank=1"),
        "cycle": (5, "cycle=1", "cycle=0"), "truncated": (7, " allocations=8", ""),
        "old": (0, "HELD", "UNKNOWN"), "kv": (2, "kv=100", "kv=101"),
        "conv": (3, "conv=20", "conv=21"), "recurrent": (7, "recurrent=80", "recurrent=79"),
        "direct": (7, "direct=101", "direct=100"), "pooled": (2, "pooled=101", "pooled=102"),
        "count": (6, "allocations=8", "allocations=6"), "zero": (5, "conv=21", "conv=0"),
        "overflow": (1, "kv=100", f"kv={2**64-1}"),
    }
    if name in changes:
        idx, before, after = changes[name]
        logs[idx] = logs[idx].replace(before, after)
    elif name == "missing":
        logs.pop()
    elif name == "extra":
        logs.append(logs[-1])
    elif name == "lost_cycle":
        del logs[4:]
    elif name == "wrong_order":
        logs[1], logs[2] = logs[2], logs[1]
    elif name == "cross_rank":
        logs[2] = logs[2].replace("rank=1", "rank=0")
        logs[3] = logs[3].replace("rank=0", "rank=1")
    elif name == "no_pool":
        logs[3] = logs[3].replace("direct=100 pooled=100", "direct=200 pooled=0")
    try:
        audit(logs, world, 4, row)
    except ValueError as error:
        if not FIXTURES[name] or FIXTURES[name] not in str(error):
            raise
        row["reason_checked"] = str(error)
        return
    if FIXTURES[name]:
        raise ValueError(f"{name}: invalid evidence accepted")


def probe(args, directory, row, *, peer=False):
    """/** 主机模式核对记录判定，设备模式复用原进程重载检查器的正式进程组路径。 */"""
    name = row["case"]
    if name in lifetime.DEVICE:
        spec = lifetime.probe(args, directory, row)
        config = json.loads((args.model / "config.json").read_text())
        return (*spec, config.get("text_config", config)["num_hidden_layers"])

    cmd = [str(args.build.resolve() / "weaveinfer_model_lifetime_check"), name]
    native = row["native"] = run_case(name, cmd, directory, 30, parse_json=False)
    result = row["result"] = (directory / f"{name}.stdout.log").read_text()
    expected = "RELEASED" if name in ("release_ok", "release_other") else "UNCONFIRMED"
    if native["status"] != "PASS" or result != expected + "\n":
        raise ValueError(f"{name}: wrong ledger result {result!r}")


def verify_device(directory, name, output, layers, row):
    """/** 同时核对两轮实际生成、进程身份、卸载前缓存读数及逐卡归还记录。 */"""
    lifetime.verify_device(directory, name, output, row)
    logs = (directory / f"{name}.stderr.log").read_text().splitlines()
    audit(logs, lifetime.DEVICE[name], layers, row)


if __name__ == "__main__":
    raise SystemExit(run_suite("稠密模型卸载时的缓存归还", FIXTURES, HOST, tuple(lifetime.DEVICE),
                               fixture, verify_device, probe=probe, device_backend="process/TP1-TP2",
                               device_warmup=0))

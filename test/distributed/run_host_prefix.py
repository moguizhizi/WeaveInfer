#!/usr/bin/env python3
"""Qwen3.5 稠密进程的 CPU 前缀恢复。配置、位置协商和 TP2 真机证据分开验收。"""

import json
import os
import struct
import sys
from unittest.mock import patch

from generation_alignment import compare_generation_top5
from run_qwen35_batch import run_suite
from run_qwen35_prefix import fixture as entry, options, probe, request
from run_qwen35_progress import RANGE
from run_qwen35_tp_eviction import forward_pages, mask
from weaveinfer.util import make_normal_llm_model

ENTRY = tuple("resident_prefix_host_" + name for name in ("single", "tp2", "selective", "disabled", "writeback"))
HOST = ("host_longer", "host_resident", "host_common", "host_forged", "host_empty")
# 每卡容量、异前缀压力请求长度、仅淘汰本卡线性快照的边界。起始前缀固定为两整页。
CASES = {
    "full": ((16, 16), 2047, (0, 0)),
    "selective": ((16, 16), 2047, (0, 0)),
    "partial": ((16, 16), 1920, (0, 0)),
    "different": ((16, 18), 1920, (0, 0)),
    "state_only": ((18, 18), 129, (0, 256)),
    "gpu_first": ((18, 18), 129, (0, 0)),
}
BAD = {
    "no_rank": "missing rank", "no_reload": "host files", "extra_reload": "host files",
    "stale": "host receipt", "duplicate": "host receipt", "no_state": "host receipt",
    "wrong_kept": "host receipt", "wrong_limit": "capacity", "wrong_request": "identity",
    "bad_length": "progress", "wrong_page": "changed prefix", "write_alias": "KV mapping",
    "missing_forward": "missing forward", "incorrect_mask": "positions", "late_hit": "positions",
    "missed_clear": "progress", "modified": "payload", "truncated": "payload", "wrong_input": "payload",
}
SEED = [11 + i % 27 for i in range(256)]


def requests(scenario, pressure):
    """/** 选择性写穿在第二次命中显存后才备份。返回各请求的输入长度和应恢复的前缀长度。 */"""
    warm = [("reuse", 257, 256)] if scenario == "selective" else []
    return [("seed", 256, 0), *warm, ("pressure", pressure, 0), ("result", 257, 256), ("reference", 257, 0)]


def compare_state(folder, row):
    """/** 首段一次完成两页。逐字节比较同卡同一位置的输入、KV、窗口、矩阵和转置位。 */"""
    with (folder / "progress_1_1_0_256_prefill.bin").open("rb") as source, (
            folder / "restore_3_1.bin").open("rb") as restored:
        for stream, name, handle in ((source, "seed", 1), (restored, "result", 3)):
            if stream.read(RANGE.size) != RANGE.pack(bytes.fromhex(row[name]["uuid"]), handle, 1, 0, 256):
                raise ValueError("snapshot identity")
            if stream.read(1024) != struct.pack("=256I", *SEED):
                raise ValueError("wrong input payload")
        size = 0
        while part := source.read(1 << 20):
            if restored.read(len(part)) != part:
                raise ValueError("modified snapshot payload")
            size += len(part)
        if not size or restored.read(1):
            raise ValueError("snapshot payload size")
        return size


def audit(root, row, layers, scenario):
    """/** 各卡按实际最大页数计算缺口。核对领取顺序、恢复来源、真实续算与清理后的冷请求。 */"""
    capacities, pressure, evicted = CASES[scenario]
    if {p.name for p in root.iterdir()} != {"rank_0", "rank_1"}:
        raise ValueError("missing rank")
    if row["ready"].get("kv_capacity") != dict(max_available_pages=min(capacities), page_tokens=128):
        raise ValueError("wrong capacity")
    row["sources"] = []
    jobs = requests(scenario, pressure)
    handle_id = len(jobs) - 1
    receipt = f"host_{handle_id}.txt"
    if len({row[key]["uuid"] for key, _, _ in jobs}) != len(jobs):
        raise ValueError("duplicate request identity")
    for rank, capacity in enumerate(capacities):
        folder = root / f"rank_{rank}"
        kept = min(2, capacity - (pressure + 127) // 128)
        use_host = kept < 2 or evicted[rank] == 256
        if {p.name for p in folder.glob("host_*")} != ({receipt} if use_host else set()):
            raise ValueError("unexpected host files")
        if use_host and (folder / receipt).read_text().split() != [
                row["result"]["uuid"], "1", str(handle_id), "256", str(kept), str(2 - kept), str(2 * layers.count("L"))]:
            raise ValueError("wrong host receipt")
        used = set()
        seed = ()
        for handle, (label, length, expected) in enumerate(jobs, 1):
            result = row[label]
            if result["restored_tokens"] != expected or len(result["token_ids"]) != (1 if handle < handle_id else 2):
                raise ValueError("wrong progress")
            flags = mask([256] if expected else [], row["ready"]["context_limit"])
            if (folder / f"prefix_{handle}.txt").read_text().split() != [
                    result["uuid"], "1", str((length - 1) // 128 * 128), flags, flags, str(expected)]:
                raise ValueError("wrong positions")
            original = seed if label == "reuse" else seed[:kept]
            pages = forward_pages(folder, layers, used, handle, result, length, expected, original)
            if max(pages) >= capacity:
                raise ValueError("physical page outside capacity")
            if handle == 1:
                seed = pages
        if used != {p.name for p in folder.glob("index_*")}:
            raise ValueError("unexpected forward")
        size = compare_state(folder, row) if scenario == "state_only" else None
        row["sources"].append(dict(rank=rank, kept=kept, reloaded=2 - kept, host_state=use_host,
                                   compared_snapshot_bytes=size))


def capture(directory, args, row, name, state_failure=(0, 0), *, disk=False, before_result=None):
    """/** 正式 TP2 主机缓存入口。可在施压后插入应当被拒绝的请求，后续仍校验连续的上下文编号。 */"""
    trace = directory / "trace"
    trace.mkdir()
    limits, pressure, evicted = CASES[name]
    settings = dict(WEAVEINFER_QWEN35_INDEX_TRACE_DIR=str(trace.resolve()),
                    WEAVEINFER_QWEN35_TEST_RESTORE_STATE=",".join(map(str, state_failure)),
                    WEAVEINFER_QWEN35_TEST_KV_PAGES=",".join(map(str, limits)),
                    WEAVEINFER_PREFIX_CACHE="0", WEAVEINFER_CUDA_GRAPH="0", WEAVEINFER_QWEN35_ENABLE_MTP="0",
                    WEAVEINFER_SKIP_WARMUP="0", USE_TORCH="0")
    if disk:
        settings["WEAVEINFER_QWEN35_PROGRESS_TRACE_DIR"] = str(trace.resolve())
    if any(evicted):
        settings["WEAVEINFER_QWEN35_TEST_EVICT_SNAPSHOT"] = ",".join(map(str, evicted))
        settings["WEAVEINFER_QWEN35_PROGRESS_TRACE_DIR"] = str(trace.resolve())
    build, model_path = args.build.resolve(), args.model.resolve()
    config = json.loads((model_path / "config.json").read_text())
    text = config.get("text_config", config)
    kinds = text.get("layer_types")
    layers = "".join("L" if (kinds[i] == "linear_attention" if kinds else
                             (i + 1) % text["full_attention_interval"] != 0) else "F"
                     for i in range(text["num_hidden_layers"]))
    job = dict(request(SEED + [71], 2), trace_top5=True)
    with patch.dict(os.environ, settings):
        options_ = options(directory / "logs", model_path, build / "weaveinfer_tp_generate",
                           build / "weaveinfer_tp_worker", ["--enable-hierarchical-cache",
                           "--max-context-length", str(min(limits) * 128),
                           "--prefix-cache-snapshot-interval-tokens", "256"], (0, 1))
        if disk:
            # 给每卡约 96 MiB 主机额度，利用异前缀的多个完整状态挤出种子，设备测试必须实测命中来源。
            from weaveinfer.hicache import available_host_bytes
            usable = available_host_bytes() - (10 << 30)
            if usable < 192 << 20:
                raise RuntimeError("insufficient memory for TP2 disk staging")
            options_.hicache_host_memory_fraction = (192 << 20) / usable
            options_.hicache_disk_dir = str(directory.resolve())
            options_.hicache_disk_bytes = 1 << 30
            row["host_fraction"] = options_.hicache_host_memory_fraction
        if name == "selective":
            options_.hicache_write_policy = "write_through_selective"
        with make_normal_llm_model(options_) as model:
            row["ready"] = model.ready
            if (model.backend != "qwen35_process_tp2_eager" or
                    [w["device"] for w in model.ready["workers"]] != [0, 1] or
                    "host_prefix" not in model.ready["model_features"]["common"] or
                    model.ready["prefix_cache"]["snapshot_tokens"] != 256):
                raise ValueError("wrong TP2 host prefix path")
            row["seed"] = model.generate(request(SEED))
            if name == "selective":
                row["reuse"] = model.generate(request(SEED + [72]))
            row["pressure"] = model.generate(request([53] * pressure))
            if before_result is not None:
                before_result(model)
            row["result"] = model.generate(job)
            row["clear"] = model.clear_prefix_cache()
            row["reference"] = model.generate(job)
            for key in ("result", "reference"):
                result = row[key]
                result["text"] = model.hf_tokenizer.decode(result["token_ids"], skip_special_tokens=False)
        if not model.session.process_group_reaped:
            raise RuntimeError("unreleased Worker group")
    return layers


def device(directory, args, row):
    """/** 从逐卡证据核实恢复来源、回载内容和生成结果。 */"""
    name = row["case"]
    layers = capture(directory, args, row, name)
    audit(directory / "trace", row, layers, name)
    row["comparison"] = compare_generation_top5(row["result"], row["reference"])
    if row["comparison"]["status"] != "PASS":
        raise ValueError("generation mismatch")


def fixture(directory, name, row):
    """/** 配置用例经正式服务入口。其余用例只验证逐卡判定器，未调用 GPU。 */"""
    if name in ENTRY:
        devices = (0,) if name.endswith("single") else (1, 0)
        invalid = dict(host_disabled="requires prefix caching", host_writeback="write-through")
        with patch("weaveinfer.hicache.available_host_bytes", return_value=64 << 30):
            entry(directory, name, row, devices=devices, invalid=invalid)
        return
    scenario = "state_only" if name in ("modified", "truncated", "wrong_input") else (
        "different" if name in BAD else name)
    limits, pressure, evicted = CASES[scenario]
    context = min(limits) * 128
    row["ready"] = dict(context_limit=context, kv_capacity=dict(max_available_pages=min(limits), page_tokens=128))
    root = directory / "trace"
    for rank, capacity in enumerate(limits):
        folder = root / f"rank_{rank}"
        folder.mkdir(parents=True)
        kept = min(2, capacity - (pressure + 127) // 128)
        jobs = requests(scenario, pressure)
        for handle, (label, size, start) in enumerate(jobs, 1):
            key = f"{handle:032x}"
            row[label] = dict(uuid=key, restored_tokens=start, token_ids=[3] if handle < len(jobs) - 1 else [3, 4])
            flags = mask([256] if start else [], context)
            (folder / f"prefix_{handle}.txt").write_text(
                f"{key} 1 {(size - 1) // 128 * 128} {flags} {flags} {start}")
            for offset, length in [(start, size - start)] + ([(size, 1)] if label in ("result", "reference") else []):
                pages = list(range((offset + length + 127) // 128))
                (folder / f"index_{handle}_{offset}.txt").write_text(
                    f"{key} 1 {handle} 0 {offset} {length} {3 if offset == size else 0}\n0 L 0 1\n1 F " +
                    " ".join(map(str, pages * 2)) + "\n")
            if label == "result" and (kept < 2 or evicted[rank]):
                (folder / f"host_{handle}.txt").write_text(f"{key} 1 {handle} 256 {kept} {2-kept} 2")
            if scenario == "state_only" and handle in (1, 3):
                file = "restore_3_1.bin" if start else "progress_1_1_0_256_prefill.bin"
                (folder / file).write_bytes(RANGE.pack(bytes.fromhex(key), handle, 1, 0, 256) +
                                            struct.pack("=256I", *SEED) + bytes(range(64)))
    if name in BAD:
        corrupt(root, row, name)
    try:
        audit(root, row, "LF", scenario)
    except ValueError as error:
        if name not in BAD or BAD[name] not in str(error):
            raise
        row["detected"] = str(error)
    else:
        if name in BAD:
            raise AssertionError("accepted damaged host evidence")


def corrupt(root, row, name):
    """/** 每次仅破坏一类证据，错误必须由对应校验路径报告。 */"""
    rank = root / "rank_0"
    host = rank / "host_3.txt"
    if name == "no_rank":
        rank.rename(root / "unknown")
    elif name == "no_reload":
        host.unlink()
    elif name == "extra_reload":
        (root / "rank_1" / "host_3.txt").write_text(host.read_text())
    elif name in ("stale", "duplicate", "no_state", "wrong_kept"):
        values = host.read_text().split()
        values[dict(stale=1, duplicate=5, no_state=6, wrong_kept=4)[name]] = "7"
        host.write_text(" ".join(values))
    elif name == "wrong_limit":
        row["ready"].clear()
    elif name == "wrong_request":
        row["pressure"]["uuid"] = row["result"]["uuid"]
    elif name in ("bad_length", "missed_clear"):
        row["result" if name == "bad_length" else "reference"]["restored_tokens"] = 128
    elif name in ("wrong_page", "write_alias"):
        path = rank / "index_3_256.txt"
        repl = "7 1 2" if name == "wrong_page" else "0 1 1"
        path.write_text(path.read_text().replace("0 1 2", repl))
    elif name == "missing_forward":
        (rank / "index_3_256.txt").unlink()
    elif name in ("incorrect_mask", "late_hit"):
        path = rank / ("prefix_3.txt" if name == "incorrect_mask" else "prefix_4.txt")
        values = path.read_text().split()
        values[3] = mask([128], row["ready"]["context_limit"])
        path.write_text(" ".join(values))
    else:
        path = rank / "restore_3_1.bin"
        data = bytearray(path.read_bytes())
        if name == "truncated":
            data.pop()
        else:
            data[-1 if name == "modified" else RANGE.size] ^= 1
        path.write_bytes(data)


if __name__ == "__main__":
    sys.exit(run_suite("进程主机前缀回载与显存页复用", (*ENTRY, *CASES, *BAD), HOST, tuple(CASES),
                       fixture, device, probe=probe, world=2))

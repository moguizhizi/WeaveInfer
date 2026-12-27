#!/usr/bin/env python3
"""正式单卡 Worker 的启动页池容量及一个最长请求的末次 Decode 占页检查。"""

import json
import os
import re
import sys

from run_process_tp import run_case
from run_qwen35_batch import run_suite
from run_qwen35_memory import audit_budget, storage_layout

HOST = ("capacity_exact", "capacity_roundup", "capacity_partial", "capacity_short", "capacity_reserved",
        "capacity_unavailable", "capacity_underflow", "capacity_truncated", "capacity_empty", "capacity_length",
        "capacity_no_pool", "capacity_overflow", "capacity_product",
        "state_double", "state_single", "state_covered", "state_short_conv", "state_short_matrix",
        "state_no_slots", "state_overflow", "state_total", "state_engine", "state_free", "state_exact")
FIXTURES = {"exact": "", "spare": "", "short_v": "pool capacity", "wrong_bytes": "pool capacity",
            "wrong_min": "pool capacity", "missing": "missing pool", "duplicate": "unexpected pool",
            "linear": "unexpected pool", "malformed": "invalid pool", "alias": "physical pages",
            "mismatch": "physical pages", "cross_layer": "common page", "token": "Decode header",
            "truncated": "layer count", "wrong_layer": "layer order", "outside": "physical pages",
            "pool_single": "", "pool_double": "", "pool_paid": "", "pool_cross": "state reserve",
            "pool_conv": "state layout", "pool_recurrent": "state layout", "pool_slots": "state layout",
            "pool_temp": "state layout", "pool_ignored": "startup balance"}
POOL = re.compile(r"QWEN35_KV_POOL layer=(\d+) part=([KV]) required=(\d+) available=(\d+) bytes=(\d+)")


def audit(directory, config, log, token, row):
    """/**
     * 独立核对每个必需池的设备容量和末次 Decode 后的页表。
     * @param directory 本次验收的索引记录目录。
     * @param config 当前模型的文本配置。
     * @param log 包含 Worker 逐池日志的文件。
     * @param token 首次采样输出，应由第 2048 个输入位置实际消费。
     * @param row 保存容量及最终页序，便于单池故障定位。
     */"""
    kinds = config.get("layer_types")
    layers = config["num_hidden_layers"]
    full = {i for i in range(layers) if (kinds[i] == "full_attention" if kinds
            else (i + 1) % config["full_attention_interval"] == 0)}
    expected = {(i, part) for i in full for part in ("K", "V")}
    page = 128 * config["num_key_value_heads"] * config["head_dim"] * 2
    pools = {}
    row["pools"] = []
    for line in log.read_text().splitlines():
        if not line.startswith("QWEN35_KV_POOL"):
            continue
        match = POOL.fullmatch(line)
        if not match:
            raise ValueError(f"invalid pool record {line}")
        layer, part, required, available, size = match.groups()
        key = int(layer), part
        if key not in expected or key in pools:
            raise ValueError(f"unexpected pool {key}")
        pools[key] = int(available)
        row["pools"].append([*key, int(required), int(available), int(size)])
        if int(required) != 16 or int(available) < 16 or int(size) < page * int(available):
            raise ValueError(f"pool capacity {line}")
    if not full or pools.keys() != expected:
        raise ValueError(f"missing pool {expected - pools.keys()}")

    lines = (directory / "index_1_2047.txt").read_text().splitlines()
    if len(lines) != layers + 1:
        raise ValueError("wrong layer count")
    header = lines[0].split()
    if (len(header) != 7 or not re.fullmatch("[0-9a-f]{32}", header[0]) or
            list(map(int, header[1:])) != [1, 1, 0, 2047, 1, token]):
        raise ValueError("wrong final Decode header")
    common = None
    for i, line in enumerate(lines[1:]):
        fields = line.split()
        if fields[:2] != [str(i), "F" if i in full else "L"]:
            raise ValueError(f"layer order at {i}")
        if i not in full:
            continue
        pages = list(map(int, fields[2:]))
        limit = min(pools[i, "K"], pools[i, "V"])
        if (len(pages) != 32 or pages[:16] != pages[16:] or len(set(pages)) != 16 or
                min(pages) < 0 or max(pages) >= limit):
            raise ValueError(f"invalid physical pages at {i}")
        if common is not None and pages[:16] != common:
            raise ValueError(f"common page order at {i}")
        common = pages[:16]
    row["decode_pages"] = common
    if row["case"] == "tp1_capacity":
        audit_budget(log, storage_layout(config), 1, row, vocab=config["vocab_size"])


def check_state_fixture(directory, name, row):
    """按单槽、双槽或已部分分配的状态构造启动日志，验证两个池的缺口互不抵扣。"""
    slots = 1 if name == "pool_single" else 2
    allocated = name in ("pool_paid", "pool_cross")
    conv = 512 if name == "pool_cross" else (256 if allocated else 0)
    state = 256 if allocated else 0
    reserve = 0 if name == "pool_cross" else (256 if allocated else 384 * slots)
    remaining = 29491 - 10000 - 16384 - 4 * slots - (32 if slots > 1 else 0) - conv - state - reserve
    if name == "pool_ignored":
        remaining += reserve
    log = directory / "native.stderr.log"
    log.write_text("WORKER_MEMORY gpu=0 total=32768 before=30000 after=8000 engine=29491 weights=10000 "
                   f"kv=16384 conv={conv} recurrent={state} managed={4 * slots} remaining={remaining} "
                   f"slots={1 if name == 'pool_slots' else slots} conv_slot={129 if name == 'pool_conv' else 128} "
                   f"recurrent_slot={255 if name == 'pool_recurrent' else 256} "
                   f"conv_temp={int(name == 'pool_temp')} recurrent_temp=0 reserved={reserve}\n")
    try:
        audit_budget(log, (1024, 128, 256), slots, row, vocab=4, legacy_fixture=True)
    except ValueError as exc:
        if not FIXTURES[name] or FIXTURES[name] not in str(exc):
            raise
        row["rejected"] = str(exc)
    else:
        if FIXTURES[name] or row["state_reserve"] != reserve:
            raise AssertionError("unexpected state budget verdict")


def check_fixture(directory, name, row):
    """合成两个全注意力层和一个线性层的启动及末次前向记录，每次只验证一个边界。"""
    if name.startswith("pool_"):
        return check_state_fixture(directory, name, row)
    config = dict(num_hidden_layers=3, layer_types=["full_attention", "linear_attention", "full_attention"],
                  num_key_value_heads=1, head_dim=4)
    log = directory / "native.stderr.log"
    records = []
    for layer in (0, 2):
        for part in ("K", "V"):
            count = 17 if name in ("spare", "short_v") else 16
            last = layer == 2 and part == "V"
            if last and name == "short_v":
                count = 15
            size = count * 1024 - int(last and name == "wrong_bytes")
            minimum = 15 if last and name == "wrong_min" else 16
            records.append(f"QWEN35_KV_POOL layer={layer} part={part} required={minimum} available={count} bytes={size}")
    if name == "missing":
        records.pop()
    if name == "duplicate":
        records.append(records[0])
    if name == "linear":
        records[0] = records[0].replace("layer=0", "layer=1")
    if name == "malformed":
        records[0] = records[0].split(" bytes")[0]
    log.write_text("\n".join(records) + "\n")
    pages = list(range(16)) * 2
    lines = ["a" * 32 + " 1 1 0 2047 1 91", "0 F " + " ".join(map(str, pages)), "1 L 2 3"]
    if name in ("alias", "mismatch", "outside"):
        pages[-1] = 16 if name == "outside" else 0
        if name != "mismatch":
            pages[15] = pages[-1]
    if name == "cross_layer":
        pages.reverse()
    if name != "truncated":
        lines.append(("1" if name == "wrong_layer" else "2") + " F " + " ".join(map(str, pages)))
    (directory / "index_1_2047.txt").write_text("\n".join(lines) + "\n")

    try:
        audit(directory, config, log, 92 if name == "token" else 91, row)
    except ValueError as exc:
        if not FIXTURES[name] or FIXTURES[name] not in str(exc):
            raise
        row["rejected"] = str(exc)
    else:
        if FIXTURES[name] or row["decode_pages"] != list(range(16)):
            raise AssertionError("unexpected capacity verdict")


def probe(args, directory, row, *, peer=False):
    """只调用已有主机检查器或正式模型工厂，设备用例通过两个输出覆盖 2048 个前向位置。"""
    build = args.build.resolve()
    if not args.model:
        name = row["case"]
        command = [str(build / "weaveinfer_qwen35_index_check"), "--startup-capacity", name]
        result = run_case(name, command, directory, 30, parse_json=False)
        row["native"] = result
        if result["status"] != "PASS" or f"QWEN35_CAPACITY_PASS {name}" not in (
                directory / f"{name}.stdout.log").read_text().splitlines():
            raise RuntimeError(result.get("reason", "missing capacity verdict"))
        return

    from run_qwen35_process import QWEN35_BACKEND, require, start_worker
    config = json.loads((args.model / "config.json").read_text())
    text = config.get("text_config", config)
    for key in tuple(os.environ):
        if key in ("WEAVEINFER_TP", "WEAVEINFER_QWEN35_THREAD_TP", "WEAVEINFER_QWEN35_TEST_FAIL_AFTER_CONV") or (
                key.startswith("WEAVEINFER_") and key.endswith("_TRACE_DIR")):
            os.environ.pop(key, None)
    os.environ.update(WEAVEINFER_SKIP_WARMUP="0", WEAVEINFER_PREFIX_CACHE="0", WEAVEINFER_CUDA_GRAPH="0",
                      WEAVEINFER_QWEN35_ENABLE_MTP="0", WEAVEINFER_QWEN35_INDEX_TRACE_DIR=str(directory))
    runner = start_worker(args.model.resolve(), build, directory, 512)
    try:
        ready = row["ready"] = runner.ready
        require(ready["backend"] == runner.backend == QWEN35_BACKEND and ready["execution"] == "eager" and
                len(ready["workers"]) == ready["model_load_count"] == 1 and ready["chunked_prefill_size"] == 512,
                "wrong device path")
        log = runner.session.output / "native.stderr.log"
        request = row["request"] = dict(token_ids=list(range(100, 2147)), max_new_tokens=2,
                                        temperature=0.0, top_k=0, top_p=1.0, seed=0, eos_token_ids=[])
        result = row["result"] = runner.generate(request)
        tokens = result["token_ids"]
        require(result["status"] == "PASS" and result["backend"] == QWEN35_BACKEND and
                result["execution"] == "eager" and result["workers"] == ready["workers"] and
                result["finish_reason"] == "length" and len(tokens) == 2 and
                all(0 <= x < text["vocab_size"] for x in tokens), "invalid generation")
    finally:
        runner.close()
    row["shutdown"] = runner.session.shutdown
    require(row["shutdown"]["shutdown_complete"] and runner.state == "closed", "shutdown failed")
    return text, log, tokens[0]


if __name__ == "__main__":
    sys.exit(run_suite("单卡启动 KV 容量与末页使用", FIXTURES, HOST, ("tp1_capacity",),
                       check_fixture, audit, probe=probe))

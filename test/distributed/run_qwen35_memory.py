#!/usr/bin/env python3
"""单卡按需取样，分别验证预算、KV 池底层容量和活动线性状态。"""

import json
import os
import sys

from run_process_tp import run_case
from run_qwen35_batch import run_suite
from run_qwen35_index import audit_reentry, reentry_fixture

# (活动槽位、逻辑页数、已经完成前向的上下文数)。物理页池只计算一次。
POINTS = ((2, 0, 0), (2, 2, 1), (2, 4, 2), (1, 2, 1), (2, 3, 2), (2, 4, 2), (0, 0, 0))
HOST = ("memory_roundtrip", "memory_legacy", "memory_request", "memory_marker", "memory_batch",
        "memory_truncated", "memory_missing", "memory_extra", "memory_overflow", "memory_budget", "memory_free",
        "memory_limit_exact", "memory_limit_driver", "memory_limit_cards", "memory_limit_resize",
        "memory_limit_zero", "memory_limit_recycle", "memory_limit_failed", "memory_limit_isolated",
        "memory_limit_device", "memory_limit_reading", "memory_limit_overflow")
FIXTURES = {
    "memory_ok": "", "lazy_pool": "", "missing": "missing snapshot", "negative": "invalid snapshot",
    "device": "device readings", "managed": "managed allocation", "budget": "managed allocation",
    "duplicate": "pool capacity", "premature": "pool capacity", "slots": "logical usage",
    "pages": "logical usage", "conv": "linear storage", "matrix": "linear storage",
    "retained": "linear storage", "overflow": "storage exceeds device", "small_pool": "pool capacity",
    "configured_layout": "", "wrong_layout": "linear storage",
}


def audit(directory, layout, row):
    """/**
     * 核对实际持有的字节数。驱动空闲量可能受其他分配影响，只检查范围。
     * @param directory 含本次运行的物理显存快照文件。
     * @param layout 一个 KV 页跨全部全注意力层的字节数和单请求两类线性状态字节数。
     * @param row 保存原始数值，方便核对失败时点。
     */"""
    samples = [list(map(int, line.split())) for line in (directory / "results.txt.memory").read_text().splitlines()]
    row["snapshot_columns"] = ["slots", "pages", "total_bytes", "free_bytes", "managed_bytes",
                               "remaining_bytes", "pool_bytes", "conv_bytes", "state_bytes"]
    row["snapshots"] = samples
    if len(samples) != len(POINTS):
        raise ValueError("missing snapshot")
    page_bytes, conv_bytes, state_bytes = layout
    if min(layout) <= 0:
        raise ValueError("invalid model layout")
    pool = None
    for i, (sample, point) in enumerate(zip(samples, POINTS)):
        if len(sample) != 9 or min(sample) < 0:
            raise ValueError(f"invalid snapshot at {i}")
        slots, pages, total, free, managed, remaining, kv, conv, state = sample
        if (slots, pages) != point[:2]:
            raise ValueError(f"logical usage at {i}")
        if not total or total != samples[0][2] or free > total:
            raise ValueError(f"device readings at {i}")
        if managed != 4 or remaining != samples[0][5] or managed + remaining > total:
            raise ValueError(f"managed allocation at {i}")
        if managed + kv + conv + state > total:
            raise ValueError(f"storage exceeds device at {i}")
        # 首次前向之前允许尚未建池。加载的是当前 16 页额度的 TP1 执行器。
        if kv or i:
            if kv < 16 * page_bytes or kv % page_bytes or (pool is not None and pool != kv):
                raise ValueError(f"pool capacity at {i}")
            pool = kv
        if conv != point[2] * conv_bytes or state != point[2] * state_bytes:
            raise ValueError(f"linear storage at {i}")


def check_fixture(directory, name, row):
    """按七个执行边界生成合成记录，每个负例只改变一个字段或删除一个时间点。"""
    samples = [[slots, pages, 32768, 15000 - i, 4, 1024, 16384, active * 128, active * 256]
               for i, (slots, pages, active) in enumerate(POINTS)]
    changes = {
        "lazy_pool": (0, 6, 0), "negative": (3, 2, -1), "device": (3, 3, 32769),
        "managed": (4, 4, 8), "budget": (3, 5, 2048), "duplicate": (2, 6, 24576),
        "premature": (6, 6, 0), "slots": (3, 0, 2), "pages": (4, 1, 4),
        "conv": (2, 7, 128), "matrix": (3, 8, 512), "retained": (6, 8, 256),
        "overflow": (1, 6, 2**64 - 1), "small_pool": (0, 6, 1024),
    }
    if name == "missing":
        samples.pop()
    elif name in ("configured_layout", "wrong_layout"):
        for sample in samples:
            sample[8] //= 4
        reentry_fixture(directory, "reentry_ok")
    elif name in changes:
        index, field, value = changes[name]
        samples[index][field] = value
    (directory / "results.txt.memory").write_text("".join(" ".join(map(str, s)) + "\n" for s in samples))
    try:
        if name in ("configured_layout", "wrong_layout"):
            config = dict(num_hidden_layers=2, full_attention_interval=2, num_key_value_heads=1, head_dim=2,
                          linear_num_key_heads=1, linear_key_head_dim=4, linear_num_value_heads=2,
                          linear_value_head_dim=4, linear_conv_kernel_dim=4, vocab_size=4096)
            if name == "wrong_layout":
                config["linear_value_head_dim"] = 8
            check_device(directory, config, row)
        else:
            audit(directory, (1024, 128, 256), row)
    except ValueError as error:
        if not FIXTURES[name] or FIXTURES[name] not in str(error):
            raise
        row["rejected"] = str(error)
    else:
        if FIXTURES[name]:
            raise AssertionError("accepted invalid memory snapshot")


def probe(args, directory, row, *, peer=False):
    """调用已有检查器，仅设备模式启动正式单卡进程组。"""
    name = row["case"]
    build = args.build.resolve()
    cmd = [str(build / "weaveinfer_qwen35_index_check")]
    env = os.environ.copy()
    if args.model:
        cmd += ["--memory-stats", str(build / "weaveinfer_tp_worker"), str(args.model.resolve()),
                str(directory / "results.txt")]
        for key in tuple(env):
            if key in ("WEAVEINFER_TP", "WEAVEINFER_QWEN35_THREAD_TP", "WEAVEINFER_QWEN35_TEST_FAIL_AFTER_CONV") or (
                    key.startswith("WEAVEINFER_") and key.endswith("_TRACE_DIR")):
                env.pop(key, None)
        env.update(WEAVEINFER_SKIP_WARMUP="0", WEAVEINFER_PREFIX_CACHE="0",
                   WEAVEINFER_CUDA_GRAPH="0", WEAVEINFER_QWEN35_ENABLE_MTP="0")
    else:
        cmd += ["--memory-protocol", name]
    result = run_case(name, cmd, directory, 900 if args.model else 30, parse_json=False, environment=env)
    result["backend"] = row["backend"]
    row["native"] = result
    if result["status"] != "PASS" or f"QWEN35_MEMORY_PASS {name}" not in (
            directory / f"{name}.stdout.log").read_text().splitlines():
        raise RuntimeError(result.get("reason", "memory verdict missing"))
    if args.model:
        config = json.loads((args.model / "config.json").read_text())
        return (config.get("text_config", config),)


def check_device(directory, config, row):
    """按模型配置独立推导单卡 FP16 存储，另核对采样步和实际贪心结果。"""
    kinds = config.get("layer_types")
    layers = config["num_hidden_layers"]
    linear = kinds.count("linear_attention") if kinds else layers - layers // config["full_attention_interval"]
    page = (layers - linear) * 2 * 128 * config["num_key_value_heads"] * config["head_dim"] * 2
    values = config["linear_num_value_heads"] * config["linear_value_head_dim"]
    channels = 2 * config["linear_num_key_heads"] * config["linear_key_head_dim"] + values
    conv = linear * channels * config["linear_conv_kernel_dim"] * 2
    state = linear * values * config["linear_key_head_dim"] * 2
    row["layout_bytes"] = [page, conv, state]
    audit(directory, row["layout_bytes"], row)
    row["compared_steps"] = audit_reentry(directory, config["vocab_size"])


if __name__ == "__main__":
    sys.exit(run_suite("Qwen3.5 单卡显存统计", FIXTURES, HOST, ("tp1_memory",), check_fixture,
                       check_device, probe=probe))

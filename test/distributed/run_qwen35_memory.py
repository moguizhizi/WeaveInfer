#!/usr/bin/env python3
"""单卡按需取样，分别验证预算、KV 池底层容量和活动线性状态。"""

import json
import os
import re
import sys

from run_process_tp import run_case
from run_qwen35_batch import run_suite
from run_qwen35_index import audit_reentry, reentry_fixture

# (活动槽位、逻辑页数、常驻线性状态份数)。已归还的槽位在卸载前仍持有实际分配。
POINTS = ((2, 0, 0), (2, 2, 1), (2, 4, 2), (1, 2, 2), (2, 2, 2),
          (2, 3, 2), (2, 4, 2), (0, 0, 2), (1, 0, 2), (0, 0, 2))
HOST = ("memory_roundtrip", "memory_legacy", "memory_request", "memory_marker", "memory_batch",
        "memory_truncated", "memory_missing", "memory_extra", "memory_overflow", "memory_budget", "memory_free",
        "memory_limit_exact", "memory_limit_driver", "memory_limit_cards", "memory_limit_resize",
        "memory_limit_zero", "memory_limit_recycle", "memory_limit_failed", "memory_limit_isolated",
        "memory_limit_device", "memory_limit_reading", "memory_limit_overflow",
        "memory_limit_startup", "memory_limit_external", "memory_limit_floor",
        "memory_limit_bounds", "memory_limit_warmup", "memory_limit_reload")
FIXTURES = {
    "memory_ok": "", "lazy_pool": "pool capacity", "missing": "missing snapshot", "negative": "invalid snapshot",
    "device": "device readings", "managed": "managed allocation", "budget": "managed allocation",
    "duplicate": "pool capacity", "premature": "pool capacity", "slots": "logical usage",
    "pages": "logical usage", "conv": "linear storage", "matrix": "linear storage",
    "retained": "linear storage", "overflow": "storage exceeds device", "small_pool": "pool capacity",
    "configured_layout": "", "wrong_layout": "linear storage",
    "startup_external": "", "startup_double": "startup balance", "startup_mismatch": "startup snapshot",
}


def audit(directory, layout, row):
    """/**
     * 核对实际持有的字节数。驱动空闲量可能受其他分配影响，只检查范围。
     * @param directory 含本次运行的物理显存快照文件。
     * @param layout 一个 KV 页跨全部全注意力层的字节数和单请求两类线性状态字节数。
     * @param row 保存原始数值，方便核对失败时点。
     */"""
    samples = [list(map(int, line.split())) for line in (directory / "results.txt.memory").read_text().splitlines()]
    audit_snapshots(samples, layout, POINTS, row)


def audit_snapshots(samples, layout, points, row, minimum_managed=8):
    """/**
     * 对照单卡各次查询的实际存储与期望槽数，活动请求和物理快照分别计数。
     * @param samples 逐次读取的九项设备统计。
     * @param layout 每页、每份卷积和递归状态的实际字节数。
     * @param points 逐次预期的逻辑槽、逻辑页、物理线性状态份数。
     * @param row 保存原始数值和字段顺序。
     * @param minimum_managed 结果槽等必要的最低托管字节数。
     */"""
    row["snapshot_columns"] = ["slots", "pages", "total_bytes", "free_bytes", "managed_bytes",
                               "remaining_bytes", "pool_bytes", "conv_bytes", "state_bytes"]
    row["snapshots"] = samples
    if len(samples) != len(points):
        raise ValueError("missing snapshot")
    page_bytes, conv_bytes, state_bytes = layout
    if min(layout) <= 0:
        raise ValueError("invalid model layout")
    pool = None
    for i, (sample, point) in enumerate(zip(samples, points)):
        if len(sample) != 9 or min(sample) < 0:
            raise ValueError(f"invalid snapshot at {i}")
        slots, pages, total, free, managed, remaining, kv, conv, state = sample
        if (slots, pages) != point[:2]:
            raise ValueError(f"logical usage at {i}")
        if not total or total != samples[0][2] or free > total:
            raise ValueError(f"device readings at {i}")
        if managed < minimum_managed or managed != samples[0][4] or remaining != samples[0][5] or managed + remaining > total:
            raise ValueError(f"managed allocation at {i}")
        if managed + kv + conv + state > total:
            raise ValueError(f"storage exceeds device at {i}")
        # 单卡加载成功时全部 16 页已经可用，首个请求前不允许缺池。
        if kv < 16 * page_bytes or kv % page_bytes or (pool is not None and pool != kv):
            raise ValueError(f"pool capacity at {i}")
        pool = kv
        if conv != point[2] * conv_bytes or state != point[2] * state_bytes:
            raise ValueError(f"linear storage at {i}")


def peak_balance(lines, data, layout, row, scratch, *, initial_pages):
    """/**
     * 以实测最低空闲量和活动状态推导预热时允许的最大 KV 容量，检查每次扩容。
     * @param lines 单卡进程一次加载的日志，按实际顺序排列。
     * @param data 已核对基础布局及设备容量的启动记录。
     * @param layout 独立推导的单页与单槽状态字节。
     * @param row 保存观测及复算结果。
     * @param scratch 多槽时保存全部 FP32 采样行所需字节，不计入结果槽。
     * @param initial_pages 按单请求上下文上限向上取整的初始页数，独立于实测 KV 字节数。
     * @return 扣除最终 KV 池和托管用量后的预热余额。
     */"""
    records = [s for s in lines if s.startswith(("WORKER_WARMUP_MEMORY", "WORKER_KV_BUDGET", "WORKER_MEMORY "))]
    if (len(records) < 3 or not records[0].startswith("WORKER_WARMUP_MEMORY ") or
            not records[-1].startswith("WORKER_MEMORY ") or
            not all(s.startswith("WORKER_KV_BUDGET ") for s in records[1:-1])):
        raise ValueError("warmup peak sequence")
    record = re.fullmatch(r"WORKER_WARMUP_MEMORY gpu=(\d+) samples=(\d+) total=(\d+) min_free=(\d+) "
                          r"base_kv=(\d+) active_state=(\d+) states=(\d+) kv_limit=(\d+)", records[0])
    if not record:
        raise ValueError("warmup peak record")
    gpu, samples, total, free, base, active, states, cap = map(int, record.groups())
    row["peak_record"] = records[0]
    page, conv, recurrent = layout
    if gpu != data["gpu"] or samples < 3 or total != data["total"] or free > total:
        raise ValueError("warmup peak readings")
    if base != page * initial_pages or active != conv + recurrent or states != active * data["slots"]:
        raise ValueError("warmup peak layout")

    peak = max(data["before"] - free, data["weights"] + base + active)
    available = min(data["engine"] - peak, free) - data["managed"] - scratch - (states - active)
    row.update(peak_bytes=peak, expected_kv_limit=base + available)
    if available < 0 or cap != base + available or data["kv"] > cap:
        raise ValueError("warmup peak capacity")

    current = initial_pages
    previous = cap
    for i, line in enumerate(records[1:-1], 1):
        plan = re.fullmatch(r"WORKER_KV_BUDGET gpu=(\d+) current=(\d+) page_bytes=(\d+) available=(\d+) target=(\d+)", line)
        if not plan:
            raise ValueError("warmup peak plan")
        device, old, size, amount, target = map(int, plan.groups())
        if (device != gpu or old != current or size != page or amount > previous or target < initial_pages or
                target != amount // page or (old == target) != (i == len(records) - 2)):
            raise ValueError("warmup peak resize")
        previous, current = amount, target
    if current * page != data["kv"]:
        raise ValueError("warmup peak final pool")
    return cap - data["kv"]


def sampling_bytes(lines, vocab):
    """/** 按有效词表独立计算两段 256 字节对齐的 64 位键数组，计入设备报告的排序临时空间。 */"""
    records = [line for line in lines if line.startswith("WORKER_SAMPLING_MEMORY")]
    if len(records) != 1:
        raise ValueError("missing or duplicate sampling workspace")
    match = re.fullmatch(r"WORKER_SAMPLING_MEMORY vocab=(\d+) stride=(\d+) temporary=(\d+) bytes=(\d+)", records[0])
    if not match:
        raise ValueError("malformed sampling workspace")
    columns, stride, temporary, total = map(int, match.groups())
    if (columns != vocab or not 1 <= columns <= 250000 or stride != (columns * 8 + 255) // 256 * 256 or
            not temporary or total != 2 * stride + temporary or total >= 2**64):
        raise ValueError("invalid sampling workspace")
    return total


def audit_budget(log, layout, slots, row, *, require_peak=False, vocab, legacy_fixture=False, context_tokens=2048):
    """/**
     * 从本卡启动日志独立核对权重、各池预算及托管余额。仅用于默认比例的 TP1 Eager 普通推理。
     * @param log 包含实际 Worker 记录的文件。
     * @param layout 一个逻辑页和两类状态的单槽字节数，按模型配置推导。
     * @param slots 本次加载指定的请求槽位数。
     * @param row 保存原始读数和独立核算结果。
     * @param require_peak 要求预热采样证据，历史合成记录可省略。
     * @param vocab 从模型配置读取的有效词表大小，单槽同样需要排序空间。
     * @param legacy_fixture 只用于原有不含排序工作区的合成预算样例。
     * @param context_tokens 本次加载的单请求长度上限。旧检查器按 2048 构造，服务使用实际协商值。
     */"""
    lines = log.read_text().splitlines()
    if legacy_fixture and row["backend"] != "python/fixture":
        raise ValueError("cannot omit device sampling evidence")
    sampler = row["sampling_bytes"] = 0 if legacy_fixture else sampling_bytes(lines, vocab)
    records = [line.split()[1:] for line in lines if line.startswith("WORKER_MEMORY ")]
    fields = ("gpu", "total", "before", "after", "engine", "weights", "kv", "conv", "recurrent", "managed", "remaining",
              "slots", "conv_slot", "recurrent_slot", "conv_temp", "recurrent_temp", "reserved")
    if len(records) != 1 or [x.partition("=")[0] for x in records[0]] != list(fields):
        raise ValueError("invalid startup evidence")
    data = {k: int(v.partition("=")[2]) for k, v in zip(fields, records[0])}
    row["startup"] = data
    total = data["total"]
    engine = total * 9 // 10
    if min(data.values()) < 0 or not total or max(data["before"], data["after"]) > total or data["engine"] != engine:
        raise ValueError("invalid startup device readings")
    page, conv, recurrent = layout
    if type(context_tokens) is not int or context_tokens <= 0:
        raise ValueError("invalid context limit")
    initial_pages = row["initial_pages"] = (context_tokens + 127) // 128
    if (min(page, conv, recurrent, slots) <= 0 or data["kv"] < page * initial_pages or
            data["slots"] != slots or data["conv_slot"] != conv or data["recurrent_slot"] != recurrent or
            data["conv_temp"] or data["recurrent_temp"]):
        raise ValueError("state layout")
    reserve = max(0, conv * slots - data["conv"]) + max(0, recurrent * slots - data["recurrent"])
    if slots > 1 and (not isinstance(vocab, int) or vocab <= 0):
        raise ValueError("missing batch vocabulary")
    scratch = 4 * vocab * slots if slots > 1 else 0
    row.update(state_reserve=reserve, batch_scratch=scratch)
    if data["reserved"] != reserve or data["after"] < reserve + data["managed"] + scratch:
        raise ValueError("state reserve")
    known = sum(data[k] for k in ("weights", "kv", "conv", "recurrent"))
    resident = max(known, data["before"] - data["after"])
    remaining = engine - resident - reserve - data["managed"] - scratch
    if require_peak or any(line.startswith("WORKER_WARMUP_MEMORY") for line in lines):
        remaining = min(remaining, peak_balance(lines, data, layout, row, scratch, initial_pages=initial_pages))
    if (not data["weights"] or data["managed"] != 4 * slots + sampler or
            known + reserve + data["managed"] + scratch > min(engine, data["before"]) or
            data["remaining"] != remaining):
        raise ValueError("startup balance")


def audit_startup(directory, row, vocab, *, legacy_fixture=False):
    """核对双槽 Worker 的启动日志并与首次请求前向之前的实际快照逐项比较。"""
    audit_budget(directory / (row["case"] + ".stderr.log"), row["layout_bytes"], 2, row, vocab=vocab,
                 legacy_fixture=legacy_fixture)
    data = row["startup"]
    first = row["snapshots"][0]
    if [first[i] for i in (2, 4, 5, 6, 7, 8)] != [data[k] for k in (
            "total", "managed", "remaining", "kv", "conv", "recurrent")]:
        raise ValueError("startup snapshot")


def check_fixture(directory, name, row):
    """按七个执行边界生成合成记录，每个负例只改变一个字段或删除一个时间点。"""
    samples = [[slots, pages, 32768, 15000 - i, 8, 1024, 16384, active * 128, active * 256]
               for i, (slots, pages, active) in enumerate(POINTS)]
    changes = {
        "lazy_pool": (0, 6, 0), "negative": (3, 2, -1), "device": (3, 3, 32769),
        "managed": (4, 4, 4), "budget": (3, 5, 2048), "duplicate": (2, 6, 24576),
        "premature": (6, 6, 0), "slots": (3, 0, 2), "pages": (4, 1, 4),
        "conv": (2, 7, 128), "matrix": (3, 8, 256), "retained": (9, 8, 256),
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
            if name.startswith("startup_"):
                remaining = 1023 if name == "startup_mismatch" else 1024
                if name == "startup_double":
                    remaining -= 128
                row["layout_bytes"] = [1024, 128, 256]
                weight = 29491 - 16384 - 768 - 8 - 32 - (1023 if name == "startup_mismatch" else 1024)
                log = (f"WORKER_MEMORY gpu=0 total=32768 before=29000 after=2000 engine=29491 weights={weight} "
                       f"kv=16384 conv=0 recurrent=0 managed=8 remaining={remaining} "
                       "slots=2 conv_slot=128 recurrent_slot=256 conv_temp=0 recurrent_temp=0 reserved=768\n")
                (directory / f"{name}.stderr.log").write_text(log)
                audit_startup(directory, row, 4, legacy_fixture=True)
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


def storage_layout(config):
    """按模型配置独立推导 TP1 FP16 一个逻辑页和每请求的两类活动状态字节。"""
    kinds = config.get("layer_types")
    layers = config["num_hidden_layers"]
    linear = kinds.count("linear_attention") if kinds else layers - layers // config["full_attention_interval"]
    page = (layers - linear) * 2 * 128 * config["num_key_value_heads"] * config["head_dim"] * 2
    values = config["linear_num_value_heads"] * config["linear_value_head_dim"]
    channels = 2 * config["linear_num_key_heads"] * config["linear_key_head_dim"] + values
    conv = linear * channels * config["linear_conv_kernel_dim"] * 2
    state = linear * values * config["linear_key_head_dim"] * 2
    return [page, conv, state]


def check_device(directory, config, row):
    """按模型配置核对实际存储、采样步和贪心结果。"""
    row["layout_bytes"] = storage_layout(config)
    audit(directory, row["layout_bytes"], row)
    if row["case"] == "tp1_memory":
        audit_startup(directory, row, config["vocab_size"])
    row["compared_steps"] = audit_reentry(directory, config["vocab_size"])


if __name__ == "__main__":
    sys.exit(run_suite("Qwen3.5 单卡显存统计", FIXTURES, HOST, ("tp1_memory",), check_fixture,
                       check_device, probe=probe))

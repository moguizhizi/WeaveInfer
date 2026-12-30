#!/usr/bin/env python3
"""稠密单卡预热采样、按峰值限制 KV 扩容及托管余额验证。"""

import json
import sys

from run_process_tp import run_case
from run_qwen35_batch import run_suite
from run_qwen35_memory import audit_budget, storage_layout
from run_qwen35_warmup import audit as audit_generation, probe as generate

HOST = ("driver", "exact", "floor", "single", "short", "total", "invalid_reading", "few", "bad_state",
        "overflow", "above_limit", "duplicate", "resize", "overrun", "managed", "steady", "exhausted",
        "sampler_exact", "sampler_short", "sampler_overflow", "sampler_batch")
DEVICE = ("auto_full", "one", "small_chunk")
FIXTURES = {
    "peak": "", "driver": "", "floor": "", "steady": "", "exact": "",
    "no_peak": "sequence", "duplicate": "sequence", "late": "sequence", "truncated": "record",
    "too_few": "readings", "wrong_device": "readings", "total": "readings", "invalid_free": "readings",
    "base": "layout", "active": "layout", "states": "layout", "double": "capacity",
    "overrun": "capacity", "unguarded": "resize", "wrong_pool": "final pool", "unlimited": "balance",
    "omit_scratch": "capacity", "short": "capacity", "missing_plan": "sequence", "bad_plan": "plan", "unstable": "resize",
}


def fixture(directory, name, row):
    """/**
     * 合成双槽启动记录，分别改变读数、布局、扩容顺序和余额。数值按字节手工推导。
     * @param directory 单用例目录。
     * @param name 独立记录场景，每次只检查一个预期结论。
     * @param row 保存原始观测、复算结果或具体拒绝原因。
     */"""
    # 双槽按四列词表预留 32 字节分数矩阵，另有 8 字节采样结果。
    # 加载前空闲、预热最小空闲、发布前空闲、峰值允许的 KV、最终整页数、托管剩余。
    before, low, after, cap, pages, remaining = {
        "peak": (32000, 5000, 5000, 19475, 19, 19),
        "driver": (28000, 900, 2000, 16860, 16, 476),
        "floor": (32000, 7900, 4000, 20683, 20, 203),
        "steady": (32000, 5000, 3332, 18451, 18, 15),
        "exact": (32000, 2933, 5000, 16384, 16, 0),
        "short": (32000, 2932, 5000, 16384, 16, 0),
    }.get(name, (32000, 5000, 5000, 18451, 18, 19))
    # 2049 个 Token 应占 17 页，base 故意给出旧的 16 页，验证不再接受旧布局。
    context = 2049 if name in ("peak", "base") else 2048
    initial = 17 if name == "peak" else 16
    peak = (f"WORKER_WARMUP_MEMORY gpu=0 samples=13 total=32768 min_free={low} base_kv={initial * 1024} "
            f"active_state=384 states=768 kv_limit={cap}")
    edits = {"too_few": ("samples=13", "samples=2"), "wrong_device": ("gpu=0", "gpu=1"),
             "total": ("total=32768", "total=32769"), "invalid_free": ("min_free=5000", "min_free=32769"),
             "active": ("active_state=384", "active_state=0"),
             "states": ("states=768", "states=384"), "double": ("kv_limit=18451", "kv_limit=18067"),
             "omit_scratch": ("kv_limit=18451", "kv_limit=18483")}
    if name in edits:
        peak = peak.replace(*edits[name])
    if name == "truncated":
        peak = peak.split(" kv_limit")[0]
    lines = [peak]
    for current in ([initial, pages] if pages != initial else [initial]):
        lines.append(f"WORKER_KV_BUDGET gpu=0 current={current} page_bytes=1024 available={cap} target={pages}")
    if name == "no_peak":
        lines.pop(0)
    elif name == "duplicate":
        lines.insert(0, peak)
    elif name == "late":
        lines[0], lines[1] = lines[1], lines[0]
    elif name == "overrun":
        pages += 1
    elif name == "wrong_pool":
        pages -= 1
    elif name == "unguarded":
        lines[1] = lines[1].replace("18451", "18452")
    elif name == "unlimited":
        remaining = 1683
    elif name == "missing_plan":
        del lines[1:]
    elif name == "bad_plan":
        lines[1] = lines[1].split(" target")[0]
    elif name == "unstable":
        lines.pop()
    lines.append(f"WORKER_MEMORY gpu=0 total=32768 before={before} after={after} engine=29491 weights=8000 "
                 f"kv={pages * 1024} conv=0 recurrent=0 managed=8 remaining={remaining} slots=2 "
                 "conv_slot=128 recurrent_slot=256 conv_temp=0 recurrent_temp=0 reserved=768")
    log = directory / "native.stderr.log"
    log.write_text("\n".join(lines) + "\n")
    expected = FIXTURES[name]
    try:
        audit_budget(log, (1024, 128, 256), 2, row, require_peak=True, vocab=4, legacy_fixture=True,
                     context_tokens=context)
    except ValueError as error:
        if not expected or expected not in str(error):
            raise
        row["rejected"] = str(error)
    else:
        if expected:
            raise AssertionError("incorrect warmup accepted")


def probe(args, directory, row, *, peer=False):
    """/** 主机运行显存管理器，设备通过正式单卡入口执行预热及生成。 */"""
    if args.model:
        config = json.loads((args.model / "config.json").read_text())
        return (*generate(args, directory, row, peer=peer), config.get("text_config", config))
    name = row["case"]
    cmd = [str(args.build.resolve() / "weaveinfer_qwen35_index_check"), "--warmup-memory", name]
    result = row["native"] = run_case(name, cmd, directory, 30, parse_json=False)
    if (result["status"] != "PASS" or f"QWEN35_PEAK_PASS {name}" not in
            (directory / f"{name}.stdout.log").read_text().splitlines()):
        raise RuntimeError(f"warmup budget check failed for {name}")


def audit(directory, length, config, row):
    """/** 核对启动预算、每次扩容、实际块长和生成证据。 */"""
    root, = directory.glob("logs/*/session")
    slots = row["result"]["startup_attempts"][-1]["max_batch"]
    audit_budget(root / "native.stderr.log", storage_layout(config), slots, row, require_peak=True,
                 vocab=config["vocab_size"], context_tokens=row["result"]["context_limit"])
    audit_generation(directory, length, row)


if __name__ == "__main__":
    sys.exit(run_suite("稠密单卡预热显存峰值", FIXTURES, HOST, DEVICE, fixture, audit, probe=probe))

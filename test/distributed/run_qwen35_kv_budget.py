#!/usr/bin/env python3
"""核对进程后端按剩余显存分配整页的启动记录、实际分配及双请求跨页结果。"""

import json
import os
import re
import sys

from qwen35_batch import generations
from run_process_tp import run_case
from run_qwen35_batch import run_suite
from run_qwen35_memory import audit_budget, storage_layout

HOST = ("kv_growth", "kv_driver", "kv_free", "kv_weight_floor", "kv_stable", "kv_rounding", "kv_no_state_room",
        "kv_bad_total", "kv_bad_capacity", "kv_min", "kv_partial", "kv_page_limit", "kv_legacy", "kv_receipt",
        "kv_corrupt", "kv_too_small", "kv_wrong_op", "kv_combined", "kv_combined_max", "kv_single_max")
FIXTURES = {"expanded": "", "reduced": "", "wrong_page": "layout", "wrong_device": "layout", "missing": "missing",
            "truncated": "malformed", "stale": "old size", "too_large": "whole pages", "cap_again": "whole pages",
            "too_small": "whole pages", "increase": "increased", "extra": "duplicate", "unstable": "unconfirmed",
            "wrong_reply": "receipt", "wrong_storage": "physical", "no_reply": "receipt", "dup_reply": "receipt"}
PLAN = re.compile(r"WORKER_KV_BUDGET gpu=(\d+) current=(\d+) page_bytes=(\d+) available=(\d+) target=(\d+)")
BATCHES = (((1, 0, 512), (2, 0, 512)), ((2, 512, 512), (1, 512, 512)), ((1, 1024, 1), (2, 1024, 1)))


def audit(log, stdout, layout, row, vocab, *, legacy_fixture=False):
    """/**
     * 将各次整页预算、最终物理占用与协调器收到的可用页数对照。
     * @param log 正式检查器的 Worker 诊断文件。
     * @param stdout 协调器收到的加载回执记录。
     * @param layout 配置推导的逻辑页及两种活动状态的字节数。
     * @param row 保存每次容量变化及预热后余额。
     * @param vocab 有效词表大小，用于核对额外的多行分数矩阵。
     * @param legacy_fixture 仅原合成样例省略排序空间，真实设备必须逐项核对。
     */"""
    audit_budget(log, layout, 2, row, vocab=vocab, legacy_fixture=legacy_fixture)
    data = row["startup"]
    page = layout[0]
    history = row["plans"] = []
    expected = 16
    for line in log.read_text().splitlines():
        if not line.startswith("WORKER_KV_BUDGET"):
            continue
        match = PLAN.fullmatch(line)
        if not match:
            raise ValueError("malformed KV budget")
        gpu, current, size, available, target = map(int, match.groups())
        if gpu != data["gpu"] or size != page:
            raise ValueError("KV device or layout mismatch")
        if current != expected:
            raise ValueError("KV old size mismatch")
        if target != available // page or target < 16:
            raise ValueError("wrong number of whole pages")
        if history:
            if history[-1]["current"] == current:
                raise ValueError("duplicate stable plan")
            if available > history[-1]["available"]:
                raise ValueError("increased budget during recalibration")
        history.append(dict(current=current, available=available, target=target))
        expected = target

    if not history:
        raise ValueError("missing budget")
    if history[-1]["current"] != expected:
        raise ValueError("unconfirmed resize")
    receipts = [line for line in stdout.read_text().splitlines() if line.startswith("QWEN35_KV_PAGES")]
    if receipts != [f"QWEN35_KV_PAGES {expected}"]:
        raise ValueError("KV receipt mismatch")
    if data["kv"] != expected * page:
        raise ValueError("KV physical pool size mismatch")
    row["pages_per_pool"] = expected


def check_fixture(directory, name, row):
    """从两槽预热样例逐项注入布局、向下取整、校准顺序和回执错误。"""
    log = directory / "worker.log"
    stdout = directory / "receipt.txt"
    pages = 19 if name == "reduced" else 20
    actual = pages - int(name == "wrong_storage")
    growth = 8000 + actual * 1024 + (500 if name == "reduced" else 0)
    lines = ["WORKER_KV_BUDGET gpu=0 current=16 page_bytes=1024 available=20683 target=20",
             "WORKER_KV_BUDGET gpu=0 current=20 page_bytes=1024 available=20683 target=20"]
    if name == "reduced":
        lines[-1] = lines[-1].replace("20683 target=20", "20183 target=19")
        lines.append(lines[-1].replace("current=20", "current=19"))
    if name in ("too_large", "cap_again", "too_small"):
        lines[0] = lines[0].replace("target=20", "target=" + dict(too_large="21", cap_again="16", too_small="19")[name])
    if name == "wrong_page":
        lines[0] = lines[0].replace("1024", "512")
    if name == "wrong_device":
        lines[0] = lines[0].replace("gpu=0", "gpu=1")
    if name == "stale":
        lines[-1] = lines[-1].replace("current=20", "current=16")
    if name == "increase":
        lines[-1] = lines[-1].replace("20683", "20684")
    if name == "extra":
        lines.append(lines[-1])
    if name == "missing":
        lines.clear()
    if name == "unstable":
        lines.pop()
    if name == "truncated":
        lines[-1] = lines[-1].split(" target")[0]
    lines.append(f"WORKER_MEMORY gpu=0 total=32768 before=32000 after={32000 - growth} engine=29491 "
                 f"weights=8000 kv={actual * 1024} conv=0 recurrent=0 managed=8 remaining={29491 - growth - 808} "
                 "slots=2 conv_slot=128 recurrent_slot=256 conv_temp=0 recurrent_temp=0 reserved=768")
    log.write_text("\n".join(lines) + "\n")
    copies = 0 if name == "no_reply" else 2 if name == "dup_reply" else 1
    stdout.write_text(f"QWEN35_KV_PAGES {pages + int(name == 'wrong_reply')}\n" * copies)
    try:
        audit(log, stdout, (1024, 128, 256), row, 4, legacy_fixture=True)
    except ValueError as exc:
        if not FIXTURES[name] or FIXTURES[name] not in str(exc):
            raise
        row["rejected"] = str(exc)
    else:
        if FIXTURES[name] or row["pages_per_pool"] != pages:
            raise AssertionError("unexpected KV verdict")


def probe(args, directory, row, *, peer=False):
    """只运行已有主机或单卡检查器，设备路径通过正式进程组提交两个独立请求。"""
    name = row["case"]
    build = args.build.resolve()
    command = [str(build / "weaveinfer_qwen35_index_check")]
    env = os.environ.copy()
    if args.model:
        command.extend(["--kv-budget-device", str(build / "weaveinfer_tp_worker"), str(args.model.resolve()),
                        str(directory / "results.txt")])
        for key in tuple(env):
            if key in ("WEAVEINFER_TP", "WEAVEINFER_QWEN35_THREAD_TP", "WEAVEINFER_QWEN35_TEST_FAIL_AFTER_CONV") or (
                    key.startswith("WEAVEINFER_") and key.endswith("_TRACE_DIR")):
                env.pop(key, None)
        env.update(WEAVEINFER_SKIP_WARMUP="0", WEAVEINFER_PREFIX_CACHE="0", WEAVEINFER_CUDA_GRAPH="0",
                   WEAVEINFER_QWEN35_ENABLE_MTP="0", WEAVEINFER_EXECUTOR_SAMPLE_TRACE_DIR=str(directory))
    else:
        command.extend(["--kv-budget", name])
    result = run_case(name, command, directory, 900 if args.model else 30, parse_json=False, environment=env)
    row["native"] = result
    stdout = directory / f"{name}.stdout.log"
    if result["status"] != "PASS" or f"QWEN35_KV_BUDGET_PASS {name}" not in stdout.read_text().splitlines():
        raise RuntimeError(result.get("reason", "missing KV verdict"))
    if args.model:
        config = json.loads((args.model / "config.json").read_text())
        return config.get("text_config", config), args.model, stdout


def check_device(directory, config, model, stdout, row):
    """核对六条实际应答，按请求分别复算两步贪心采样，保留完整分数文件。"""
    from transformers import AutoTokenizer
    audit(directory / f"{row['case']}.stderr.log", stdout, storage_layout(config), row, config["vocab_size"])
    replies = [list(map(int, line.split())) for line in (directory / "results.txt").read_text().splitlines()]
    expected = [(ctx, 1, start + count) for batch in BATCHES for ctx, start, count in batch]
    if len(replies) != len(expected) or any(len(r) != 4 or tuple(r[:3]) != prefix or
            (r[2] == 512 and r[3]) or not 0 <= r[3] < config["vocab_size"] for r, prefix in zip(replies, expected)):
        raise ValueError(f"invalid batch progress {replies}")
    tokenizer = AutoTokenizer.from_pretrained(str(model), trust_remote_code=False, local_files_only=True)
    results = generations(directory, config["vocab_size"], tokenizer.decode, batches=BATCHES,
                          owners={1: (1, 1, 1024), 2: (2, 1, 1024)}, outputs={1: 2, 2: 2},
                          inputs=lambda ctx: list(range(ctx * 1000, ctx * 1000 + 1024)))
    row["generated"] = {k: v["token_ids"] for k, v in results.items()}


if __name__ == "__main__":
    sys.exit(run_suite("单卡共享 KV 扩容与跨页执行", FIXTURES, HOST, ("tp1_kv_budget",),
                       check_fixture, check_device, probe=probe))

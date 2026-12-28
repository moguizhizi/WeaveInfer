#!/usr/bin/env python3
"""检查进程后端完整历史的最低驻留页数、实际分块增长和入队前拒绝。"""

import json
import os
from unittest.mock import patch

from generation_alignment import compare_generation_top5
from run_disk_prefix import receipts
from run_host_prefix import CASES, SEED, audit, capture, fixture as host_fixture
from run_qwen35_batch import run_suite
from run_qwen35_prefix import options, probe, request
from run_qwen35_tp_eviction import forward_pages
from run_qwen35_tp_session import require
from weaveinfer.qwen3_process_session import GenerationRejected
from weaveinfer.util import make_normal_llm_model

TAG = "WEAVEINFER_KV_RESIDENCY"
# 输入数、输出上限、分块大小、完成 Prefill 时的逻辑页数。
INPUTS = {"below": (127, 1, 128, 1), "equal": (128, 1, 128, 1), "above": (129, 1, 128, 2),
          "more_output": (128, 4, 128, 1), "small_chunks": (1024, 1, 128, 8),
          "large_chunks": (1024, 1, 256, 8), "at_capacity": (2048, 1, 256, 16)}
TIERS = {"gpu": "gpu_first", "cpu": "full", "disk": "full"}
BAD = {"lost": "missing verdict", "extra": "missing verdict", "identity": "wrong owner",
       "reorder": "wrong owner", "duplicate": "wrong owner", "input": "wrong shape",
       "output": "wrong shape", "page": "wrong shape", "maximum": "wrong capacity",
       "deduct_hit": "wrong demand", "only_chunk": "wrong demand", "count_generation": "wrong demand",
       "round_down": "wrong demand", "allow_over": "wrong rejection", "reject_equal": "wrong rejection",
       "admitted": "admitted rejection", "work": "rejected work", "temporary": "wrong error",
       "idle": "wrong evidence", "retry": "wrong evidence", "false_limit": "wrong evidence",
       "missing_progress": "wrong growth", "extra_progress": "wrong growth", "premature": "wrong growth"}


def validate(log, expected, limit, row):
    """/** 输入与输出分开核对，缓存命中、每轮分块和最大生成数均不改变本路径的完整驻留需求。 */"""
    records = row["residency"] = [line.split()[1:] for line in log.splitlines() if line.startswith(TAG + " ")]
    require(len(records) == len(expected), "missing verdict or extra row")
    owners = set()
    for fields, (uuid, length, output, pages) in zip(records, expected, strict=True):
        require(len(fields) == 7 and fields[0] == uuid and uuid not in owners, "wrong owner")
        owners.add(uuid)
        tokens, generated, size, required, maximum, rejected = map(int, fields[1:])
        require((tokens, generated, size) == (length, output, 128), "wrong shape")
        require(maximum == limit, "wrong capacity")
        require(required == pages, "wrong demand")
        require(rejected == int(pages > limit), "wrong rejection")


def rejection(report, pages):
    """/** 超限拒绝发生在请求取得资源之前，结果中不应存在有效输出或归还过程。 */"""
    require(report["status"] == "FAIL" and report["error"] == "kv_cache_capacity_exceeded", "wrong error")
    require(report["admitted"] is False and report["reusable"] is True and not report["cancelled"],
            "admitted rejection")
    require(report["steps"] == [] and "token_ids" not in report and "request_cleanup" not in report, "rejected work")
    expected = dict(input_tokens=pages * 128 + 1, max_supported_input_tokens=pages * 128,
                    max_available_pages=pages, required_pages=pages + 1)
    require(report["kv_rejection"] == expected, "wrong evidence")


def growth(progress, length, chunk):
    """/** 冷请求无其他任务竞争，核对每块结束位置和所有历史页数。 */"""
    ends = [*range(chunk, length, chunk), length]
    require(progress == [(end, (end + 127) // 128) for end in ends], "wrong growth")


def tier_sequence(row, source):
    """/** 将超限请求放在施压与命中之间，命中和清空后重算的最低页数必须相同。 */"""
    capacities, pressure, _ = CASES[TIERS[source]]
    limit = min(capacities)
    length = limit * 128 + 1
    expected = [(row[label]["uuid"], n, count, demand) for label, n, count, demand in (
        ("seed", 256, 1, 2), ("pressure", pressure, 1, 2 if source == "gpu" else 16),
        ("rejected", length, 1, limit + 1), ("result", 257, 2, 3), ("reference", 257, 2, 3))]
    return expected


def fixture(directory, name, row):
    """/** 构造独立的入队记录与拒绝证据，覆盖容量边界、整段最小需求和已恢复位置。 */"""
    length, output, chunk, pages = INPUTS.get(name, INPUTS["large_chunks"])
    limit = 18 if name == "gpu" else 16
    expected = [(f"{i:032x}", *spec) for i, spec in enumerate((
        (length, output, pages), (128, 4, 1), (257, 2, 3), (2048, 1, 16), (128 * limit + 1, 1, limit + 1)), 1)]
    records = [[key, n, count, 128, demand, limit, int(demand > limit)] for key, n, count, demand in expected]
    progress = [(min(i + chunk, length), (min(i + chunk, length) + 127) // 128) for i in range(0, length, chunk)]
    report = row["rejection"] = dict(status="FAIL", error="kv_cache_capacity_exceeded", admitted=False,
                                    reusable=True, cancelled=False, steps=[], kv_rejection=dict(
                                        input_tokens=128 * limit + 1, max_supported_input_tokens=128 * limit,
                                        max_available_pages=limit, required_pages=limit + 1))
    if name in TIERS:
        host_fixture(directory, TIERS[name], row)
        if name == "disk":
            root = directory / "trace"
            for rank in range(2):
                (root / f"rank_{rank}" / "disk_3.txt").write_text(f'{row["result"]["uuid"]} 1 3 256 2 2 1')
            receipts(root, row)
        row["rejected"] = dict(report, uuid="a" * 32)
        expected = tier_sequence(row, name)
        records = [[row[key]["uuid"], n, count, 128, demand, limit, rejected]
                   for key, n, count, demand, rejected in (
                       ("seed", 256, 1, 2, 0), ("pressure", 129, 1, 2, 0) if name == "gpu" else
                       ("pressure", 2047, 1, 16, 0), ("rejected", limit * 128 + 1, 1, limit + 1, 1),
                       ("result", 257, 2, 3, 0), ("reference", 257, 2, 3, 0))]
    if name == "lost":
        records.pop()
    if name == "extra":
        records.append(records[0])
    if name == "reorder":
        records.reverse()
    if name == "duplicate":
        records[2] = records[0]
    for case, i, field, value in (("identity", 0, 0, "f" * 32), ("input", 0, 1, 5), ("output", 0, 2, 4),
                                  ("page", 0, 3, 64), ("maximum", 0, 5, 48), ("deduct_hit", 2, 4, 1),
                                  ("only_chunk", 0, 4, 2), ("count_generation", 1, 4, 2), ("round_down", 2, 4, 2),
                                  ("allow_over", 4, 6, 0), ("reject_equal", 3, 6, 1)):
        if name == case:
            records[i][field] = value
    if name == "admitted":
        report["admitted"] = True
    if name == "work":
        report["steps"].append(1)
    if name == "temporary":
        report["error"] = "waiting"
    if name == "idle":
        report["kv_rejection"]["max_available_pages"] = 2
    if name == "retry":
        report["kv_rejection"]["retryable"] = True
    if name == "false_limit":
        report["kv_rejection"]["max_supported_input_tokens"] = 1024
    if name == "missing_progress":
        progress.pop()
    if name == "extra_progress":
        progress.append(progress[-1])
    if name == "premature":
        progress[0] = (chunk, pages)
    log = "\n".join(TAG + " " + " ".join(map(str, record)) for record in records)
    (directory / "native.stderr.log").write_text(log)
    row["growth"] = progress
    try:
        validate(log, expected, limit, row)
        rejection(report, limit)
        growth(progress, length, chunk)
    except AssertionError as error:
        require(name in BAD and BAD[name] in str(error), f"{name}: {error}")
        row["detected"] = str(error)
        return
    require(name not in BAD, "damaged minimum residency evidence accepted")


def tier(directory, args, row, source):
    """/** 已有同前缀副本后，先拒绝比整池多一个位置的请求，再核对合法续算与冷对照。 */"""
    scenario = TIERS[source]
    limit = min(CASES[scenario][0])
    length = limit * 128 + 1

    def reject(model):
        """/** 复用当前实例和已经计算过的前缀，保留下一个合法请求的上下文编号。 */"""
        row["log"] = str(model.output / "session" / "native.stderr.log")
        try:
            model.generate(request(SEED + [71] * (length - len(SEED))))
        except GenerationRejected as error:
            row["rejected"] = error.report
            rejection(error.report, limit)
            return
        raise AssertionError("oversized input accepted")

    layers = capture(directory, args, row, scenario, disk=source == "disk", before_result=reject)
    root = directory / "trace"
    audit(root, row, layers, scenario)
    if source == "disk":
        receipts(root, row)
    else:
        require("disk_prefix" not in row["ready"]["model_features"]["common"], "unexpected disk path")
    row["comparison"] = compare_generation_top5(row["result"], row["reference"])
    require(row["comparison"]["status"] == "PASS", "tier generation mismatch")
    return tier_sequence(row, source), limit


def cold(directory, args, row, name):
    """/** 从正式页表逐层核对每个 Prefill 块，清空后用相同参数再次独立生成。 */"""
    length, output, chunk, pages = INPUTS[name]
    trace = directory / "trace"
    trace.mkdir()
    model_path, build = args.model.resolve(), args.build.resolve()
    config = json.loads((model_path / "config.json").read_text())
    text = config.get("text_config", config)
    kinds = text.get("layer_types")
    layers = "".join("L" if (kinds[i] == "linear_attention" if kinds else
                             (i + 1) % text["full_attention_interval"] != 0) else "F"
                     for i in range(text["num_hidden_layers"]))
    settings = dict(WEAVEINFER_QWEN35_INDEX_TRACE_DIR=str(trace.resolve()),
                    WEAVEINFER_QWEN35_TEST_KV_PAGES="16,18", WEAVEINFER_PREFIX_CACHE="0",
                    WEAVEINFER_CUDA_GRAPH="0", WEAVEINFER_QWEN35_ENABLE_MTP="0",
                    WEAVEINFER_SKIP_WARMUP="0", USE_TORCH="0")
    with patch.dict(os.environ, settings):
        opts = options(directory / "logs", model_path, build / "weaveinfer_tp_generate", build / "weaveinfer_tp_worker",
                       ["--prefix-cache", "true", "--prefix-cache-snapshot-interval-tokens", "256"], (0, 1))
        opts.chunked_prefill_size = chunk
        job = dict(request([47 + i % 27 for i in range(length)], output), trace_top5=True)
        with make_normal_llm_model(opts) as model:
            row["log"] = str(model.output / "session" / "native.stderr.log")
            row["ready"] = model.ready
            require(model.backend == "qwen35_process_tp2_eager" and
                    model.ready["kv_capacity"] == dict(page_tokens=128, max_available_pages=16), "wrong capacity")
            for label in ("result", "reference"):
                if label == "reference":
                    model.clear_prefix_cache()
                result = row[label] = model.generate(job)
                require(result["restored_tokens"] == 0 and len(result["token_ids"]) == output, "wrong cold request")
                result["text"] = model.hf_tokenizer.decode(result["token_ids"], skip_special_tokens=False)
        require(model.session.process_group_reaped, "unreleased Worker group")
    row["comparison"] = compare_generation_top5(row["result"], row["reference"])
    require(row["comparison"]["status"] == "PASS", "cold generation mismatch")
    row["growth"] = []
    for rank, capacity in enumerate((16, 18)):
        used = set()
        folder = trace / f"rank_{rank}"
        for handle, label in enumerate(("result", "reference"), 1):
            indices = forward_pages(folder, layers, used, handle, row[label], length, 0, ())
            require(max(indices) < capacity, "wrong physical page")
            progress = []
            for path in folder.glob(f"index_{handle}_*.txt"):
                lines = path.read_text().splitlines()
                start, count = map(int, lines[0].split()[4:6])
                if start < length:
                    progress.append((start + count, (len(lines[1 + layers.index("F")].split()) - 2) // 2))
            row["growth"].append(sorted(progress))
            growth(sorted(progress), length, chunk)
        require(used == {file.name for file in folder.glob("index_*")}, "unexpected cold computation")
    return [(row[key]["uuid"], length, output, pages) for key in ("result", "reference")], 16


def device(directory, args, row):
    """/** 关联原生协调器真实判定与各卡输出，不从模拟回执推断设备是否执行。 */"""
    from pathlib import Path
    name = row["case"]
    with patch.dict(os.environ, WEAVEINFER_GENERATION_PROGRESS_TRACE="1"):
        expected, limit = (tier if name in TIERS else cold)(directory, args, row, name)
    validate(Path(row["log"]).read_text(), expected, limit, row)


if __name__ == "__main__":
    raise SystemExit(run_suite("完整历史最低驻留量与分层回载", (*INPUTS, *TIERS, *BAD), (), (*INPUTS, *TIERS),
                               fixture, device, probe=probe, world=2))

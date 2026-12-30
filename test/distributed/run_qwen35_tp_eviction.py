#!/usr/bin/env python3
"""稠密 TP2 真实快照淘汰与逐卡恢复证据对照。合成模式只检查判定器。"""

import json
import os
import sys
from unittest.mock import patch

from generation_alignment import compare_generation_top5
from run_qwen35_batch import run_suite
from run_qwen35_index import layer_pages
from run_qwen35_prefix import options, probe, request
from weaveinfer.util import make_normal_llm_model

# 发布输入长度、续算输入长度、各卡首次实际淘汰的位置、应共同恢复的位置。位置从序列起点计。
SCENARIOS = {
    "sparse": (769, 769, (512, 768), 256),
    "longest": (769, 769, (768, 0), 512),
    "bounded": (769, 512, (0, 768), 256),
    "disjoint": (513, 513, (256, 512), 0),
    "missing_rank": (257, 257, (0, 256), 0),
}
ERRORS = {
    "lost_rank": "missing rank", "lost_vote": "missing selection", "wrong_owner": "identity",
    "extra_local": "local positions", "min_of_max": "common positions", "not_longest": "selection",
    "false_hit": "coordinator", "missing_forward": "missing forward", "bad_origin": "forward position",
    "bad_pages": "prefix page", "wrong_step": "decode input", "damaged_mask": "local positions",
    "bad_layer": "wrong layer", "extra_context": "unexpected index", "bad_boundary": "boundary",
    "lost_eviction": "eviction receipt", "wrong_eviction": "eviction receipt",
}
LABELS = ("seed", "result", "reference")


def mask(positions, context_tokens):
    """/**
     * 按加载回执推导 TP 前缀标记宽度，独立核对本卡和跨卡交集的每一位。
     * @param positions 已发布且符合本次恢复边界的整页末尾位置，单位 Token。
     * @param context_tokens 协调器协商的单请求长度上限，与物理页池容量和分块大小独立。
     * @return 每个逻辑页一位，最后不足整页时保留零位。
     */"""
    if type(context_tokens) is not int or context_tokens <= 0:
        raise ValueError("invalid prefix context limit")
    return "".join("1" if start + 128 in positions else "0" for start in range(0, context_tokens, 128))


def forward_pages(folder, layers, used, ctx, result, length, expected, seed_pages):
    """/** 逐层确认真实续算起点、物理页与上一步采样 ID，返回该上下文最终页序。 */"""
    key, generation = result["uuid"], "1"
    # 从实际恢复边界开始逐段遍历，核对前缀物理页稳定、未漏算，Decode 消费本请求上一步结果。
    pages = seed_pages[:expected // 128]
    start = expected
    while start < length + len(result["token_ids"]) - 1:
        path = folder / f"index_{ctx}_{start}.txt"
        if not path.is_file():
            raise ValueError("missing forward evidence")
        used.add(path.name)
        lines = path.read_text().splitlines()
        uuid, gen, handle, offset, origin, count, token = lines[0].split()
        if (uuid, gen, int(handle)) != (key, generation, ctx):
            raise ValueError("wrong forward identity")
        end = start + int(count)
        if int(origin) != start or int(offset) < 0 or end <= start or (
                start < length and end > length) or (start >= length and end != start + 1):
            raise ValueError("wrong forward position")
        if int(token) != (0 if start < length else result["token_ids"][start - length]):
            raise ValueError("wrong decode input")
        current = layer_pages(lines, layers, end, path.name)
        if current[:len(pages)] != pages:
            raise ValueError("changed prefix page")
        pages, start = current, end
    return pages


def audit(directory, layers, scenario, row):
    """/** 对照已知淘汰位置与实际逐卡索引，拒绝用协调器的单个长度替代各卡续算证据。 */"""
    seed_len, target_len, evictions, selected = SCENARIOS[scenario]
    root = directory / "trace"
    if {p.name for p in root.iterdir()} != {"rank_0", "rank_1"}:
        raise ValueError("missing rank evidence")
    if len({row[label]["uuid"] for label in LABELS}) != 3:
        raise ValueError("duplicate request identity")
    valid = set(range(256, min(seed_len, target_len), 256))
    common = valid.difference(evictions)
    if max(common, default=0) != selected:
        raise ValueError("incorrect test expectation")

    context = row["ready"]["context_limit"]
    row["positions"] = []
    for rank, evicted in enumerate(evictions):
        folder = root / f"rank_{rank}"
        event = folder / "evicted.txt"
        if event.is_file() != bool(evicted) or (evicted and event.read_text().split() != [
                row["seed"]["uuid"], "1", "1", str(evicted)]):
            raise ValueError("wrong eviction receipt")
        if {p.name for p in folder.glob("prefix_*")} != {f"prefix_{i}.txt" for i in (1, 2, 3)}:
            raise ValueError("missing selection")
        used = set()
        seed_pages = ()
        for ctx, label in enumerate(LABELS, 1):
            result = row[label]
            length = seed_len if ctx == 1 else target_len
            expected = selected if ctx == 2 else 0
            if result["restored_tokens"] != expected or len(result["token_ids"]) != (1 if ctx == 1 else 8):
                raise ValueError("wrong coordinator receipt")
            key, generation, limit, local, group, actual = (folder / f"prefix_{ctx}.txt").read_text().split()
            if (key, generation) != (result["uuid"], "1"):
                raise ValueError("wrong request identity")
            if int(limit) != (length - 1) // 128 * 128:
                raise ValueError("wrong boundary")
            if local != mask(valid.difference({evicted}) if ctx == 2 else (), context):
                raise ValueError("wrong local positions")
            if group != mask(common if ctx == 2 else (), context):
                raise ValueError("wrong common positions")
            if int(actual) != expected:
                raise ValueError("wrong selection")
            row["positions"].append(dict(rank=rank, request=key, local=local, common=group, selected=expected))

            pages = forward_pages(folder, layers, used, ctx, result, length, expected, seed_pages)
            if ctx == 1:
                seed_pages = pages
        if used != {p.name for p in folder.glob("index_*")}:
            raise ValueError("unexpected index")


def capture(directory, args, row, seed_len, target_len, evictions, expiry=(0, 0), state_failure=(0, 0)):
    """/** 正式常驻 TP2 路径注入快照淘汰或领取后的状态分配失败，保留冷、热请求和逐卡证据。 */"""
    trace = directory / "trace"
    trace.mkdir()
    model_path = args.model.resolve()
    build = args.build.resolve()
    config = json.loads((model_path / "config.json").read_text())
    text = config.get("text_config", config)
    kinds = text.get("layer_types")
    layers = "".join("L" if (kinds[i] == "linear_attention" if kinds else
                              (i + 1) % text["full_attention_interval"] != 0) else "F"
                     for i in range(text["num_hidden_layers"]))
    source = [11 + i % 27 for i in range(seed_len)]
    job = dict(request(source[:target_len], 8), trace_top5=True)
    settings = dict(WEAVEINFER_QWEN35_INDEX_TRACE_DIR=str(trace.resolve()),
                    WEAVEINFER_QWEN35_TEST_RESTORE_STATE=",".join(map(str, state_failure)),
                    WEAVEINFER_QWEN35_TEST_EXPIRE_CLAIM=",".join(map(str, expiry)),
                    WEAVEINFER_QWEN35_TEST_EVICT_SNAPSHOT=",".join(map(str, evictions)),
                    WEAVEINFER_PREFIX_CACHE="0", WEAVEINFER_CUDA_GRAPH="0", WEAVEINFER_QWEN35_ENABLE_MTP="0",
                    WEAVEINFER_SKIP_WARMUP="0", USE_TORCH="0")
    with patch.dict(os.environ, settings):
        config = options(directory / "logs", model_path, build / "weaveinfer_tp_generate",
                         build / "weaveinfer_tp_worker", ["--prefix-cache", "true",
                         "--prefix-cache-snapshot-interval-tokens", "256"], (0, 1))
        with make_normal_llm_model(config) as model:
            row["ready"] = model.ready
            if (model.backend != "qwen35_process_tp2_eager" or
                    [w["device"] for w in model.ready["workers"]] != [0, 1] or
                    model.ready["prefix_cache"]["snapshot_tokens"] != 256):
                raise RuntimeError("wrong TP2 execution path")
            row["seed"] = model.generate(request(source))
            row["result"] = model.generate(job)
            row["clear"] = model.clear_prefix_cache()
            row["reference"] = model.generate(job)
            for label in ("result", "reference"):
                data = row[label]
                data["text"] = model.hf_tokenizer.decode(data["token_ids"], skip_special_tokens=False)
        if not model.session.process_group_reaped:
            raise RuntimeError("worker group still active")
    return layers


def device(directory, args, row):
    """/** 按各卡预置的发布淘汰位置检查最终交集与生成结果。 */"""
    name = row["case"]
    layers = capture(directory, args, row, *SCENARIOS[name][:3])
    audit(directory, layers, name, row)
    row["generation"] = compare_generation_top5(row["result"], row["reference"])
    if row["generation"]["status"] != "PASS":
        raise ValueError("TP2 generation mismatch")


def fixture(directory, name, row):
    """/** 用不同物理页号和独立请求身份构造各卡记录，每个负例只扰动一个检查条件。 */"""
    scenario = name if name in SCENARIOS else "sparse"
    context = 8193
    row["ready"] = dict(context_limit=context)
    seed_len, target_len, evictions, selected = SCENARIOS[scenario]
    for rank in range(2):
        folder = directory / "trace" / f"rank_{rank}"
        if rank == 1 and name == "lost_rank":
            continue
        folder.mkdir(parents=True)
        if evictions[rank]:
            (folder / "evicted.txt").write_text(f"{1:032x} 1 1 {evictions[rank]}")
        for ctx, label in enumerate(LABELS, 1):
            length = seed_len if ctx == 1 else target_len
            resume = selected if ctx == 2 else 0
            key = f"{ctx:032x}"
            row[label] = dict(uuid=key, restored_tokens=resume, token_ids=[3] * (1 if ctx == 1 else 8))
            local = [p for p in (256, 512, 768) if ctx == 2 and p < length and p != evictions[rank]]
            group = [p for p in local if p != evictions[1 - rank]]
            limit = (length - 1) // 128 * 128
            record = f"{key} 1 {limit} {mask(local, context)} {mask(group, context)} {resume}"
            (folder / f"prefix_{ctx}.txt").write_text(record)
            for start in [resume, *range(length, length + len(row[label]["token_ids"]) - 1)]:
                count = length - start if start < length else 1
                pages = [str(rank * 20 + i) for i in range((start + count + 127) // 128)]
                header = f"{key} 1 {ctx} 0 {start} {count} {0 if start < length else 3}"
                (folder / f"index_{ctx}_{start}.txt").write_text(
                    header + "\n0 L 0 1\n1 F " + " ".join(pages * 2) + "\n")

    folder = directory / "trace" / "rank_1"
    if name not in SCENARIOS and name != "lost_rank":
        vote = folder / "prefix_2.txt"
        line = vote.read_text().split()
        for error, i, value in (("wrong_owner", 0, "x"), ("bad_boundary", 2, "0"),
                                ("extra_local", 3, mask([256, 512, 768], context)), ("damaged_mask", 3, "01"),
                                ("min_of_max", 4, mask([512], context)), ("not_longest", 5, "0")):
            if name == error:
                line[i] = value
                vote.write_text(" ".join(line))
        index = folder / "index_2_256.txt"
        if name == "lost_vote":
            vote.unlink()
        elif name == "lost_eviction":
            (folder / "evicted.txt").unlink()
        elif name == "wrong_eviction":
            (folder / "evicted.txt").write_text(f"{1:032x} 1 1 256")
        elif name == "false_hit":
            row["result"]["restored_tokens"] = 512
        elif name == "missing_forward":
            index.unlink()
        elif name == "extra_context":
            (folder / "index_4_0.txt").touch()
        elif name == "bad_origin":
            index.write_text(index.read_text().replace(" 256 ", " 0 "))
        elif name == "wrong_step":
            path = folder / "index_2_769.txt"
            path.write_text(path.read_text().replace(" 3\n", " 7\n"))
        elif name == "bad_pages":
            index.write_text(index.read_text().replace(" 20 ", " 30 "))
        elif name == "bad_layer":
            index.write_text(index.read_text().replace("1 F", "1 L"))
    try:
        audit(directory, "LF", scenario, row)
    except ValueError as error:
        if name not in ERRORS or ERRORS[name] not in str(error):
            raise
        row["detected"] = str(error)
    else:
        if name in ERRORS:
            raise AssertionError("invalid trace accepted")


if __name__ == "__main__":
    sys.exit(run_suite("TP2 各卡独立淘汰后的共同恢复", (*SCENARIOS, *ERRORS), (), SCENARIOS,
                       fixture, device, probe=probe, world=2))

#!/usr/bin/env python3
"""TP2 真实驻留前缀压力下的 Prefill 缩块、独占尾页与跨页 Decode。"""

import json
import os
import sys
from unittest.mock import patch

from generation_alignment import compare_generation_top5
from run_qwen35_batch import run_suite
from run_qwen35_prefix import options, probe, request
from run_qwen35_tp_eviction import forward_pages
from weaveinfer.util import make_normal_llm_model

# 每卡真实页池上限、热身前缀的整页数、下一请求的输入长度、预期 Prefill 分块。之后各执行一次 Decode。
CASES = {
    "small_first": ((16, 18), 14, 385, [256, 1, 127, 1]),
    "small_last": ((18, 16), 14, 385, [256, 1, 127, 1]),
    "both_full": ((16, 16), 16, 129, [1, 127, 1]),
    "decode_grow": ((16, 18), 14, 256, [256]),
    "decode_tail": ((16, 18), 14, 255, [255]),
    "one_free": ((18, 17), 16, 257, [128, 1, 127, 1]),
}
BAD = {
    "missing_rank": "missing pool", "lost_value": "pool counts", "extra_write": "unexpected traces",
    "wrong_chunk": "submission", "early_evict": "pool counts", "over_evict": "pool counts",
    "wrong_card": "pool counts", "wrong_state": "wrong linear slots", "wrong_output": "decode input",
    "unknown_context": "identity", "double_page": "invalid KV mapping", "bad_range": "physical range",
    "false_hit": "restored", "reuse_live": "reclaimed order", "missing_token": "generation length",
    "untracked": "pool counts", "missing_cap": "loaded capacity", "missing_cold": "missing forward",
}


def spans(length):
    """/** 未施压时使用启动参数给出的最大块长。 */"""
    return [min(320, length - start) for start in range(0, length, 320)]


def audit(directory, layers, scenario, row):
    """/** 源请求逐页核实，热请求按各卡独立缺口检查，清空后重新走整块前向。 */"""
    limits, cached, length, expected = CASES[scenario]
    if row["ready"].get("kv_capacity") != dict(max_available_pages=min(limits), page_tokens=128):
        raise ValueError("loaded capacity")
    if len({row[key]["uuid"] for key in ("seed", "result", "reference")}) != 3:
        raise ValueError("wrong identity")
    row["pool_history"] = []
    for rank, capacity in enumerate(limits):
        folder = directory / "trace" / f"rank_{rank}"
        used, records = set(), set()
        seed = ()
        retired = 0
        for handle, (label, prompt, chunks) in enumerate((
                ("seed", cached * 128, spans(cached * 128)),
                ("result", length, [*expected, 1]),
                ("reference", length, [*spans(length), 1])), 1):
            result = row[label]
            if result["restored_tokens"] != 0:
                raise ValueError("unexpected restored prefix")
            if len(result["token_ids"]) != (1 if handle == 1 else 2):
                raise ValueError("wrong generation length")
            pages = forward_pages(folder, layers, used, handle, result, prompt, 0, ())
            if max(pages) >= capacity:
                raise ValueError("physical range")
            if handle == 1:
                seed = pages
            start = 0
            for count in chunks:
                suffix = f"{handle}_{start}.txt"
                path = folder / ("index_" + suffix)
                if not path.exists() or int(path.read_text().splitlines()[0].split()[5]) != count:
                    raise ValueError("wrong submission")
                proof = folder / ("room_" + suffix)
                if not proof.exists():
                    raise ValueError("missing pool")
                records.add(proof.name)
                start += count
                active = (start + 127) // 128
                kept = 0
                if handle == 2:
                    retired = max(0, active + cached - capacity)
                    kept = cached - retired
                    overwritten = [page for page in pages[:active] if page in seed]
                    if overwritten != list(reversed(seed))[:retired]:
                        raise ValueError("reclaimed order")
                free = capacity - kept - active
                counts = [capacity, free, kept, retired, 0]
                wanted = [[str(i), name, *map(str, counts)] for i, kind in enumerate(layers)
                          if kind == "F" for name in ("K", "V")]
                actual = [line.split() for line in proof.read_text().splitlines()]
                if not wanted or actual != wanted:
                    raise ValueError(f"pool counts rank={rank} file={proof.name} expected={wanted} actual={actual}")
                row["pool_history"].append(dict(rank=rank, request=label, end=start, count=count, free=free,
                                                cached=kept, evicted=retired, occupied=active))
        if (used != {p.name for p in folder.glob("index_*")} or
                records != {p.name for p in folder.glob("room_*")}):
            raise ValueError("unexpected traces")


def device(directory, args, row):
    """/** 使用真实进程、预热和显存预算，仅收紧各卡页数。两次生成共享同一输入和采样配置。 */"""
    limits, cached, length, _ = CASES[row["case"]]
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
    job = dict(request([47 + i % 27 for i in range(length)], 2), trace_top5=True)
    settings = dict(WEAVEINFER_QWEN35_INDEX_TRACE_DIR=str(trace.resolve()),
                    WEAVEINFER_QWEN35_TEST_KV_PAGES=",".join(map(str, limits)),
                    WEAVEINFER_PREFIX_CACHE="0", WEAVEINFER_CUDA_GRAPH="0", WEAVEINFER_QWEN35_ENABLE_MTP="0",
                    WEAVEINFER_SKIP_WARMUP="0", USE_TORCH="0")
    with patch.dict(os.environ, settings):
        args = options(directory / "logs", model_path, build / "weaveinfer_tp_generate",
                       build / "weaveinfer_tp_worker", ["--prefix-cache", "true",
                       "--max-context-length", str(min(limits) * 128),
                       "--prefix-cache-snapshot-interval-tokens", str(cached * 128)], (0, 1))
        with make_normal_llm_model(args) as model:
            row["ready"] = model.ready
            if (model.backend != "qwen35_process_tp2_eager" or
                    [w["device"] for w in model.ready["workers"]] != [0, 1] or
                    model.ready["prefix_cache"]["snapshot_tokens"] != cached * 128):
                raise RuntimeError("wrong TP2 execution path")
            row["seed"] = model.generate(request([11 + i % 27 for i in range(cached * 128)]))
            row["result"] = model.generate(job)
            row["clear"] = model.clear_prefix_cache()
            row["reference"] = model.generate(job)
            for label in ("result", "reference"):
                result = row[label]
                result["text"] = model.hf_tokenizer.decode(result["token_ids"], skip_special_tokens=False)
        if not model.session.process_group_reaped:
            raise RuntimeError("unreleased Worker group")
    audit(directory, layers, row["case"], row)
    row["generation"] = compare_generation_top5(row["result"], row["reference"])
    if row["generation"]["status"] != "PASS":
        raise ValueError("TP2 generation mismatch")


def fixture(directory, name, row):
    """/** 分别构造两张卡的空闲页栈与缓存叶子，模拟真实领页顺序，负例一次损坏一份证据。 */"""
    scenario = "small_first" if name in BAD else name
    limits, cached, length, chunks = CASES[scenario]
    row["ready"] = dict(kv_capacity=dict(max_available_pages=min(limits), page_tokens=128))
    for rank, capacity in enumerate(limits):
        folder = directory / "trace" / f"rank_{rank}"
        folder.mkdir(parents=True)
        free = list(range(capacity))
        trie = []
        evicted = 0
        for handle, (label, prompt, steps) in enumerate((
                ("seed", cached * 128, spans(cached * 128)), ("result", length, [*chunks, 1]),
                ("reference", length, [*spans(length), 1])), 1):
            key = f"{handle:032x}"
            row[label] = dict(uuid=key, restored_tokens=0, token_ids=[3] if handle == 1 else [3, 5])
            start, active = 0, []
            for size in steps:
                while len(active) * 128 < start + size:
                    if not free:
                        free.append(trie.pop())
                        evicted += 1
                    active.append(free.pop())
                suffix = f"{handle}_{start}.txt"
                header = f"{key} 1 {handle} 0 {start} {size} {3 if start >= prompt else 0}"
                (folder / ("index_" + suffix)).write_text(
                    header + "\n0 L 0 1\n1 F " + " ".join(map(str, active * 2)) + "\n")
                text = "".join(f"1 {x} {capacity} {len(free)} {len(trie)} {evicted} 0\n" for x in "KV")
                (folder / ("room_" + suffix)).write_text(text)
                start += size
            if handle == 1:
                trie = active
            else:
                free.extend(active + trie)
                trie.clear()
    if name in BAD:
        corrupt(name, directory / "trace", row)
    try:
        audit(directory, "LF", scenario, row)
    except ValueError as error:
        if name not in BAD or BAD[name] not in str(error):
            raise
        row["rejected"] = str(error)
    else:
        if name in BAD:
            raise AssertionError("damaged KV pressure evidence accepted")


def corrupt(name, trace, row):
    """/** 逐项扰动页池、前向身份、回收数量及输出证据。 */"""
    folder = trace / "rank_0"
    proof = folder / "room_2_0.txt"
    index = folder / "index_2_0.txt"
    if name == "missing_rank":
        (trace / "rank_1" / "room_2_0.txt").unlink()
    elif name == "lost_value":
        proof.write_text(proof.read_text().splitlines()[0])
    elif name == "extra_write":
        (folder / "index_4_0.txt").touch()
    elif name == "wrong_chunk":
        # 将完整合法的调度区间拆成两个，不能靠解析坏行来通过负例。
        lines = index.read_text().splitlines()
        header = lines[0].split()
        header[5] = "128"
        index.write_text(" ".join(header) + "\n0 L 0 1\n1 F 1 1\n")
        header[4] = "128"
        (folder / "index_2_128.txt").write_text(" ".join(header) + "\n" + "\n".join(lines[1:]))
    elif name in ("early_evict", "over_evict", "wrong_card", "untracked"):
        path = folder / ("room_2_256.txt" if name == "over_evict" else proof.name)
        field = {"early_evict": 5, "over_evict": 5, "wrong_card": 2, "untracked": 6}[name]
        lines = path.read_text().splitlines()
        first = lines[0].split()
        first[field] = str(int(first[field]) + 1)
        path.write_text(" ".join(first) + "\n" + lines[1])
    elif name == "wrong_state":
        index.write_text(index.read_text().replace("L 0 1", "L 1 0"))
    elif name == "wrong_output":
        row["result"]["token_ids"][0] += 1
    elif name == "unknown_context":
        index.write_text(index.read_text().replace(" 1 2 0 ", " 1 7 0 "))
    elif name == "double_page":
        index.write_text(index.read_text().replace("F 1 0 1 0", "F 1 1 1 1"))
    elif name in ("bad_range", "reuse_live"):
        for path in folder.glob("index_2_*.txt"):
            lines = path.read_text().splitlines()
            ids = lines[2].split()
            ids[2:] = [("33" if name == "bad_range" else "12") if p == "1" else p for p in ids[2:]]
            path.write_text("\n".join([*lines[:2], " ".join(ids)]))
    elif name == "false_hit":
        row["result"]["restored_tokens"] = 128
    elif name == "missing_token":
        row["result"]["token_ids"].pop()
    elif name == "missing_cap":
        row["ready"].clear()
    elif name == "missing_cold":
        (folder / "index_3_0.txt").unlink()


if __name__ == "__main__":
    sys.exit(run_suite("TP2 驻留页压力与预填充分块", (*CASES, *BAD), (), tuple(CASES), fixture, device,
                       probe=probe, world=2))

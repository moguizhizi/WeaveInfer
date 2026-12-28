#!/usr/bin/env python3
"""分开核验稠密普通 DP 的已加载词表分片和同副本真实组批。只使用已有设备产物。"""

from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import threading
from unittest.mock import patch

from qwen35_batch import SAMPLE
from run_generation_budget import audit_budget, check_frames
from run_generation_rounds import audit_samples
from run_http_admission import require
from run_qwen35_batch import run_suite
from run_qwen35_dp import check_pool, environment
from run_resident_load import factory
from weaveinfer.qwen3_process_chat import text_config
from weaveinfer.util import make_normal_llm_model, make_normal_parser

SAMPLE_DIR = "WEAVEINFER_EXECUTOR_SAMPLE_TRACE_DIR"
TAG = "WEAVEINFER_QWEN35_VOCAB"
FIXTURES = ("tp1", "tp2", "tied", "uneven", "lost", "duplicate", "swapped", "foreign", "overlap",
            "head", "hidden", "empty", "wrong_binding", "unbound", "disagree", "stale", "invalid", "wrong_tag", "trace",
            "batch", "no_frame", "wrong_frame", "extra_row", "wrong_token", "missing_sample", "wrong_uuid")
DEVICE = ("layout_tp1", "layout_tp2", "batch_tp1", "batch_tp2")


def partitions(logs, tp, vocab, hidden, tied, row, *, replicas=2):
    """/**
     * 逐副本复算两张词表的有效行。只接收原生协调器已核对全部源区间后的记录。
     * @param logs 按 DP 编号排列的协调器日志，允许出现其他种类的诊断。
     * @param tp 每个副本的独立 TP 规模。
     * @param vocab 有效词表行数，不包含对齐填充。
     * @param hidden 每行的隐藏维。
     * @param tied 配置是否允许复用输入表，显式输出权重仍可独立加载。
     * @param row 保留所有读取到的分片证据，失败时不删除。
     * @param replicas 启动前约定的副本数，普通 DP 检查固定两个，独立 TP 为一个。
     */"""
    require(len(logs) == replicas and replicas > 0, "wrong replica count")
    rows = row["shards"] = []
    base, extra = divmod(vocab, tp)
    for dp, log in enumerate(logs):
        entries = [list(map(int, line.split()[1:])) for line in log.splitlines() if line.startswith(TAG + " ")]
        rows.append(entries)
        require(len(entries) == tp, "wrong receipt count")
        for rank, entry in enumerate(entries):
            require(len(entry) == 10, "invalid receipt")
            r, device, total, width, start, end, out_start, out_end, shared, count = entry
            require((r, device, total, width) == (rank, dp * tp + rank, vocab, hidden), "wrong worker")
            first = rank * base + min(rank, extra)
            target = (first, first + base + int(rank < extra))
            require(start < end and (start, end) == (out_start, out_end) == target, "wrong vocabulary rows")
            require(count > 0 and shared in (0, 1) and (not shared or tied), "wrong binding")
            require(shared == rows[0][0][8] and entry[2:] == rows[0][rank][2:], "inconsistent replicas")


def batch_evidence(directory, log, vocab, tokenizer, row):
    """/** 以成功回执、逐轮预算和逐请求分数核实组批，串行结果不能代替批次证据。 */"""
    loaded = row["ready"]["startup_attempts"][-1]
    require(loaded["max_batch"] == 2 and loaded["max_batched_tokens"] == 32, "unexpected budget")
    pages = row["ready"]["kv_capacity"]["max_available_pages"]
    rounds = row["rounds"] = audit_budget(log, (2, 32, pages, 2))
    frames = row["frames"] = [list(map(int, line.split()[1:])) for line in log.splitlines()
                              if line.startswith("WEAVEINFER_GENERATION_BATCH ")]
    require(frames and all(n == 2 and 0 <= p <= n and n <= length <= 32 for n, p, length in frames),
            "no valid multi-request frame")
    check_frames(rounds, frames, 32)
    require(len(row["batch"]) == len(row["solo"]) == 2 and
            len({r["uuid"] for r in row["batch"] + row["solo"]}) == 4, "missing or reused UUID")
    try:
        audit_samples(directory, vocab, tokenizer, row)
    except KeyError as error:
        raise ValueError(f"missing sample: {error}") from error


def probe(args, directory, row, *, peer=False, moe=False):
    """/** 用正式模型工厂独立启动两个进程组。只在生成用例中开启逐步采样记录，不请求逐行回传。 */"""
    del peer
    tp = int(row["case"][-1])
    generate = row["case"].startswith("batch_")
    build = args.build.resolve()
    model = args.model.resolve()
    row["backend"] = f"process/DP2/TP{tp}/eager" + ("/MoE" if moe else "")
    config = make_normal_parser("process").parse_args([
        str(model), "--tp-backend", "process", "--dp", "2", "--tp", str(tp),
        "--tp-output", str(directory), "--tp-binary", str(build / "weaveinfer_tp_generate"),
        "--tp-worker", str(build / "weaveinfer_tp_worker"), "--tp-timeout", "600",
        "--max_batch", "2", "--max_batched_tokens", "32", "--chunked_prefill_size", "16",
        "--prefix-cache", "false"])
    config.command = "serve"
    with patch.dict(os.environ, WEAVEINFER_GENERATION_PROGRESS_TRACE="1", USE_TORCH="0", WEAVEINFER_SKIP_WARMUP="0",
                    WEAVEINFER_PREFIX_CACHE="0", WEAVEINFER_CUDA_GRAPH="0", WEAVEINFER_QWEN35_ENABLE_MTP="0"):
        os.environ.pop(SAMPLE_DIR, None)
        if generate:
            os.environ[SAMPLE_DIR] = str(directory / "samples")
        with make_normal_llm_model(config) as pool:
            check_pool(pool, 2, tp, "load", row, moe=moe)
            text = dict(text_config(pool.config))
            text.setdefault("tie_word_embeddings", pool.config.get("tie_word_embeddings", False))
            tokenizer = pool.hf_tokenizer
            replicas = row["groups"] = [dict(ready=r.ready, output=str(r.session.output)) for r in pool.replicas]
            if generate:
                for group, replica in zip(replicas, pool.replicas, strict=True):
                    group["samples"] = replica.session.environment[SAMPLE_DIR]
                require(len({r["samples"] for r in replicas}) == 2, "shared sample directory")
                collect(pool, replicas, row, text["vocab_size"])
        require(pool.state == "closed" and all(r.session.process_group_reaped for r in pool.replicas),
                "missing process group cleanup")
    return tp, text, tokenizer


def collect(pool, replicas, row, vocab):
    """/** 先并发运行四个请求，按实际归属记录，再交替单独运行完全相同的输入核对同卡结果。 */"""
    barrier = threading.Barrier(4, timeout=15)
    requests = row["requests"] = [dict(token_ids=[(3 + i + j % 23) % vocab for j in range(257 + 16 * i)], max_new_tokens=8,
                                       seed=0, temperature=0, top_k=0, top_p=1, eos_token_ids=[]) for i in range(4)]

    def run(request, parallel):
        if parallel:
            barrier.wait()
        tokens = []
        result = pool.generate(request, on_token=tokens.append)
        group = replicas[result["dp_rank"]]
        require(result.get("status") == "PASS" and len(tokens) == request["max_new_tokens"] and
                result.get("finish_reason") == "length", "partial generation")
        require(result["workers"] == group["ready"]["workers"] and result["backend"] == group["ready"]["backend"] and
                result["request"] == request and tokens == result["token_ids"] and result["trace_logits"] is False,
                "wrong execution group, submitted request or streamed tokens")
        require(result["load_samples"][-1]["phase"] == "complete", "missing final page count")
        return result

    for group in replicas:
        group.update(batch=[], solo=[])
    with ThreadPoolExecutor(max_workers=4) as workers:
        results = [workers.submit(run, req, True) for req in requests]
        for future in results:
            result = future.result()
            replicas[result["dp_rank"]]["batch"].append(result)
    require(all(len(group["batch"]) == 2 for group in replicas), "did not exercise two requests per replica")
    for i in range(2):
        for rank, group in enumerate(replicas):
            result = run(group["batch"][i]["request"], False)
            require(result["dp_rank"] == rank, "reference moved to another replica")
            group["solo"].append(result)
    row["final_load"] = pool.load_snapshot()
    require(all(not l["running"] and not l["waiting"] and l["kv_cache_usage"] == 0 for l in row["final_load"]),
            "residual DP load")


def verify(directory, tp, text, tokenizer, row, *, moe=False):
    """/** 保留每张卡的范围和每个副本的独立结论，全部成功才允许该用例通过。 */"""
    logs = [(Path(group["output"]) / "native.stderr.log").read_text() for group in row["groups"]]
    if moe:
        # MoE 的单卡加载报告按专家压缩，不使用稠密 TP 专属的词表诊断日志。
        require(tp == 1 and len(logs) == 2 and text["vocab_size"] == 16 and text["num_experts"] == 7,
                "wrong MoE test model")
    else:
        partitions(logs, tp, text["vocab_size"], text["hidden_size"], text.get("tie_word_embeddings", False), row)
    if row["case"].startswith("batch_"):
        for rank, group in enumerate(row["groups"]):
            root = Path(group["samples"])
            require(root.parent == directory / "samples" / f"replica-{rank}", "wrong sample provenance")
            batch_evidence(root, logs[rank], text["vocab_size"], tokenizer, group)


def synthetic_batch(directory, name, row):
    """/** 构造两个独立提交和两个并发提交的最小证据，只核验检查工具自身。 */"""
    import struct
    from types import SimpleNamespace
    ready = dict(startup_attempts=[dict(max_batch=2, max_batched_tokens=32)], kv_capacity=dict(max_available_pages=16))
    row.update(ready=ready, batch=[], solo=[])
    for i in range(4):
        key = f"00000000000040008000{i:012x}"
        req = dict(token_ids=[i % 2 + 1], max_new_tokens=1, eos_token_ids=[], top_k=0, top_p=1, temperature=0)
        row["batch" if i < 2 else "solo"].append(dict(uuid=key, status="PASS", request=req,
                                                       token_ids=[3], finish_reason="length"))
        if i == 0 and name == "missing_sample":
            continue
        data = SAMPLE.pack(bytes.fromhex(key), 4 if not i and name == "wrong_token" else 3)
        (directory / f"sample_{i+1}_1_1.bin").write_bytes(data + struct.pack("=5f", 0, 0, 0, 1, 0))
    if name == "extra_row":
        (directory / "sample_5_1_2.bin").write_bytes((directory / "sample_1_1_1.bin").read_bytes())
    if name == "wrong_uuid":
        row["batch"][0]["uuid"] = row["solo"][0]["uuid"]
    log = ("WEAVEINFER_GENERATION_BUDGET planned 1 0 31 15 0\n"
           "WEAVEINFER_GENERATION_BUDGET planned 2 0 30 14 0\n"
           "WEAVEINFER_GENERATION_BUDGET submit 0 0 30 14 0\n")
    if name != "no_frame":
        log += "WEAVEINFER_GENERATION_BATCH 2 2 " + ("3" if name == "wrong_frame" else "2")
    batch_evidence(directory, log, 5, SimpleNamespace(decode=str), row)


def fixture(directory, name, row):
    """/** 每例只破坏一种证据。坏记录必须在对应的核验环节失败。 */"""
    if name == "trace":
        root = directory / "samples"
        session = directory / "resident_load_dp_trace"
        session.mkdir()
        args = factory(session, 2, "--dp", "2")
        with environment(), patch.dict(os.environ, {SAMPLE_DIR: str(root)}), make_normal_llm_model(args) as pool:
            paths = [Path(r.session.environment[SAMPLE_DIR]) for r in pool.replicas]
            row["paths"] = list(map(str, paths))
            require(all(p.is_dir() and p.parent == root / f"replica-{i}" for i, p in enumerate(paths)),
                    "wrong session folders")
        return
    if name in FIXTURES[FIXTURES.index("batch"):]:
        try:
            synthetic_batch(directory, name, row)
        except (AssertionError, ValueError) as error:
            expected = {"no_frame": "no valid multi-request frame", "wrong_frame": "confirmed frame mismatch",
                        "extra_row": "generation mismatch or extra rows", "wrong_token": "misdirected output:",
                        "missing_sample": "missing sample:", "wrong_uuid": "missing or reused UUID"}
            if name not in expected or not str(error).startswith(expected[name]):
                raise
            row["rejected"] = str(error)
            return
        require(name == "batch", "bad batch evidence accepted")
        return
    tp = 1 if name == "tp1" else 2
    vocab = 17 if name == "uneven" else 16
    logs = []
    for dp in range(2):
        lines = []
        for rank in range(tp):
            start = 0 if rank == 0 else (vocab + 1) // 2
            end = vocab if rank + 1 == tp else (vocab + 1) // 2
            data = [rank, dp * tp + rank, vocab, 32, start, end, start, end, int(name == "tied"), 123]
            if dp and rank:
                faults = {"swapped": (0, 0), "foreign": (1, 1), "overlap": (4, 7), "head": (7, 15),
                          "hidden": (3, 64), "empty": (9, 0), "wrong_binding": (8, 2), "unbound": (8, 1),
                          "disagree": (9, 100), "stale": (2, 15)}
                if name in faults:
                    k, v = faults[name]
                    data[k] = v
                if name == "invalid":
                    data.pop()
                if name == "lost":
                    continue
            tag = TAG + "_OTHER" if dp and rank and name == "wrong_tag" else TAG
            lines.append(tag + " " + " ".join(map(str, data)))
        if dp and name == "duplicate":
            lines.append(lines[0])
        logs.append("\n".join(lines))
    row["input"] = logs
    ok = name in ("tp1", "tp2", "tied", "uneven")
    try:
        partitions(logs, tp, vocab, 32, name == "tied", row)
    except AssertionError as error:
        reasons = {"wrong receipt count": ("lost", "duplicate", "wrong_tag"),
                   "wrong worker": ("swapped", "foreign", "hidden", "stale"),
                   "wrong vocabulary rows": ("overlap", "head"),
                   "wrong binding": ("empty", "wrong_binding", "unbound"),
                   "inconsistent replicas": ("disagree",), "invalid receipt": ("invalid",)}
        if name not in reasons.get(str(error), ()):
            raise
        row["rejected"] = str(error)
        return
    require(ok, "bad layout accepted")


if __name__ == "__main__":
    raise SystemExit(run_suite("稠密副本独立加载和组批", FIXTURES, (), DEVICE, fixture, verify, probe=probe,
                               device_backend="process/DP2 TP1、TP2"))

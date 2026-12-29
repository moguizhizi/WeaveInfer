#!/usr/bin/env python3
"""核对同一张两行解码图的跨页换序、缩批续算以及逐请求生成结果。"""

import json
import os
import re
import shlex
import struct
import sys

import numpy as np

from generation_alignment import compare_generation_all, validate_output
from qwen35_batch import SAMPLE, generations
from run_process_tp import case_process, wait_case
from run_qwen35_batch import run_suite
from run_qwen35_graph import require

BATCHES = (((1, 0, 127), (2, 0, 128)), ((2, 128, 1), (1, 127, 1)),
           ((1, 128, 1), (2, 129, 1)), ((2, 130, 1),))
OWNERS = {1: (1, 1, 127), 2: (2, 1, 128)}
HOST = ("reorder", "duplicate", "empty", "null", "overflow", "partial", "second_failed")
FIXTURES = {"valid": "", "wrong_progress": "progress", "wrong_pair": "graph count",
            "wrong_single": "graph count", "missing_ready": "graph lifecycle", "wrong_device": "graph lifecycle",
            "wrong_owner": "wrong sample identity", "missed_step": "missing or truncated sample",
            "eager_replay": "eager graph", "extra_trace": "graph traces", "missing_trace": "graph traces",
            "swapped_token": "graph input", "wrong_position": "graph input", "wrong_offset": "graph input",
            "wrong_insert": "graph pages", "out_of_range": "graph pages", "changed_page": "graph pages",
            "aliased_page": "graph pages", "retired_page": "graph pages", "wrong_exit": "exit",
            "failed_shutdown": "completion", "bad_alignment": "alignment", "top5": "", "top5_near_tie": ""}


def prompt(ctx):
    """/** 按正式检查器的请求参数还原输入，首个请求末尾固定为 2000。 */"""
    tokens = list(range(ctx * 1000, ctx * 1000 + OWNERS[ctx][2]))
    if ctx == 1:
        tokens[-1] = 2000
    return tokens


def inspect_pair(path, label, vocab, decode, record):
    """/** 按实际批次顺序校验回执、各行的完整采样分数、写入位置以及设备页表。 */"""
    require(record["exit_code"] == 0, "exit")
    require(f"QWEN35_PAIR_PASS {label}" in (path / "stdout.log").read_text().splitlines(), "completion")
    events = [line for line in (path / "stderr.log").read_text().splitlines()
              if re.search(r"QWEN35_(?:BATCH_)?GRAPH ", line)]
    record["events"] = events
    graph = label == "graph"
    if graph:
        ready = re.fullmatch(r"QWEN35_GRAPH ready gpu=0 rows=1 pages=(\d+)", events[0]) if len(events) == 4 else None
        require(ready and int(ready[1]) >= 16 and
                events[1] == f"QWEN35_BATCH_GRAPH ready gpu=0 rows=2 pages={ready[1]}", "graph lifecycle")
        require(events[2:] == ["QWEN35_GRAPH unloaded gpu=0 rows=1 replays=1",
                               "QWEN35_BATCH_GRAPH unloaded gpu=0 rows=2 replays=2"], "graph count")
    else:
        require(not events, "eager graph")

    lines = (path / "results.txt").read_text().splitlines()
    require([list(map(int, line.split()[:-1])) for line in lines] ==
            [[ctx, 1, start + count] for batch in BATCHES for ctx, start, count in batch], "progress")
    outputs = generations(path, vocab, decode, batches=BATCHES, owners=OWNERS, inputs=prompt, outputs={1: 3, 2: 4})
    record["token_ids"] = {ctx: entry["token_ids"] for ctx, entry in outputs.items()}
    for entry in outputs.values():
        validate_output(entry, 5)

    files = set(path.glob("graph_*"))
    evidence = record["inputs"] = []
    tables = {1: [], 2: []}
    for batch in BATCHES[1:] if graph else ():
        for ctx, start, count in batch:
            trace = path / f"graph_{ctx}_1_{start}_{count}_decode.bin"
            require(trace in files, "graph traces")
            files.remove(trace)
            token, pos, inserted, offset, *table = struct.unpack(f"=ffii{1 + start // 128}i", trace.read_bytes())
            prior = tables[ctx]
            evidence.append(dict(context=ctx, token=token, position=pos, offset=offset, inserted=inserted, pages=table))
            require(token == outputs[ctx]["token_ids"][start - OWNERS[ctx][2]] and pos == start and
                    offset == start % 128, "graph input")
            require(inserted == table[-1] and len(set(table)) == len(table) and 0 <= min(table) and
                    max(table) < int(ready[1]) and table[:len(prior)] == prior and
                    not set(table).intersection(tables[3 - ctx]), "graph pages")
            tables[ctx] = table
    require(not files, "graph traces")
    return outputs


def audit(directory, vocab, decode, row):
    """/** 对照相同分批计划的 Eager 与 Graph，保留两个请求各自的接受级别。 */"""
    eager, graph = (inspect_pair(directory / side, side, vocab, decode, row[side]) for side in ("eager", "graph"))
    row["alignment"] = {ctx: compare_generation_all(graph[ctx], eager[ctx]) for ctx in OWNERS}
    require(all(item["status"] == "PASS" for item in row["alignment"].values()), "alignment")


def run_checks(args, directory, row, *, four=False, world=1, fallback=0):
    """/** 复用进程组检查器及独立的证据目录，按两种执行模式或单独主机模式运行。 */"""
    build = args.build.resolve()
    modes = ("exact", "padded") if four else ("eager", "graph")
    for label in (modes if args.model else ("host",)):
        path = directory / label
        path.mkdir(mode=0o700)
        cmd = [str(build / "weaveinfer_qwen35_index_check")]
        settings = {}
        if args.model:
            option = "--decode-four" if four else "--decode-pair"
            if fallback:
                require(not four and world in (2, 4) and fallback in (3, 5), "unsupported fallback")
                option = "--fallback-three" if fallback == 3 else "--fallback-five"
            if four and row["case"].endswith("random_four"):
                option = "--draw-four"
            cmd += [option, label, str(build / "weaveinfer_tp_worker"), str(args.model.resolve()),
                    str(path / "results.txt")]
            settings.update(WEAVEINFER_QWEN35_GRAPH_TRACE_DIR=str(path), WEAVEINFER_EXECUTOR_SAMPLE_TRACE_DIR=str(path),
                            WEAVEINFER_SKIP_WARMUP="0", WEAVEINFER_PREFIX_CACHE="0", WEAVEINFER_CUDA_GRAPH="0",
                            WEAVEINFER_QWEN35_ENABLE_MTP="0")
            if world > 1:
                require((four or fallback) and world in (2, 4), "unsupported TP test")
                cmd.append(str(world))
            if (four and world == 1) or fallback:
                settings["WEAVEINFER_QWEN35_PROGRESS_TRACE_DIR"] = str(path)
        else:
            cmd += ["--padding-page" if four else "--graph-progress", row["case"]]
        env = {k: v for k, v in os.environ.items() if not k.startswith("WEAVEINFER_QWEN35_") and k != "WEAVEINFER_TP"}
        env.update(settings)
        side = row[label] = dict(command=shlex.join(cmd), environment=settings)
        with (path / "stdout.log").open("x") as stdout, (path / "stderr.log").open("x") as stderr:
            with case_process(cmd, stdout=stdout, stderr=stderr, env=env) as proc:
                side["exit_code"] = wait_case(proc, 600)
        require(side["exit_code"] == 0, f"{label} exit")
        if not args.model:
            marker = "QWEN35_PAGE_PASS" if four else "QWEN35_PROGRESS_PASS"
            require(f"{marker} {row['case']}" in (path / "stdout.log").read_text().splitlines(), "host")
            return
    from transformers import AutoTokenizer

    config = json.loads((args.model / "config.json").read_text())
    tokenizer = AutoTokenizer.from_pretrained(str(args.model.resolve()), trust_remote_code=False, local_files_only=True)
    return config.get("text_config", config), tokenizer.decode


def probe(args, directory, row, *, peer=False):
    """/** 主机只检查位置提交，设备模式返回词表大小和分词器。 */"""
    result = run_checks(args, directory, row)
    if result:
        config, decode = result
        return config["vocab_size"], decode


def fixture(directory, name, row):
    """/** 构造两份独立证据，每个异常用例修改一个检查点。模拟通过不代表模型已运行。 */"""
    vocab = 4096
    for side in ("eager", "graph"):
        path = directory / side
        path.mkdir()
        graph = side == "graph"
        fault = name if graph else ""
        row[side] = dict(exit_code=int(fault == "wrong_exit"))
        (path / "stdout.log").write_text("" if fault == "failed_shutdown" else f"QWEN35_PAIR_PASS {side}")
        events = ["QWEN35_GRAPH ready gpu=0 rows=1 pages=16",
                  f"QWEN35_BATCH_GRAPH ready gpu={int(fault == 'wrong_device')} rows=2 pages=16",
                  f"QWEN35_GRAPH unloaded gpu=0 rows=1 replays={1 - int(fault == 'wrong_single')}",
                  f"QWEN35_BATCH_GRAPH unloaded gpu=0 rows=2 replays={2 - int(fault == 'wrong_pair')}"]
        if fault == "missing_ready":
            events.pop(1)
        (path / "stderr.log").write_text("\n".join(events) if graph or name == "eager_replay" else "")
        lines = []
        last = {}
        for batch in BATCHES:
            for ctx, start, count in batch:
                step = start + count - OWNERS[ctx][2] + 1
                token = ctx + step + (100 if ctx == 2 else 0)
                if ctx == 1 and step == 3:
                    token += 1 if fault == "top5" else 10 if fault in ("bad_alignment", "top5_near_tie") else 0
                lines.append(f"{ctx} 1 {start + count + int(fault == 'wrong_progress')} {token}")
                scores = -np.arange(vocab, dtype=np.float32)
                scores[token] = 2
                scores[4 if token == 5 else 5] = 1
                if fault == "bad_alignment" and ctx == 1 and step == 3:
                    scores.fill(0)
                    scores[token] = 0.01
                tag = ctx + int(fault == "wrong_owner" and step == 2)
                if not (fault == "missed_step" and ctx == 1 and step == 2):
                    (path / f"sample_{ctx}_1_{step}.bin").write_bytes(
                        SAMPLE.pack(bytes([tag]) + bytes(15), token) + scores.tobytes())
                if graph and start:
                    trace = path / f"graph_{ctx}_1_{start}_1_decode.bin"
                    table = [ctx, ctx + 2][:1 + start // 128]
                    if ctx == 1 and start == 128:
                        table[0] = {"changed_page": 7, "aliased_page": 2, "out_of_range": 16}.get(fault, 1)
                    if ctx == 2 and step == 4 and fault == "retired_page":
                        table[1] = 3
                    values = [last[ctx] + int(fault == "swapped_token"), start + int(fault == "wrong_position"),
                              table[-1] + int(fault == "wrong_insert"), start % 128 + int(fault == "wrong_offset")]
                    if not (fault == "missing_trace" and ctx == 2 and step == 2):
                        trace.write_bytes(struct.pack(f"=ffii{len(table)}i", *values, *table))
                last[ctx] = token
        if fault == "extra_trace":
            (path / "graph_extra.bin").touch()
        (path / "results.txt").write_text("\n".join(lines))

    try:
        audit(directory, vocab, str, row)
    except ValueError as exc:
        if not FIXTURES[name] or FIXTURES[name] not in str(exc):
            raise
        row["rejected"] = str(exc)
    else:
        require(not FIXTURES[name], "unexpected acceptance")
        level = "exact" if name == "valid" else name
        require(row["alignment"][1]["accepted_by"] == level and
                row["alignment"][2]["accepted_by"] == "exact", "acceptance level")


if __name__ == "__main__":
    sys.exit(run_suite("Qwen3.5 双行图跨页换序", FIXTURES, HOST, ("swap_and_shrink",), fixture, audit, probe=probe))

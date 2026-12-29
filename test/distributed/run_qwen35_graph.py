#!/usr/bin/env python3
"""从正式单卡生成入口比对普通解码和 CUDA Graph。采样后旁路记录分数，避免诊断指令改变选图。"""

import json
import os
import re
import shlex
import struct
import sys

import numpy as np

from generation_alignment import compare_generation_all, validate_output
from qwen35_batch import SAMPLE
from run_process_tp import case_process, parse_report, wait_case
from run_qwen35_batch import run_suite


DEVICE = {"short": (1, 6), "last_slot": (127, 6), "new_page": (128, 6),
          "chunked": (257, 6), "prefill_only": (129, 1)}
FIXTURES = {"valid": "", "prefill_only": "", "top5": "", "wrong_exit": "process exit",
            "wrong_execution": "execution", "wrong_rank": "worker", "missing_cap": "graph capabilities",
            "no_ready": "graph lifecycle", "early_release": "graph lifecycle", "wrong_gpu": "graph lifecycle",
            "missing_unload": "graph lifecycle", "capacity": "graph lifecycle", "wrong_rows": "graph lifecycle",
            "fake_replay": "replay count", "eager_replay": "unexpected graph", "leak": "cleanup",
            "short_scores": "sample size", "extra_step": "sample files", "missing_step": "sample files",
            "wrong_generation": "sample files", "wrong_owner": "sample owner", "wrong_id": "sample token",
            "missing_graph_step": "graph steps", "wrong_graph_token": "graph input",
            "wrong_graph_offset": "graph input", "wrong_graph_page": "graph pages",
            "wrong_slot": "mapping", "nonfinite": "nonfinite", "not_greedy": "greedy maximum",
            "bad_alignment": "alignment", "wrong_input": "request", "no_shutdown": "cleanup"}
EMPTY = [dict(active=False, capacity=0, tokens=0, device_bytes=0)]


def require(ok, reason):
    """/** 缺失或不匹配的执行证据即判失败。 */"""
    if not ok:
        raise ValueError(reason)


def inspect_run(path, request, vocab, decode, record, graph, *, replay=None, eos_step=None):
    """/**
     * 逐项核对实际路径、释放、采样身份和设备端输入槽，返回可供生成三级比较的完整输出。
     * @param path 单侧原始日志目录。
     * @param request 两侧共同的贪心请求。
     * @param vocab 模型配置报告的词表长度。
     * @param decode 本地分词器的解码函数。
     * @param record 当前子进程记录，保存退出码和可追溯的路径信息。
     * @param graph 是否要求所有普通 Decode 都发生回放。
     * @param replay 指定普通解码在输出序列中的输入下标，默认每步都回放。
     * @param eos_step 停止专项要求的实际输出长度，常规对照按最大生成步数验收。
     */"""
    require(record["exit_code"] == 0, "process exit")
    report = parse_report((path / "stdout.log").read_text())
    count = request["max_new_tokens"] if eos_step is None else eos_step
    mode = "decode_cuda_graph" if graph else "eager"
    backend = "qwen35_process_tp1_" + ("decode_graph" if graph else "eager")
    require(report["execution"] == mode and report["backend"] == backend and
            report["model_type"] == "qwen3_5" and report["trace_logits"] is False, "execution")
    require(report["request"] == request and report["chunked_prefill_size"] == 128 and
            len(report["token_ids"]) == count, "request")
    require([(p["device"], p["rank"]) for p in report["workers"]] == [(0, 0)], "worker")
    features = report["model_features"]
    require(len(features["ranks"]) == 1 and all(("decode_graph_1" in caps) == graph
            for caps in (features["common"], *features["ranks"])), "graph capabilities")
    require(report["cache_after_generate"] == report["cache_after_unload"] == EMPTY and
            report["shutdown_complete"] is True, "cleanup")

    logs = [line for line in (path / "stderr.log").read_text().splitlines() if "QWEN35_GRAPH" in line]
    record.update(graph_events=logs, backend=backend, token_ids=report["token_ids"])
    if graph:
        ready = re.fullmatch(r"QWEN35_GRAPH ready gpu=0 rows=1 pages=(\d+)", logs[0]) if len(logs) == 2 else None
        require(ready and int(ready[1]) >= 16, "graph lifecycle")
        calls = count - 1 if replay is None else len(replay)
        require(logs[1] == f"QWEN35_GRAPH unloaded gpu=0 rows=1 replays={calls}", "replay count")
    else:
        require(not logs, "unexpected graph")

    context = sample_output(path, report, vocab, decode, eos_step=eos_step)
    check_inputs(path, request, report, record, context, int(ready[1]) if graph else 0, replay=replay)
    return report


def sample_output(path, report, vocab, decode, *, eos_step=None):
    """/** 校验 Rank 0 汇总后的全词表分数、采样身份与结果槽，返回用于逐卡查找记录的上下文编号。 */"""
    count = len(report["token_ids"])
    files = sorted(path.glob("sample_*"))
    first = re.fullmatch(r"sample_([1-9]\d*)_1_1[.]bin", files[0].name) if files else None
    require(first and len(files) == count, "sample files")
    context = first[1]
    steps = []
    owner = slot = None
    for index, token in enumerate(report["token_ids"], 1):
        stem = f"{context}_1_{index}"
        sample = path / f"sample_{stem}.bin"
        require(sample in files, "sample files")
        require(sample.stat().st_size == SAMPLE.size + 4 * vocab, "sample size")
        with sample.open("rb") as stream:
            uuid, observed = SAMPLE.unpack(stream.read(SAMPLE.size))
            scores = np.fromfile(stream, dtype=np.float32)
        source, target = map(int, (path / f"mapping_{stem}.txt").read_text().split())
        if index == 1:
            owner, slot = uuid, target
        require(any(uuid) and uuid == owner, "sample owner")
        require(token == observed, "sample token")
        require(source == (-1 if index == 1 else slot) and target == slot and slot >= 0, "mapping")
        steps.append(dict(token_id=observed, logits=scores.tolist()))
    report.update(steps=steps, text=decode(report["token_ids"]))
    validate_output(report, 5, eos_step=eos_step)
    return context


def check_inputs(path, request, report, record, context, capacity, *, replay=None):
    """/** 仅按本卡容量检查每步页表，通过全组一致的生成结果核对设备输入。容量为零时禁止回放。 */"""
    # 首次采样使用 Prefill 输出，后续才消费上一步的 Token 和本请求的物理页。
    files = set(path.glob("graph_*"))
    pages = []
    inputs = record["graph_inputs"] = []
    if capacity:
        indices = range(len(report["token_ids"]) - 1) if replay is None else replay
        for index in indices:
            require(0 <= index < len(report["token_ids"]) - 1, "graph range")
            token = report["token_ids"][index]
            start = len(request["token_ids"]) + index
            trace = path / f"graph_{context}_1_{start}_1_decode.bin"
            require(trace in files, "graph steps")
            files.remove(trace)
            ident, position, page, offset, *table = struct.unpack(f"=ffii{start // 128 + 1}i", trace.read_bytes())
            require(ident == token and position == start and offset == start % 128, "graph input")
            require(page == table[-1] and table[:len(pages)] == pages and len(set(table)) == len(table) and
                    min(table) >= 0 and max(table) < capacity, "graph pages")
            pages = table
            inputs.append(dict(token=token, position=start, offset=offset, pages=pages))
    require(not files, "graph steps")


def audit(directory, request, vocab, decode, row):
    """/** 对比同输入的两次独立生成，保留比较等级及逐级告警。 */"""
    eager, graph = [inspect_run(directory / label, request, vocab, decode, row[label], label == "graph")
                    for label in ("eager", "graph")]
    row["alignment"] = compare_generation_all(graph, eager)
    require(row["alignment"]["status"] == "PASS", "alignment")


def probe(args, directory, row, *, peer=False):
    """/** 使用已有命令行产物独立启动两次，不更改设备选择、缓存容量或分块上限。 */"""
    return generate(args, directory, row, DEVICE[row["case"]], "0")


def generate(args, directory, row, shape, devices, *, sums=False, peer_mode=None):
    """/** 两次生成共用同一输入、设备顺序及分块设置，分别保留两组进程的原始日志。 */"""
    from transformers import AutoTokenizer

    model = args.model.resolve()
    config = json.loads((model / "config.json").read_text())
    vocab = config.get("text_config", config)["vocab_size"]
    tokenizer = AutoTokenizer.from_pretrained(str(model), trust_remote_code=False, local_files_only=True)
    length, count = shape
    request = dict(token_ids=[3 + i % 23 for i in range(length)], max_new_tokens=count,
                   temperature=0, top_k=0, top_p=1, eos_token_ids=[])
    prompt = directory / "request.json"
    prompt.write_text(json.dumps(request))
    build = args.build.resolve()
    for flag, label in enumerate(("eager", "graph")):
        path = directory / label
        path.mkdir(mode=0o700)
        cmd = [str(build / "weaveinfer_tp_generate"), "--worker", str(build / "weaveinfer_tp_worker"),
               "--model", str(model), "--model-type", "qwen3_5", "--devices", devices, "--request", str(prompt),
               "--page-size", "128", "--tokens", "2048", "--chunked-prefill-size", "128",
               "--prefix-cache", "0", "--cuda-graph", str(flag)]
        env = {k: v for k, v in os.environ.items() if not k.startswith("WEAVEINFER_QWEN35_") and k != "WEAVEINFER_TP"}
        settings = dict(WEAVEINFER_QWEN35_GRAPH_TRACE_DIR=str(path),
                        WEAVEINFER_EXECUTOR_SAMPLE_TRACE_DIR=str(path), WEAVEINFER_SKIP_WARMUP="0",
                        WEAVEINFER_PREFIX_CACHE="0", WEAVEINFER_CUDA_GRAPH="0", WEAVEINFER_QWEN35_ENABLE_MTP="0")
        if sums:
            settings["WEAVEINFER_QWEN35_DECODE_SUM_DIR"] = str(path)
        if peer_mode and flag:
            settings["WEAVEINFER_QWEN35_TEST_GRAPH_PEER"] = peer_mode
        env.update(settings)
        row[label] = dict(command=shlex.join(cmd), environment=settings)
        with (path / "stdout.log").open("x") as stdout, (path / "stderr.log").open("x") as stderr:
            with case_process(cmd, stdout=stdout, stderr=stderr, env=env) as proc:
                row[label]["exit_code"] = wait_case(proc, 600)
        expected = int(flag and peer_mode == "missing")
        require(row[label]["exit_code"] == expected, f"{label} process exit")
    return request, vocab, tokenizer.decode


def fixture(directory, name, row):
    """/** 合成单个完整证据目录，每次只更改一个检查对象，不能替代设备执行。 */"""
    request = build_fixture(directory, name, row)
    try:
        audit(directory, request, 8, str, row)
    except ValueError as error:
        if not FIXTURES[name] or FIXTURES[name] not in str(error):
            raise
        row["expected_error"] = str(error)
    else:
        require(not FIXTURES[name], "missed invalid evidence")
        require(row["alignment"]["accepted_by"] == ("top5" if name == "top5" else "exact"), "level")


def build_fixture(directory, name, row):
    """/** 写入模拟的完整生成及回放证据，供单卡和多卡故障注入共用。 */"""
    count = 1 if name == "prefill_only" else 3
    request = dict(token_ids=[2], max_new_tokens=count, temperature=0, top_k=0, top_p=1, eos_token_ids=[])
    for label in ("eager", "graph"):
        path = directory / label
        path.mkdir()
        graph = label == "graph"
        fault = name if graph else ""
        row[label] = dict(exit_code=int(fault == "wrong_exit"))
        caps = ["decode_graph_1"] if graph and fault != "missing_cap" else []
        token = 7 if fault == "bad_alignment" else (1 if fault == "top5" else 0)
        report = dict(status="PASS", finish_reason="length", token_ids=[token] * count, trace_logits=False,
                      chunked_prefill_size=128, request=dict(request, top_k=int(fault == "wrong_input")),
                      execution="decode_cuda_graph" if graph and fault != "wrong_execution" else "eager",
                      backend="qwen35_process_tp1_" + ("decode_graph" if graph else "eager"), model_type="qwen3_5",
                      workers=[dict(rank=int(fault == "wrong_rank"), device=0)],
                      model_features=dict(common=caps, ranks=[caps]), cache_after_unload=EMPTY,
                      cache_after_generate=[] if fault == "leak" else EMPTY, shutdown_complete=fault != "no_shutdown")
        (path / "stdout.log").write_text(json.dumps(report))
        events = [f"QWEN35_GRAPH ready gpu={int(fault == 'wrong_gpu')} rows={1 + int(fault == 'wrong_rows')} "
                  f"pages={15 if fault == 'capacity' else 16}",
                  f"QWEN35_GRAPH unloaded gpu=0 rows=1 replays={count - 1 - int(fault == 'fake_replay')}"]
        if fault == "no_ready":
            events.pop(0)
        if fault == "missing_unload":
            events.pop()
        if fault == "early_release":
            events.reverse()
        (path / "stderr.log").write_text("\n".join(events) if graph or name == "eager_replay" else "")
        for i in range(1, count + 1 + int(fault == "extra_step") - int(fault == "missing_step")):
            if graph and i < count and fault != "missing_graph_step":
                trace = struct.pack("=ffiii", token + int(fault == "wrong_graph_token"), i, 3,
                                    i + int(fault == "wrong_graph_offset"), 3 + int(fault == "wrong_graph_page"))
                (path / f"graph_1_1_{i}_1_decode.bin").write_bytes(trace)
            stem = f"1_{1 + int(fault == 'wrong_generation')}_{i}"
            owner = 2 if fault == "wrong_owner" and i == 2 else 1
            scores = np.arange(8, 0, -1, dtype=np.float32)
            if fault == "top5":
                scores[1] = 9
            if name == "bad_alignment" and not graph:
                scores[:5] = 20
            if fault == "bad_alignment":
                scores[:] = 0
                scores[7] = 0.01
            if fault == "nonfinite":
                scores[0] = np.nan
            if fault == "not_greedy":
                scores[1] = 10
            raw = SAMPLE.pack(bytes([owner]) * 16, token + int(fault == "wrong_id")) + scores.tobytes()
            (path / f"sample_{stem}.bin").write_bytes(raw[:-1] if fault == "short_scores" else raw)
            (path / f"mapping_{stem}.txt").write_text(f"{-1 if i == 1 else int(fault == 'wrong_slot')} 0")
    return request


if __name__ == "__main__":
    sys.exit(run_suite("稠密单卡普通解码图实际回放与生成比对", FIXTURES, (), DEVICE, fixture, audit,
                       probe=probe, device_backend="process/TP1 eager + graph"))

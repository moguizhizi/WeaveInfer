#!/usr/bin/env python3
"""Qwen3.5-35B-A3B 正式权重在 TP1、Attention DP4/EP4 下的生成对照和资源回收。"""

import json
import os
from pathlib import Path

import numpy as np

from generation_alignment import compare_generation_all
from qwen35_batch import SAMPLE
from qwen35_moe_hf_reference import identity, OUTPUT, PROMPTS
from run_qwen35_batch import run_suite
from run_qwen35_graph import require
from weaveinfer.qwen3_process_session import Qwen3ProcessSession


def probe(args, directory, row, *, peer=False):
    """/**
     * 用相同的两条输入交替请求四次，逐卡轮询。正式入口验证请求、归还和关停回执。
     * @param args 已编译的协调器、工作进程和正式模型路径。
     * @param directory 本次实际采样证据和常驻会话日志目录。
     * @param row 保存模型版本依据、进程身份、输出及回收状态。
     * @param peer 统一套件参数，此场景只调用真实设备。
     * @return 绑定到相同检查点的参考目录、生成对照和分词器。
     */"""
    from transformers import AutoTokenizer

    model, build = args.model.resolve(), args.build.resolve()
    ref_dir = Path(os.environ["WEAVEINFER_M3_REFERENCE"]).resolve(strict=True)
    reference = json.loads((ref_dir / "reference.json").read_text())
    row.update(reference_dir=str(ref_dir), reference=reference, results=[])
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True, trust_remote_code=False)
    config = json.loads((model / "config.json").read_text())["text_config"]
    require((config["num_experts"], config["num_hidden_layers"], config["vocab_size"]) == (256, 40, 248320)
            and reference["identity"] == identity(model) and reference["dtype"] == "float16"
            and len(reference["cases"]) == len(PROMPTS), "wrong reference or checkpoint")
    for text, case in zip(PROMPTS, reference["cases"], strict=True):
        require(case["request"]["token_ids"] == tokenizer.encode(text, add_special_tokens=False)
                and case["request"]["max_new_tokens"] == OUTPUT, "incorrect prompt or length")

    options = row["options"] = dict(max_batch=1, max_context_length=512, max_batched_tokens=128,
                                    chunked_prefill_size=128, expert_routing="round_robin")
    with Qwen3ProcessSession(build / "weaveinfer_tp_generate", build / "weaveinfer_tp_worker", model,
                             "0,1,2,3", directory / "session", timeout=600,
                             environment=dict(os.environ, WEAVEINFER_EXECUTOR_SAMPLE_TRACE_DIR=str(directory)),
                             **options) as session:
        row["ready"] = session.ready
        require(session.ready["backend"] == "qwen35_moe_process_ep4_eager"
                and [w["device"] for w in session.ready["workers"]] == list(range(4)), "expected EP4")
        for i in range(4):
            streamed = []
            result = session.generate(reference["cases"][i % len(PROMPTS)]["request"], on_token=streamed.append)
            row["results"].append(result)
            require(result["token_ids"] == streamed and len(streamed) == OUTPUT, "stream or length mismatch")
            print(i, result["uuid"], streamed, flush=True)
    row.update(shutdown=session.shutdown, reaped=session.process_group_reaped)
    require(session.process_group_reaped, "EP4 workers not reaped")
    return ref_dir, reference, tokenizer


def output(request, tokens, text, scores):
    """/**
     * 恢复三级比较器所需的定长贪心生成记录，保留每一步全部词表分数。
     * @param request 与参考后端逐项对齐的请求。
     * @param tokens 独立生成的输出 ID。
     * @param text 对应输出的解码文本。
     * @param scores 按生成步排列的 FP32 分数，形状为 [输出长度, 词表大小]。
     * @return 比较器输入，非法形状直接失败。
     */"""
    require(scores.shape == (OUTPUT, 248320) and scores.dtype == np.float32, "score layout")
    return dict(status="PASS", finish_reason="length", request=request, token_ids=tokens, text=text,
                steps=[dict(token_id=t, logits=s.tolist()) for t, s in zip(tokens, scores, strict=True)])


def audit(directory, ref_dir, reference, tokenizer, row):
    """/**
     * 以请求 UUID、归属卡、代次和生成步关联实测分数，避免把一个请求的结论扩至整个副本。
     * @param directory 同一会话的采样证据目录。
     * @param ref_dir 独立 CPU 对照的逐步词表目录。
     * @param reference 参考配置、输入和输出。
     * @param tokenizer 同一份模型分词器。
     * @param row 按请求保存比较等级、分歧、文本和归属卡。
     */"""
    by_uuid = {}
    for path in directory.glob("sample_*.bin"):
        _, rank, context, generation, step = path.stem.split("_")
        data = path.read_bytes()
        key, token = SAMPLE.unpack_from(data)
        entry = by_uuid.setdefault(key.hex(), (rank, context, {}))
        require(generation == "1" and (rank, context) == entry[:2] and int(step) not in entry[2],
                "duplicate or misplaced sample")
        entry[2][int(step)] = token, np.frombuffer(data, np.float32, offset=SAMPLE.size)

    checks = row["checks"] = []
    for i, result in enumerate(row["results"]):
        rank, _, steps = by_uuid.pop(result["uuid"])
        require(rank == f"rank{i}" and set(steps) == set(range(1, OUTPUT + 1)), "wrong owner or missing step")
        tokens = result["token_ids"]
        require([steps[j][0] for j in sorted(steps)] == tokens, "trace token differs from response")
        index = i % len(PROMPTS)
        case = reference["cases"][index]
        expected = output(case["request"], case["token_ids"], case["text"],
                          np.load(ref_dir / f"scores_{index}.npy", allow_pickle=False))
        actual = output(case["request"], tokens, tokenizer.decode(tokens), np.stack([steps[j][1] for j in sorted(steps)]))
        checks.append(dict(rank=rank, uuid=result["uuid"], text=actual["text"],
                           comparison=compare_generation_all(actual, expected)))
    require(not by_uuid and len(checks) == 4 and all(c["comparison"]["status"] == "PASS" for c in checks),
            "unexpected sample or failed generation comparison")


if __name__ == "__main__":
    raise SystemExit(run_suite("Qwen3.5-35B-A3B 四卡正式权重验收", (), (), ("ep4_fp16",), None, audit,
                               world=4, probe=probe, device_backend="process/Attention DP4/EP4/Eager"))

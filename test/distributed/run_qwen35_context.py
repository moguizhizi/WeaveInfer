#!/usr/bin/env python3
"""M3 第 17 组。常驻进程按 8193 个上下文位置检查四块 Prefill、续算、越界拒绝与复用。"""

import json
import os

from generation_alignment import compare_token_ids
from run_qwen35_batch import run_suite
from run_qwen35_moe_forward import weights
from run_qwen35_tp_session import require
from weaveinfer.qwen3_process_session import GenerationRejected, Qwen3ProcessSession

PROMPT, CHUNK = 8192, 2048
LIMIT = PROMPT + 1
WORLDS = {"dense_tp1": 1, "dense_tp2": 2, "dense_tp4": 4, "moe_tp1": 1, "moe_ep2": 2, "moe_ep4": 4}


def probe(args, directory, row, *, peer=False):
    """/**
     * 通过正式常驻入口提交界内、到界、越界和拒绝后复用请求。
     * @param args 已编译程序及真实稠密模型路径。
     * @param directory 当前场景独占的模型、请求和工作进程记录目录。
     * @param row 保存模型来源、协商容量、每次完整结果及失败原因。
     * @param peer 保留套件约定，本组在同一会话顺序执行。
     * @return 复核前向区间所需的设备数量。
     */"""
    name = row["case"]
    world = WORLDS[name]
    moe = name.startswith("moe")
    model = args.model.resolve()
    if moe:
        weights(directory, "packed")
        model = directory / "model"
        path = model / "config.json"
        cfg = json.loads(path.read_text())
        cfg["text_config"]["max_position_embeddings"] = LIMIT
        path.write_text(json.dumps(cfg))
    row.update(model=str(model), world=world, synthetic=moe)

    build = args.build.resolve()
    session = Qwen3ProcessSession(
        build / "weaveinfer_tp_generate", build / "weaveinfer_tp_worker", model,
        ",".join(map(str, range(world))), directory / "session", timeout=600,
        max_context_length=LIMIT, max_batch=1, max_batched_tokens=CHUNK, chunked_prefill_size=CHUNK,
        expert_routing="round_robin" if moe and world > 1 else None,
        environment=dict(os.environ, WEAVEINFER_GENERATION_PROGRESS_TRACE="1"))
    prompt = [3 + i % 9 for i in range(PROMPT)]
    results = row["results"] = []
    with session:
        ready = row["ready"] = session.ready
        row["backend"] = ready["backend"]
        require(ready["context_limit"] == LIMIT and ready["chunked_prefill_size"] == CHUNK
                and ready["kv_capacity"]["max_available_pages"] >= (LIMIT + 127) // 128,
                "incorrect startup limits")
        for count in (1, 2, 3, 2):
            streamed = []
            request = dict(token_ids=prompt, max_new_tokens=count, temperature=0, top_k=0, top_p=1,
                           eos_token_ids=[])
            try:
                result = session.generate(request, on_token=streamed.append)
            except GenerationRejected as error:
                results.append(error.report)
                require(count == 3 and not streamed and not error.report.get("token_ids")
                        and error.report.get("admitted") is False and f"context_limit={LIMIT}" in str(error),
                        f"unexpected rejection: {error}")
                continue
            results.append(result)
            require(count != 3 and len(streamed) == count and streamed == result["token_ids"],
                    "generation length, rejection or stream mismatch")
    require(session.process_group_reaped, "worker group was not reaped")
    return (world,)


def audit(directory, world, row):
    """/**
     * 核对每个请求的实际提交、前向和采样位置，拒绝后须能重现到界输出。
     * @param directory 包含协调器进度事件的本次结果目录。
     * @param world 本次启动的设备数。
     * @param row 包含四次请求原始回执的结果，并记录实际执行区间与逐请求对照。
     * @return 无。重复、丢失、越界、拒绝前执行或缺少比对证据均报错。
     */"""
    results = row["results"]
    require(len(row["ready"]["workers"]) == world and len({r["uuid"] for r in results}) == 4,
            "invalid worker or request identity")
    actual = row["progress"] = []
    for line in (directory / "session" / "native.stderr.log").read_text().splitlines():
        if line.startswith("WEAVEINFER_GENERATION_PROGRESS "):
            fields = line.split()
            require(len(fields) == 12, "invalid progress record")
            actual.append(fields[1:])
    offset = 0
    for result in (results[0], results[1], results[3]):
        tokens = result["token_ids"]
        blocks = [(i, CHUNK, "prefill") for i in range(0, PROMPT, CHUNK)]
        if len(tokens) == 2:
            blocks.append((PROMPT, 1, "decode"))
        # Decode 可在末块 Prefill 结束前提交。分别推进计划、完成和采样计数，
        # 仍要求实际 Decode 前向完成时，上一位置的真实 Token 已经产生。
        submitted = completed = sampled = planned = computed = 0
        for _ in range(2 * len(blocks) + len(tokens)):
            require(offset < len(actual), "missing progress record")
            key, generation, event, phase, *values = actual[offset]
            offset += 1
            require(key == result["uuid"] and generation == "1", "unexpected request or generation")
            index = {"submit": submitted, "forward": completed, "sample": completed - 1}.get(event, -1)
            require(0 <= index < len(blocks), "unexpected event or block")
            start, count, expected_phase = blocks[index]
            end = start + count
            step = max(0, end - PROMPT + 1)
            token = -1
            if event == "submit":
                submitted += 1
                planned = end
            elif event == "forward":
                require(completed < submitted and sampled == int(phase == "decode"), "invalid dependency")
                completed += 1
                computed = end
            else:
                require(step == sampled + 1 and sampled < len(tokens), "unexpected sample")
                token = tokens[sampled]
                sampled += 1
            require(phase == expected_phase and list(map(int, values)) ==
                    [start, count, step, planned, computed, sampled, token], f"incorrect progress at {offset}")
        require(submitted == completed == len(blocks) and sampled == len(tokens), "incomplete request")
    require(offset == len(actual), "extra execution after rejection or completion")
    ids = results[1]["token_ids"]
    comparisons = row["comparisons"] = [compare_token_ids(results[0]["token_ids"], ids[:1], 1),
                                        compare_token_ids(results[3]["token_ids"], ids, 2)]
    require(all(c["status"] == "PASS" for c in comparisons), "inconsistent generation after reuse")


if __name__ == "__main__":
    raise SystemExit(run_suite("长输入边界与拒绝后复用", (), (), WORLDS, None, audit, probe=probe,
                               device_worlds=WORLDS, device_backend="Qwen3.5 dense TP / synthetic MoE TP1, EP"))

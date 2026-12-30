#!/usr/bin/env python3
"""第 23 组。两卡真实进程中核对随机采样能力缺失时的拒绝边界和卸载后的更新。"""

import os
import re

from run_http_admission import require
from run_process_tp import run_case
from run_qwen35_batch import run_suite
from weaveinfer.qwen3_process_chat import model_output_spec


def probe(args, directory, row, *, peer=False):
    """/** 按真实权重配置选择 TP2 或 EP2，限制首次加载的随机采样资源，保留两轮执行记录。 */"""
    build, model = args.build.resolve(), args.model.resolve()
    _, kind, vocab = model_output_spec(model)
    kind = "qwen3_5_moe" if kind == "qwen3_5_moe_text" else kind
    require(kind in ("qwen3_5", "qwen3_5_moe"), "unsupported model")
    expert = kind == "qwen3_5_moe"
    cmd = [str(build / "weaveinfer_qwen35_group_check"), str(build / "weaveinfer_tp_worker"),
           str(model), "0", "1", "--sampling=" + kind]
    flags = dict(WEAVEINFER_EXECUTOR_LIFETIME_TRACE="1", WEAVEINFER_TEST_GREEDY_FIRST_LOAD="1")
    row.update(backend="process/EP2" if expert else "process/TP2", model_type=kind, vocab=vocab,
               environment=flags, synthetic_weights=expert and vocab == 16)
    result = row["wire"] = run_case(row["case"], cmd, directory, 300, environment=dict(os.environ, **flags))
    require(result["status"] == "PASS", result.get("reason", "worker command failed"))
    require(result["model_type"] == kind and result["devices"] == [0, 1] and result["shutdown"],
            "invalid device or shutdown")
    return (expert,)


def audit(directory, expert, row):
    """/** 每个拒绝前后序号必须连续。首轮无排序空间，重载后正温度 Top-1 仍应生成同一 Token。 */"""
    log = (directory / (row["case"] + ".stderr.log")).read_text()
    marks = row["probe_sequences"] = {}
    for rank in (0, 1):
        numbers = [int(i) for i in re.findall(rf"^WORKER_ADMISSION_PING {rank} (\d+)$", log, re.M)]
        marks[str(rank)] = numbers
        require(len(numbers) == (2 if expert else 3) and numbers == list(range(numbers[0], numbers[-1] + 1)),
                f"unexpected frame on rank {rank}: {numbers}")
    require(marks["0"] == marks["1"], "different probe sequences")
    # sampling 是排序工作区字节数，scratch 记录的是批次工作区。
    work = row["root_sampling_bytes"] = [int(n) for n in re.findall(
        r"^WORKER_MANAGED_READY rank=0 .* sampling=(\d+) ", log, re.M)]
    require(len(work) == 2 and work[0] == 0 < work[1], "invalid workspace evidence")
    tokens = row["wire"]["samples"]
    require(len(tokens) == 2 and all(type(t) is int and 0 <= t < row["vocab"] for t in tokens),
            "invalid samples")
    row.update(exact="PASS" if tokens[0] == tokens[1] else "WARNING", top5="SKIP", top5_near_tie="SKIP")
    require(tokens[0] == tokens[1], "no exact match or additional candidate evidence")


if __name__ == "__main__":
    raise SystemExit(run_suite("非排队请求的采样准入与重载", (), (), ("sampling_gate",), None, audit,
                               probe=probe, world=2, device_backend="process/TP2 or EP2"))

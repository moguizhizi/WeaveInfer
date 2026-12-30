#!/usr/bin/env python3
"""第 19 组。只在主模型发生真实拒绝时，检查回退中断是否阻止进度和快照交付。"""

import json
import os
import random
import shlex

from run_http_admission import require
from run_mtp_process import history
from run_process_tp import case_process, parse_report, wait_case
from run_qwen35_batch import run_suite
from run_qwen35_prefix import request
from weaveinfer.qwen3_process_chat import model_output_spec


def probe(args, directory, row, *, peer=False):
    """/** 两次独立加载并使用相同的输入、预测预算、页大小与发布间隔。只在负例中断状态复制。 */"""
    build, model = args.build.resolve(), args.model.resolve()
    _, kind, vocab = model_output_spec(model)
    require(kind == "qwen3_5", "expected dense Qwen3.5")
    rng = random.Random(20261230)
    prompt = request([rng.randrange(1000, 30000) for _ in range(127)], 4)
    (directory / "request.json").write_text(json.dumps(prompt))
    cmd = [str(build / "weaveinfer_tp_generate"), "--worker", str(build / "weaveinfer_tp_worker"),
           "--model", str(model), "--model-type", kind, "--devices", "0", "--request", str(directory / "request.json"),
           "--page-size", "128", "--max-context-length", "512", "--tokens", "512", "--chunked-prefill-size", "128",
           "--prefix-cache", "1", "--prefix-cache-snapshot-interval-tokens", "128", "--cuda-graph", "0", "--mtp", "1"]
    settings = dict(WEAVEINFER_QWEN35_PROGRESS_TRACE_DIR=str(directory), WEAVEINFER_QWEN35_MTP_TRACE="1",
                    WEAVEINFER_GENERATION_PROGRESS_TRACE="1", WEAVEINFER_SKIP_WARMUP="0")
    if row["case"] == "interrupted":
        settings["WEAVEINFER_QWEN35_TEST_PARTIAL_ROLLBACK"] = "1"
    row.update(command=shlex.join(cmd), environment=settings, input=prompt)
    env = {k: v for k, v in os.environ.items() if not k.startswith("WEAVEINFER_QWEN35_")}
    with (directory / "stdout.log").open("x") as stdout, (directory / "stderr.log").open("x") as stderr:
        with case_process(cmd, stdout=stdout, stderr=stderr, env={**env, **settings}) as proc:
            row["exit_code"] = wait_case(proc, 300)
    row["report"] = parse_report((directory / "stdout.log").read_text())
    return prompt, vocab


def audit(directory, prompt, vocab, row):
    """/** 正例要求实际回退到整页并发布后续算，负例要求旧位置失效、无新快照和成功输出、整组回收。 */"""
    report = row["report"]
    log = (directory / "stderr.log").read_text()
    require(report["backend"] == "qwen35_process_tp1_eager" and report["request"]["token_ids"] == prompt["token_ids"]
            and report["mtp_limit"] == 1 and report["prefix_cache"]["snapshot_tokens"] == 128
            and report["shutdown_complete"] and len(report["workers"]) == 1, "wrong path or shutdown")
    markers = row["markers"] = [line for line in log.splitlines() if line.startswith(
        ("QWEN35_VERIFIED_PREFIX ", "QWEN35_ROLLBACK_STOP ", "QWEN35_PARTIAL_ROLLBACK ", "QWEN35_ROLLBACK_COPY "))]
    if row["case"] == "complete":
        require(row["exit_code"] == 0 and report["status"] == "PASS" and len(report["token_ids"]) == 4 and
                report["finish_reason"] == "length", "bad control generation")
        history(log, prompt, report["token_ids"], 1, vocab, row)
        require(row["retention"][0]["end"] == 128 and row["retention"][0]["accepted"] == 0 and
                row["retention"][1]["start"] == 128 and
                markers[:2] == ["QWEN35_ROLLBACK_COPY 1 1 127 0 48", "QWEN35_VERIFIED_PREFIX 1 1 128 1"],
                "no confirmed rollback to first page")
        return

    require(row["exit_code"] == 1 and report["status"] == "FAIL" and report["group_failed"] and
            "injected partial MTP rollback" in report["error"], "missing rollback failure")
    require(markers == ["QWEN35_PARTIAL_ROLLBACK 1 1 127 0 0", "QWEN35_ROLLBACK_STOP 127 0 0 1 0"],
            "unexpected rollback, isolation or publication")
    require(not any(k in report for k in ("token_ids", "finish_reason", "cache_after_generate", "cache_after_error"))
            and len(report["steps"]) == 1 and "QWEN35_MTP " not in log, "unconfirmed tokens returned")
    events = [line.split() for line in log.splitlines() if line.startswith("WEAVEINFER_GENERATION_PROGRESS ")]
    require(len(events) == 4 and len({e[1] for e in events}) == 1 and
            [e[3] for e in events] == ["submit", "forward", "sample", "submit"] and
            int(events[2][-1]) == report["steps"][0]["token_id"] and
            events[-1][2:] == "1 submit decode 127 2 2 129 127 1 -1".split(),
            "late sampling, retry or unconfirmed progress")
    require([p.name for p in directory.glob("progress_*.bin")] == ["progress_1_1_0_127_prefill.bin"],
            "invalid cache progress after failed rollback")


if __name__ == "__main__":
    raise SystemExit(run_suite("MTP 整页回退和发布保护", (), (), ("complete", "interrupted"), None, audit,
                               probe=probe))

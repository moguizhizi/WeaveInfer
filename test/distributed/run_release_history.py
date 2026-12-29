#!/usr/bin/env python3
"""核对本卡回执保留期报告和已有 C++ 主机检查产物。"""
import json

from run_process_tp import run_case
from run_qwen35_batch import run_suite

TIMED = {"idle": 200, "pinned": 200, "reload": 200, "candidate": 60000}
OWNERSHIP = ("claim_context", "claim_other_pool", "claim_retry", "claim_self", "ref_empty_pool",
             "ref_duplicate", "ref_cross", "ref_returned", "ref_detached", "ref_excess")
QUERIES = ("query_current", "query_generation", "query_preempt", "query_missing", "query_unloaded", "query_any")
HOST = (*QUERIES, *TIMED, "reuse", "new_generation", "shutdown", "invalid", "worker", "immutable", "generation", *OWNERSHIP)
GOOD = ("idle", "candidate", "shutdown")
BAD = ("early", "late", "failure", "wrong_path", "no_elapsed", "float_time", "unknown")


def verify(mode, record):
    """/** 仅核验主机记录中的路径、状态和时间边界，不能替代真实到期检查。 */"""
    if (mode not in HOST or not isinstance(record, dict) or record.get("status") != "PASS" or
            record.get("backend") != "process/release-history"):
        raise ValueError("invalid history evidence")
    if mode in TIMED:
        elapsed = record.get("elapsed_ms")
        if type(elapsed) is not int or not TIMED[mode] <= elapsed < TIMED[mode] + 3000:
            raise ValueError("invalid history retention")


def fixture(directory, name, row):
    """/** 构造边界及损坏报告，仅用于独立验证报告判定。 */"""
    mode = name if name in GOOD or name == "unknown" else "candidate"
    record = dict(status="PASS", backend="process/release-history")
    if mode in TIMED and name != "no_elapsed":
        record["elapsed_ms"] = {"early": 59999, "late": 63000, "float_time": 60000.0}.get(name, TIMED[mode])
    if name == "failure":
        record["status"] = "FAIL"
    if name == "wrong_path":
        record["backend"] = "mock"
    (directory / "native.json").write_text(json.dumps(record))
    row["evidence"] = record
    try:
        verify(mode, record)
    except ValueError as error:
        if name in GOOD:
            raise
        row["detected"] = str(error)
    else:
        if name in BAD:
            raise AssertionError("missed invalid retention evidence")


def probe(args, directory, row, *, peer=False):
    """/** 只运行已有主机程序，真实保留期单独给予 75 秒时限。 */"""
    mode = row["case"]
    binary = args.build.resolve() / "weaveinfer_release_history_check"
    row["native"] = run_case(mode, [str(binary), mode], directory, 75 if mode == "candidate" else 10)
    verify(mode, row["native"])


if __name__ == "__main__":
    raise SystemExit(run_suite("各卡回收记录保留与清理", (*GOOD, *BAD), HOST, (), fixture, None, probe=probe))

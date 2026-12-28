"""Qwen3.5 稠密线性注意力分片错误必须先于权重读取，并通过正式加载路径报告。"""
import json
import os
import re
import shlex
import sys

from run_http_admission import require
from run_process_tp import case_process, parse_report, wait_case
from run_qwen35_batch import run_suite
from run_qwen35_partition import checkpoint

FAULTS = {
    "limit": (1, 4, "TP=2 exceeds linear K heads=1 (replication unsupported)"),
    "ratio": (2, 3, "incompatible attention layout: TP=2 linear K heads=2 must divide V heads=3"),
}
FIXTURES = ("limit", "ratio", "bad_index", "read", "prepared", "accepted", "wrong_tp", "wrong_k", "wrong_error",
            "aborted", "zero_exit", "ready", "generation", "leak", "missing_worker", "wrong_rank", "mixed_rank",
            "success", "capacity_retry", "unrelated_failure", "wrong_scope", "wrong_code", "host_plan", "host_corrupt")
HOST = tuple(f"{mode}_{reason}_r{rank}" for mode in ("plan", "startup") for reason in FAULTS for rank in (0, 1))


def build_model(directory, reason):
    """/** 构造分片非法且索引损坏的双卡模型，用不同失败原因区分检查顺序。 */"""
    model = directory / "model"
    checkpoint(model, "tp2_copy")
    path = model / "config.json"
    config = json.loads(path.read_text())
    keys, values, _ = FAULTS[reason]
    config["text_config"].update(linear_num_key_heads=keys, linear_num_value_heads=values)
    path.write_text(json.dumps(config))
    index = model / "model.safetensors.index.json"
    require(json.loads(index.read_text())["weight_map"], "expected sharded input")
    index.write_text("{")
    return model


def rejection(reason, code, log, report=None):
    """/**
     * 检查加载在读取前失败，不能将崩溃、文件错误或回收异常当成预期拒绝。
     * @param reason 卡数超限或 K/V 分组不整除。
     * @param code 原生程序退出码，必须精确为 1。
     * @param log 原生标准错误。
     * @param report 正式入口的完整报告，主机读取器没有此报告。
     */"""
    require(code == 1 and "[weight-read]" not in log and
            not re.search(r"\[weight-startup\].*event=(?:prepared|accepted)", log), "read or unexpected exit")
    expected = "checkpoint: " + FAULTS[reason][2]
    if report is None:
        require(log.strip().endswith(expected), "unexpected host error")
        return

    require(report["status"] == "FAIL" and report["shutdown_complete"] is True and not report["steps"] and
            not report.get("startup_attempts") and "model_features" not in report and "cleanup_error" not in report,
            "unexpected model publication or cleanup failure")
    workers = report["workers"]
    require([(w["rank"], w["device"]) for w in workers] == [(0, 0), (1, 1)] and
            len({w["pid"] for w in workers if w["pid"] > 0}) == 2, "wrong TP2 participants")
    error = report["error"]
    require(re.search(r"executor error 3 scope=Worker LOAD_FAILED gpu=([01]) rank=\1\b[^\n]*" + re.escape(expected), error),
            "missing per-worker error or incorrect partition diagnostic")


def fixture(directory, name, row):
    """/** 模拟正式入口的失败回执，验证无权重读取、没有发布和退出完整三项约束。 */"""
    reason = "ratio" if name == "ratio" else "limit"
    model = build_model(directory, reason)
    row["input"] = json.loads((model / "config.json").read_text())["text_config"]
    if name.startswith("host_"):
        log = "checkpoint: " + FAULTS[reason][2] if name == "host_plan" else "checkpoint: malformed index"
        row["stderr"] = log
        try:
            rejection(reason, 1, log)
        except AssertionError as error:
            require(name == "host_corrupt", "failed to recognize host diagnostic")
            row["rejected"] = str(error)
        else:
            require(name == "host_plan", "wrong host error accepted")
        return

    error = "executor error 3 scope=Worker LOAD_FAILED gpu=1 rank=1 checkpoint: " + FAULTS[reason][2]
    for fault, old, new in (("wrong_tp", "TP=2", "TP=3"), ("wrong_k", "heads=1", "heads=2"),
                            ("wrong_error", "LOAD_FAILED", "COMPUTE_FAILED"), ("wrong_rank", "rank=1", "rank=3"),
                            ("mixed_rank", "gpu=1", "gpu=0"), ("wrong_code", "error 3", "error 0"),
                            ("wrong_scope", "scope=Worker", "scope=Group")):
        if name == fault:
            error = error.replace(old, new)
    if name == "bad_index":
        error = "checkpoint: malformed index"
    if name == "unrelated_failure":
        error = "worker failed before loading"
    workers = [dict(rank=i, device=i, pid=50+i) for i in range(1 if name == "missing_worker" else 2)]
    report = dict(status="PASS" if name == "success" else "FAIL", workers=workers, error=error,
                  shutdown_complete=name != "leak", steps=[{}] if name == "generation" else [])
    if name == "ready":
        report["model_features"] = {}
    if name == "capacity_retry":
        report["startup_attempts"] = [{"status": "capacity"}]
    code = {"aborted": -6, "zero_exit": 0}.get(name, 1)
    log = "[weight-read] rank=1" if name == "read" else ""
    if name in ("prepared", "accepted"):
        log = f"[weight-startup] rank=1 event={name} parts=2"
    row.update(native=report, exit_code=code, stderr=log)
    try:
        rejection(reason, code, log, report)
    except AssertionError as error:
        if name in FAULTS:
            raise
        row["rejected"] = str(error)
        return
    require(name in FAULTS, "invalid rejection accepted")


def probe(args, directory, row, *, peer=False):
    """/** 主机分别走普通加载和启动预读，双卡用正式进程入口检查 Worker 公共错误。 */"""
    build = args.build.resolve()
    name = row["case"]
    device = bool(args.architecture)
    reason = name if device else name.split("_")[1]
    model = build_model(directory, reason)
    if device:
        request = directory / "request.json"
        request.write_text(json.dumps(dict(token_ids=[1, 2, 3], max_new_tokens=1, temperature=0, top_k=0,
                                           top_p=1, seed=0, eos_token_ids=[])))
        cmd = [str(build / "weaveinfer_tp_generate"), "--worker", str(build / "weaveinfer_tp_worker"),
               "--model-type", "qwen3_5", "--model", str(model), "--devices", "0,1", "--max-batch", "1",
               "--max-batched-tokens", "128", "--request", str(request)]
    else:
        dump = directory / "dump"
        dump.mkdir()
        cmd = [str(build / "weaveinfer_qwen35_weight_check"), str(model), str(dump), "2", name[-1], "3", "0"]
        if name.startswith("startup_"):
            cmd.append("startup")

    stdout, stderr = directory / "native.stdout.log", directory / "native.stderr.log"
    row.update(command=shlex.join(cmd), warmup=0)
    with stdout.open("wb") as out, stderr.open("wb") as err:
        env = dict(os.environ, WEAVEINFER_WEIGHT_OFFLOAD_TRACE="1")
        with case_process(cmd, stdout=out, stderr=err, env=env) as process:
            row["pid"] = process.pid
            row["exit_code"] = wait_case(process, 120)
    if device:
        row["native"] = parse_report(stdout.read_text())
        return ()
    require(not any(dump.iterdir()), "unexpected weight output")
    rejection(reason, row["exit_code"], stderr.read_text())


def audit(directory, row):
    """/** 两张卡完成启动握手后，正式入口应在权重加载前报告分片失败。 */"""
    rejection(row["case"], row["exit_code"], (directory / "native.stderr.log").read_text(), row["native"])


if __name__ == "__main__":
    sys.exit(run_suite("线性注意力分片加载边界", FIXTURES, HOST, tuple(FAULTS), fixture, audit,
                       probe=probe, world=2, model_free=True, device_warmup=0))

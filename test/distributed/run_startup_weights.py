#!/usr/bin/env python3
"""核对 Qwen3.5 本卡权重准备、启动身份、文件稳定性及 TP4 延迟启动时序。"""

import os
from pathlib import Path
import re
import shutil
import time
from unittest.mock import patch

from delayed_weight_worker import wait_for_local_reads
from generation_alignment import compare_generation_top5
from run_communicator_startup import verify_members
from run_communicator_shutdown import verify_close
from run_http_admission import require
from run_process_tp import run_case
from run_qwen35_batch import run_suite
from run_qwen35_weights import fixture as weights, reference, verify
from weaveinfer.util import make_normal_llm_model, make_normal_parser

FIXTURES = ("early", "late", "missing_read", "no_group", "unbound", "duplicate", "wrong_parts",
            "extra_rank", "published", "truncated")
HOST = ("single", "rank0", "rank1", "startup_rank", "startup_device", "startup_world", "startup_type",
        "startup_path", "startup_changed")
RELEASE = "[weight-gate] release rank=2"


def audit_trace(log, row):
    """/** 逐卡核对真实读取、通信组可用和正式加载的偏序，不要求各卡同时到达。 */"""
    lines = log.read_text(errors="replace").splitlines()
    require(lines.count(RELEASE) == 1, "missing or duplicate gate")
    gate = lines.index(RELEASE)
    progress = row["progress"] = {str(i): {} for i in range(4)}
    for i, line in enumerate(lines):
        read = re.match(r"\[weight-read\] rank=([0-3]) thread=\d+ start_ns=\d+ end_ns=\d+ file=.+ name=\S+$", line)
        if read:
            progress[read[1]].setdefault("first_read", i)
        if not line.startswith("[weight-startup]"):
            continue
        entry = re.fullmatch(r"\[weight-startup\] rank=([0-3]) event=(prepared|accepted|communicator)(?: parts=(\d+))?", line)
        require(entry, "invalid startup event")
        rank, event, parts = entry.groups()
        item = progress[rank]
        require(event not in item, "duplicate worker phase")
        item[event] = i
        if event != "communicator":
            require(parts and int(parts) > 0 and item.setdefault("parts", parts) == parts, "inconsistent parts")
    for rank, item in progress.items():
        require({"first_read", "prepared", "communicator", "accepted"} <= item.keys(), "missing evidence")
        require(item["first_read"] < item["prepared"] < item["accepted"] and
                gate < item["communicator"] < item["accepted"], "unsafe handoff")
        require(gate < item["first_read"] if rank == "2" else item["prepared"] < gate, "read outside delay")
    require(max(x["communicator"] for x in progress.values()) < min(x["accepted"] for x in progress.values()),
            "load before group ready")


def fixture(directory, name, row):
    """/** 只检查放行条件和诊断判定，合成数据不作为原生读取凭据。 */"""
    def stage(rank, event):
        return f"[weight-startup] rank={rank} event={event}" + ("" if event == "communicator" else " parts=2")

    log = directory / "synthetic.log"
    entries = []
    for rank in (1, 3, 0, 2):
        if rank == 2:
            entries.append(RELEASE)
        entries.extend([f"[weight-read] rank={rank} thread=7 start_ns=10 end_ns=20 file=t name=w",
                        stage(rank, "prepared")])
    entries.extend(stage(rank, "communicator") for rank in range(4))
    entries.extend(stage(rank, "accepted") for rank in range(4))
    if name == "late":
        entries.insert(0, entries.pop(entries.index(RELEASE)))
    elif name == "missing_read":
        del entries[0]
    elif name == "no_group":
        entries.remove(stage(1, "communicator"))
    elif name == "unbound":
        entries.insert(2, entries.pop(-1))
    elif name == "duplicate":
        entries.insert(1, stage(1, "prepared"))
    elif name == "wrong_parts":
        entries[-1] = entries[-1].replace("parts=2", "parts=3")
    elif name == "extra_rank":
        entries.append(stage(4, "accepted"))
    elif name == "published":
        (directory / "ready.json").touch()
    try:
        before = "\n".join(entries[:entries.index(RELEASE)]) + "\n"
        log.write_text(before[:-1] if name == "truncated" else before)
        wait_for_local_reads(log, time.monotonic() + 0.3)
        log.write_text("\n".join(entries) + "\n")
        audit_trace(log, row)
    except (AssertionError, RuntimeError, TimeoutError) as error:
        if name == "early":
            raise
        row["rejected"] = str(error)
        return
    require(name == "early", "invalid evidence accepted")


def host(args, directory, row):
    """/** 用小型文件和原生读取器逐字节验证单卡、双卡和拒绝路径。 */"""
    name = row["case"]
    world, rank = (1 if name == "single" else 2), int(name == "rank1")
    model, dump = directory / "model", directory / "output"
    weights(model, "flat" if world == 1 else "tp2_groups", world)
    dump.mkdir()
    mode = name if name.startswith("startup_") else "startup"
    cmd = [str(args.build.resolve() / "weaveinfer_qwen35_weight_check"), str(model), str(dump),
           str(world), str(rank), "3", "0", mode]
    result = run_case(name, cmd, directory, 30, environment=dict(os.environ, WEAVEINFER_WEIGHT_OFFLOAD_TRACE="1"))
    row["native"] = result
    require(result["status"] == "PASS", "native checker failed")
    if mode != "startup":
        expected = "checkpoint changed during worker startup" if name == "startup_changed" else "unexpected prepared weight owner"
        require(result.get("observed_error") == expected and not list(dump.glob("*.bin")), "missing rejection")
        return
    expected, positions = reference(model, world, rank, False)
    require(result["source_bytes"] == sum(len(b) for _, b in expected.values()), "unexpected byte count")
    row.update(verify(directory, name, dump, expected, positions, rank, 1))


def probe(args, directory, row, *, peer=False):
    """/** 对照正常启动与延迟单卡启动，两次均经正式入口执行相同的自由生成。 */"""
    if args.model is None:
        return host(args, directory, row)
    build = args.build.resolve()
    native = build / "weaveinfer_tp_worker"
    wrapper = directory / "delayed-worker"
    shutil.copyfile(Path(__file__).with_name("delayed_weight_worker.py"), wrapper)
    wrapper.chmod(0o700)
    (directory / "native-worker").symlink_to(native)
    for label, worker in (("reference", native), ("delayed", wrapper)):
        opts = make_normal_parser("process").parse_args([
            str(args.model.resolve()), "--tp-backend", "process", "--tp", "4", "--tp-output", str(directory / label / "logs"),
            "--tp-binary", str(build / "weaveinfer_tp_generate"), "--tp-worker", str(worker), "--tp-timeout", "600",
            "--max_batch", "1", "--max_batched_tokens", "128", "--prefix-cache", "false"])
        opts.command = "serve"
        with patch.dict(os.environ, USE_TORCH="0", WEAVEINFER_WEIGHT_OFFLOAD_TRACE="1", WEAVEINFER_SKIP_WARMUP="0",
                        WEAVEINFER_CUDA_GRAPH="0", WEAVEINFER_PREFIX_CACHE="0", WEAVEINFER_QWEN35_ENABLE_MTP="0"), \
                make_normal_llm_model(opts) as model:
            session = model.session
            ready = row[label + "_startup"] = session.ready
            require(ready["backend"] == "qwen35_process_tp4_eager" and
                    [w["device"] for w in ready["workers"]] == list(range(4)), "incorrect process group")
            verify_members((session.output / "native.stderr.log").read_text(errors="replace"), ready["workers"])
            if label == "delayed":
                audit_trace(session.output / "native.stderr.log", row)
            result = row[label] = model.generate(dict(token_ids=[1, 2, 3], max_new_tokens=4, top_k=0, top_p=1,
                                                      temperature=0, seed=0, eos_token_ids=[], trace_top5=True))
            result["text"] = model.hf_tokenizer.decode(result["token_ids"], skip_special_tokens=False)
        require(session.process_group_reaped and session.shutdown["shutdown_complete"], "group not reaped")
        row[label + "_close"] = verify_close((session.output / "native.stderr.log").read_text(errors="replace"),
                                             ready["workers"], False, check_sum=False)
    return ()


def audit(directory, row):
    """/** 两次完整输出逐级检查，并保留未命中的单项告警。 */"""
    row["comparison"] = compare_generation_top5(row["delayed"], row["reference"])
    require(row["comparison"]["status"] == "PASS", "generation changed")


if __name__ == "__main__":
    raise SystemExit(run_suite("独立准备本卡权重", FIXTURES, HOST, ("delayed_tp4",), fixture, audit,
                               probe=probe, world=4))

#!/usr/bin/env python3
"""分别检查副本预热回执、C++ 选档以及正式在线和离线入口的多卡启动。"""

from contextlib import redirect_stderr, redirect_stdout
import os

from run_generation_rounds import check_qwen35_process, qwen35_backend, require
from run_process_tp import run_case
from run_qwen35_batch import run_suite

HOST = dict.fromkeys(("online", "offline", "reverse", "four", "replicas", "override", "retry_locked",
                      "retry_auto", "retry_memory", "retry_slots"), "ok")
HOST.update(empty="empty startup worker group", rank="unexpected startup rank",
            unknown="missing GPU name or memory for startup schedule", zero="missing GPU name or memory for startup schedule",
            retry_fixed="--max_batch=16 with minimum Prefill chunk 128 requires --max_batched_tokens >= 143",
            retry_chunk="insufficient Prefill budget for minimum chunk 257",
            retry_repeat="insufficient Prefill budget for minimum chunk 128")
VALID = ("auto", "fixed_tokens", "fixed_slots", "four", "single", "slot_only", "floor", "grow", "two_limits")
INVALID = ("fixed_both", "missing", "old", "negative", "bool", "fraction", "too_large", "fits", "wrong_count",
           "extra", "floor_crossed", "bad_worker", "wrong_rank", "wrong_group", "wrong_total", "bad_reason",
           "short_chunk", "misplaced", "wrong_budget", "old_floor")
FIXTURES = (*VALID, *INVALID)
DEVICE = {"tp2_cli": ("run", 2), "tp2_api": ("serve", 2), "tp4_cli": ("run", 4), "tp4_api": ("serve", 4)}


def fixture(directory, name, row):
    """/**
     * 构造整组启动应答。第一轮发现最小分块为 128，保留显式上限并逐次核对实际重建顺序。
     * @param directory 本用例的独立输出目录。
     * @param name 正常组合或单独注入的回执错误。
     * @param row 保留实际回执与拒绝原因。
     */"""
    world = {"single": 1, "four": 4}.get(name, 2)
    devices = list(range(world))
    base = os.getpid() + 10
    batch = 16 if name in ("fixed_slots", "fixed_both") else -1
    tokens = 130 if name in ("fixed_tokens", "fixed_both") else -1
    chunk = 127 if name == "short_chunk" else 256
    attempts = []

    def attempt(slots, budget, status="ready", minimum=None):
        pids = [base + 10 * (len(attempts) + 1) + i for i in devices]
        item = dict(worker_pid=pids[0], max_batch=slots, max_batched_tokens=budget,
                    prefill_limit=min(chunk, budget), status=status)
        if world > 1:
            item["worker_pids"] = pids
        if status != "ready":
            item["reason"] = "executor budget"
        if minimum is not None:
            item["minimum_prefill_tokens"] = minimum
        attempts.append(item)

    attempt(16, 130, "prefill_budget", 128)
    if name in ("fixed_slots", "fixed_both"):
        attempt(16, 143)
    elif name == "slot_only":
        attempt(3, 130, "slot_capacity")
        attempt(1, 130)
    elif name in ("floor", "floor_crossed", "old_floor"):
        attempt(3, 130, "capacity")
        if name == "old_floor":
            attempt(3, 65)
        else:
            attempt(1, 130, "capacity")
            attempt(1, 127 if name == "floor_crossed" else 128)
    elif name == "two_limits":
        attempt(3, 130, "prefill_budget", 129)
        attempt(2, 130)
    elif name == "grow":
        attempts[0]["minimum_prefill_tokens"] = 140
        attempt(1, 140)
    else:
        attempt(3, 130)

    first, last = attempts[0], attempts[-1]
    pids = last.get("worker_pids", [last["worker_pid"]])
    workers = [dict(rank=i, device=i, pid=pids[i], gpu="H100" if i == 0 else "A100",
                    device_total_bytes=str((79 if i == 0 else 80) << 30)) for i in devices]
    invalid = dict(old=1, negative=-1, bool=True, fraction=128.0, too_large=257, fits=115)
    if name in invalid:
        first["minimum_prefill_tokens"] = invalid[name]
    elif name == "missing":
        del first["minimum_prefill_tokens"]
    elif name == "extra":
        last["minimum_prefill_tokens"] = 128
    elif name == "wrong_count":
        last["max_batch"] = 2
    elif name == "wrong_budget":
        last.update(max_batched_tokens=129, prefill_limit=129)
    elif name == "bad_worker":
        first["worker_pids"][1] = first["worker_pid"]
    elif name == "wrong_group":
        last["worker_pids"][1] += 1
    elif name == "wrong_rank":
        workers[1]["rank"] = 0
    elif name == "bad_reason":
        first["reason"] = ""
    elif name == "misplaced":
        first["status"] = "capacity"

    candidate = dict(mode="online", max_batch=16, max_batched_tokens=130,
                     device_total_bytes=str((80 if name == "wrong_total" else 79) << 30))
    report = row["report"] = dict(backend=qwen35_backend(devices), model_type="qwen3_5", execution="eager",
                                 coordinator_pid=base, workers=workers, gpu_memory_utilization="0.9",
                                 chunked_prefill_size=chunk, continuous_batching=1,
                                 startup_attempts=attempts, startup_candidate=candidate)
    try:
        check_qwen35_process(report, devices, base, live=False, online=True, max_batch=batch,
                             max_batched_tokens=tokens, chunked_prefill_size=chunk)
    except RuntimeError as error:
        if name in VALID or ("startup" not in str(error) and name != "wrong_rank"):
            raise
        row["rejected"] = str(error)
    else:
        require(name in VALID, "accepted invalid replica startup")


def probe(args, directory, row, *, peer=False):
    """/** 启动已有主机检查器，或由 CLI 分别启动多卡生成和监听前的真实会话。 */"""
    name = row["case"]
    if name in HOST:
        command = [str(args.build.resolve() / "weaveinfer_replica_schedule_check"), name, HOST[name]]
        result = row["native"] = run_case(name, command, directory, 30, parse_json=False)
        output = (directory / f"{name}.stdout.log").read_text()
        row.update(expected=HOST[name], observed=output)
        require(result["status"] == "PASS" and output == f"{name} {HOST[name]}\n", "native result")
        return

    from run_qwen35_entry import run_entry
    entry, world = DEVICE[name]
    row.update(world=world, entry=entry)
    with (directory / "stdout.log").open("w") as out, (directory / "stderr.log").open("w") as err:
        with redirect_stdout(out), redirect_stderr(err):
            try:
                row["ready"] = run_entry(args, directory, entry, world=world)
            except SystemExit as error:
                raise RuntimeError("entry exited during replica startup") from error
    return (world,)


def device(directory, world, row):
    """/** 逐卡核对实际预热槽位和页池上限。入口已检查按型号选档、在线状态或实际输出及进程回收。 */"""
    ready = row["ready"]
    slots = ready["startup_attempts"][-1]["max_batch"]
    memory = ready["worker_memory"]
    require(len(memory) == world and all(record["slots"] == slots for record in memory), "worker slots")
    pages = [entry["total_pages"] for entry in ready["load"]["workers"]]
    require(len(pages) == world and min(pages) == ready["kv_capacity"]["max_available_pages"] >= slots,
            "worker pages")


if __name__ == "__main__":
    raise SystemExit(run_suite("副本启动选档和最小分块重试", FIXTURES, HOST, DEVICE, fixture, device,
                               probe=probe, device_backend="process/TP2,TP4"))

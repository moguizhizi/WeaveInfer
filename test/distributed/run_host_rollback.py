#!/usr/bin/env python3
"""Qwen3.5 TP2 主机缓存恢复中断，核对本卡归还和重新协商后的实际生成。"""

import sys

from generation_alignment import compare_generation_top5
from run_host_prefix import CASES as PLANS, capture
from run_qwen35_batch import run_suite
from run_qwen35_prefix import probe
from run_qwen35_tp_eviction import forward_pages, mask

# 两个完整页中实际需要回载的数量由真实容量和压力输入决定。
CASES = {
    "full_peer": ("full", (0, 256)),
    "one_root": ("partial", (256, 0)),
    "both": ("full", (256, 256)),
    "mixed_source": ("different", (256, 0)),
    "state": ("state_only", (0, 256)),
}
BAD = {
    "lost": "releases", "early": "starts", "false_success": "completions",
    "retained": "state release", "wrong_source": "state release", "double": "state release",
    "stale": "state release", "bad_peer": "transfer", "missing_retry": "rollback",
    "late": "discarded context", "reused": "unexpected progress", "wrong_limit": "selection",
    "wrong_token": "decode input", "missing_rank": "rank evidence",
}


def jobs(pressure):
    """/** 第三个上下文在复制前或整组缩短时撤销，同一请求在第四个上下文从零重算。 */"""
    return ((1, "seed", 256), (2, "pressure", pressure), (4, "result", 257), (5, "reference", 257))


def audit(root, row, layers, scenario):
    """/** 分开核对本地领取回滚和整组撤销。拒绝用最终相同的输出掩盖失效上下文提前执行。 */"""
    plan, faults = CASES[scenario]
    capacities, pressure, evicted = PLANS[plan]
    if {p.name for p in root.iterdir()} != {"rank_0", "rank_1"}:
        raise ValueError("missing rank evidence")
    if row["ready"]["kv_capacity"] != dict(max_available_pages=min(capacities), page_tokens=128):
        raise ValueError("capacity")
    if len({row[label]["uuid"] for _, label, _ in jobs(pressure)}) != 4:
        raise ValueError("wrong identity")
    key = row["result"]["uuid"]
    row["claims"] = []
    for rank, capacity in enumerate(capacities):
        folder = root / f"rank_{rank}"
        targets = 2 - min(2, capacity - (pressure + 127) // 128)
        cpu = bool(targets or evicted[rank])
        failed = bool(faults[rank])
        if failed and not cpu:
            raise AssertionError("case must exercise CPU restore")
        for kind, wanted, label in (("restore_release", failed, "releases"), ("rollback", True, "rollback"),
                                    ("reload_start", cpu and not failed, "starts"),
                                    ("host", cpu and not failed, "completions")):
            if {p.name for p in folder.glob(f"{kind}_*")} != ({f"{kind}_3.txt"} if wanted else set()):
                raise ValueError(f"wrong {label} on rank {rank}")

        prefix = [key, "1", "3", "256"]
        if failed:
            released = (folder / "restore_release_3.txt").read_text().split()
            if released != prefix + ["2", "1", "0", "cpu", str(targets)]:
                raise ValueError("invalid state release")
        elif cpu:
            begin = (folder / "reload_start_3.txt").read_text().split()
            done = (folder / "host_3.txt").read_text().split()
            if (begin != prefix + [str(targets)] or
                    done != prefix + [str(2 - targets), str(targets), str(2 * layers.count("L"))]):
                raise ValueError("wrong peer transfer")
        if (folder / "rollback_3.txt").read_text().split() != prefix + ["0" if failed else "256"]:
            raise ValueError("unconfirmed rollback")
        if {p.name for p in folder.glob("prefix_*")} != {f"prefix_{i}.txt" for i in range(1, 6)}:
            raise ValueError("selection count")
        context = row["ready"]["context_limit"]
        hit = mask([256], context)
        if (folder / "prefix_3.txt").read_text().split() != [key, "1", "256", hit, hit, "256"]:
            raise ValueError("initial selection")

        used = set()
        for ctx, label, size in jobs(pressure):
            result = row[label]
            if result["restored_tokens"] != 0 or len(result["token_ids"]) != (1 if ctx <= 2 else 2):
                raise ValueError("unexpected progress")
            maximum = 128 if ctx == 4 else (size - 1) // 128 * 128
            if (folder / f"prefix_{ctx}.txt").read_text().split() != [
                    result["uuid"], "1", str(maximum), mask([], context), mask([], context), "0"]:
                raise ValueError("wrong selection boundary")
            pages = forward_pages(folder, layers, used, ctx, result, size, 0, ())
            if not pages or min(pages) < 0 or max(pages) >= capacity:
                raise ValueError("page outside limit")
        if used != {p.name for p in folder.glob("index_*")}:
            raise ValueError("discarded context ran")
        row["claims"].append(dict(rank=rank, host=cpu, targets=targets, released_before_copy=failed))


def device(directory, args, row):
    """/** 走常驻主机缓存正式入口，逐卡核对并与清空缓存后的独立生成比较。 */"""
    name = row["case"]
    plan, faults = CASES[name]
    layers = capture(directory, args, row, plan, faults)
    audit(directory / "trace", row, layers, name)
    row["comparison"] = compare_generation_top5(row["result"], row["reference"])
    if row["comparison"]["status"] != "PASS":
        raise ValueError("TP2 host rollback generation mismatch")


def fixture(directory, name, row):
    """/** 合成独立的两卡记录，并按用例仅损坏一个条件。 */"""
    scenario = name if name in CASES else "full_peer"
    plan, faults = CASES[scenario]
    capacities, pressure, evicted = PLANS[plan]
    root = directory / "trace"
    key = f"{4:032x}"
    context = min(capacities) * 128
    row["ready"] = dict(context_limit=context, kv_capacity=dict(max_available_pages=min(capacities), page_tokens=128))
    for rank, capacity in enumerate(capacities):
        if rank == 1 and name == "missing_rank":
            continue
        folder = root / f"rank_{rank}"
        folder.mkdir(parents=True)
        count = max(0, 2 + (pressure + 127) // 128 - capacity)
        head = f"{key} 1 3 256"
        (folder / "prefix_3.txt").write_text(f"{key} 1 256 {mask([256], context)} {mask([256], context)} 256")
        if name != "missing_retry" or rank == 0:
            (folder / "rollback_3.txt").write_text(f"{head} {0 if faults[rank] else 256}")
        if faults[rank]:
            item = f"{head} 2 1 0 cpu {count}"
            if name == "retained":
                item = item.replace(" 0 cpu", " 1 cpu")
            elif name == "wrong_source":
                item = item.replace("cpu", "gpu")
            elif name == "double":
                item = item[:-1] + "4"
            elif name == "stale":
                item = item.replace(" 1 3 ", " 2 3 ")
            if name != "lost":
                (folder / "restore_release_3.txt").write_text(item)
            if name == "early":
                (folder / "reload_start_3.txt").write_text(f"{head} {count}")
            if name == "false_success":
                (folder / "host_3.txt").touch()
            if name == "late":
                (folder / "index_3_256.txt").touch()
        elif count or evicted[rank]:
            (folder / "reload_start_3.txt").write_text(f"{head} {0 if name == 'bad_peer' else count}")
            (folder / "host_3.txt").write_text(f"{head} {2-count} {count} 2")

        for ctx, label, size in jobs(pressure):
            uid = f"{ctx:032x}"
            row[label] = dict(uuid=uid, restored_tokens=256 if name == "reused" and ctx == 4 else 0,
                              token_ids=[3] if ctx < 3 else [3, 4])
            bound = 128 if ctx == 4 and name != "wrong_limit" else (size - 1) // 128 * 128
            (folder / f"prefix_{ctx}.txt").write_text(f"{uid} 1 {bound} {mask([], context)} {mask([], context)} 0")
            for start in ([0] if ctx < 3 else [0, size]):
                token = (7 if name == "wrong_token" else 3) if start else 0
                length = 1 if start else size
                pages = list(range((start + length + 127) // 128))
                (folder / f"index_{ctx}_{start}.txt").write_text(
                    f"{uid} 1 {ctx} 0 {start} {length} {token}\n0 L 0 1\n1 F " + " ".join(map(str, pages * 2)))
    try:
        audit(root, row, "LF", scenario)
    except ValueError as error:
        if name not in BAD or BAD[name] not in str(error):
            raise
        row["rejected"] = str(error)
    else:
        if name in BAD:
            raise AssertionError("corrupt rollback evidence accepted")


if __name__ == "__main__":
    sys.exit(run_suite("主机回载前的私有状态回滚", (*CASES, *BAD), (), tuple(CASES),
                       fixture, device, probe=probe, world=2))

#!/usr/bin/env python3
"""用同一副本两条互异输入核对真实抢占、整页恢复、尾段重算和输出交付。"""

import argparse
import json
import os

from run_process_tp import run_case
from run_qwen35_batch import run_suite

A, B = (str(i) + "0112233445546778899aabbccddeeff" for i in (1, 2))
HOST = {"host_cold": 0, "host_one": 128, "host_partial": 896, "host_full": 1024}
REFUSED = ("host_refused", "host_rollback")
DEVICE = {"plain": 0, "both": 1024, "one_rank": 1024, "tp4_cold": 0, "tp4_split": 1024}
# 两条 1024 Token 的历史占满 16 页。保留的请求再写一页时，只有容量为 16 的卡必须淘汰旧页。
POOLS = {"plain": (16, 16), "both": (16, 16), "one_rank": (16, 17),
         "tp4_cold": (17, 17, 17, 16), "tp4_split": (17, 16, 17, 16)}
TP4_FAULTS = {"lost_last_vote": "tp4_cold", "wrong_reload_rank": "tp4_split", "stale_last_id": "tp4_split"}
FIXTURES = (*HOST, *DEVICE, "wrong_generation", "wrong_history", "double_reentry", "wrong_step",
            "over_budget", "wrong_suffix", "missing_reentry", "extra_forward", "repeat_sample",
            "wrong_delivery", "lost_output", "missing_shutdown", "lost_rank", "wrong_vote", "no_reload",
            "extra_reload", "wrong_source", "wrong_components", "stale_release", "still_active",
            "duplicate_page", "missing_page", "wrong_count", "extra_index",
            "unexpected_prefill", "premature_decode", "wrong_decode_input", *TP4_FAULTS)
PROGRESS = "WEAVEINFER_GENERATION_PROGRESS"
REENTRY = "WEAVEINFER_GENERATION_REENTRY"


def expected_ranges(restored):
    """/** 每个新代的执行起点来自实际共同恢复位置。原代两个请求各执行八个整页。 */"""
    first = [(start, 128, "prefill", int(start == 896)) for start in range(0, 1024, 128)]
    tail = [(start, 128, "prefill", 0) for start in range(restored, 1024, 128)]
    last = "prefill" if tail else "decode"
    return {(A, 1): first + [(1024, 1, "decode", 2)], (B, 1): first, (B, 2): tail + [(1024, 1, last, 2)]}


def audit(directory, name, output, row):
    """/** 按 UUID、代次和步号重建每次交付，不能把恢复的页数当作本轮输入。 */"""
    restored = (HOST | DEVICE)[name]
    ranges = expected_ranges(restored)
    lines = output.splitlines()
    world = len(POOLS[name]) if name in DEVICE else 2
    # 设备 Worker 启动时会打印 CPU 能力和预热提示。只跳过交付前已知的启动行。
    if name in DEVICE:
        while lines and (lines[0].startswith("CPU Instruction Info: [") or lines[0] == "Warmup..."):
            lines.pop(0)
    if len(lines) != 3 or lines[-1] != f"CHECKED reenter_{name} {world}":
        raise ValueError("missing shutdown or extra output")
    delivered = {}
    for i, line in enumerate(lines[:2], 1):
        fields = line.split()
        if len(fields) != 5 or fields[:3] != ["REENTER", str(i), str(restored if i == 2 else 0)]:
            raise ValueError("wrong delivery identity")
        tokens = list(map(int, fields[3:]))
        if min(tokens) < 0 or (name in HOST and tokens != [8 * i + 1, 8 * i + 2]):
            raise ValueError("wrong delivered sample")
        delivered[A if i == 1 else B] = tokens

    reentered = False
    observed = {key: [] for key in ranges}
    for line in (directory / f"{name}.stderr.log").read_text().splitlines():
        if line.startswith(REENTRY):
            if reentered or line.split() != [REENTRY, B, "2", "1025", "1", "1024", "8",
                                              str(restored), str(1025 - restored)]:
                raise ValueError("wrong reentry receipt")
            if not observed[B, 1] or observed[B, 1][-1][0] != "sample":
                raise ValueError("reentry before sampling")
            reentered = True
        elif line.startswith(PROGRESS):
            fields = line.split()
            if len(fields) != 12 or fields[0] != PROGRESS:
                raise ValueError("malformed progress")
            _, key, generation, event, phase, *values = fields
            owner = key, int(generation)
            if owner not in ranges or (owner == (B, 2)) != reentered:
                raise ValueError("wrong generation")
            observed[owner].append((event, phase, *map(int, values)))
    if not reentered:
        raise ValueError("missing reentry")
    if name in DEVICE and restored < 1024:
        # 冷重入可以按当轮可用页缩块。严格检查无重叠、无缺口、每块不越过当前页，
        # 再逐项核对提交、完成、采样和各卡真实前向索引，末尾已生成的 Token 单独续算。
        cursor = restored
        tail = []
        for event, _, start, count, *_ in observed[B, 2]:
            if event != "submit" or start >= 1024:
                continue
            if start != cursor or not 0 < count <= 128 - start % 128:
                raise ValueError("noncontiguous or oversized recomputation")
            tail.append((start, count, "prefill", 0))
            cursor += count
        if cursor != 1024:
            raise ValueError("incomplete recomputation")
        ranges[B, 2] = tail + [(1024, 1, "prefill", 2)]
    for (key, generation), intervals in ranges.items():
        history = generation - 1
        expected = []
        for start, count, phase, step in intervals:
            end = start + count
            expected.append(("submit", phase, start, count, step, end, start, history, -1))
            expected.append(("forward", phase, start, count, step, end, end, history, -1))
            if step:
                expected.append(("sample", phase, start, count, step, end, end, step, delivered[key][step - 1]))
                history = step
        if observed[key, generation] != expected:
            raise ValueError(f"wrong execution history for {key} generation {generation}")
    row.update(restored=restored, recomputed=1024 - restored, delivered=delivered,
               resume_phase=ranges[B, 2][0][2])
    if name in DEVICE:
        audit_workers(directory / "trace", name, ranges[B, 2], row)


def audit_workers(root, name, intervals, row):
    """/** 逐卡核对旧代解除占用、共同前缀、实际回载的页和新代的前向区间。 */"""
    pools = POOLS[name]
    if {path.name for path in root.iterdir()} != {f"rank_{rank}" for rank in range(len(pools))}:
        raise ValueError("missing rank")
    row.update(pool_pages=pools, reload_pages=[], local_votes=[])
    for rank, capacity in enumerate(pools):
        folder = root / f"rank_{rank}"
        release = (folder / "ownership_2.txt").read_text().splitlines()
        if len(release) != 9 or release[0].split() != [B, "1", "2", "0"]:
            raise ValueError("stale or incomplete release")
        detached = set()
        for record in release[1:]:
            action, raw_page, holders = record.split()
            page = int(raw_page)
            if action != "D" or holders != "0" or not 0 <= page < capacity or page in detached:
                raise ValueError("invalid detached page")
            detached.add(page)
        # 本卡仍有完整前缀时可投命中票，但其他卡无备份时必须一起从零重算。
        hit = "0000000100000000"
        common = hit if DEVICE[name] else "0" * 16
        local = hit if capacity > 16 else common
        vote = (folder / "prefix_3.txt").read_text().split()
        if vote != [B, "2", "1024", local, common, str(DEVICE[name])]:
            raise ValueError("wrong vote")
        row["local_votes"].append(vote[3])
        reload = capacity == 16 and DEVICE[name] > 0
        if {p.name for p in folder.glob("host_*")} != ({"host_3.txt"} if reload else set()):
            raise ValueError("unexpected reload")
        if reload and (folder / "host_3.txt").read_text().split() != [
                B, "2", "3", "1024", "7", "1", str(row["linear_parts"])]:
            raise ValueError("wrong reload evidence")
        row["reload_pages"].append(int(reload))
        if {p.name for p in folder.glob("index_3_*")} != {f"index_3_{start}.txt" for start, *_ in intervals}:
            raise ValueError("unexpected recomputation")
        for start, count, phase, _ in intervals:
            first = (folder / f"index_3_{start}.txt").read_text().splitlines()[0]
            token = row["delivered"][B][0] if phase == "decode" else 0
            if first.split() != [B, "2", "3", "0", str(start), str(count), str(token)]:
                raise ValueError("wrong forward range")


def probe(args, directory, row, *, peer=False):
    """/** 调用现有检查器，设备用例只在显式指定模型与编译产物后运行。 */"""
    name = row["case"]
    build = args.build.resolve()
    world = len(POOLS[name]) if name in DEVICE else 2
    command = [str(build / "weaveinfer_prefix_budget_check"), "reenter_" + name,
               str(world), str(0 if name in REFUSED else (HOST | DEVICE)[name]), "0"]
    env = dict(os.environ, WEAVEINFER_GENERATION_PROGRESS_TRACE="1")
    if name in DEVICE:
        from weaveinfer import hicache

        model = args.model.resolve()
        config = json.loads((model / "config.json").read_text())
        text = config.get("text_config", config)
        kinds = text.get("layer_types")
        row["linear_parts"] = 2 * sum(kinds[i] == "linear_attention" if kinds else
                                       (i + 1) % text["full_attention_interval"] != 0
                                       for i in range(text["num_hidden_layers"]))
        if row["linear_parts"] <= 0:
            raise ValueError("missing linear states")
        command += [str(build / "weaveinfer_tp_worker"), str(model)]
        trace = directory / "trace"
        trace.mkdir()
        env.update(WEAVEINFER_QWEN35_INDEX_TRACE_DIR=str(trace.resolve()), WEAVEINFER_PREFIX_CACHE="0",
                   WEAVEINFER_QWEN35_TEST_KV_PAGES=",".join(map(str, POOLS[name])),
                   WEAVEINFER_CUDA_GRAPH="0", WEAVEINFER_QWEN35_ENABLE_MTP="0", WEAVEINFER_SKIP_WARMUP="0")
        options = argparse.Namespace(enable_hierarchical_cache=True, prefix_cache_snapshot_interval_tokens=1024)
        env = hicache.worker_environment(env, hicache.startup_config(options, world) if DEVICE[name] else None)
    result = row["native"] = run_case(name, command, directory, 900 if name in DEVICE else 30,
                                      parse_json=False, environment=env)
    if result["status"] != "PASS":
        raise ValueError("native check failed")
    output = (directory / f"{name}.stdout.log").read_text()
    if name in DEVICE:
        return name, output
    if name in REFUSED:
        lines = output.splitlines()
        if (len(lines) != 3 or sorted(lines[:2]) != ["REENTER 1 0 9 10", "REFUSED 2 17"] or
                lines[2] != f"CHECKED reenter_{name} 2"):
            raise ValueError("changed output after failed reentry")
        return
    audit(directory, name, output, row)


def fixture(directory, name, row):
    """/** 手工构造交付顺序与逐卡证据，单独破坏回执、计数、来源和归还记录。 */"""
    target = name if name in HOST or name in DEVICE else TP4_FAULTS.get(name, "one_rank")
    if name == "premature_decode":
        target = "host_partial"
    restored = (HOST | DEVICE)[target]
    log = []

    def block(key, gen, start, count, token=0, phase="prefill"):
        history = int(gen == 2 or phase == "decode")
        step = history + 1 if token else 0
        end = start + count
        for event in ("submit", "forward", "sample"):
            if event == "sample" and not token:
                continue
            actual = start if event == "submit" else end
            delivered = step if event == "sample" else history
            value = token if event == "sample" else -1
            log.append(f"{PROGRESS} {key} {gen} {event} {phase} {start} {count} {step} {end} "
                       f"{actual} {delivered} {value}")

    for page in range(8):
        block(A, 1, page * 128, 128, 9 if page == 7 else 0)
        block(B, 1, page * 128, 128, 17 if page == 7 else 0)
    block(A, 1, 1024, 1, 10, "decode")
    receipt = [REENTRY, B, "2", "1025", "1", "1024", "8", str(restored), str(1025 - restored)]
    if name in ("wrong_generation", "wrong_history", "wrong_step", "over_budget", "wrong_suffix"):
        receipt[{"wrong_generation": 2, "wrong_history": 3, "wrong_step": 4, "over_budget": 6,
                 "wrong_suffix": 8}[name]] = "9"
    if name != "missing_reentry":
        log.extend([" ".join(receipt)] * (2 if name == "double_reentry" else 1))
    chunks = [(start, 128) for start in range(restored, 1024, 128)]
    if target == "plain":
        chunks[1:2] = [(128, 1), (129, 127)]
    for start, count in chunks:
        block(B, 2, start, count)
    decode = (restored == 1024 and name != "unexpected_prefill") or name == "premature_decode"
    block(B, 2, 1024, 1, 18, "decode" if decode else "prefill")
    if name in ("extra_forward", "repeat_sample"):
        log.append(log[-2 if name == "extra_forward" else -1])
    (directory / f"{target}.stderr.log").write_text("\n".join(log) + "\n")
    world = 4 if target.startswith("tp4_") else 2
    lines = ["REENTER 1 0 9 10", f"REENTER 2 {restored} 17 18", f"CHECKED reenter_{target} {world}"]
    if target == "plain":
        lines[:0] = ["CPU Instruction Info: [AVX2: ON]", "Warmup..."]
    if name == "wrong_delivery":
        lines[1] = lines[1].replace("17 18", "17 17")
    if name in ("lost_output", "missing_shutdown"):
        lines.pop(1 if name == "lost_output" else 2)
    output = "\n".join(lines) + "\n"
    (directory / f"{target}.stdout.log").write_text(output)

    if target in DEVICE:
        row["linear_parts"] = 6
        for rank in range(1 if name == "lost_rank" else world):
            path = directory / "trace" / f"rank_{rank}"
            path.mkdir(parents=True)
            released = [f"{B} {2 if name == 'stale_release' else 1} 2 0"]
            for page in range(7 if name == "missing_page" else 8):
                released.append(f"D {0 if name == 'duplicate_page' else page} {int(name == 'still_active')}")
            (path / "ownership_2.txt").write_text("\n".join(released))
            flags = "0" * 16 if not restored else "0000000100000000"
            local = "0000000100000000" if target == "tp4_cold" and rank < 3 else flags
            if name == "wrong_vote":
                local = "0" * 16
            if name == "lost_last_vote" and rank == 3:
                flags = "0000000100000000"
            (path / "prefix_3.txt").write_text(f"{B} 2 1024 {local} {flags} {restored}")
            reload_ranks = {1, 3} if world == 4 else ({0, 1} if target == "both" else {0})
            if name == "wrong_reload_rank":
                reload_ranks = {1, 2}
            if restored and name != "no_reload" and (rank in reload_ranks or name == "extra_reload"):
                pages = "8 0" if name == "wrong_source" else "7 1"
                parts = 4 if name == "wrong_components" else 6
                (path / "host_3.txt").write_text(f"{B} 2 3 1024 {pages} {parts}")
            indexes = ([(0, 128)] if name == "extra_index" else []) + chunks
            for start, count in indexes + [(1024, 128 if name == "wrong_count" else 1)]:
                token = 17 if decode else 0
                if (name == "wrong_decode_input" and rank == 1) or (name == "stale_last_id" and rank == 3):
                    token = 9
                (path / f"index_3_{start}.txt").write_text(f"{B} 2 3 0 {start} {count} {token}")

    try:
        audit(directory, target, output, row)
    except ValueError as error:
        if name == target:
            raise
        reasons = {"lost_last_vote": "wrong vote", "wrong_reload_rank": "unexpected reload",
                   "stale_last_id": "wrong forward range"}
        if name in reasons and str(error) != reasons[name]:
            raise
        row["rejected"] = str(error)
        return
    if name != target:
        raise ValueError("accepted corrupted reentry evidence")


if __name__ == "__main__":
    raise SystemExit(run_suite("稠密 TP2/TP4 抢占后的分层前缀恢复与输出交付", FIXTURES, tuple(HOST) + REFUSED, DEVICE,
                               fixture, audit, probe=probe, world=2,
                               device_worlds={name: len(pages) for name, pages in POOLS.items()}))

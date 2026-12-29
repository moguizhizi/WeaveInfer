#!/usr/bin/env python3
"""专家组并发验收。正式常驻会话的记录与离线模拟记录使用同一套判读。"""
from concurrent.futures import ThreadPoolExecutor
import json
import os
import re
import struct
import sys
import threading
from types import SimpleNamespace
from unittest.mock import patch

from generation_alignment import compare_generation_all
from qwen35_batch import SAMPLE
from run_expert_group import probe as group_probe
from run_qwen35_batch import run_suite
from run_qwen35_moe_forward import weights
from weaveinfer.util import make_normal_llm_model, make_normal_parser

DEVICE = {"packed": (2, "load"), "split": (4, "round_robin"), "mixed": (2, "round_robin"), "single": (4, "load")}
PREFIX = {"prefix_ep2": (2, "round_robin"), "prefix_ep4": (4, "round_robin")}
TIERS = {"host_ep2": (2, "round_robin"), "disk_ep4": (4, "round_robin")}
PREFIX.update(TIERS)
HOST = ("budget_prefix_restore", "budget_prefix_growth", "budget_prefix_release", "budget_prefix_split")
RELAXED = ("top5", "top5_near_tie")
BAD = ("missing_rank", "wrong_width", "duplicate_batch", "wrong_count", "wrong_owner", "extra_owner", "stale",
       "position", "pages", "step", "late_release", "leak", "lost_sample", "foreign_sample", "duplicate_sample",
       "nonfinite", "shape", "token", "mismatch", "missing_batch", "crossed_output", "excess_range")
SCORES = struct.Struct("=16f")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def routes(log, world, row):
    """/** 重建各次已确认的归属、区间和通信宽度，空闲卡也要有回执。同时核对本卡暖命中与清空后的冷重算。 */"""
    prefix = row["case"] in PREFIX
    outputs = row["series"] + row.get("pressure", []) if prefix else row["batch"] + row["solo"]
    chunk, budget = (256, 256) if prefix else (8, 16)
    requests = {result["uuid"]: result["request"] for result in outputs}
    restored = {result["uuid"]: result["restored_tokens"] if prefix else 0 for result in outputs}
    if prefix:
        pressure = 36 * world if row["case"] in TIERS else 0
        require(len(row["series"]) == world + 2 and len(requests) == len(outputs) == world + 2 + pressure and
                list(restored.values()) == [0] * world + [128, 0] + [0] * pressure,
                "unexpected cross-rank hit or stale prefix")
    else:
        require(len(row["batch"]) == len(row["solo"]) == 2 and len(requests) == 4, "missing independent submissions")
    pair = {result["uuid"] for result in row.get("batch", [])}
    owners = row["owners"] = {}
    active, positions, rounds = {}, {}, {}
    for line in log.splitlines():
        if not line.startswith("WEAVEINFER_EP_"):
            continue
        tag, *fields = line.split()
        if tag == "WEAVEINFER_EP_OWNER":
            op, rank, key, generation, pages, slots = fields
            rank = int(rank)
            require(rank in range(world) and key in requests and generation == "1", "bad owner")
            require(int(pages) == (restored[key] // 128 if op == "bind" else 0), "wrong bound pages")
            if op == "bind":
                require(key not in owners and slots == "1", "duplicate or missing slot")
                active[key] = owners[key] = rank
                positions[key] = restored[key]
            else:
                req = requests[key]
                require(op == "release" and slots == "0" and active.get(key) == rank and
                        positions[key] == len(req["token_ids"]) + req["max_new_tokens"] - 1, "bad release")
                del active[key]
        elif tag == "WEAVEINFER_EP_BATCH":
            seq, rank, width, count = map(int, fields)
            require(seq > 0 and (not rounds or seq >= next(reversed(rounds))), "backwards sequence")
            batch = rounds.setdefault(seq, {})
            require(rank in range(world) and rank not in batch and 0 < width <= budget and count in (0, 1, 2),
                    "invalid rank or count")
            batch[rank] = dict(width=width, count=count, rows={}, tokens=0)
        else:
            require(tag == "WEAVEINFER_EP_ROW", "unrecognized expert report")
            seq, rank, key, generation, start, end, step, pages = fields
            seq, rank, start, end, step, pages = map(int, (seq, rank, start, end, step, pages))
            require(rounds and seq == next(reversed(rounds)) and rank in rounds[seq] and
                    active.get(key) == rank and generation == "1", "misrouted row")
            local = rounds[seq][rank]
            length = len(requests[key]["token_ids"])
            if prefix and start < length:
                require(end <= (start // 128 + 1) * 128, "crossed expert snapshot boundary")
            require(key not in local["rows"] and positions[key] == start and
                    (start < end <= min(length, start + chunk) if start < length else end == start + 1) and
                    step == max(0, end - length + 1) and pages == (end + 127) // 128, "wrong progress")
            local["rows"][key] = [start, end, step, pages]
            local["tokens"] += end - start
            positions[key] = end

    require(not active and owners.keys() == requests.keys(), "incomplete lifetime")
    together = []
    for seq, batch in rounds.items():
        require(len(batch) == world, "incomplete communication group")
        width = max(r["tokens"] for r in batch.values())
        require(all(r["count"] == len(r["rows"]) and r["width"] == width for r in batch.values()),
                "inconsistent shared row count")
        ids = [key for r in batch.values() for key in r["rows"]]
        require(0 < len(ids) <= 2 and sum(r["tokens"] for r in batch.values()) <= budget, "shared budget exceeded")
        if len(ids) == 2:
            require(set(ids) == pair, "unexpected overlapping requests")
            together.append(seq)
    if prefix:
        ranks = [owners[out["uuid"]] for out in outputs]
        require(len(set(ranks[:world])) == world and ranks[world:world + 2] == ranks[:2],
                "missing owner-local replay or cold restart")
        if row["case"] in TIERS:
            require(ranks[world + 2:] == ranks[:world] * 36, "pressure missed an owner")
        pattern = r"^WEAVEINFER_MOE_RELOAD (\d+) (\d+) (\d+) (\d+)$"
        loads = row["reloads"] = [list(map(int, match)) for match in re.findall(pattern, log, re.M)]
        disk = int(row["case"] == "disk_ep4")
        expected = [[1, 1, disk, disk]] if row["case"] in TIERS else []
        require(loads == expected, "incorrect KV or state reload tier")
    else:
        require(together and len({owners[key] for key in pair}) == 2, "no cross-card batching")
    row.update(rounds=rounds, joint_sequences=together)
    return owners


def audit(directory, world, log, row):
    """/** 以真实采样文件、请求和卡号互证。逐请求比较同组并发和单独运行的自由生成结果。 */"""
    owners = routes(log, world, row)
    samples, contexts = {}, {}
    for path in (directory / "samples").glob("sample_*.bin"):
        _, rank, context, generation, step = path.stem.split("_")
        data = path.read_bytes()
        require(len(data) == SAMPLE.size + SCORES.size, "truncated sample")
        key, token = SAMPLE.unpack_from(data)
        key = key.hex()
        require(key in owners and rank == f"rank{owners[key]}" and generation == "1" and int(context) > 0 and
                contexts.setdefault((rank, context), key) == key and (key, int(step)) not in samples,
                "invalid sample identity")
        samples[key, int(step)] = dict(token_id=token, logits=list(SCORES.unpack_from(data, SAMPLE.size)))

    def report(output):
        ids = output["token_ids"]
        key = output["uuid"]
        require(all((key, step) in samples for step in range(1, len(ids) + 1)), "missing step")
        steps = [samples.pop((key, step)) for step in range(1, len(ids) + 1)]
        return dict(output, steps=steps, text=" ".join(map(str, ids)))

    comparisons = row["comparisons"] = []
    if row["case"] in PREFIX:
        cold, *others = map(report, row["series"])
        comparisons.extend(compare_generation_all(actual, cold) for actual in others)
        pressure = row.get("pressure", [])
        for start in range(0, len(pressure), world):
            first, *peers = map(report, pressure[start:start + world])
            comparisons.extend(compare_generation_all(peer, first) for peer in peers)
    else:
        for batch, solo in zip(row["batch"], row["solo"], strict=True):
            comparisons.append(compare_generation_all(report(batch), report(solo)))
    require(len(contexts) == len(owners) and not samples, "extra samples or reused context")
    require(all(item["status"] == "PASS" for item in comparisons), "generation mismatch")



def probe(args, directory, row, *, peer=False):
    """/** 主机用例核对逐卡余量。设备用例经正式工厂提交，对照并发与独立输出、采样及负载。 */"""
    name = row["case"]
    if name in HOST:
        return group_probe(args, directory, row, peer=peer)
    prefix = name in PREFIX
    world, policy = PREFIX[name] if prefix else DEVICE[name]
    chunk, budget = (256, 256) if prefix else (8, 16)
    flags = (["--prefix-cache", "true", "--prefix-cache-snapshot-interval-tokens", "128"] if prefix
             else ["--prefix-cache", "false"])
    weights(directory, name)
    model = directory / "model"
    path = model / "config.json"
    data = json.loads(path.read_text())
    data["eos_token_id"] = 15
    path.write_text(json.dumps(data))
    if name in TIERS:
        from weaveinfer.hicache import available_host_bytes
        remaining = available_host_bytes() - (10 << 30)
        require(remaining >= world * (1 << 20), "insufficient host budget for EP reload")
        # 入口传的是整组预算。磁盘用例压缩每卡主机容量，要求首个完整页及快照均从磁盘回载。
        per_rank = 8192 if name == "disk_ep4" else 1 << 20
        flags.extend(["--enable-hierarchical-cache", "--hicache-host-memory-fraction",
                      str(per_rank * world / remaining)])
        if name == "disk_ep4":
            flags.extend(["--hicache-disk-dir", str(model.resolve()), "--hicache-disk-bytes", str(world << 20)])
    build = args.build.resolve()
    config = make_normal_parser("process").parse_args([
        str(model), "--tp-backend", "process", "--tp", "1", "--ep", str(world), "--attention-dp", str(world),
        "--dp-routing", policy, "--tp-output", str(directory), "--tp-binary", str(build / "weaveinfer_tp_generate"),
        "--tp-worker", str(build / "weaveinfer_tp_worker"), "--tp-timeout", "600", "--max_batch", "2",
        "--max_batched_tokens", str(budget), "--chunked_prefill_size", str(chunk), *flags])
    config.command = "serve"
    tokenizer = SimpleNamespace(decode=lambda ids, **kw: " ".join(map(str, ids)), eos_token_id=15)
    transformers = SimpleNamespace(AutoTokenizer=SimpleNamespace(from_pretrained=lambda *a, **kw: tokenizer))
    samples = directory / "samples"
    samples.mkdir()
    barrier = threading.Barrier(2, timeout=15)
    requests = [dict(token_ids=[(offset + i) % 16 for i in range(129 + offset * 16)], max_new_tokens=4,
                     eos_token_ids=[], top_k=0, top_p=1, temperature=0, seed=0) for offset in range(2)]

    def generate(request, concurrent):
        if concurrent:
            barrier.wait()
        tokens = []
        result = pool.generate(request, on_token=tokens.append)
        require(result["request"] == request and result["token_ids"] == tokens and result["trace_logits"] is False
                and result["workers"] == ready["workers"] and result["load_samples"][-1]["phase"] == "complete",
                "incorrect stream, worker or load report")
        return result

    with patch.dict(sys.modules, transformers=transformers), patch.dict(
            os.environ, WEAVEINFER_EXECUTOR_SAMPLE_TRACE_DIR=str(samples), WEAVEINFER_GENERATION_PROGRESS_TRACE="1",
            USE_TORCH="0", WEAVEINFER_PREFIX_CACHE="0", WEAVEINFER_SKIP_WARMUP="0",
            WEAVEINFER_CUDA_GRAPH="0", WEAVEINFER_QWEN35_ENABLE_MTP="0"):
        with make_normal_llm_model(config) as pool:
            ready = row["ready"] = pool.ready
            startup = ready["startup_attempts"][-1]
            require(ready["backend"] == f"qwen35_moe_process_ep{world}_eager" and ready["dp_routing"] == policy and
                    ready["attention_dp"] == ready["ep"] == world and startup["max_batch"] == 2 and
                    startup["max_batched_tokens"] == budget and ready["chunked_prefill_size"] == chunk,
                    "wrong expert topology or budget")
            pool.session.load_observer = lambda snapshot: None
            if prefix:
                require(ready.get("prefix_cache") == dict(snapshot_tokens=128, snapshot_pages=0),
                        "missing EP device prefix")
                # 同一输入依次覆盖所有归属卡，然后回到首卡。清空后下一卡也必须冷启动。
                row["series"] = [generate(requests[0], False) for _ in range(world)]
                if name in TIERS:
                    # 每轮轮转一圈。36 个不同整页超出各卡的设备保留容量。
                    pressure = row["pressure"] = []
                    for n in range(36):
                        req = dict(requests[0], token_ids=[n // 16, n % 16] + [5] * 126, max_new_tokens=1)
                        pressure.extend(generate(req, False) for _ in range(world))
                row["series"].append(generate(requests[0], False))
                row["clear"] = pool.clear_prefix_cache()
                row["series"].append(generate(requests[0], False))
            else:
                with ThreadPoolExecutor(max_workers=2) as executor:
                    jobs = [executor.submit(generate, req, True) for req in requests]
                    row["batch"] = [job.result(timeout=610) for job in jobs]
                row["solo"] = [generate(req, False) for req in requests]
            row["final_load"] = pool.session.load_state
            require(row["final_load"]["kv_cache_usage"] == 0, "incomplete KV release")
        require(pool.state == "closed" and pool.session.process_group_reaped, "group not reaped")
        row["shutdown"] = pool.session.shutdown
        return world, (pool.session.output / "native.stderr.log").read_text()


def fixture(directory, name, row):
    """/** 合成四条身份独立的记录，覆盖同编号上下文、空闲卡、收尾与设备样本损坏。 */"""
    world, _ = DEVICE.get(name, DEVICE["packed"])
    lines = []
    root = directory / "samples"
    root.mkdir()
    outputs = []
    for index in range(4):
        key = f"{index + 1}0112233445546778899aabbccddeeff"
        token = 2 + index % 2
        outputs.append(dict(uuid=key, status="PASS", finish_reason="length", token_ids=[token, token],
                            request=dict(token_ids=[token], max_new_tokens=2, temperature=0, top_k=0, top_p=1,
                                         seed=0, eos_token_ids=[])))
        for step in (1, 2):
            rank = index % world
            damaged = index == 0 and step == 1
            if damaged and name == "lost_sample":
                continue
            if damaged and name == "foreign_sample":
                rank = 1
            if damaged and name in (*RELAXED, "mismatch"):
                outputs[0]["token_ids"][0] = 3 if name == "top5" else 14
            if damaged and name == "crossed_output":
                outputs[0]["token_ids"][0] = 3
            selected = outputs[0]["token_ids"][0] if damaged and name in (*RELAXED, "mismatch") else token
            scores = [0.] * 16
            scores[selected] = 0.001 if damaged and name == "mismatch" else 1.
            if name == "mismatch" and index == 2 and step == 1:
                # 单独运行的候选集中在前五项，批次输出的第 14 号分数低于近似接受门槛。
                scores[:5] = [10.] * 5
                scores[selected] = 11.
            if damaged and name == "nonfinite":
                scores[0] = float("nan")
            if damaged and name == "token":
                selected = 4
            data = SAMPLE.pack(bytes.fromhex(key), selected) + SCORES.pack(*scores)
            context = 9 if damaged and name == "foreign_sample" else 1 + index // world
            path = root / f"sample_rank{rank}_{context}_1_{step}.bin"
            path.write_bytes(data[:-1] if damaged and name == "shape" else data)
            if damaged and name == "duplicate_sample":
                (root / f"sample_rank{rank}_9_1_{step}.bin").write_bytes(data)
    row.update(batch=outputs[:2], solo=outputs[2:])
    seq = 0
    groups = ((0,), (1,), (2,), (3,)) if name == "missing_batch" else ((0, 1), (2,), (3,))
    for group in groups:
        for i in group:
            lines.append(f"WEAVEINFER_EP_OWNER bind {i % world} {outputs[i]['uuid']} 1 0 1")
            if name == "extra_owner" and i == 0:
                lines.append(lines[-1])
        for step in (1, 2):
            seq += 1
            for rank in range(world):
                affected = seq == 1 and rank == 0
                if name == "missing_rank" and rank == world - 1 and seq == 3:
                    continue
                local = [i for i in group if i % world == rank]
                width = 2 if affected and name == "wrong_width" else 1
                count = 0 if affected and name == "wrong_count" else len(local)
                lines.append(f"WEAVEINFER_EP_BATCH {seq} {rank} {width} {count}")
                if affected and name == "duplicate_batch":
                    lines.append(lines[-1])
                for i in local:
                    values = [rank, outputs[i]["uuid"], 1, step - 1, step, step, 1]
                    if affected:
                        for mode, pos, value in (("wrong_owner", 0, 1), ("stale", 2, 2), ("position", 3, 1),
                                                 ("pages", 6, 2), ("step", 5, 0), ("excess_range", 4, 9)):
                            if name == mode:
                                values[pos] = value
                    lines.append(f"WEAVEINFER_EP_ROW {seq} " + " ".join(map(str, values)))
        for i in group:
            if name == "late_release" and i == 0:
                continue
            held = int(name == "leak" and i == 0)
            lines.append(f"WEAVEINFER_EP_OWNER release {i % world} {outputs[i]['uuid']} 1 {held} 0")
    log = "\n".join(lines)
    (directory / "native.stderr.log").write_text(log)
    try:
        audit(directory, world, log, row)
    except ValueError as exc:
        if name not in BAD or (name == "mismatch" and str(exc) != "generation mismatch"):
            raise
        row["detected"] = str(exc)
        return
    require(name in (*DEVICE, *RELAXED), "accepted incorrect evidence")
    require(row["comparisons"][0]["accepted_by"] == (name if name in RELAXED else "exact"),
            "wrong comparison level")


if __name__ == "__main__":
    raise SystemExit(run_suite("专家组并发和按卡采样", (*DEVICE, *RELAXED, *BAD), HOST, (*DEVICE, *PREFIX), fixture, audit, probe=probe,
                               model_free=True, device_backend="C++ 常驻会话 / CUDA C++ / NCCL / EP2、EP4"))

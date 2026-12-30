#!/usr/bin/env python3
"""稠密 TP2、TP4 在四槽常驻组中逐卡核对最长请求的启动保障和最终占页。"""

import json
import os
import re
import sys

from run_generation_rounds import Qwen3ProcessSession, qwen35_backend, require
from run_qwen35_batch import run_suite
from run_qwen35_prefix import probe, request
from run_qwen35_tp_eviction import forward_pages

# 每卡上限只收紧正式预算。Eager 保留本卡容量，捕获图的组按共同页数重建。
DEVICE = {f"tp{w}_{mode}": (w, mode) for w in (2, 4)
          for mode in ("first", "last", "graph_exact", "graph_pad", "graph_no_pad")}
FAULTS = {
    "missing": "pool inventory", "duplicate": "pool identity", "foreign": "pool identity",
    "linear": "pool identity", "broken": "pool format", "short_key": "pool geometry",
    "short_value": "pool geometry", "multiplied": "pool geometry", "wrong_width": "pool geometry",
    "wrong_common": "replica capacity", "paid_twice": "rank capacity", "swapped": "rank capacity",
    "lost_slot": "slots", "bad_padding": "padding capability", "no_replay": "graph replay",
    "wrong_reserved": "graph reservation", "bad_input": "decode input", "alias": "invalid KV mapping",
    "wrong_request": "forward identity", "lost_tail": "missing forward", "extra": "unexpected index",
    "wrong_origin": "forward position", "wrong_layer": "wrong layer", "partial": "pool geometry",
    "reserved_write": "physical range", "lost_output": "generation", "missing_worker": "worker identity",
}
FIXTURES = (*DEVICE, *FAULTS)
POOL = re.compile(r"QWEN35_KV_POOL rank=(\d+) layer=(\d+) part=([KV]) required=(\d+) available=(\d+) bytes=(\d+)")


def limits(world, mode):
    """/** 返回各卡测试上限、建池页数和每池固定不可用的页数。 */"""
    target = 0 if mode == "first" else world - 1
    smallest = 17 if mode in ("graph_pad", "graph_no_pad") else 16
    caps = [smallest if rank == target else 18 + rank for rank in range(world)]
    return caps, [smallest] * world if mode.startswith("graph") else caps, int(mode == "graph_pad")


def audit(directory, text, world, mode, row):
    """/**
     * 对照模型配置、建池日志、加载回执和逐步前向索引。不同卡的物理页号可以不同。
     * @param directory 只包含本次常驻组的会话日志和逐卡索引。
     * @param text 稠密模型文本配置，按全注意力的本卡 KV 头数计算 FP16 页字节数。
     * @param world 同一组的 Worker 数。
     * @param mode 控制最窄卡的位置以及是否允许图补齐。
     * @param row 保存原始应答、逐池几何与每卡实际使用的物理页号。
     */"""
    _, physical, fixed = limits(world, mode)
    graph = mode.startswith("graph")
    ready, result = row["ready"], row["result"]
    require([w["rank"] for w in ready["workers"]] == list(range(world)) and
            [w["device"] for w in ready["workers"]] == list(range(world)), "worker identity")
    require(ready["startup_attempts"][-1]["max_batch"] == 4, "slots")
    usable = [p - fixed for p in physical]
    require(ready["kv_capacity"] == dict(max_available_pages=min(usable), page_tokens=128), "replica capacity")
    require(ready["load"]["workers"] == [dict(rank=r, total_pages=p, free_pages=p) for r, p in enumerate(usable)],
            "rank capacity")
    features = ready["model_features"]
    require(len(features["ranks"]) == world and
            all(("decode_graph_pad_4" in f) == bool(fixed) for f in [features["common"], *features["ranks"]]),
            "padding capability")
    ids = result["token_ids"]
    require(result["status"] == "PASS" and result["finish_reason"] == "length" and
            result["restored_tokens"] == 0 and len(ids) == 2 and
            all(type(i) is int and 0 <= i < text["vocab_size"] for i in ids), "generation")

    types = text.get("layer_types")
    layers = "".join("F" if (types[i] == "full_attention" if types else
                             (i + 1) % text["full_attention_interval"] == 0) else "L"
                     for i in range(text["num_hidden_layers"]))
    wanted = {(r, i, kind) for r in range(world) for i, t in enumerate(layers) if t == "F" for kind in "KV"}
    records = row["pools"] = []
    lines = (directory / "session" / "native.stderr.log").read_text().splitlines()
    for line in lines:
        if "QWEN35_KV_POOL" not in line:
            continue
        match = POOL.fullmatch(line)
        require(match, "pool format")
        rank, layer = int(match[1]), int(match[2])
        key = rank, layer, match[3]
        require(key in wanted, "pool identity")
        wanted.remove(key)
        minimum, count, size = map(int, match.groups()[3:])
        records.append([*key, minimum, count, size])
        heads, extra = divmod(text["num_key_value_heads"], world)
        local = max(1, heads + int(rank < extra))
        require(minimum == 16 and physical[rank] == count and count - fixed >= minimum and
                size == count * 128 * local * text["head_dim"] * 2, "pool geometry")
    require(records and not wanted, "pool inventory")

    row["pages"] = []
    for rank, capacity in enumerate(usable):
        if graph:
            page = capacity if fixed else -1
            require(lines.count(f"QWEN35_FOUR_GRAPH ready gpu={rank} pages={capacity} padding_page={page}") == 1,
                    "graph reservation")
            require(lines.count(f"QWEN35_GRAPH unloaded gpu={rank} rows=1 replays=1") == 1, "graph replay")
        folder = directory / "trace" / f"rank_{rank}"
        used = set()
        pages = forward_pages(folder, layers, used, 1, result, 2047, 0, ())
        require(used == {p.name for p in folder.glob("index_*")}, "unexpected index")
        require(len(pages) == 16 and max(pages) < capacity, "physical range")
        row["pages"].append(pages)


def device(directory, args, row):
    """/** 一次常驻组加载后只生成一条请求，逐卡核实第 2048 个前向位置确实消费首个输出。 */"""
    world, mode = DEVICE[row["case"]]
    caps, _, _ = limits(world, mode)
    build, model = args.build.resolve(), args.model.resolve()
    config = json.loads((model / "config.json").read_text())
    trace = directory / "trace"
    trace.mkdir()
    graph = mode.startswith("graph")
    env = {k: v for k, v in os.environ.items()
           if not k.startswith("WEAVEINFER_TEST_") and not k.startswith("WEAVEINFER_QWEN35_TEST_")
           and not (k.startswith("WEAVEINFER_") and k.endswith("_TRACE_DIR"))}
    env.update(WEAVEINFER_QWEN35_INDEX_TRACE_DIR=str(trace.resolve()), WEAVEINFER_SKIP_WARMUP="0",
               WEAVEINFER_QWEN35_TEST_KV_PAGES=",".join(map(str, caps)), WEAVEINFER_QWEN35_ENABLE_MTP="0",
               WEAVEINFER_PREFIX_CACHE="0", WEAVEINFER_CUDA_GRAPH="0")
    devices = list(range(world))
    # 提前提交窗口的尾批走 Eager。图专项保留试排，等首个 Token 确认后提交唯一的 Decode。
    env.pop("WEAVEINFER_BENCH_CONTINUATION", None)
    if graph:
        env["WEAVEINFER_BENCH_CONTINUATION"] = "prepare"
    session = Qwen3ProcessSession(build / "weaveinfer_tp_generate", build / "weaveinfer_tp_worker", model,
                                  ",".join(map(str, devices)), directory / "session", environment=env, online=True,
                                  max_batch=4, max_context_length=16 * 128, max_batched_tokens=512,
                                  chunked_prefill_size=512, prefix_cache=True,
                                  cuda_graph=graph, cuda_graph_padding=mode != "graph_no_pad")
    row["page_limits"] = caps
    job = row["request"] = request(list(range(100, 2147)), 2)
    with session:
        ready = row["ready"] = session.ready
        require(ready["backend"] == qwen35_backend(devices, cuda_graph=graph) and
                ready["execution"] == ("decode_cuda_graph" if graph else "eager"), "execution path")
        require(ready.get("continuation_mode") == ("prepare" if graph else None), "continuation policy")
        tokens = []
        result = row["result"] = session.generate(job, on_token=tokens.append)
        require(result["request"] == job and result["token_ids"] == tokens and
                result["workers"] == ready["workers"] and result["backend"] == ready["backend"], "stream")
    require(session.process_group_reaped and session.shutdown["shutdown_complete"], "shutdown")
    audit(directory, config.get("text_config", config), world, mode, row)


def fixture(directory, name, row):
    """/** 独立构造各卡的加载与前向证据，逐项损坏扇出卡的物理页、专用页或最终输入。 */"""
    world, mode = DEVICE.get(name, (4, "last" if name == "swapped" else "graph_pad"))
    _, counts, fixed = limits(world, mode)
    target = world - 1
    text = dict(num_hidden_layers=3, layer_types=["full_attention", "linear_attention", "full_attention"],
                head_dim=64, num_key_value_heads=2, vocab_size=8192)
    common = ["decode_graph_pad_4"] if fixed else []
    ready = row["ready"] = dict(workers=[dict(rank=r, device=r) for r in range(world)],
                                startup_attempts=[dict(max_batch=4)], model_features=dict(
                                    common=common, ranks=[common.copy() for _ in range(world)]),
                                load=dict(workers=[]),
                                kv_capacity=dict(max_available_pages=min(counts) - fixed, page_tokens=128))
    result = row["result"] = dict(uuid="a" * 32, token_ids=[123, 124], status="PASS",
                                  finish_reason="length", restored_tokens=0)
    lines = []
    for rank, count in enumerate(counts):
        n = count - fixed
        ready["load"]["workers"].append(dict(rank=rank, total_pages=n, free_pages=n))
        for layer in (0, 2):
            for part in "KV":
                if rank == target and layer == 2 and name == "missing" and part == "V":
                    continue
                line = f"QWEN35_KV_POOL rank={rank} layer={layer} part={part} required=16 available={count} bytes={count * 16384}"
                if rank == target and layer == 2:
                    if (name == "short_key" and part == "K") or (name == "short_value" and part == "V"):
                        line = line.replace(f"available={count}", "available=15")
                    if name == "partial" and part == "K":
                        line = line.replace(f"bytes={count * 16384}", f"bytes={count * 16384 - 1}")
                    if part == "V":
                        if name == "duplicate":
                            lines.append(line)
                        elif name == "foreign":
                            line = line.replace(f"rank={target}", f"rank={world}")
                        elif name == "linear":
                            line = line.replace("layer=2", "layer=1")
                        elif name == "broken":
                            line = line.split(" bytes")[0]
                        elif name == "multiplied":
                            line = line.replace("required=16", "required=64")
                        elif name == "wrong_width":
                            line = line.replace("bytes=", "bytes=1")
                lines.append(line)
        if mode.startswith("graph"):
            reserved = n if fixed and (rank != target or name != "wrong_reserved") else -1
            lines.append(f"QWEN35_FOUR_GRAPH ready gpu={rank} pages={n} padding_page={reserved}")
            if rank != target or name != "no_replay":
                lines.append(f"QWEN35_GRAPH unloaded gpu={rank} rows=1 replays=1")

        folder = directory / "trace" / f"rank_{rank}"
        folder.mkdir(parents=True)
        slots = list(range(16))
        if rank % 2:
            slots.reverse()
        if rank == target and name == "alias":
            slots[-1] = slots[0]
        if rank == target and name == "reserved_write":
            slots[-1] = 16
        for start, end in ((0, 512), (512, 1024), (1024, 1536), (1536, 2047), (2047, 2048)):
            last = start == 2047 and rank == target
            if last and name == "lost_tail":
                continue
            token = 124 if last and name == "bad_input" else (123 if start == 2047 else 0)
            key = "b" * 32 if last and name == "wrong_request" else result["uuid"]
            pages = " ".join(map(str, slots[:(end + 127) // 128] * 2))
            origin = start - 1 if last and name == "wrong_origin" else start
            layer = 3 if last and name == "wrong_layer" else 2
            (folder / f"index_1_{start}.txt").write_text(
                f"{key} 1 1 0 {origin} {end - start} {token}\n0 F {pages}\n1 L 2 3\n{layer} F {pages}\n")
    (directory / "session").mkdir()
    (directory / "session" / "native.stderr.log").write_text("\n".join(reversed(lines)) + "\n")
    if name == "wrong_common":
        ready["kv_capacity"]["max_available_pages"] += 1
    elif name == "paid_twice":
        ready["load"]["workers"][-1]["total_pages"] -= 1
    elif name == "swapped":
        ready["load"]["workers"].reverse()
    elif name == "lost_slot":
        ready["startup_attempts"][0]["max_batch"] = 1
    elif name == "bad_padding":
        ready["model_features"]["ranks"][-1] = []
    elif name == "lost_output":
        result["token_ids"].pop()
    elif name == "missing_worker":
        ready["workers"].pop()
    elif name == "extra":
        (folder / "index_2_0.txt").touch()

    try:
        audit(directory, text, world, mode, row)
    except (ValueError, AssertionError) as error:
        require(name in FAULTS and FAULTS[name] in str(error), str(error))
        row["detected"] = str(error)
        return
    require(name not in FAULTS, "accepted invalid evidence")


if __name__ == "__main__":
    sys.exit(run_suite("多卡逐池启动容量与最长请求", FIXTURES, (), DEVICE, fixture, device,
                       probe=probe, device_backend="process/TP2,TP4"))

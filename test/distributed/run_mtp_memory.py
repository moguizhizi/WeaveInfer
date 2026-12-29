#!/usr/bin/env python3
"""单卡验证候选数变化时逐次核对逻辑占用、物理快照和真实回放。"""

import json
import os

from run_cache_release import RELEASE, check_release
from run_forward_completion import probe as host_probe
from run_process_tp import run_case
from run_qwen35_batch import run_suite
from run_qwen35_memory import audit_snapshots, storage_layout

HOST = ("ws_storage", "ws_invalid_storage")
DEVICE = ("mtp_memory_eager", "mtp_memory_graph")
FIXTURES = {"eager": "", "graph": "", "missing": "snapshot fields", "truncated": "snapshot fields",
            "wrong_k": "candidate count", "not_retained": "position", "stale": "position",
            "idle_lost": "linear storage", "lost_growth": "linear storage", "overcount": "linear storage",
            "short_freed": "linear storage", "shared_twice": "linear storage", "bad_start": "linear storage",
            "leak": "logical usage", "small_pool": "pool capacity", "low_budget": "managed allocation",
            "overflow": "storage exceeds device", "missing_slot": "verification slot",
            "wrong_slot": "verification slot", "stale_use": "verification slot", "no_graph": "graph path",
            "unexpected_graph": "graph path", "bad_replay": "graph path", "missing_unload": "graph path",
            "missing_release": "release events", "extra_release": "release events",
            "wrong_device": "release rank", "missing_graph_slot": "accounting",
            "stale_snapshot": "inventory", "linear_direct": "accounting"}


def audit(samples, logs, layout, graph, layers, row):
    """/**
     * 将候选数、实际保留位置和内存读数对应到同一轮，核对已归还的槽仍计入物理占用。
     * @param samples 单卡执行器加载后至请求结束的六次查询。
     * @param logs 正式进程的逐次验证和卸载日志。
     * @param layout 模型配置导出的单页与两类线性状态字节数。
     * @param graph 开启时两槽预分配，只有四候选的单行验证匹配图。
     * @param layers 全注意力和线性注意力层数，分别用于核对池数和快照数。
     * @param row 保存原始读数和执行路径。
     */"""
    row.update(readings=samples, graph=graph, layout_bytes=layout)
    if len(samples) != 6 or any(len(s) != 11 for s in samples):
        raise ValueError("snapshot fields")
    if [s[0] for s in samples] != [0, 0, 1, 4, 2, 0]:
        raise ValueError("candidate count")
    positions = [s[1] for s in samples]
    if positions[:2] != [0, 2] or positions[-1] or any(
            not 1 <= positions[i] - positions[i - 1] <= samples[i][0] + 1 for i in range(2, 5)):
        raise ValueError("retained position")

    # 两个逻辑槽，Graph 各留四份快照，Eager 保留实际最大宽度。两者还保留一份已用的请求状态。
    points = [(0, 0, 8 if graph else 0), (1, 1, 9 if graph else 1)]
    points += [(1, 1, 9 if graph else width + 1) for width in (1, 4, 4)]
    points.append((0, 0, 9 if graph else 5))
    audit_snapshots([s[2:] for s in samples], layout, points, row, minimum_managed=12)

    slots = row["slots"] = [list(map(int, line.split()[1:])) for line in logs
                           if line.startswith("QWEN35_VERIFY_SLOT ")]
    if len(slots) != 3 or len(slots[0]) != 7 or not slots[0][1] or any(
            slot != [0, slots[0][1], 1, positions[i + 1], 0, i + 1, samples[i + 2][0]]
            for i, slot in enumerate(slots)):
        raise ValueError("verification slot")
    events = row["events"] = [line for line in logs if line.startswith("QWEN35_VERIFY_GRAPH ")]
    expected = ["QWEN35_VERIFY_GRAPH ready rank=0 width=5 replays=0",
                "QWEN35_VERIFY_GRAPH eager rank=0 start=2 width=2",
                f"QWEN35_VERIFY_GRAPH replay rank=0 start={positions[2]} width=5",
                f"QWEN35_VERIFY_GRAPH eager rank=0 start={positions[3]} width=3",
                "QWEN35_VERIFY_GRAPH unloaded rank=0 width=5 replays=1"]
    if events != (expected if graph else []):
        raise ValueError("graph path")

    releases = row["release_events"] = [line for line in logs if "QWEN35_CACHE_RELEASE" in line]
    if len(releases) != 1 or not (match := RELEASE.fullmatch(releases[0])):
        raise ValueError("release events")
    rank, *components = map(int, match.groups())
    if rank:
        raise ValueError("release rank")
    full, linear = layers
    count = 2 * (full + linear * points[-1][2])
    row["release"] = check_release(components, samples[-1][-3:], count)


def fixture(directory, name, row):
    """/** 使用固定小布局验证报告判读。模拟数据不代表执行器已运行。 */"""
    graph = name in ("graph", "shared_twice", "bad_start", "no_graph", "bad_replay", "missing_unload",
                     "missing_graph_slot")
    states = [8, 9, 9, 9, 9, 9] if graph else [0, 1, 2, 5, 5, 5]
    samples = [[k, pos, int(pos > 0), int(pos > 0), 65536, 24576, 32, 4096, 16384, n * 128, n * 256]
               for (k, pos), n in zip([(0, 0), (0, 2), (1, 3), (4, 6), (2, 7), (0, 0)], states)]
    errors = {"wrong_k": (3, 0, 3), "not_retained": (4, 1, 10), "stale": (2, 1, 2),
              "idle_lost": (5, 9, 0), "lost_growth": (3, 10, 512), "overcount": (2, 9, 640),
              "short_freed": (4, 10, 768), "shared_twice": (0, 9, 2048), "bad_start": (0, 10, 0),
              "leak": (5, 2, 1), "small_pool": (0, 8, 15360), "low_budget": (0, 6, 8),
              "overflow": (1, 10, 65536)}
    if name in errors:
        i, j, value = errors[name]
        samples[i][j] = value
    if name == "missing":
        samples.pop()
    if name == "truncated":
        samples[0].pop()

    slots = ["QWEN35_VERIFY_SLOT 0 1 1 2 0 1 1", "QWEN35_VERIFY_SLOT 0 1 1 3 0 2 4",
             "QWEN35_VERIFY_SLOT 0 1 1 6 0 3 2"]
    if name == "missing_slot":
        slots.pop()
    if name == "stale_use":
        slots[-1] = slots[-1].replace("6 0 3", "6 0 2")
    if name == "wrong_slot":
        slots[1] = slots[1].replace("3 0 2", "3 1 2")
    if (graph and name != "no_graph") or name == "unexpected_graph":
        slots += ["QWEN35_VERIFY_GRAPH ready rank=0 width=5 replays=0",
                  "QWEN35_VERIFY_GRAPH eager rank=0 start=2 width=2",
                  "QWEN35_VERIFY_GRAPH replay rank=0 start=3 width=5",
                  "QWEN35_VERIFY_GRAPH eager rank=0 start=6 width=3",
                  "QWEN35_VERIFY_GRAPH unloaded rank=0 width=5 replays=1"]
        if name == "bad_replay":
            slots[5] = slots[5].replace("replay", "eager")
        if name == "missing_unload":
            slots.pop()
    n = states[-1]
    release = (f"QWEN35_CACHE_RELEASE rank=0 kv=16384 conv={n*128} recurrent={n*256} "
               f"direct=16384 pooled={n*384} allocations={2*(1+n)}")
    if name == "wrong_device":
        release = release.replace("rank=0", "rank=1")
    elif name == "missing_graph_slot":
        release = release.replace("allocations=20", "allocations=12")
    elif name == "stale_snapshot":
        release = release.replace("conv=640", "conv=512")
    elif name == "linear_direct":
        release = release.replace("direct=16384 pooled=1920", "direct=18304 pooled=0")
    if name != "missing_release":
        slots.extend([release] * (2 if name == "extra_release" else 1))
    (directory / "evidence.json").write_text(json.dumps([samples, slots]))
    try:
        audit(samples, slots, [1024, 128, 256], graph, (1, 1), row)
    except ValueError as exc:
        if not FIXTURES[name] or FIXTURES[name] not in str(exc):
            raise
        row["rejected"] = str(exc)
    else:
        if FIXTURES[name]:
            raise ValueError("missed invalid memory evidence")


def probe(args, directory, row, *, peer=False):
    """/** 主机检查租约遍历，设备通过已有的进程组检查器执行变长预测。 */"""
    name = row["case"]
    if name in HOST:
        return host_probe(args, directory, row)
    build = args.build.resolve()
    model = args.model.resolve()
    command = [str(build / "weaveinfer_qwen35_index_check"), "--mtp-memory", name,
               str(build / "weaveinfer_tp_worker"), str(model), str(directory / "memory.txt")]
    env = {key: value for key, value in os.environ.items() if key != "WEAVEINFER_TP" and
           not key.startswith("WEAVEINFER_QWEN35_")}
    env.update(WEAVEINFER_SKIP_WARMUP="0", WEAVEINFER_PREFIX_CACHE="0",
               WEAVEINFER_CUDA_GRAPH="0", WEAVEINFER_QWEN35_MTP_TRACE="1")
    result = row["native"] = run_case(name, command, directory, 900, parse_json=False, environment=env)
    if result["status"] != "PASS" or f"QWEN35_MEMORY_PASS {name}" not in (
            directory / f"{name}.stdout.log").read_text().splitlines():
        raise RuntimeError(result.get("reason", "missing memory verdict"))
    config = json.loads((model / "config.json").read_text())
    config = config.get("text_config", config)
    total = config["num_hidden_layers"]
    kinds = config.get("layer_types")
    full = kinds.count("full_attention") if kinds else total // config["full_attention_interval"]
    return storage_layout(config), (full, total - full)


def device(directory, layout, layers, row):
    """/** 只接受正式运行产生的物理读数、实际槽位、验证路径及卸载记录。 */"""
    samples = [list(map(int, line.split())) for line in (directory / "memory.txt").read_text().splitlines()]
    logs = (directory / f"{row['case']}.stderr.log").read_text().splitlines()
    audit(samples, logs, layout, row["case"] == "mtp_memory_graph", layers, row)


if __name__ == "__main__":
    raise SystemExit(run_suite("MTP 验证槽与快照物理存储", FIXTURES, HOST, DEVICE, fixture, device, probe=probe))

#!/usr/bin/env python3
"""按设备归并稠密 TP 启动记录，与混合批次运行时的真实显存查询逐卡核对。"""

import json
import re

from run_process_tp import run_case
from run_qwen35_batch import run_suite
from run_qwen35_group import fixture as group_fixture, verify as verify_group
from run_qwen35_memory import peak_balance, sampling_bytes, storage_layout

HOST = tuple("reserve_" + key for key in ("first", "overflow", "overplan", "between", "device",
                                         "cards", "incomplete", "after", "exact"))
DEVICE = {"tp2_worker_budget": 2, "tp4_worker_budget": 4}
FIXTURES = {
    "tp2": "", "tp4": "", "missing": "missing", "duplicate": "duplicate", "rank": "rank",
    "unknown": "device", "low": "reserved", "device_total": "total", "slots": "state",
    "extra_sampler": "workspace", "result": "workspace", "scratch": "workspace",
    "logits": "workspace", "missing_sampler": "workspace", "managed": "managed", "balance": "balance",
    "late": "snapshot", "pool": "pool", "slot_count": "snapshot", "head": "state", "swapped": "snapshot",
    "reserve": "reserved", "corrupt": "fields", "rank_order": "snapshot", "limit": "peak capacity",
    "extra_peak": "peak sequence", "shape": "logits", "busy": "allocations", "underflow": "reserved",
    "foreign_peak": "peak device", "malformed_plan": "peak device", "cross_window": "peak sequence",
    "no_scratch": "reserved", "lost_states": "reserved",
}
MEMORY = ("gpu total before after engine weights kv conv recurrent managed remaining slots "
          "conv_slot recurrent_slot conv_temp recurrent_temp reserved")
READY = "rank gpu free result sampling logits scratch reserved"


def layout(config, rank, world):
    """/** 独立按头组和本卡词表切分，线性 V 保留与 K 的整数组关系。 */"""
    def split(n):
        return n // world + int(rank < n % world)

    keys = config["linear_num_key_heads"]
    values = config["linear_num_value_heads"]
    if keys < world or values % keys:
        raise ValueError("unsupported head layout")
    local = dict(config, num_key_value_heads=max(1, split(config["num_key_value_heads"])),
                 linear_num_key_heads=split(keys), linear_num_value_heads=split(keys) * (values // keys))
    return storage_layout(local), split(config["vocab_size"])


def records(lines, prefix, fields, devices):
    """/** 只接受每张目标设备各一条完整记录，禁止用全组总量替代缺失设备。 */"""
    table = {}
    for line in lines:
        if not line.startswith(prefix + " "):
            continue
        columns = line.split()[1:]
        if (any(not re.fullmatch(r"[a-z_]+=[0-9]+", c) for c in columns) or
                [c.partition("=")[0] for c in columns] != fields.split()):
            raise ValueError(f"{prefix} fields")
        data = {k: int(v) for k, v in (c.split("=") for c in columns)}
        gpu = data["gpu"]
        if gpu not in devices or max(data.values()) >= 2**64:
            raise ValueError(f"{prefix} device")
        if gpu in table:
            raise ValueError(f"{prefix} duplicate")
        table[gpu] = data
    if set(table) != set(devices):
        raise ValueError(f"{prefix} missing")
    return table


def audit(lines, config, devices, evidence, row):
    """/**
     * 将每卡预热上限、发布余额、两行实际执行和状态槽占用联系起来，不依赖卡间日志顺序。
     * @param lines Worker 共享的进程组标准错误日志。
     * @param config 本次模型文本配置。
     * @param devices 按 Rank 排列的可见设备号。
     * @param evidence 正式进程组检查器输出。
     * @param row 保存每卡分项读数和复算结果。
     */"""
    verify_group(evidence, devices)
    world, vocab = len(devices), config["vocab_size"]
    if evidence["vocab"] != vocab or len(evidence["worker_budgets"]) != world:
        raise ValueError("wrong snapshot layout")
    memory = records(lines, "WORKER_MEMORY", MEMORY, devices)
    ready = records(lines, "WORKER_MANAGED_READY", READY, devices)
    logits = records(lines, "WORKER_LOGITS_MEMORY", "gpu local bytes", devices)
    samplers = [s for s in lines if s.startswith("WORKER_SAMPLING_MEMORY ")]
    idle = f"WORKER_SAMPLING_MEMORY vocab={vocab} stride=0 temporary=0 bytes=0"
    if len(samplers) != world or samplers.count(idle) != world - 1:
        raise ValueError("sampling workspace")
    sorting = sampling_bytes([s for s in samplers if s != idle], vocab)
    width = (vocab + world - 1) // world
    gather = 4 * (width * world + (vocab if vocab % world else 0))
    peaks = {gpu: [] for gpu in devices}
    for line in lines:
        if not line.startswith(("WORKER_WARMUP_MEMORY ", "WORKER_KV_BUDGET ", "WORKER_MEMORY ")):
            continue
        match = re.match(r"^\S+ gpu=(\d+) ", line)
        if not match or int(match[1]) not in peaks:
            raise ValueError("unexpected peak device")
        peaks[int(match[1])].append(line)
    workers = row["workers"] = []
    for rank, gpu in enumerate(devices):
        m, r = memory[gpu], ready[gpu]
        part = dict(startup=m, ready=r, logits=logits[gpu])
        workers.append(part)
        if r["rank"] != rank:
            raise ValueError("wrong worker rank")
        if not m["total"] or max(m["before"], m["after"], r["free"]) > m["total"] or m["engine"] != m["total"] * 9 // 10:
            raise ValueError("device total")
        local, columns = layout(config, rank, world)
        page, conv, state = local
        if logits[gpu]["local"] != columns or logits[gpu]["bytes"] != gather:
            raise ValueError("wrong logits layout")
        if (r["result"], r["sampling"], r["logits"], r["scratch"]) != (8, 0 if rank else sorting, gather, 8 * columns):
            raise ValueError("wrong workspace")
        if (m["slots"], m["conv_slot"], m["recurrent_slot"], m["conv_temp"], m["recurrent_temp"]) != (2, conv, state, 0, 0):
            raise ValueError("state layout")
        if m["kv"] != page * evidence["capacity"][rank]:
            raise ValueError("wrong KV pool")
        if m["managed"] != 8 + gather + r["sampling"]:
            raise ValueError("wrong managed amount")
        reserve = max(0, 2 * conv - m["conv"]) + max(0, 2 * state - m["recurrent"])
        if (r["reserved"] != reserve or m["reserved"] != reserve or r["free"] < reserve + r["scratch"] or
                m["after"] < reserve + r["scratch"] + m["managed"]):
            raise ValueError("insufficient reserved memory")

        # 双槽进程组检查器加载旧协议固定的 2048 Token 上下文。
        margin = peak_balance(peaks[gpu], m, local, part, r["scratch"], initial_pages=2048 // 128)
        known = sum(m[k] for k in ("weights", "kv", "conv", "recurrent"))
        charged = max(known, m["before"] - m["after"])
        available = m["engine"] - charged - reserve - m["managed"] - r["scratch"]
        if (not m["weights"] or m["remaining"] != min(margin, available) or
                known + reserve + m["managed"] + r["scratch"] > m["before"]):
            raise ValueError("wrong per-device balance")
        snapshot = evidence["worker_budgets"][rank]
        expected = [rank, *map(str, (m["total"], m["managed"], m["remaining"], m["kv"], 2 * conv, 2 * state))]
        if snapshot != expected or type(snapshot[0]) is not int:
            raise ValueError("mixed-batch snapshot mismatch")


def synthetic(world):
    """/** 模拟反序卡号、非均分的头和词表、不同总量和缓存上限。只生成判读输入。 */"""
    devices = list(reversed(range(world)))
    evidence = group_fixture(devices, "")
    config = dict(vocab_size=5001, num_hidden_layers=2, full_attention_interval=2, head_dim=2,
                  num_key_value_heads=2, linear_num_key_heads=5, linear_num_value_heads=10,
                  linear_key_head_dim=2, linear_value_head_dim=2, linear_conv_kernel_dim=4)
    evidence.update(vocab=5001, worker_budgets=[])
    lines = []
    for rank, gpu in enumerate(devices):
        total, weights = 1000000 + gpu * 100000, 20000
        page = 1024
        keys = (3, 2)[rank] if world == 2 else (2, 1, 1, 1)[rank]
        conv, state = keys * 64, keys * 16
        columns = 5001 // world + int(rank == 0)
        logits = 40012 if world == 2 else 40020
        sampling = 80512 if rank == 0 else 0
        scratch, managed = columns * 8, 8 + sampling + logits
        reserve, kv = 2 * (conv + state), (16 + rank) * page
        before, engine = total - 1000, total * 9 // 10
        after = before - weights - kv
        low = before - weights - 16384 - conv - state - 1000
        cap = engine - weights - 1000 - managed - scratch - reserve
        left = cap - kv
        evidence["worker_budgets"].append([rank, *map(str, (total, managed, left, kv, 2 * conv, 2 * state))])
        lines.extend([
            f"WORKER_SAMPLING_MEMORY vocab=5001 stride={0 if rank else 40192} temporary={0 if rank else 128} bytes={sampling}",
            f"WORKER_LOGITS_MEMORY gpu={gpu} local={columns} bytes={logits}",
            f"WORKER_WARMUP_MEMORY gpu={gpu} samples=4 total={total} min_free={low} base_kv=16384 "
            f"active_state={conv+state} states={reserve} kv_limit={cap}",
            f"WORKER_KV_BUDGET gpu={gpu} current=16 page_bytes=1024 available={kv} target={16+rank}",
        ])
        if rank:
            lines.append(f"WORKER_KV_BUDGET gpu={gpu} current={16+rank} page_bytes=1024 available={kv} target={16+rank}")
        lines.extend([
            f"WORKER_MANAGED_READY rank={rank} gpu={gpu} free={after-managed} result=8 sampling={sampling} "
            f"logits={logits} scratch={scratch} reserved={reserve}",
            f"WORKER_MEMORY gpu={gpu} total={total} before={before} after={after} engine={engine} weights={weights} "
            f"kv={kv} conv=0 recurrent=0 managed={managed} remaining={left} slots=2 conv_slot={conv} "
            f"recurrent_slot={state} conv_temp=0 recurrent_temp=0 reserved={reserve}",
        ])
    return lines, config, devices, evidence


def fixture(directory, name, row):
    """/** 每次仅改变一项启动记录或运行中读数，判读失败必须命中预期原因。 */"""
    lines, config, devices, data = synthetic(2 if name == "tp2" else 4)
    changed = {
        "rank": ("WORKER_MANAGED_READY", "rank", 1), "unknown": ("WORKER_MEMORY", "gpu", 4),
        "low": ("WORKER_MANAGED_READY", "free", 1), "device_total": ("WORKER_MEMORY", "engine", 0),
        "slots": ("WORKER_MEMORY", "slots", 3), "result": ("WORKER_MANAGED_READY", "result", 4),
        "scratch": ("WORKER_MANAGED_READY", "scratch", 0), "logits": ("WORKER_MANAGED_READY", "logits", 4),
        "managed": ("WORKER_MEMORY", "managed", 1), "balance": ("WORKER_MEMORY", "remaining", 0),
        "pool": ("WORKER_MEMORY", "kv", 1), "reserve": ("WORKER_MEMORY", "reserved", 0),
        "corrupt": ("WORKER_MEMORY", "before", "-1"), "limit": ("WORKER_WARMUP_MEMORY", "kv_limit", 0),
        "shape": ("WORKER_LOGITS_MEMORY", "local", 0), "underflow": ("WORKER_MEMORY", "after", 0),
        "head": ("WORKER_MEMORY", "conv_slot", 1),
        "no_scratch": ("WORKER_MANAGED_READY", "free", 320),
        "lost_states": ("WORKER_MANAGED_READY", "free", 10008),
        "malformed_plan": ("WORKER_KV_BUDGET", "gpu", "x"),
    }
    amounts = data["worker_budgets"]
    if name in changed:
        tag, field, value = changed[name]
        i = next(i for i, s in enumerate(lines) if s.startswith(tag + " "))
        lines[i] = re.sub(fr"\b{field}=\d+", f"{field}={value}", lines[i])
    elif name == "missing":
        lines.pop()
    elif name == "duplicate":
        lines.append(lines[-1])
    elif name == "extra_sampler":
        lines.append(lines[0])
    elif name == "missing_sampler":
        lines.pop(0)
    elif name == "late":
        amounts[1][3] = "0"
    elif name == "slot_count":
        amounts[0][-1] = "0"
    elif name == "swapped":
        amounts[0][1:], amounts[-1][1:] = amounts[-1][1:], amounts[0][1:]
    elif name == "rank_order":
        amounts.reverse()
    elif name == "extra_peak":
        lines.append(lines[2])
    elif name == "foreign_peak":
        lines.append(lines[2].replace("gpu=3", "gpu=4"))
    elif name == "cross_window":
        lines[2], lines[3] = lines[3], lines[2]
    elif name == "busy":
        data["states"][0][-1] = 1
    row.update(lines=lines, evidence=data)
    try:
        audit(lines, config, devices, data, row)
    except ValueError as error:
        if not FIXTURES[name] or FIXTURES[name] not in str(error):
            raise
        row["reason_checked"] = str(error)
        return
    if FIXTURES[name]:
        raise ValueError("invalid evidence accepted")


def probe(args, directory, row, *, peer=False):
    """/** 用既有主机检查器直接验证管理器，实机复用双请求进程组和现有逐卡查询。 */"""
    name, build = row["case"], args.build.resolve()
    if name in HOST:
        cmd = [str(build / "weaveinfer_qwen35_index_check"), "--memory-protocol", name]
        result = row["native"] = run_case(name, cmd, directory, 30, parse_json=False)
        evidence = (directory / f"{name}.stdout.log").read_text().splitlines()
        if result["status"] != "PASS" or f"QWEN35_MEMORY_PASS {name}" not in evidence:
            raise ValueError(f"{name}: missing host verdict")
        return

    model = args.model.resolve()
    config = json.loads((model / "config.json").read_text())
    devices = list(reversed(range(DEVICE[name])))
    command = [str(build / "weaveinfer_qwen35_group_check"), str(build / "weaveinfer_tp_worker"),
               str(model), *map(str, devices)]
    data = row["native"] = run_case(name, command, directory, 900)
    row.update(backend=f"process/TP{len(devices)}", devices=devices)
    if data["status"] != "PASS":
        raise ValueError(f"{name}: {data.get('reason', 'group failed')}")
    return config.get("text_config", config), devices, data


def device(directory, config, devices, evidence, row):
    """/** 对照真实进程组输出和设备启动记录。 */"""
    lines = (directory / f"{row['case']}.stderr.log").read_text().splitlines()
    audit(lines, config, devices, evidence, row)


if __name__ == "__main__":
    raise SystemExit(run_suite("TP 各卡启动预留和托管余额", FIXTURES, HOST, tuple(DEVICE), fixture, device,
                               probe=probe, device_backend="process/TP2-TP4"))

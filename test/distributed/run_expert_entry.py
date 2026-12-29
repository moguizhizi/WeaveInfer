#!/usr/bin/env python3
"""专家并行 Python 公开入口、逐卡负载及常驻会话握手。模拟用例不加载 CUDA。"""
from contextlib import ExitStack, redirect_stdout
import json
import os
from pathlib import Path
import shlex
import sys
from types import SimpleNamespace
from unittest.mock import patch

from run_qwen35_batch import run_suite
from run_qwen35_entry import exercise
from run_qwen35_moe_entry import config, probe
from test_parallel_config import inventory
from weaveinfer import parallel_config
from weaveinfer.tp_load import validate_load

VALID = {"run": (2, "load"), "chat": (4, "round_robin"), "serve": (2, "round_robin"), "server": (4, "load")}
BAD_FLAGS = {"graph": (("--cuda-graph",), "Eager EP"), "invariant": (("--batch-invariant",), "batch-invariant"),
             "prefix": (("--prefix-cache", "true"), "prefix cache"), "mtp": (("--mtp", "1"), "GPU executor")}
BAD_REPORT = {"policy": "topology or routing", "attention": "topology or routing", "count": "topology or routing",
              "members": "expert capabilities", "stats": "resident load telemetry"}
BAD_REPORT.update({"partial_" + name: "invalid Qwen3.5 MoE capability report at rank 1"
                   for name in ("prefix_cache", "host_prefix", "disk_prefix")})
VALID_LOAD = ("idle_peer", "balanced", "limit", "multi_pool", "both_full", "rank_empty")
LOAD = VALID_LOAD + ("empty", "overflow", "root_over", "drift", "pressure", "bad_tp")


def load_check(name, row):
    """/** 直接验证公开解析器。专家模式逐卡检查占用范围，普通 TP 仍须等量。 */"""
    first, second = {"idle_peer": (0, 2), "balanced": (3, 3), "empty": (0, 0),
                     "limit": (4, 12), "multi_pool": (8, 9), "both_full": (16, 17), "rank_empty": (0, 17),
                     "overflow": (8, 18), "root_over": (17, 0)}.get(name, (1, 3))
    previous = dict(workers=[dict(total_pages=16), dict(total_pages=17)])
    pages = (16, 18 if name == "drift" else 17)
    workers = [dict(rank=i, total_pages=n, free_pages=n - used)
               for i, (n, used) in enumerate(zip(pages, (first, second)))]
    pressure = max(first / pages[0], second / pages[1])
    value = row["receipt"] = dict(workers=workers, kv_cache_usage=1.0 if name == "pressure" else pressure)
    try:
        actual = validate_load(value, 2, previous=previous, resident_limit=16, running=True,
                               expert_parallel=name != "bad_tp")
    except RuntimeError as exc:
        if name in VALID_LOAD:
            raise
        row["reason_detected"] = str(exc)
        return
    if name not in VALID_LOAD or actual["workers"] != workers:
        raise ValueError("incorrect active page report")


def run_entry(directory, row, model, binary, worker, simulated):
    """/** 走正式 CLI、模型工厂、设备规划、进程会话和服务健康接口，保留每次原始命令与报告。 */"""
    name = row["case"]
    world, policy = VALID.get(name, VALID["run"])
    extra = ["--max-batch", "2", "--max-batched-tokens", "8", "--chunked_prefill_size", "3"]
    if policy == "round_robin":
        extra.extend(["--dp-routing", policy])
    if name in BAD_FLAGS:
        extra.extend(BAD_FLAGS[name][0])
    tokenizer = SimpleNamespace(chat_template="fixture", eos_token_id=15, decode=lambda ids, **k: f"token-{ids[0]}",
                                apply_chat_template=lambda *a, **k: [1, 2])
    transform = SimpleNamespace(AutoTokenizer=SimpleNamespace(from_pretrained=lambda *a, **k: tokenizer))

    with ExitStack() as stack:
        if simulated:
            stack.enter_context(patch.object(parallel_config, "cuda_inventory", return_value=inventory()))
            stack.enter_context(patch.dict(os.environ, CUDA_VISIBLE_DEVICES="0,1,2,3"))
        stack.enter_context(patch.dict(sys.modules, transformers=transform))
        stack.enter_context(patch.dict(os.environ, WEAVEINFER_PREFIX_CACHE="0", WEAVEINFER_CUDA_GRAPH="0",
                                       USE_TORCH="0", WEAVEINFER_QWEN35_ENABLE_MTP="0", WEAVEINFER_SKIP_WARMUP="0"))
        stack.enter_context(redirect_stdout(stack.enter_context((directory / "stdout.log").open("w"))))
        try:
            result = exercise(name if name in VALID else "run", directory, model, binary, worker, tokenizer,
                              simulated, batch=2, tokens=8, extra=extra, world=world, moe=True, expert=True)
        except (RuntimeError, ValueError) as exc:
            reason = BAD_REPORT.get(name, BAD_FLAGS.get(name, ((), None))[1])
            if not reason or reason not in str(exc) or (model / "started.json").exists() != (name in BAD_REPORT):
                raise
            row["rejected"] = str(exc)
            return
    if name not in VALID or result["ep"] != world or result["attention_dp"] != world or result["dp_routing"] != policy:
        raise ValueError("incorrect resident topology")
    if "health" in result:
        health = result["health"]
        if (health["dp_routing"] != policy or health["ep_size"] != world or health["attention_dp_size"] != world
                or not health["direct_submission"]):
            raise ValueError("unexpected service scheduling mode")
    elif len(result["token_ids"]) != 1 or not 0 <= result["token_ids"][0] < 16:
        raise ValueError("invalid MoE token")
    cmd = shlex.split(next(directory.glob("logs/*/session/command.txt")).read_text())
    for key, value in (("--ep", str(world)), ("--attention-dp", str(world)), ("--dp-routing", policy),
                       ("--model-type", "qwen3_5_moe"), ("--devices", ",".join(map(str, range(world))))):
        if cmd.count(key) != 1 or cmd[cmd.index(key) + 1] != value:
            raise ValueError(f"incorrect expert option {key}")
    row.update(result=result, command_line=cmd)


def fixture(directory, name, row):
    """/** 模拟设备枚举与原生程序，覆盖不支持的配置、错误身份、成员及路由回执。 */"""
    if name in LOAD:
        load_check(name, row)
        return
    model = directory / ("resident_load_moe_ep_" + name)
    model.mkdir()
    (model / "config.json").write_text(json.dumps(config(name)))
    binary = Path(__file__).with_name("qwen35_entry_fixture.py").resolve()
    run_entry(directory, row, model, binary, binary, True)


def audit(directory, model, build, row):
    """/** 设备模式使用实际库存和已有二进制，生成记录与健康检查按入口分别核对。 */"""
    run_entry(directory, row, model, build / "weaveinfer_tp_generate", build / "weaveinfer_tp_worker", False)


if __name__ == "__main__":
    raise SystemExit(run_suite("Qwen3.5 MoE EP 公开入口", (*VALID, *BAD_FLAGS, *BAD_REPORT, *LOAD),
                               (), tuple(VALID), fixture, audit, probe=probe, model_free=True,
                               device_backend="Python CLI / C++ 协调器 / CUDA C++ EP2、EP4"))

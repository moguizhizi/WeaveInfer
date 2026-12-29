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
from run_qwen35_dp import environment
from run_resident_load import factory, tokenizer_module
from run_worker_recovery import exercise as exercise_restart, audit as audit_restart
from run_worker_recovery import BROKEN, MIDFLIGHT, check_recovery, midflight
from run_qwen35_moe_entry import config, probe
from test_parallel_config import inventory
from weaveinfer import parallel_config
from weaveinfer.tp_load import validate_load
from weaveinfer.util import make_normal_llm_model, make_normal_parser

VALID = {"run": (2, "load"), "chat": (4, "round_robin"), "serve": (2, "round_robin"), "server": (4, "load")}
TIERS = {"tier_selective": (2, "load"), "tier_disk": (4, "round_robin")}
BAD_FLAGS = {"graph": (("--cuda-graph",), "Eager EP"), "invariant": (("--batch-invariant",), "batch-invariant"),
             "mtp": (("--mtp", "1"), "GPU executor")}
BAD_REPORT = {"policy": "topology or routing", "attention": "topology or routing", "count": "topology or routing",
              "members": "expert capabilities", "stats": "resident load telemetry"}
BAD_REPORT.update(partial_prefix_cache="invalid Qwen3.5 MoE capability report at rank 1",
                  partial_host_prefix="invalid model features at rank 1",
                  partial_disk_prefix="invalid model features at rank 1")
RESTART = ("probe", "ep2", "ep4", "rank", "survivor", "old_result", "retry", "interrupt", "cleanup", "failed",
           "resize_ep", "not_moe", "legacy", "missing_interval")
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
    world, policy = TIERS.get(name, VALID.get(name, VALID["run"]))
    extra = ["--max-batch", "2", "--max-batched-tokens", "8", "--chunked_prefill_size", "3"]
    if policy == "round_robin":
        extra.extend(["--dp-routing", policy])
    if name == "prefix":
        extra.extend(["--prefix-cache", "true", "--prefix-cache-snapshot-interval-pages", "1"])
    if name in TIERS:
        from run_qwen35_moe_tier import flags
        extra.extend(["--prefix-cache", "true", "--prefix-cache-snapshot-interval-tokens", "128",
                      *flags(name, model)])
    if name in BAD_FLAGS:
        extra.extend(BAD_FLAGS[name][0])
    tokenizer = SimpleNamespace(chat_template="fixture", eos_token_id=15, decode=lambda ids, **k: f"token-{ids[0]}",
                                apply_chat_template=lambda *a, **k: [1, 2])
    transform = SimpleNamespace(AutoTokenizer=SimpleNamespace(from_pretrained=lambda *a, **k: tokenizer))

    with ExitStack() as stack:
        if simulated:
            stack.enter_context(patch("weaveinfer.hicache.available_host_bytes", return_value=64 << 30))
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
    if (name not in (*VALID, *TIERS, "prefix") or result["ep"] != world or
            result["attention_dp"] != world or result["dp_routing"] != policy):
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
    if name == "prefix":
        for key in ("--prefix-cache", "--prefix-cache-snapshot-interval-pages"):
            if cmd.count(key) != 1 or cmd[cmd.index(key) + 1] != "1":
                raise ValueError(f"incorrect expert prefix option {key}")
    row.update(result=result, command_line=cmd)


def recovery(directory, name, row):
    """/**
     * 经正式 EP 模型工厂校验故障重建。子进程模拟两卡或四卡的初始组、退役和新组握手。
     * @param directory 仅供本用例写入配置和交接事件。
     * @param name 检查参数边界、空闲换组或执行中断。
     * @param row 保存握手、请求结果或具体拒绝原因。
     */"""
    root = directory / ("resident_load_moe_ep_wr_" + name)
    root.mkdir()
    size = "4" if name in ("ep4", "interrupt") else "2"
    policy = "round_robin" if size == "4" else "load"
    flags = ["--ep", size, "--attention-dp", size, "--dp-routing", policy, "--worker-restart-limit", "2"]
    if name != "missing_interval":
        flags.extend(["--worker-restart-interval-ms", "0"])
    with environment():
        args = factory(root, 1, *flags, moe=name != "not_moe")
        if name == "probe":
            exercise_restart(args, int(size), 1, row, fixture_root=root)
            audit_restart(directory, row)
            return
        if name == "legacy":
            (root / "config.json").write_text(json.dumps(dict(model_type="qwen2_moe")))
        rejects = {"not_moe": "requires Qwen3.5 MoE", "legacy": "requires Qwen3.5 MoE",
                   "missing_interval": "positive"}
        try:
            model = make_normal_llm_model(args)
        except ValueError as error:
            if name not in rejects or rejects[name] not in str(error) or (root / "started.json").exists():
                raise
            row["rejected"] = str(error)
            return
        with model:
            if name in rejects:
                raise AssertionError("accepted unsupported EP recovery")
            if name in MIDFLIGHT:
                midflight(model, root, name, row)
                if name == "retry":
                    # 首条请求的旧卡、重算与完成，随后另一请求的运行与完成。
                    pages = [[w["free_pages"] for w in sample["workers"]] for sample in row["loads"]]
                    if pages != [[16, 15], [14, 17], [16, 17], [14, 17], [16, 17]]:
                        raise AssertionError(f"stale owner load after worker replacement: {pages}")
            else:
                check_recovery(model, root, name, row)
            if name not in BROKEN and name != "old_result":
                live = model.session.ready
                if name == "resize_ep":
                    capacity = row["capacity"] = model.session._capacity_evidence
                    if capacity["expert_pages"] != (19, 16) or capacity["max_available_pages"] != 16:
                        raise AssertionError("stale expert capacity after restart")
                if (live["ep"] != int(size) or live["attention_dp"] != int(size) or live["dp_routing"] != policy or
                        live["worker_epoch"] != 1 or live["worker_restart_limit"] != 2):
                    raise AssertionError("expert recovery changed group configuration")
        if not model.session.process_group_reaped:
            raise AssertionError("expert group not reaped")


def fixture(directory, name, row):
    """/** 模拟设备枚举与原生程序，覆盖不支持的配置、错误身份、成员及路由回执。 */"""
    if name in RESTART:
        recovery(directory, name, row)
        return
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
    if row["case"] in ("restart_ep2", "restart_ep4"):
        size = row["case"][-1]
        args = make_normal_parser("process").parse_args([
            str(model), "--tp-backend", "process", "--tp", "1", "--attention-dp", size, "--ep", size,
            "--tp-output", str(directory / "logs"), "--tp-binary", str(build / "weaveinfer_tp_generate"),
            "--tp-worker", str(build / "weaveinfer_tp_worker"), "--tp-timeout", "600", "--max_batch", "2",
            "--max_batched_tokens", "128", "--chunked_prefill_size", "64", "--prefix-cache", "false",
            "--worker-restart-limit", "1", "--worker-restart-interval-ms", "2000"])
        args.command = "serve"
        # 微型权重没有分词器。沿用固定输入 ID，协调进程、Worker 与设备计算均使用正式入口。
        with patch.dict(sys.modules, transformers=tokenizer_module()), patch.dict(
                os.environ, USE_TORCH="0", WEAVEINFER_PREFIX_CACHE="0", WEAVEINFER_CUDA_GRAPH="0",
                WEAVEINFER_QWEN35_ENABLE_MTP="0", WEAVEINFER_SKIP_WARMUP="0"):
            exercise_restart(args, int(size), 1, row)
        audit_restart(directory, row)
        return
    run_entry(directory, row, model, build / "weaveinfer_tp_generate", build / "weaveinfer_tp_worker", False)


if __name__ == "__main__":
    raise SystemExit(run_suite("Qwen3.5 MoE EP 公开入口", (*VALID, *TIERS, "prefix", *BAD_FLAGS, *BAD_REPORT, *LOAD, *RESTART),
                               (), (*VALID, "restart_ep2", "restart_ep4"), fixture, audit, probe=probe, model_free=True,
                               device_backend="Python CLI / C++ 协调器 / CUDA C++ EP2、EP4"))

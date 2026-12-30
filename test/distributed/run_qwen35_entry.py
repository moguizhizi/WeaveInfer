#!/usr/bin/env python3
"""Qwen3.5 稠密单卡进程入口。区分模拟握手和已有原生产物，服务检查止于监听前。"""

import argparse
from contextlib import ExitStack, redirect_stderr, redirect_stdout
import json
import os
import re
from pathlib import Path
import shlex
import sys
import traceback
from unittest.mock import patch
from types import SimpleNamespace

from run_process_tp import capture, save_report
from weaveinfer import cli, qwen3_process_server
from weaveinfer.qwen3_process_chat import QWEN35_BACKEND, check_qwen35_process, prepare_request, run_native

ENTRY = ("run", "chat", "serve", "server", "single")
# 入口命令、选项名和显存比例。设备模式同时核对本卡实际日志，不只回读命令行。
RATIOS = {
    "ratio_default": ("serve", "--gpu-memory-utilization", 0.90),
    "ratio_custom": ("run", "--gpu-memory-utilization", 0.75),
    "ratio_alias": ("server", "--gpu_mem_ratio", 0.875),
    "single_custom": ("single", "", 0.8123456789123456),
}
REJECT = {
    "ratio_zero": (["--gpu-memory-utilization", "0"], "must be in (0, 1]"),
    "ratio_negative": (["--gpu-memory-utilization", "-0.5"], "must be in (0, 1]"),
    "ratio_high": (["--gpu-memory-utilization", "1.01"], "must be in (0, 1]"),
    "ratio_nan": (["--gpu-memory-utilization", "nan"], "must be in (0, 1]"),
    "ratio_infinite": (["--gpu-memory-utilization", "inf"], "must be in (0, 1]"),
    "ratio_missing": (["--gpu-memory-utilization", "0.75"], "GPU memory utilization mismatch"),
    "same_pid": ([], "worker identity"),
    "wrong_coordinator": ([], "coordinator identity"),
    "switched_worker": ([], "worker changed during shutdown"),
    "tp_duplicate": (["--tp", "1,1"], "TP devices must be distinct"),
    "graph": (["--cuda-graph", "--tp", "0,0"], "TP devices must be distinct"),
    "prefix_unaligned_tp2": (["--prefix-cache", "true", "--tp", "2",
                              "--prefix-cache-snapshot-interval-tokens", "127"], "invalid Qwen3.5 snapshot interval"),
    "page": (["--page_size", "16"], "requires FP16, page=128"),
    "capacity": (["--tokens", "4096", "--max-context-length", "4097"], "insufficient KV capacity"),
    "moe": ([], "expected unquantized dense"),
    "quant": ([], "expected unquantized dense"),
}
# 每次只替换握手的一个字段。设备 ID 0 与布尔值 False 必须区分。
INVALID = {
    "mode": (dict(execution="decode_cuda_graph"), "execution mode"),
    "backend": (dict(backend="thread"), "execution mode"),
    "executor": (dict(model_type="qwen3_5_moe"), "execution mode"),
    "no_coordinator": (dict(coordinator_pid=None), "coordinator identity"),
    "no_worker": (dict(workers=[]), "expected one"),
    "two_workers": (dict(workers=[{}, {}]), "expected one"),
    "wrong_rank": (dict(rank=1), "worker identity"),
    "bool_rank": (dict(rank=False), "worker identity"),
    "wrong_device": (dict(device=1), "worker identity"),
    "bool_device": (dict(device=False), "worker identity"),
    "bool_pid": (dict(pid=True), "worker identity"),
    "zero_pid": (dict(pid=0), "worker identity"),
    "service_pid": (dict(pid=os.getpid()), "worker identity"),
    "other_group": ({}, "outside coordinator"),
    "vanished": ({}, "process unavailable"),
}


def invalid_identity(name):
    """/** 只向正式入口检查函数注入无效握手，不向实际进程发送任何信号。 */"""
    fields, reason = INVALID[name]
    coordinator = os.getpid() + 1
    worker = dict(rank=0, device=0, pid=coordinator + 1)
    report = dict(backend=QWEN35_BACKEND, model_type="qwen3_5", execution="eager",
                  coordinator_pid=coordinator, workers=[worker])
    target = worker if fields.keys() & worker.keys() else report
    target.update(fields)
    with patch.object(os, "getpgid", return_value=0 if name == "other_group" else coordinator,
                      side_effect=ProcessLookupError() if name == "vanished" else None):
        try:
            check_qwen35_process(report, [0], coordinator, live=True)
        except RuntimeError as error:
            if reason in str(error):
                return dict(observed_error=str(error))
            raise
    raise AssertionError("accepted invalid process identity")


def check_budget(report, root, expected, simulated, *, online=False, batch=-1, tokens=-1):
    """/** 核对应答、实际启动参数和 Worker 执行的本卡比例，默认配置保留无扩展命令。 */"""
    command = shlex.split((root / "command.txt").read_text())
    mode = "online" if online else "offline"
    candidate = report["startup_candidate"]
    if (command.count("--schedule-mode") != int(online) or
            (online and command[command.index("--schedule-mode") + 1] != mode) or candidate["mode"] != mode):
        raise ValueError("incorrect scheduling mode")
    total = int(candidate["device_total_bytes"])
    workers = report["workers"]
    totals = {w["device"]: int(w.get("device_total_bytes", total)) for w in workers}
    profiles = []
    for worker in workers:
        models = set(re.findall(r"[A-Z0-9]+", worker["gpu"].upper()))
        physical = totals[worker["device"]]
        if physical >= 160 << 30:
            profiles.append((1024, 16384))
        elif physical >= 70 << 30 and not models.intersection({"A100", "GB10"}):
            profiles.append((1024, 8192 if online else 16384))
        else:
            profiles.append((256, 2048 if online else 8192))
    limits = tuple(map(min, zip(*profiles, strict=True)))
    for key, value in (("--max-batch", batch), ("--max-batched-tokens", tokens)):
        if command.count(key) != int(value != -1) or (key in command and command[command.index(key) + 1] != str(value)):
            raise ValueError(f"incorrect native option {key}")
    budget = limits[1] if tokens == -1 else tokens
    slots = min(limits[0], budget) if batch == -1 else batch
    if (candidate["max_batch"], candidate["max_batched_tokens"]) != (slots, budget):
        raise ValueError("wrong initial schedule")
    option = "--gpu-memory-utilization"
    if (float(report["gpu_memory_utilization"]) != expected or command.count(option) != int(expected != 0.9)
            or (option in command and float(command[command.index(option) + 1]) != expected)):
        raise ValueError("unexpected configured GPU memory utilization")
    if simulated:
        return
    lines = (root / "native.stderr.log").read_text(errors="replace").splitlines()
    records = worker_budgets(lines, totals, expected)
    report["worker_memory"] = records[0] if len(records) == 1 else records


def worker_budgets(lines, totals, expected):
    """/**
     * 用各卡报告的独立总量复算预算，重复卡号或同一行重复字段均拒绝。
     * @param lines 协调进程启动日志。
     * @param totals 设备号到本卡物理总显存字节数的映射。
     * @param expected 本次启动要求的显存使用比例。
     * @return 按日志出现顺序保存的逐卡读数。
     */"""
    records = []
    for line in lines:
        if not line.startswith("WORKER_MEMORY "):
            continue
        fields = line.split()[1:]
        if any(not re.fullmatch(r"[a-z_]+=[0-9]+", field) for field in fields):
            raise ValueError("invalid worker memory field")
        data = {k: int(v) for k, v in (field.split("=") for field in fields)}
        if len(data) != len(fields) or not {"gpu", "total", "engine"} <= data.keys():
            raise ValueError("invalid worker memory field")
        records.append(data)
    if not totals or sorted(d["gpu"] for d in records) != sorted(totals):
        raise ValueError("missing or duplicate worker memory record")
    numerator, denominator = (9, 10) if expected == 0.9 else expected.as_integer_ratio()
    for data in records:
        physical = totals[data["gpu"]]
        if physical <= 0 or data["total"] != physical or data["engine"] != physical * numerator // denominator:
            raise ValueError("wrong worker memory budget")
    return records


def exercise(name, root, model, binary, worker, tokenizer, simulated, *, batch=-1, tokens=-1, extra=(),
             graph=False, padding=True, world=1, moe=False, expert=False):
    """/**
     * 通过正式命令分发与模型工厂检查显式选择、请求或监听前服务状态、进程回收。
     * @param name 入口名称或提前拒绝场景。
     * @param root 独占日志目录。
     * @param model 本地模型路径。
     * @param binary 已有协调器或模拟程序。
     * @param worker 已有 Worker 或模拟程序。
     * @param tokenizer 本地分词器或固定 ID 的替身。
     * @param simulated 为真时额外核对固定输出及模拟进程的退出证据。
     * @param batch 期望的显式并发数，-1 表示按设备自动选择。
     * @param tokens 期望的每轮 Token 预算，-1 表示按设备自动选择。
     * @param padding 关闭后仅按实际请求数精确选图。
     * @param graph 显式启用普通 Decode 图，预期后端和实际启动参数必须一致。
     * @param moe 本用例预期为 MoE，按参数核对执行器，不从返回值推导。
     * @param expert 显式建立一个 TP=1 专家组，world 为组内卡数。
     * @param world 实际参与推理的进程数，使用从零开始的逻辑设备编号。
     * @param extra 传给正式命令入口的附加选项，独立于应答期望值。
     * @return 本次启动的服务、协调器和 Worker 身份，或预期拒绝原因。
     */"""
    backend = f"qwen35_process_tp{world}_" + ("decode_graph" if graph else "eager")
    if moe:
        backend = f"qwen35_moe_process_ep{world}_eager" if expert else (
            "qwen35_moe_process_tp1_decode_graph" if graph else "qwen35_moe_process_tp1_eager")
    devices = ",".join(map(str, range(world)))
    execution = "decode_cuda_graph" if graph else "eager"
    ratio = RATIOS.get(name, (None, None, 0.9))[2]
    if name in ("single", "single_wrong_coordinator", "single_custom"):
        request = prepare_request(model, tokenizer, "你好", max_new_tokens=1)
        try:
            report = run_native(binary, worker, model, request, devices, root, timeout=600, utilization=ratio,
                                max_batch=batch, max_batched_tokens=tokens, cuda_graph=graph, cuda_graph_padding=padding)
        except RuntimeError as error:
            if name == "single_wrong_coordinator" and "coordinator identity" in str(error):
                return dict(observed_error=str(error))
            raise
        if name == "single_wrong_coordinator":
            raise AssertionError("single-shot coordinator mismatch accepted")
        check_budget(report, root, ratio, simulated, batch=batch, tokens=tokens)
        if len(report.get("token_ids", [])) != 1 or (simulated and report["token_ids"] != [3]):
            raise ValueError("unexpected single-shot output")
        return report

    def health(session, tok, path, display, output, **kwargs):
        # 仅在监听边界替换网络循环。实际模型、会话、调度线程及健康检查都使用正式实现。
        service = qwen3_process_server.ChatService(session, tok, path, display, output,
                                                  queue_size=kwargs["queue_size"],
                                                  request_timeout=kwargs["request_timeout"])
        try:
            return service.health()
        finally:
            service.close()

    command = name if name in ENTRY else ("run" if name in ("graph", "tp_duplicate", "capacity", "moe", "switched_worker") else "serve")
    flags, reason = REJECT.get(name, ([], None))
    if graph:
        flags = [*flags, "--cuda-graph"]
    if not padding:
        flags = [*flags, "--no-cuda-graph-padding"]
    if name in RATIOS:
        command, option, ratio = RATIOS[name]
        flags = [option, str(ratio)]
    if expert:
        flags = [*flags, "--attention-dp", str(world), "--ep", str(world)]
    argv = ["weaveinfer", command, str(model), "--tp-backend", "process", "--tp", "1" if expert else str(world),
            "--tp-binary", str(binary), "--tp-worker", str(worker), "--tp-output", str(root / "logs"),
            "--tp-timeout", "600", *flags, *extra]
    if command in ("run", "chat"):
        argv.extend(["--prompt", "你好", "--max-new-tokens", "1"])
    (root / "entry.txt").write_text(shlex.join(argv))
    try:
        with patch.object(sys, "argv", argv), patch.object(qwen3_process_server, "serve_model", health):
            result = cli.main()
    except (RuntimeError, ValueError) as error:
        if not reason or reason not in str(error):
            raise
        if (model / "started.json").exists() != (name in ("same_pid", "wrong_coordinator", "switched_worker", "ratio_missing")):
            raise AssertionError("unexpected launch before rejection") from error
        if bool(list(root.glob("logs/*/session/ready.json"))) != (name == "switched_worker"):
            raise AssertionError("unexpected readiness before rejection") from error
        if list(root.glob("logs/*/session/shutdown.json")):
            raise AssertionError("accepted incorrect shutdown") from error
        return dict(observed_error=str(error))
    if reason:
        raise AssertionError("invalid entry accepted")

    session, = root.glob("logs/*/session")
    report = json.loads((session / "ready.json").read_text())
    shutdown = json.loads((session / "shutdown.json").read_text())
    check_budget(report, session, ratio, simulated, online=command in ("serve", "server"), batch=batch, tokens=tokens)
    if float(shutdown["gpu_memory_utilization"]) != ratio:
        raise ValueError("wrong shutdown GPU memory utilization")
    if (shutdown["shutdown_complete"] is not True or report["workers"] != shutdown["workers"]
            or report["coordinator_pid"] != shutdown["coordinator_pid"] or report["backend"] != backend
            or report["model_type"] != ("qwen3_5_moe" if moe else "qwen3_5") or report["execution"] != execution):
        raise ValueError("wrong execution or incomplete shutdown")
    if command in ("serve", "server"):
        if (result["status"] != "ready" or result["backend"] != backend
                or result["workers"] != report["workers"] or result["model_load_count"] != 1):
            raise ValueError("different workers in health response")
        report["health"] = result
    else:
        generated = json.loads((session / "request-000001.response.json").read_text())
        if (generated["workers"] != report["workers"] or len(generated["token_ids"]) != 1
                or (simulated and generated["token_ids"] != [3])):
            raise ValueError("wrong CLI output or worker")
        text = tokenizer.decode(generated["token_ids"], skip_special_tokens=True, clean_up_tokenization_spaces=False)
        sys.stdout.flush()
        if not (root / "stdout.log").read_text().endswith(text + "\n"):
            raise ValueError("CLI output differs from recorded token")
        report["token_ids"] = generated["token_ids"]
    return report


def run_entry(args, root, name, **options):
    """/** 隔离各次启动环境。模拟只替换分词器和原生应答，设备模式使用本地模型与已有产物。 */"""
    with ExitStack() as scope:
        scope.enter_context(patch.dict(os.environ, WEAVEINFER_PREFIX_CACHE="0", WEAVEINFER_CUDA_GRAPH="0",
                                       WEAVEINFER_QWEN35_ENABLE_MTP="0", WEAVEINFER_SKIP_WARMUP="0", USE_TORCH="0"))
        if args.fixtures_only:
            model = root
            binary = worker = Path(__file__).with_name("qwen35_entry_fixture.py").resolve()
            os.environ["CUDA_VISIBLE_DEVICES"] = "0,1,2,3" if options.get("world") == 4 else "0,1"
            text = dict(model_type="qwen3_5_text", vocab_size=16, eos_token_id=15)
            if name == "moe":
                text["num_experts"] = 16
            if name == "quant":
                text["quantization_config"] = {}
            (model / "config.json").write_text(json.dumps(dict(model_type="qwen3_5", text_config=text)))
            tokenizer = SimpleNamespace(chat_template="fixture", eos_token_id=15, decode=lambda *a, **kw: "答",
                                        apply_chat_template=lambda *a, **kw: [1, 2])
            factory = SimpleNamespace(from_pretrained=lambda *a, **kw: tokenizer)
            scope.enter_context(patch.dict(sys.modules, transformers=SimpleNamespace(AutoTokenizer=factory)))
        else:
            model = args.model.resolve()
            binary = args.build.resolve() / "weaveinfer_tp_generate"
            worker = args.build.resolve() / "weaveinfer_tp_worker"
            from transformers import AutoTokenizer
            tokenizer = AutoTokenizer.from_pretrained(str(model), local_files_only=True, trust_remote_code=False)

        result = exercise(name, root, model, binary, worker, tokenizer, args.fixtures_only, **options)
        launched = model / "started.json"
        evidence = json.loads(launched.read_text()) if args.fixtures_only and launched.exists() else result
        if "coordinator_pid" in evidence:
            pids = [evidence["coordinator_pid"], *(w["pid"] for w in evidence["workers"])]
            if len({os.getpid(), *pids}) != options.get("world", 1) + 2 or any(Path(f"/proc/{pid}").exists() for pid in pids):
                raise ValueError("process identity collision or leaked process")
            result.update(service_pid=os.getpid(), reaped_processes=pids)
        return result


def main():
    """/** 每个入口单独保留证据。参数错误、PID 冲突或退出不完整均返回非零。 */"""
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--fixtures-only", action="store_true")
    mode.add_argument("--build", type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--architecture")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.build and not (args.model and args.architecture):
        parser.error("设备检查需要本地模型和实际编译架构")
    out = args.output.resolve()
    if not out.is_dir() or (out / "summary.json").exists():
        parser.error("请使用独立目录")
    native = (*ENTRY, *RATIOS)
    fixtures = (*native, "single_wrong_coordinator", *REJECT, *INVALID)
    if len(native) + len(fixtures) > 50 or len(set(fixtures)) != len(fixtures):
        parser.error("入口用例重复或超过 50 项")
    cases = fixtures if args.fixtures_only else native
    meta = dict(report_title="Qwen3.5 稠密单卡进程入口", expected_case_count=len(cases),
                report_description="CLI、HTTP 监听前健康状态和单次入口。模拟应答不代表原生验收。",
                command=shlex.join([sys.executable, *sys.argv]), git=capture(["git", "rev-parse", "HEAD"]),
                model=str(args.model), gpu=capture(["nvidia-smi", "-L"]) if args.build else "未使用",
                cuda=capture(["nvidia-smi"]) if args.build else "未使用", architecture=args.architecture or "未编译",
                warmup=int(bool(args.build)), iterations=1, repeats=1, seed=0)
    rows = []
    for name in cases:
        root = out / name
        root.mkdir()
        row = dict(case=name, status="FAIL", backend="python/fixture" if args.fixtures_only else "process/TP1")
        try:
            with (root / "stdout.log").open("w") as stdout, (root / "stderr.log").open("w") as stderr:
                with redirect_stdout(stdout), redirect_stderr(stderr):
                    result = invalid_identity(name) if name in INVALID else run_entry(args, root, name)
            row.update(status="PASS", result=result)
        except (Exception, SystemExit):
            row["reason"] = traceback.format_exc()
            traceback.print_exc()
        rows.append(row)
        (root / "result.json").write_text(json.dumps(row, indent=2, ensure_ascii=False))
        status = save_report(out, rows, meta)
    return int(status != "PASS")


if __name__ == "__main__":
    sys.exit(main())

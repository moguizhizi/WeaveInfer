#!/usr/bin/env python3
"""验证 Qwen3.5 MoE 显式进程入口，模拟只替代分词器和原生进程的计算。"""
from contextlib import redirect_stdout
import json
import os
from pathlib import Path
import shlex
import sys
from types import SimpleNamespace
from unittest.mock import patch

from run_qwen35_batch import run_suite
from run_qwen35_entry import exercise
from weaveinfer.qwen3_process_chat import model_backend, text_config, QWEN35_MOE_BACKEND
from weaveinfer.qwen3_process_session import Qwen3ProcessSession

PREFIX = ("prefix", "prefix_pages", "prefix_mtp")
MTP_PREFIX = {"prefix_mtp": "mtp_packed", "accepted_prefix": "mtp_accept", "rejected_prefix": "mtp_page"}
DEVICE_PREFIX = (*PREFIX, "decode_prefix", "changed_prefix", "cross_intervals", "shorter_match", "accepted_prefix", "rejected_prefix")
GRAPH = ("graph", "graph_exact", "graph_service", "graph_mtp")
VALID = (*PREFIX, *GRAPH, "single", "run", "chat", "serve", "server", "flat", "bare", "budget", "mtp")
BAD_CONFIG = ("dense_text", "quant", "topk", "zero", "bool", "conflict", "vocab")
BAD_OPTIONS = {"ep_graph": ({"cuda_graph": True, "expert_routing": "load"}, "Eager EP2/EP4"),
               "tp": ({}, "single GPU"),
               "ep_snapshot": ({"expert_routing": "load", "prefix_cache": True, "snapshot_tokens": 127},
                               "snapshot interval"),
               "negative_mtp": ({"mtp": -1}, "--mtp"),
               "ep_mtp": ({"expert_routing": "load", "mtp": 1}, "MTP requires a single GPU"),
               "snapshot": ({"snapshot_pages": 1}, "snapshot interval")}
BAD_REPORT = {"bad_graph_width": "MTP Graph exceeds prediction limit", "missing_graph": "Decode Graph capability", "missing_prefix": "MoE capability report", "bad_mtp": "inconsistent mtp limit", "identity": "executor or execution mode", "features": "MoE startup report"}


def config(name):
    """/** 只提供入口所依赖的文本配置，原生权重检查由独立套件执行。 */"""
    text = dict(model_type="qwen3_5_moe_text", vocab_size=16, num_experts=7, num_experts_per_tok=2,
                moe_intermediate_size=3)
    root = dict(model_type="qwen3_5_moe", text_config=text, eos_token_id=15)
    if name == "flat":
        return dict(text, model_type="qwen3_5_moe", eos_token_id=15)
    if name == "bare":
        return dict(text, eos_token_id=15)
    if name == "dense_text":
        text["model_type"] = "qwen3_5_text"
    if name == "quant":
        text["quantization_config"] = {}
    if name == "topk":
        text["num_experts_per_tok"] = 8
    if name == "zero":
        text["num_experts"] = 0
    if name == "bool":
        text["moe_intermediate_size"] = True
    if name == "conflict":
        root["vocab_size"] = 17
    if name == "vocab":
        text["vocab_size"] = 250001
    return root


def fixture(directory, name, row):
    """/** 经正式模型工厂和真实子进程连接验证模型标识、入口参数、生成和退出。 */"""
    model = directory / ("resident_moe_" + name)
    model.mkdir()
    data = config(name)
    (model / "config.json").write_text(json.dumps(data))
    binary = Path(__file__).with_name("qwen35_entry_fixture.py").resolve()
    if name in BAD_CONFIG or name in BAD_OPTIONS:
        options, reason = BAD_OPTIONS.get(name, ({}, "MoE text config"))
        try:
            Qwen3ProcessSession(binary, binary, model, "0,1" if name in ("tp", "ep_mtp", "ep_snapshot", "ep_graph") else "0", directory, **options)
        except ValueError as error:
            if reason not in str(error) or (model / "started.json").exists():
                raise
            row["rejected"] = str(error)
            return
        raise ValueError("unsupported MoE option accepted")

    if model_backend(model) != QWEN35_MOE_BACKEND or text_config(data)["eos_token_id"] != 15:
        raise ValueError("wrong executor selection or EOS")
    if name in PREFIX or name == "missing_prefix":
        return prefix_entry(directory, name, row, model, binary, binary, True)
    run_entry(directory, name, row, model, binary, binary, True)


def prediction_prefix(name, row, model):
    """/** 用真实提交的 Token 构造复用前缀。接受整组、首候选拒绝和跨两处保存边界分别验收。 */"""
    from run_qwen35_prefix import request
    if name == "prefix_mtp":
        seed = request([i % 11 for i in range(257)], 7)
        boundary = 256
    elif name == "accepted_prefix":
        seed = request([2] * 123, 6)
        boundary = 128
    else:
        seed = request([2] * 127, 9)
        boundary = 128
    first = row["seed"] = model.generate(seed)
    actual = seed["token_ids"] + first["token_ids"][:-1]
    job = request(actual[:boundary] + [7, 8, 9], 6)
    warm = row["warm"] = model.generate(job)
    row["clear"] = model.clear_prefix_cache()
    cold = row["cold"] = model.generate(job)
    if [x["restored_tokens"] for x in (first, warm, cold)] != [0, boundary, 0]:
        raise ValueError("wrong verified MoE prefix position")


def check_prediction_prefix(directory, name, row):
    """/** 根据 UUID 将设备采样与接受记录逐请求对应，不允许恢复主模型状态后从空预测 KV 续算。 */"""
    import numpy as np
    from qwen35_batch import SAMPLE
    from generation_alignment import compare_generation_all, validate_output
    from run_mtp_process import history
    log = next(directory.glob("logs/*/session/native.stderr.log")).read_text()
    records = [line for line in log.splitlines() if line.startswith("QWEN35_MTP ")]
    if not records:
        raise ValueError("missing MoE verification")
    samples = {}
    contexts = {}
    for path in directory.glob("sample_*.bin"):
        _, context, generation, step = path.stem.split("_")
        with path.open("rb") as stream:
            uuid, token = SAMPLE.unpack(stream.read(SAMPLE.size))
            scores = np.fromfile(stream, dtype=np.float32)
        key = uuid.hex(), int(step)
        if (generation != "1" or len(scores) != 16 or key in samples or
                contexts.setdefault(uuid.hex(), int(context)) != int(context)):
            raise ValueError("unexpected sample identity or shape")
        samples[key] = dict(token_id=token, logits=scores.tolist())

    for label in ("seed", "warm", "cold"):
        data = row[label]
        ctx = contexts[data["uuid"]]
        data["steps"] = [samples.pop((data["uuid"], i + 1)) for i in range(len(data["token_ids"]))]
        data["text"] = " ".join(map(str, data["token_ids"]))
        validate_output(data, 5)
        lines = [line for line in records if int(line.split()[1]) == ctx]
        if label == "warm":
            if lines:
                raise ValueError("restored MoE request used stale prediction history")
            continue
        history("\n".join(lines), data["request"], data["token_ids"], 4, 16, data, expected_context=ctx)
    if samples or len(set(contexts.values())) != 3 or len(records) != sum(len(row[k]["retention"]) for k in ("seed", "cold")):
        raise ValueError("unmatched MoE generation evidence")
    first = row["seed"]["retention"][0]
    if name == "accepted_prefix" and (first["end"], first["accepted"]) != (128, 4):
        raise ValueError("missing full candidate acceptance at page boundary")
    if name == "rejected_prefix" and (first["end"], first["accepted"], first["main_pages"]) != (128, 0, 1):
        raise ValueError("missing rollback at page boundary")
    row["comparison"] = compare_generation_all(row["warm"], row["cold"])
    if row["comparison"]["status"] != "PASS":
        raise ValueError("MoE recovered generation differs from recomputation")


def prefix_entry(directory, name, row, path, binary, worker, simulated, *, extra_flags=(), pressure=None):
    """/** 用同一常驻会话核实 MoE 模型身份、暖命中、清空及冷重算。设备模式比对完整生成结果。 */"""
    from generation_alignment import compare_generation_top5
    from run_qwen35_prefix import options, request
    from weaveinfer.util import make_normal_llm_model

    pages = name == "prefix_pages"
    flags = ["--prefix-cache", "true", "--prefix-cache-snapshot-interval-pages" if pages
             else "--prefix-cache-snapshot-interval-tokens", "1" if pages else "128"]
    if name in MTP_PREFIX:
        flags.extend(["--mtp", "7"])
    args = options(directory / "logs", path, binary, worker, [*flags, *extra_flags])
    tokenizer = SimpleNamespace(decode=lambda ids, **kw: " ".join(map(str, ids)))
    mock = SimpleNamespace(AutoTokenizer=SimpleNamespace(from_pretrained=lambda *a, **kw: tokenizer))
    env = {"CUDA_VISIBLE_DEVICES": "0"} if simulated else {}
    if pressure is not None:
        env["WEAVEINFER_GENERATION_PROGRESS_TRACE"] = "1"
    if name in MTP_PREFIX and not simulated:
        env.update(WEAVEINFER_QWEN35_MTP_TRACE="1", WEAVEINFER_EXECUTOR_SAMPLE_TRACE_DIR=str(directory))
    with (patch.dict(sys.modules, transformers=mock),
          patch.dict(os.environ, WEAVEINFER_CUDA_GRAPH="0", WEAVEINFER_PREFIX_CACHE="0", USE_TORCH="0",
                     WEAVEINFER_QWEN35_ENABLE_MTP="0", WEAVEINFER_SKIP_WARMUP="0", **env)):
        try:
            with make_normal_llm_model(args) as model:
                row["ready"] = model.ready
                interval = dict(snapshot_tokens=0 if pages else 128, snapshot_pages=int(pages))
                backend = "qwen35_moe_process_tp1_decode_graph" if args.cuda_graph else QWEN35_MOE_BACKEND
                if model.backend != backend or model.ready.get("prefix_cache") != interval:
                    raise ValueError("incorrect MoE prefix execution path")
                if name in MTP_PREFIX and model.ready.get("mtp_limit") != 4:
                    raise ValueError("missing prediction capability")
                if name in MTP_PREFIX and not simulated:
                    prediction_prefix(name, row, model)
                else:
                    # 一次 257 位置的 Prefill 需保留 128、256 两份真实状态。
                    cross = name in ("cross_intervals", "shorter_match")
                    base = [i % 11 for i in range(257 if cross else 128)]
                    seed = base[:-1] if name == "decode_prefix" else base
                    first = row["seed"] = model.generate(request(seed, 2 if name == "decode_prefix" else 1))
                    if first["restored_tokens"]:
                        raise ValueError("unexpected MoE warm startup")
                    if name == "decode_prefix":
                        base[-1] = first["token_ids"][0]
                    elif name == "changed_prefix":
                        base[23] = 15
                    elif name == "shorter_match":
                        base[177] = 15
                    expected = {"changed_prefix": 0, "cross_intervals": 256}.get(name, 128)
                    if pressure is not None:
                        pressure(model, base)
                    job = request(base + [7, 8, 9], 1 if simulated else 5)
                    if not simulated:
                        job["trace_top5"] = True
                    for key, restored in (("warm", expected), ("cold", 0)):
                        if key == "cold":
                            row["clear"] = model.clear_prefix_cache()
                        data = row[key] = model.generate(job)
                        if data["restored_tokens"] != restored or (simulated and data["token_ids"] != [3]):
                            raise ValueError("incorrect MoE prefix restore or output")
                        data["text"] = tokenizer.decode(data["token_ids"])
                    if not simulated:
                        row["comparison"] = compare_generation_top5(row["warm"], row["cold"])
                        if row["comparison"]["status"] != "PASS":
                            raise ValueError("MoE warm and cold outputs differ")
        except RuntimeError as error:
            if name != "missing_prefix" or BAD_REPORT[name] not in str(error):
                raise
            row["rejected"] = str(error)
            return
    if name == "missing_prefix" or not model.session.process_group_reaped:
        raise ValueError("missing rejection or incomplete MoE shutdown")
    if name in MTP_PREFIX and not simulated:
        check_prediction_prefix(directory, name, row)


def run_entry(directory, name, row, model, binary, worker, simulated):
    """/** 固定分词后输入，保留正式生成链路和 CLI 对输出 Token 的解码。 */"""
    tokenizer = SimpleNamespace(chat_template="fixture", eos_token_id=15, decode=lambda ids, **k: f"token-{ids[0]}",
                                apply_chat_template=lambda *a, **k: [1, 2])
    transform = SimpleNamespace(AutoTokenizer=SimpleNamespace(from_pretrained=lambda *a, **k: tokenizer))
    command = name if name in ("run", "chat", "serve", "server") else "single"
    options = {}
    graph = name in GRAPH or name in ("missing_graph", "bad_graph_width")
    if graph:
        command = "serve" if name == "graph_service" else "single"
        options = dict(graph=True, padding=name != "graph_exact")
    if name in ("mtp", "bad_mtp", "graph_mtp", "bad_graph_width"):
        command = "run"
        options["extra"] = ("--mtp", "7")
    if name == "budget":
        command = "run"
        options = dict(batch=2, tokens=8, extra=("--max-batch", "2", "--max-batched-tokens", "8",
                                                 "--chunked_prefill_size", "3", "--threads", "3"))
    env = {"CUDA_VISIBLE_DEVICES": "0"} if simulated else {}
    with (patch.dict(sys.modules, transformers=transform),
          patch.dict(os.environ, WEAVEINFER_CUDA_GRAPH="0", WEAVEINFER_PREFIX_CACHE="0", USE_TORCH="0",
                     WEAVEINFER_QWEN35_ENABLE_MTP="0", WEAVEINFER_SKIP_WARMUP="0", **env),
          (directory / "stdout.log").open("w") as out, redirect_stdout(out)):
        try:
            result = exercise(command, directory, model, binary, worker, tokenizer, simulated, moe=True, **options)
        except RuntimeError as error:
            if name not in BAD_REPORT or BAD_REPORT[name] not in str(error) or not (model / "started.json").exists():
                raise
            row["rejected"] = str(error)
            return
    expected = "qwen35_moe_process_tp1_decode_graph" if graph else QWEN35_MOE_BACKEND
    if name in BAD_REPORT or result["model_type"] != "qwen3_5_moe" or result["backend"] != expected:
        raise ValueError("wrong MoE execution identity")
    root = directory if command == "single" else next(directory.glob("logs/*/session"))
    args = shlex.split((root / "command.txt").read_text())
    if args.count("--model-type") != 1 or args[args.index("--model-type") + 1] != "qwen3_5_moe":
        raise ValueError("incorrect model argument")
    if graph and (args.count("--cuda-graph") != 1 or args[args.index("--cuda-graph") + 1] != "1" or
                  ("--cuda-graph-padding" in args) != (name == "graph_exact")):
        raise ValueError("missing MoE graph option")
    if name in ("mtp", "graph_mtp") and (args.count("--mtp") != 1 or args[args.index("--mtp") + 1] != "7"):
        raise ValueError("missing MoE prediction limit")
    if name == "budget" and args[args.index("--chunked-prefill-size") + 1] != "3":
        raise ValueError("missing chunk size")
    if command not in ("serve", "server") and any(type(i) is not int or not 0 <= i < 16 for i in result["token_ids"]):
        raise ValueError("unexpected token outside model vocabulary")
    row.update(command_line=args, result=result)


def probe(args, directory, row, *, peer=False):
    """/** 在单卡生成微型 MoE 权重，设备与日志路径由正式入口解析。 */"""
    from run_qwen35_moe_forward import weights
    weights(directory, MTP_PREFIX.get(row["case"], "packed"))
    model = directory / "model"
    path = model / "config.json"
    data = json.loads(path.read_text())
    data["eos_token_id"] = 15
    path.write_text(json.dumps(data))
    return (model, args.build.resolve())


def audit(directory, model, build, row):
    """/** 仅执行已有协调器和 Worker 产物，服务用例在监听前验证健康回执。 */"""
    if row["case"] in DEVICE_PREFIX:
        return prefix_entry(directory, row["case"], row, model, build / "weaveinfer_tp_generate",
                            build / "weaveinfer_tp_worker", False)
    run_entry(directory, row["case"], row, model, build / "weaveinfer_tp_generate",
              build / "weaveinfer_tp_worker", False)


if __name__ == "__main__":
    raise SystemExit(run_suite("Qwen3.5 MoE 显式单卡入口", (*VALID, *BAD_CONFIG, *BAD_OPTIONS, *BAD_REPORT),
                               (), ("run", "serve", "single", "budget", *DEVICE_PREFIX),
                               fixture, audit, probe=probe,
                               model_free=True, device_backend="Python / C++ 协调器 / CUDA C++ 单卡 MoE"))

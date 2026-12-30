#!/usr/bin/env python3
"""Qwen3 多进程 TP 单次/常驻文本入口；tokenizer 在 CPU，权重和前向只在独立 worker。"""

import argparse
from datetime import datetime, timezone
import json
import os
import re
from pathlib import Path
import shlex
import sys
import uuid

from .qwen3_limits import DEFAULT_PREFILL_CHUNK, LEGACY_CONTEXT, MAX_CONTEXT_TOKENS, MAX_PROMPT_TOKENS
from .tp_process_utils import isolated_process, wait_case
from .tp_session_io import decode_session_object, generation_wire_request, matches_generation_request, token_finish

ROOT = Path(__file__).resolve().parents[2]
BACKEND = "qwen3_process_generate_cublas_nccl"
QWEN35_BACKEND = "qwen35_process_tp1_eager"
QWEN35_MOE_BACKEND = "qwen35_moe_process_tp1_eager"
# 仅表示公共进程协议和原生工厂键。前向、加载、缓存布局由各自的执行器负责。
QWEN35_EXECUTORS = {QWEN35_BACKEND: "qwen3_5", QWEN35_MOE_BACKEND: "qwen3_5_moe"}
# 兼容模型的常驻组批仅供显式选择。模型自动识别和单次兼容入口仍使用 BACKEND。
QWEN3_BATCH_BACKEND = "qwen3_batch_process_tp1_eager"
QWEN2_MOE_BATCH_BACKEND = "qwen2_moe_batch_process_tp1_eager"
BATCH_EXECUTORS = {QWEN3_BATCH_BACKEND: "qwen3", QWEN2_MOE_BATCH_BACKEND: "qwen2_moe"}
SESSION_EXECUTORS = {**QWEN35_EXECUTORS, **BATCH_EXECUTORS}
MOE_TYPES = ("qwen3_5_moe", "qwen3_5_moe_text")
DEFAULT_GPU_MEMORY_UTILIZATION = 0.9


def compat_batch_family(model_type):
    """/**
     * 仅供显式组批入口选择普通 TP 执行器，保留原有模型识别和默认后端。
     * @param model_type 从本地模型配置读取的架构标识。
     * @return 常驻协议的后端标识，其他架构拒绝该开关。
     */"""
    for family, target in BATCH_EXECUTORS.items():
        if target == model_type:
            return family
    raise ValueError("--tp-compat-batch requires dense Qwen3 or Qwen2 MoE")


def compat_batch_options(family):
    """/** 固定本次会话的模型身份，底层启动前再次核对磁盘配置。 */"""
    if family in BATCH_EXECUTORS:
        return {BATCH_EXECUTORS[family] + "_batch": True}
    return {}


def mtp_arguments(family, mtp):
    """/** 旧协议不能传递本轮候选上限。零值不改变启动参数，能力由加载时逐卡确认。 */"""
    if type(mtp) is not int or not 0 <= mtp <= 0xffffffff:
        raise ValueError("--mtp must be a nonnegative uint32")
    if mtp and family not in QWEN35_EXECUTORS:
        raise ValueError("--mtp requires the public GPU executor")
    return ["--mtp", str(mtp)] if mtp else []


def graph_arguments(family, cuda_graph, padding):
    """/**
     * 构造原生图参数。默认保留协调器的安全补齐策略，禁用时必须由公共执行器显式确认。
     * @param expert_routing 专家组路由策略，仅显式创建多卡 EP 时传入。
     * @param family 从模型配置读取的执行器类型。
     * @param cuda_graph 当前会话是否启用图。
     * @param padding 是否允许将较小批次补齐到共同安全规格。
     * @return 原生参数列表，旧协议或未启用图时拒绝无法落实的非默认设置。
     */"""
    if type(cuda_graph) is not bool or type(padding) is not bool:
        raise ValueError("cuda_graph and cuda_graph_padding must be boolean")
    if not padding and (family not in QWEN35_EXECUTORS or not cuda_graph):
        raise ValueError("--no-cuda-graph-padding requires executor Decode Graph")
    flags = ["--cuda-graph", "1"] if cuda_graph else []
    return flags if padding else flags + ["--cuda-graph-padding", "0"]


def qwen35_backend(devices, *, cuda_graph=False, family=QWEN35_BACKEND, expert_routing=None):
    """/** 根据调用方指定的逻辑设备顺序和模型架构确定预期的进程后端，禁止重复绑定同一设备。 */"""
    if (not devices or len(devices) > 1024 or any(type(d) is not int or not 0 <= d <= 2147483647 for d in devices)
            or len(set(devices)) != len(devices)):
        raise ValueError("devices must be distinct nonnegative indices")
    if type(cuda_graph) is not bool:
        raise ValueError("cuda_graph must be boolean")
    if expert_routing is not None:
        if (family != QWEN35_MOE_BACKEND or cuda_graph or len(devices) not in (2, 4) or
                expert_routing not in ("load", "round_robin")):
            raise ValueError("expected Qwen3.5 MoE Eager EP2/EP4 with load or round_robin")
        return f"qwen35_moe_process_ep{len(devices)}_eager"
    if family == QWEN35_MOE_BACKEND:
        if len(devices) != 1:
            raise ValueError("Qwen3.5 MoE requires single GPU or explicit Eager EP")
        return "qwen35_moe_process_tp1_decode_graph" if cuda_graph else QWEN35_MOE_BACKEND
    if family in BATCH_EXECUTORS:
        if cuda_graph:
            raise ValueError("scheduled TP requires Eager")
        return f"{BATCH_EXECUTORS[family]}_batch_process_tp{len(devices)}_eager"
    if family != QWEN35_BACKEND:
        raise ValueError("unsupported Qwen3.5 executor")
    return f"qwen35_process_tp{len(devices)}_" + ("decode_graph" if cuda_graph else "eager")


def text_config(config):
    """按架构取出文本配置，拒绝误将 MoE、量化或非法嵌套配置作为稠密模型。"""
    if config.get("model_type") in MOE_TYPES:
        text = config.get("text_config", config)
        if (not isinstance(text, dict) or ("text_config" in config and (
                config["model_type"] != "qwen3_5_moe" or text.get("model_type") != "qwen3_5_moe_text")) or
                any(source.get("quantization_config") is not None for source in (text, config)) or
                any(type(text.get(k)) is not int or text[k] <= 0 for k in
                    ("vocab_size", "num_experts", "num_experts_per_tok", "moe_intermediate_size")) or
                text["vocab_size"] > 250000 or text["num_experts_per_tok"] > text["num_experts"] or
                any(k in config and config[k] != text[k] for k in
                    ("vocab_size", "num_experts", "num_experts_per_tok", "moe_intermediate_size"))):
            raise ValueError("expected unquantized Qwen3.5 MoE text config")
        if "eos_token_id" not in text and "eos_token_id" in config:
            return dict(text, eos_token_id=config["eos_token_id"])
        return text
    if config.get("model_type") != "qwen3_5":
        return config
    text = config.get("text_config", config)
    if (not isinstance(text, dict) or text.get("model_type", "qwen3_5_text") not in ("qwen3_5_text", "qwen3_5")
            or any(source.get(key) is not None and (type(source[key]) is not int or source[key] != 0)
                   for source in (config, text) for key in ("num_experts", "num_experts_per_tok"))
            or config.get("quantization_config") is not None or text.get("quantization_config") is not None
            or type(text.get("vocab_size")) is not int or not 0 < text["vocab_size"] <= 250000):
        raise ValueError("expected unquantized dense Qwen3.5 text config")
    if "eos_token_id" not in text and "eos_token_id" in config:
        return dict(text, eos_token_id=config["eos_token_id"])
    return text


def model_backend(model):
    """仅显式进程入口使用。旧会话可由原生加载器自行报告缺失目录。"""
    return model_identity(model)[0]


def model_identity(model):
    """/** 在启动前固定执行后端和本地模型类型，禁止用远端能力反推本地配置。 */"""
    return model_output_spec(model)[:2]


def model_output_spec(model):
    """/**
     * 从同一份本地配置确定执行器身份和生成 Token 的上界，不采用应答自报的词表大小。
     * @param model 本次加载的模型目录。兼容入口缺少配置时仍由原生加载器报告加载错误。
     * @return 后端、模型类型和不含端点的全词表上界。无词表的旧配置仅能核对协议的 uint32 范围。
     */"""
    path = Path(model) / "config.json"
    config = json.loads(path.read_text()) if path.is_file() else {}
    if not isinstance(config, dict):
        raise ValueError("invalid model configuration")
    model_type = config.get("model_type")
    vocab_size = text_config(config).get("vocab_size", 1 << 32)
    if type(vocab_size) is not int or not 0 < vocab_size <= 1 << 32:
        raise ValueError("invalid model vocabulary size")

    family = BACKEND
    if model_type in MOE_TYPES:
        family = QWEN35_MOE_BACKEND
    elif model_type == "qwen3_5":
        family = QWEN35_BACKEND
    return family, model_type, vocab_size


def check_workers(workers, devices, *, coordinator_pid=None):
    """/**
     * 按本次启动的设备顺序核实逐卡回执归属。单次生成读报告时进程已经退出。
     * @param workers 协调器按 Rank 排列的工作进程信息，PID 必须逐卡唯一。
     * @param devices 本地启动参数中的逻辑设备编号，允许非升序排列。
     * @param coordinator_pid 统一执行器已核实的协调进程 PID，兼容协议未提供时省略。
     */"""
    if not isinstance(workers, list) or not devices or len(workers) != len(devices):
        if coordinator_pid is not None:
            raise RuntimeError("expected one Qwen3.5 worker per device")
        raise RuntimeError("invalid session workers")
    seen = {coordinator_pid, os.getpid()} if coordinator_pid is not None else set()
    for rank, (worker, device) in enumerate(zip(workers, devices)):
        if (not isinstance(worker, dict) or any(type(worker.get(k)) is not int for k in ("rank", "device", "pid"))
                or worker["rank"] != rank or worker["device"] != device
                or not 0 < worker["pid"] <= 2147483647 or worker["pid"] in seen):
            raise RuntimeError("invalid Qwen3.5 worker identity" if coordinator_pid is not None else "invalid session workers")
        seen.add(worker["pid"])


def check_empty_cache(cache, world, *, legacy=False):
    """/**
     * 校验本请求的逐卡归还证据。布尔值、数字零及缺失字段不可互换。
     * @param cache 按 Worker 顺序返回的本次请求占用，不涉及其他请求或可共享的前缀。
     * @param world 启动时指定的参与卡数，不采用回执自报的长度。
     * @param legacy 旧协议用 double 编码 device_bytes，仅这一项兼容浮点零。
     */"""
    empty = dict(active=False, tokens=0, capacity=0, device_bytes=0)
    byte_types = (int, float) if legacy else (int,)
    if cache != [empty] * world or any(
            type(row["active"]) is not bool or type(row["tokens"]) is not int or
            type(row["capacity"]) is not int or type(row["device_bytes"]) not in byte_types for row in cache):
        raise RuntimeError("invalid per-worker release evidence: nonempty or invalid KV state")


def check_compat_features(report, model_type, world, *, graph, prefix):
    """/**
     * 单次和常驻普通 TP 共用的兼容加载校验。旧版本允许整段缺省，显式空值一律拒绝。
     * @param report 协调器返回的本次加载或卸载快照。
     * @param model_type 启动前读取的模型配置，不能由回执决定。
     * @param world 参与本次加载的工作进程数。
     * @param graph 本次是否启用单请求 Decode 图。
     * @param prefix 本次是否允许复用前缀。
     * @return 已核对的逐卡报告，旧协议省略时返回 None。
     */"""
    if "model_features" not in report:
        return None
    info = report["model_features"]
    if (model_type not in ("qwen3", "qwen2_moe") or not isinstance(info, dict)
            or info.keys() != {"common", "ranks"} or not isinstance(info["ranks"], list)
            or not world or len(info["ranks"]) != world):
        raise RuntimeError("invalid compatibility feature report")

    expected = {"text", "single_request", "host_logits"}
    if model_type == "qwen2_moe":
        expected.add("moe")
    root = info["ranks"][0]
    if isinstance(root, list) and "gpu_sampling" in root:
        # 设备采样需要带身份的结果槽和完整的随机采样工作区，各卡同时确认。
        expected.update(("request_identity", "gpu_sampling", "random_sampling"))
    elif model_type == "qwen3" and isinstance(root, list) and "request_identity" in root:
        expected.add("request_identity")
    if graph:
        expected.add("legacy_decode_graph")
    if prefix:
        expected.add("prefix_cache")
    for rank, names in enumerate(info["ranks"]):
        if (not isinstance(names, list) or len(names) != len(expected)
                or not all(isinstance(name, str) for name in names) or set(names) != expected):
            raise RuntimeError(f"invalid compatibility features at rank {rank}")
    if info["common"] != info["ranks"][0]:
        raise RuntimeError("inconsistent common compatibility features")
    return info


def gpu_memory_utilization(backend, value):
    """/** 校验本次加载的显存比例。尚未接入本卡预算的旧协议拒绝非默认配置。 */"""
    if type(value) not in (float, int) or not 0 < value <= 1:
        raise ValueError("--gpu-memory-utilization must be in (0, 1]")
    if backend not in SESSION_EXECUTORS and value != DEFAULT_GPU_MEMORY_UTILIZATION:
        raise ValueError("custom --gpu-memory-utilization requires the Qwen3.5 process backend")
    return float(value)


def schedule_arguments(backend, max_batch, max_batched_tokens, *, session=False):
    """/**
     * 校验当前生成入口的调度配置，只向支持该参数的协调器传递显式设置。
     * @param backend 模型配置解析出的进程后端。
     * @param max_batch 并发上限，单次命令仅接受自动或 1，常驻副本最多 16。
     * @param max_batched_tokens 每轮计算位置上限，-1 由协调器选档。
     * @param session 常驻进程支持连续批处理，与在线或离线的选档方式独立。
     * @return 原生进程命令行参数列表。能力不符或数值非法时在启动前拒绝。
     */"""
    flags = []
    for key, value in (("max_batch", max_batch), ("max_batched_tokens", max_batched_tokens)):
        if type(value) is not int or (value != -1 and not 1 <= value <= 2147483647):
            raise ValueError(f"--{key} must be -1 or a positive int32")
        if value != -1:
            flags.extend(["--" + key.replace("_", "-"), str(value)])
    if not session and max_batch > 1:
        raise ValueError("single-request generation requires --max_batch=1 or -1")
    if flags and backend not in SESSION_EXECUTORS:
        raise ValueError("schedule limits require the Qwen3.5 process backend")
    if max_batch > 16:
        raise ValueError("--max_batch exceeds replica request slot capacity (16)")
    if max_batched_tokens != -1 and max_batch > max_batched_tokens:
        raise ValueError("--max_batched_tokens must cover all requested slots")
    return flags


def check_startup_attempts(report, chunk, tokens, batch=-1):
    """/**
     * 核对加载回执和降档顺序，调度决策只由 C++ 协调器执行。
     * @param report 协调器的完整加载应答，含已校验的初值和最终 Worker 身份。
     * @param chunk 用户设置的分块上限，-1 使用独立的默认块长。
     * @param tokens 显式每轮上限，-1 允许因容量不足缩小实际预热块。
     * @param batch 显式并发数，-1 允许根据本卡容量缩小并发。
     */"""
    attempts = report["startup_attempts"]
    limit = DEFAULT_PREFILL_CHUNK if chunk == -1 else chunk
    final_context = report.get("context_limit", LEGACY_CONTEXT)
    native = report.get("model_context_limit", 0)
    if (type(native) is not int or not 0 <= native <= 2147483647 or type(final_context) is not int
            or not 0 < final_context <= min(native or MAX_CONTEXT_TOKENS, MAX_CONTEXT_TOKENS)):
        raise RuntimeError("invalid process context limit")
    previous = None
    if (not isinstance(attempts, list) or not attempts or type(report.get("chunked_prefill_size")) is not int
            or report["chunked_prefill_size"] != limit):
        raise RuntimeError("invalid Qwen3.5 startup attempts or Prefill setting")
    continuous = report.get("continuous_batching") == 1
    initial = report["startup_candidate"]
    expected_slots = min(16 if continuous else 1, initial["max_batch"])
    expected_budget = initial["max_batched_tokens"]
    minimum = 1
    for i, attempt in enumerate(attempts):
        if (not isinstance(attempt, dict) or any(type(attempt.get(field)) is not int or
                not 0 < attempt[field] <= 2147483647
                for field in ("max_batch", "max_batched_tokens", "prefill_limit", "worker_pid"))):
            raise RuntimeError("invalid Qwen3.5 startup attempt fields")
        context = attempt.get("context_limit", LEGACY_CONTEXT)
        if (type(context) is not int or not final_context <= context <= min(native or MAX_CONTEXT_TOKENS, MAX_CONTEXT_TOKENS)
                or (i + 1 == len(attempts) and context != final_context)):
            raise RuntimeError("invalid startup context")
        if previous is not None and context != previous:
            if (attempts[i - 1]["status"] not in ("capacity", "context_capacity") or previous <= 128 or context != max(128, previous // 2)):
                raise RuntimeError("invalid startup context adjustment")
            expected_slots = min(16 if continuous else 1, initial["max_batch"])
            expected_budget = initial["max_batched_tokens"]
            minimum = 1
        previous = context
        budget, size = attempt["max_batched_tokens"], attempt["prefill_limit"]
        slots = attempt["max_batch"]
        if len(report["workers"]) > 1:
            pids = attempt.get("worker_pids")
            if (not isinstance(pids, list) or len(pids) != len(report["workers"])
                    or any(type(p) is not int or not 0 < p <= 2147483647 or
                           p in (os.getpid(), report["coordinator_pid"]) for p in pids)
                    or len(set(pids)) != len(pids) or pids[0] != attempt["worker_pid"]
                    or (i == len(attempts) - 1 and pids != [w["pid"] for w in report["workers"]])):
                raise RuntimeError("invalid Qwen3.5 startup worker group")
        if (slots != expected_slots or budget != expected_budget or slots > budget or
                size != min(limit, context, budget) or (batch != -1 and batch != slots)):
            raise RuntimeError("invalid Qwen3.5 startup adjustment")
        status = attempt.get("status")
        floor = slots - 1 + minimum
        if size < minimum or budget < floor or ("minimum_prefill_tokens" in attempt and status != "prefill_budget"):
            raise RuntimeError("invalid Qwen3.5 startup minimum")
        if i == len(attempts) - 1:
            if status != "ready" or attempt["worker_pid"] != report["workers"][0]["pid"]:
                raise RuntimeError("invalid Qwen3.5 startup worker or final result")
            continue

        if (status not in ("capacity", "slot_capacity", "context_capacity", "prefill_budget") or
                not isinstance(attempt.get("reason"), str) or not attempt["reason"]):
            raise RuntimeError("invalid Qwen3.5 startup retry reason")
        if (status in ("capacity", "context_capacity") and isinstance(attempts[i + 1], dict)
                and attempts[i + 1].get("context_limit", LEGACY_CONTEXT) != context):
            continue
        if status == "context_capacity":
            raise RuntimeError("missing startup context adjustment")
        if status == "prefill_budget":
            # 加载后才知道副本的最小分块。下限必须严格提高，且确实使上一组参数不可行。
            required = attempt.get("minimum_prefill_tokens")
            if (type(required) is not int or not minimum < required <= min(limit, context)
                    or slots - 1 + required <= budget):
                raise RuntimeError("invalid Qwen3.5 startup minimum change")
            minimum = required
            if batch == -1:
                expected_slots = max(1, budget - minimum + 1)
            if tokens == -1:
                expected_budget = max(budget, expected_slots - 1 + minimum)
        elif status == "capacity" and tokens == -1 and size > floor:
            expected_budget = max(floor, size // 2)
        elif batch == -1 and slots > 1:
            expected_slots = slots // 2
        else:
            raise RuntimeError("invalid Qwen3.5 startup adjustment")


def check_model_features(info, world, *, graph=False, padding=True, slots=16):
    """/**
     * 单次和常驻入口按 Rank 0 的顺序重建共同能力，允许其他卡有局部扩展。
     * @param info 本次加载的公共能力及逐卡报告，按设备参数的顺序排列。
     * @param world 本副本的参与卡数，不能用实际应答数代替。
     * @param graph 开启普通解码图时，每卡至少确认单行回放。
     * @param padding 关闭补齐时禁止模型宣告可用的补齐规格。
     * @param slots 经加载回执确认的实际请求槽数。
     * @return 格式、能力依赖或交集不一致时抛出运行错误。
     */"""
    if (not isinstance(info, dict) or info.keys() != {"common", "ranks"} or
            not isinstance(info["ranks"], list) or not world or len(info["ranks"]) != world):
        raise RuntimeError("invalid model feature report")

    required = {"text", "greedy", "gpu_sampling", "chunked_prefill"}
    if graph:
        required.add("decode_graph_1")
    for rank, names in enumerate(info["ranks"]):
        if (not isinstance(names, list) or not 1 <= len(names) <= 64 or
                any(not isinstance(n, str) or not re.fullmatch(r"[a-z][a-z0-9_]{0,63}", n) for n in names) or
                len(set(names)) != len(names) or not required.issubset(names)):
            raise RuntimeError(f"invalid model features at rank {rank}")
        for name in names:
            if name.startswith("mtp_graph_"):
                shape = re.fullmatch(r"mtp_graph_([1-9]|1[0-6])_([1-9][0-9]{0,3})", name)
                if (not graph or "mtp" not in names or not shape or int(shape[1]) > slots or
                        not 2 <= int(shape[2]) <= MAX_CONTEXT_TOKENS):
                    raise RuntimeError(f"invalid MTP Graph capability at rank {rank}")
            if not name.startswith("decode_graph_"):
                continue
            match = re.fullmatch(r"decode_graph_(pad_)?([1-9]|1[0-6])", name)
            if (not graph or not match or int(match[2]) > slots or
                    (match[1] and (not padding or "decode_graph_" + match[2] not in names))):
                raise RuntimeError(f"invalid Decode Graph capability at rank {rank}")

    common = set.intersection(*(set(names) for names in info["ranks"]))
    if info["common"] != [name for name in info["ranks"][0] if name in common]:
        raise RuntimeError("inconsistent common model features")


def check_mtp_report(report, requested):
    """/**
     * 对已通过格式和交集检查的加载报告，独立核对配置及每卡候选上限。
     * @param report 协调器本次加载、重建或关闭的回执。
     * @param requested 本会话的原始上限，零关闭。旧版关闭时可省略回执。
     * @return 不匹配时抛出运行错误，禁止继续使用该模型实例。
     */"""
    if requested:
        if type(report.get("mtp")) is not int or report["mtp"] != requested:
            raise RuntimeError("missing or changed mtp configuration")
    elif "mtp" in report or "mtp_limit" in report:
        raise RuntimeError("unexpected mtp configuration")

    limit = requested
    for rank, names in enumerate(report["model_features"]["ranks"]):
        values = [name[8:] for name in names if name.startswith("mtp_max_")]
        if (("mtp" in names) != bool(requested) or len(values) != int(bool(requested)) or
                (values and (not re.fullmatch(r"[1-9][0-9]{0,9}", values[0]) or int(values[0]) > 0xffffffff))):
            raise RuntimeError(f"invalid mtp capability at rank {rank}")
        if values:
            local = min(requested, int(values[0]))
            if any(int(name.rsplit("_", 1)[1]) - 1 > local for name in names if name.startswith("mtp_graph_")):
                raise RuntimeError(f"MTP Graph exceeds prediction limit at rank {rank}")
            limit = min(limit, local)
    if requested and (type(report.get("mtp_limit")) is not int or report["mtp_limit"] != limit):
        raise RuntimeError("inconsistent mtp limit")


def check_qwen35_process(report, devices, coordinator_pid, *, live, utilization=DEFAULT_GPU_MEMORY_UTILIZATION,
                         online=False, max_batch=-1, max_batched_tokens=-1, chunked_prefill_size=-1,
                         initial_workers=None, cuda_graph=False, cuda_graph_padding=True, mtp=0,
                         family=QWEN35_BACKEND, expert_routing=None):
    """/**
     * 核对 Qwen3.5 进程入口的加载结果，防止旧入口或错误进程冒充独立 Worker。
     * @param report 单次生成的最终报告，或常驻会话的启动、关闭应答。
     * @param devices 调用方指定的逻辑设备编号列表。
     * @param coordinator_pid 本次启动的原生子进程 PID，不能使用应答值代替。
     * @param live 仅在常驻会话启动时核对 Worker 所属的进程组。收尾后不再查询已回收的 PID。
     * @param utilization 本次启动要求的每卡显存比例，旧协调器仅兼容默认值。
     * @param online 服务入口显式下发在线场景，离线调用兼容没有初始档位的旧应答。
     * @param max_batch 本次指定的并发上限，-1 为自动。
     * @param max_batched_tokens 本次指定的每轮计算上限，-1 为自动。
     * @param chunked_prefill_size 单请求分块上限，-1 为默认值。
     * @param cuda_graph_padding 默认允许安全补齐，关闭时不接受缺少配置回执的旧版应答。
     * @param cuda_graph 来自调用方的图开关，启用后必须有与设备布局相符的预热能力。
     * @param mtp 本次加载配置的预测数量上限。
     * @param family 从本地配置固定的执行器类型，不允许从远端应答推断。
     * @param initial_workers 已确认的原始成员，仅用于核对不变的预热记录。当前组仍逐卡检查。
     * @return 身份一致时正常返回，否则抛出异常，由调用方回收本次会话。
     */"""
    expected = "decode_cuda_graph" if cuda_graph else "eager"
    if (report.get("backend") != qwen35_backend(devices, cuda_graph=cuda_graph, family=family,
                                                  expert_routing=expert_routing)
            or report.get("model_type") != SESSION_EXECUTORS[family] or report.get("execution") != expected):
        if family in BATCH_EXECUTORS:
            raise RuntimeError(f"unexpected scheduled {BATCH_EXECUTORS[family]} executor or execution mode")
        raise RuntimeError("unexpected Qwen3.5 executor or execution mode")
    if cuda_graph:
        if report.get("cuda_graph_padding", True) is not cuda_graph_padding:
            raise RuntimeError("Qwen3.5 graph padding mismatch")
    if expert_routing is not None:
        if (any(type(report.get(k)) is not int or report[k] != len(devices) for k in ("attention_dp", "ep"))
                or report.get("dp_routing") != expert_routing):
            raise RuntimeError("invalid Qwen3.5 expert topology or routing")
    elif any(k in report for k in ("attention_dp", "ep", "dp_routing")):
        raise RuntimeError("unexpected expert topology on ordinary TP")
    pid = report.get("coordinator_pid")
    if type(pid) is not int or not 0 < pid <= 2147483647 or pid != coordinator_pid or pid == os.getpid():
        raise RuntimeError("invalid Qwen3.5 coordinator identity")

    workers = report.get("workers")
    check_workers(workers, devices, coordinator_pid=pid)
    totals = []
    for worker in workers:
        if len(devices) > 1:
            total = worker.get("device_total_bytes")
            if (not isinstance(total, str) or not 1 <= len(total) <= 20 or not total.isascii()
                    or not total.isdecimal() or not 0 < int(total) < 1 << 64
                    or not isinstance(worker.get("gpu"), str) or not worker["gpu"]):
                raise RuntimeError("invalid Qwen3.5 worker profile")
            totals.append(int(total))
        if live:
            try:
                group = os.getpgid(worker["pid"])
            except OSError as error:
                raise RuntimeError("Qwen3.5 worker process unavailable") from error
            if group != pid:
                raise RuntimeError("Qwen3.5 worker outside coordinator process group")
    actual = report.get("gpu_memory_utilization", str(DEFAULT_GPU_MEMORY_UTILIZATION))
    try:
        matches = isinstance(actual, str) and float(actual) == utilization
    except ValueError:
        matches = False
    if not matches:
        raise RuntimeError("Qwen3.5 GPU memory utilization mismatch")
    continuous = report.get("continuous_batching", 0)
    if (type(continuous) is not int or continuous not in (0, 1) or
            (max_batch > 1 and not continuous) or (continuous and "startup_attempts" not in report)):
        raise RuntimeError("invalid Qwen3.5 startup schedule continuous batching capability")
    if totals and ("startup_attempts" not in report or "gpu_memory_utilization" not in report):
        raise RuntimeError("missing Qwen3.5 multi-worker startup evidence")
    if online or max_batch != -1 or max_batched_tokens != -1 or "startup_candidate" in report or "startup_attempts" in report:
        candidate = report.get("startup_candidate")
        if not isinstance(candidate, dict) or candidate.get("mode") != ("online" if online else "offline"):
            raise RuntimeError("Qwen3.5 startup schedule mode mismatch")
        total = candidate.get("device_total_bytes")
        if (not isinstance(total, str) or not 1 <= len(total) <= 20 or not total.isascii() or
                not total.isdecimal() or not 0 < int(total) < 1 << 64 or (totals and int(total) != min(totals)) or
                any(type(candidate.get(k)) is not int or not 0 < candidate[k] <= 2147483647
                    for k in ("max_batch", "max_batched_tokens"))):
            raise RuntimeError("invalid Qwen3.5 startup candidate")
        if (candidate["max_batch"] > candidate["max_batched_tokens"] or
                (max_batch != -1 and candidate["max_batch"] != max_batch) or
                (max_batched_tokens != -1 and candidate["max_batched_tokens"] != max_batched_tokens)):
            raise RuntimeError("Qwen3.5 startup schedule limits mismatch")
        if "startup_attempts" in report:
            startup = report if initial_workers is None else dict(report, workers=initial_workers)
            check_startup_attempts(startup, chunked_prefill_size, max_batched_tokens, max_batch)

    if family in BATCH_EXECUTORS and (continuous != 1 or "startup_attempts" not in report or
            "model_features" not in report or "prefix_cache" in report or mtp):
        raise RuntimeError(f"incomplete scheduled {BATCH_EXECUTORS[family]} startup report")
    if family == QWEN35_MOE_BACKEND and ("startup_attempts" not in report or "model_features" not in report or
                                       (expert_routing is not None and mtp)):
        raise RuntimeError("incomplete or unsupported Qwen3.5 MoE startup report")
    if cuda_graph or mtp or "mtp" in report or "mtp_limit" in report or "model_features" in report:
        slots = report["startup_attempts"][-1]["max_batch"] if "startup_attempts" in report else 1
        try:
            check_model_features(report.get("model_features"), len(devices), graph=cuda_graph,
                                 padding=cuda_graph_padding, slots=slots)
        except RuntimeError as error:
            if cuda_graph:
                raise RuntimeError("missing or inconsistent Qwen3.5 Decode Graph capability") from error
            raise
        check_mtp_report(report, mtp)
        moe = family == QWEN35_MOE_BACKEND
        tiers = None
        for rank, names in enumerate(report["model_features"]["ranks"]):
            if ("expert_parallel" in names) != (moe and expert_routing is not None):
                raise RuntimeError(f"inconsistent Qwen3.5 expert capabilities at rank {rank}")

            # 单卡误报的功能会从交集中消失。与加载配置绑定的能力必须逐卡核对。
            prefix = "prefix_cache" in names
            host = "host_prefix" in names
            disk = "disk_prefix" in names
            missing_release = slots > 1 and "preempt_release" not in names
            if family in BATCH_EXECUTORS and (prefix or host or disk or "preempt_release" not in names or
                    "random_sampling" not in names or "single_request" in names or "host_logits" in names or
                    ("moe" in names) != (family == QWEN2_MOE_BATCH_BACKEND)):
                raise RuntimeError(f"invalid scheduled {BATCH_EXECUTORS[family]} capability report at rank {rank}")
            if moe and (prefix != ("prefix_cache" in report) or missing_release):
                raise RuntimeError(f"invalid Qwen3.5 MoE capability report at rank {rank}")
            if (missing_release or (host and not prefix) or (disk and not host) or
                    (tiers is not None and (prefix, host, disk) != tiers)):
                raise RuntimeError(f"invalid model features at rank {rank}")
            tiers = (prefix, host, disk)


def valid_repeat_penalty(value):
    """/** 请求使用 FP32 重复惩罚，排除布尔值、溢出及舍入后为零的值。 */"""
    return type(value) in (int, float) and 2.0**-150 < value <= float.fromhex("0x1.fffffep+127")


def validate_request(request, vocab, *, coordinator_length_check=False):
    """拒绝越界输入；不截断 Prompt，不改变 EOS 或采样参数。"""
    for name in ("max_new_tokens", "top_k", "seed"):
        value = request[name]
        if type(value) is not int or not 0 <= value <= 4294967295:
            raise ValueError(f"{name} must be uint32")
    ids = request["token_ids"]
    # 协商了容量回执的会话交给 C++ 依次检查最低驻留量和上下文，保留两种错误的区别。
    if not ids or (not coordinator_length_check and len(ids) > MAX_PROMPT_TOKENS):
        raise ValueError(f"Prompt contains {len(ids)} tokens including chat template; supported range is 1..{MAX_PROMPT_TOKENS}")
    if request["max_new_tokens"] < 1 or (not coordinator_length_check and
                                         len(ids) + request["max_new_tokens"] - 1 > MAX_CONTEXT_TOKENS):
        raise ValueError(f"max_new_tokens must be positive and prompt + max_new_tokens - 1 <= {MAX_CONTEXT_TOKENS}")
    stops = request.get("stop_token_ids", [])
    if not isinstance(stops, list):
        raise ValueError("stop_token_ids must be a list")
    for token in ids + request["eos_token_ids"] + stops:
        if type(token) is not int or not 0 <= token < vocab:
            raise ValueError(f"token ID outside model vocabulary: {token}")
    if not valid_repeat_penalty(request.get("repeat_penalty", 1.0)):
        raise ValueError("repeat_penalty must be a finite positive FP32 value")
    temperature, top_p = request["temperature"], request["top_p"]
    if (type(temperature) not in (float, int) or type(top_p) not in (float, int) or
            not 0 <= temperature <= sys.float_info.max or not 0 < top_p <= 1):
        raise ValueError("temperature must be finite >=0; top_p must be in (0,1]")


def prepare_request(model, tokenizer, prompt, *, raw=False, thinking=False, max_new_tokens=32,
                    temperature=0.0, top_k=0, top_p=1.0, seed=0, eos_ids=None, ignore_eos=False,
                    messages=None, coordinator_length_check=False, stop_token_ids=None, repeat_penalty=1.0):
    """复用本地模型的聊天模板和 EOS 配置，保存实际送入模型的完整 token ID。"""
    config = json.loads((model / "config.json").read_text())
    if config.get("model_type") not in ('qwen3', 'qwen2_moe', 'qwen3_5', *MOE_TYPES):
        raise ValueError('unsupported process text model')
    config = text_config(config)
    # 当前进程入口只把文本编码成 Token。先检查原始消息，避免模板跳过图片等未支持的输入。
    if messages is not None:
        if (raw or not isinstance(messages, (tuple, list)) or not messages or
                any(not isinstance(item, dict) or set(item) != {"role", "content"} or
                    not isinstance(item["content"], str) for item in messages)):
            raise ValueError("process text model requires text-only chat messages")
    elif not isinstance(prompt, str):
        raise ValueError("process text model requires a text prompt")

    if raw:
        ids = tokenizer.encode(prompt, add_special_tokens=False)
    else:
        if not tokenizer.chat_template:
            template = model / "chat_template.jinja"
            if template.is_file():
                tokenizer.chat_template = template.read_text()
            else:
                raise ValueError("model has no chat template; use --raw only for raw completion")
        # 显式返回 token 列表，避免新版默认 BatchEncoding 被 list() 转成字段名。
        ids = tokenizer.apply_chat_template(messages if messages is not None else [dict(role="user", content=prompt)],
            tokenize=True, return_dict=False,
            add_generation_prompt=True, enable_thinking=thinking)

    eos = []
    if not ignore_eos:
        if eos_ids is not None:
            eos = list(eos_ids)
        else:
            generation_path = model / "generation_config.json"
            generation = json.loads(generation_path.read_text()) if generation_path.is_file() else {}
            configured = generation.get("eos_token_id", config.get("eos_token_id"))
            if configured is not None:
                eos.extend(configured if isinstance(configured, list) else [configured])
            if tokenizer.eos_token_id is not None:
                eos.append(tokenizer.eos_token_id)
            if not eos:
                raise ValueError("model has no EOS ID; specify --eos-token-id or --ignore-eos")
    request = dict(token_ids=list(ids), max_new_tokens=max_new_tokens, temperature=temperature,
        top_k=top_k, top_p=top_p, seed=seed, eos_token_ids=list(dict.fromkeys(eos)))
    if not valid_repeat_penalty(repeat_penalty):
        raise ValueError("repeat_penalty must be a finite positive FP32 value")
    if repeat_penalty != 1:
        request["repeat_penalty"] = repeat_penalty
    if stop_token_ids is not None:
        if not isinstance(stop_token_ids, (tuple, list)):
            raise ValueError("stop_token_ids must be a list")
        request["stop_token_ids"] = list(stop_token_ids)
    validate_request(request, config["vocab_size"], coordinator_length_check=coordinator_length_check)
    if not coordinator_length_check:
        native = config.get("max_position_embeddings", LEGACY_CONTEXT)
        if type(native) is not int or native <= 0:
            raise ValueError("invalid max_position_embeddings")
        if len(ids) + max_new_tokens - 1 > native:
            raise ValueError(f"prompt + max_new_tokens - 1 exceeds model context {native}")
    return request


def check_generation_stop(request, report, *, vocab_size, require_steps=False):
    """/**
     * 按原请求核对已接受序列和最终原因。不能将首个停止位置之后的 Token 当成有效输出。
     * @param request 已提交的固定请求参数。
     * @param report 单次或常驻会话的成功回执，原始序列保留触发停止的采样 ID。
     * @param vocab_size 启动时确定的文本词表大小，所有 TP 分片共用全局 Token 编号。
     * @param require_steps 单次 Qwen3.5 入口要求回传逐步记录。旧会话可同时省略准入标记和逐步记录。
     */"""
    ids = report.get("token_ids")
    limit = request.get("max_new_tokens", 32)
    if (not isinstance(ids, list) or not 1 <= len(ids) <= limit or
            any(type(token) is not int or not 0 <= token < vocab_size for token in ids)):
        raise RuntimeError("invalid session generated output")
    reason = token_finish(request, ids[-1]) or "length"
    if (report.get("finish_reason") != reason or (reason == "length" and len(ids) != limit)
            or any(token_finish(request, token) for token in ids[:-1])):
        raise RuntimeError("invalid session stopping condition")

    if report.get("admitted", True) is not True:
        raise RuntimeError("invalid generation admission")
    if require_steps or "admitted" in report or "steps" in report:
        steps = report.get("steps")
        if (not isinstance(steps, list) or len(steps) != len(ids) or
                any(not isinstance(step, dict) or type(step.get("token_id")) is not int or step["token_id"] != token
                    for step, token in zip(steps, ids))):
            raise RuntimeError("invalid generation steps")


def visible_tokens(request, report):
    """/** 仅在文本解码前去除指定停止符，原始结果、事件及用量仍包含这一步。 */"""
    ids = report["token_ids"]
    return ids[:-1] if ids and ids[-1] in request.get("stop_token_ids", ()) else ids


def parse_report(text):
    """允许 NCCL 前置日志，但不允许跳过损坏的 JSON 而误识别嵌套 PASS。"""
    offset = 0
    for line in text.splitlines(keepends=True):
        stripped = line.lstrip()
        if stripped.startswith("{"):
            return decode_session_object(text[offset + len(line) - len(stripped):])
        offset += len(line)
    raise ValueError("no generation JSON report")


def run_native(binary, worker, model, request, devices, output, timeout=1800, *,
               utilization=DEFAULT_GPU_MEMORY_UTILIZATION, max_batch=-1, max_batched_tokens=-1,
               cuda_graph=False, cuda_graph_padding=True, mtp=0, max_context_length=-1):
    """运行同一个正式生成程序；文件记录输出，超时/中断终止整个进程组。"""
    request = generation_wire_request(request)
    (output / "request.json").write_text(json.dumps(request, ensure_ascii=False, allow_nan=False))
    command = [str(binary), "--worker", str(worker), "--model", str(model),
               "--request", str(output / "request.json"), "--devices", devices]
    family, model_type, vocab_size = model_output_spec(model)
    expected = family
    utilization = gpu_memory_utilization(family, utilization)
    if type(max_context_length) is not int or (max_context_length != -1 and not 1 <= max_context_length <= MAX_CONTEXT_TOKENS):
        raise ValueError("invalid max_context_length")
    if max_context_length > 0:
        command += ["--max-context-length", str(max_context_length)]
    command += schedule_arguments(family, max_batch, max_batched_tokens)
    command += graph_arguments(family, cuda_graph, cuda_graph_padding)
    command += mtp_arguments(family, mtp)
    selected = list(map(int, devices.split(",")))
    if family in QWEN35_EXECUTORS:
        expected = qwen35_backend(selected, cuda_graph=cuda_graph, family=family)
        command += ["--model-type", QWEN35_EXECUTORS[family]]
        if utilization != DEFAULT_GPU_MEMORY_UTILIZATION:
            command += ["--gpu-memory-utilization", str(utilization)]
    (output / "command.txt").write_text(shlex.join(command) + "\n")
    with (output / "native.stdout.log").open("wb") as stdout, (output / "native.stderr.log").open("wb") as stderr:
        with isolated_process(command, stdout=stdout, stderr=stderr) as process:
            code = wait_case(process, timeout)
    report = parse_report((output / "native.stdout.log").read_text())
    if code != 0 or report.get("status") != "PASS" or report.get("backend") != expected:
        raise RuntimeError(f"generation exit={code}: {report.get('error', 'invalid backend/status')}; logs: {output}")
    if max_context_length > 0 and report.get("context_limit") != max_context_length:
        raise RuntimeError("coordinator did not confirm the requested context limit")
    if family in QWEN35_EXECUTORS:
        check_qwen35_process(report, selected, process.pid, live=False, family=family, cuda_graph=cuda_graph,
                            cuda_graph_padding=cuda_graph_padding, mtp=mtp,
                            utilization=utilization, max_batch=max_batch, max_batched_tokens=max_batched_tokens)
    else:
        check_workers(report.get("workers"), selected)
        check_compat_features(report, model_type, len(selected), graph=cuda_graph, prefix=False)
    # 兼容入口与统一执行器都要独立核实两次归还，不能用卸载成功覆盖生成结束时的占用。
    for key in ("cache_after_generate", "cache_after_unload"):
        check_empty_cache(report.get(key), len(selected), legacy=family not in QWEN35_EXECUTORS)
    if family not in QWEN35_EXECUTORS and cuda_graph:
        from .tp_graph import validate_graph
        if report.get("execution") != "decode_cuda_graph":
            raise RuntimeError("CUDA Graph execution mode mismatch")
        validate_graph(report.get("graph"), len(selected), True)
        validate_graph(report.get("graph_after_unload"), len(selected), True)
    if not matches_generation_request(request, report.get("request")) or report.get("shutdown_complete") is not True:
        raise RuntimeError("generation request mismatch or incomplete shutdown")
    check_generation_stop(request, report, vocab_size=vocab_size, require_steps=family in QWEN35_EXECUTORS)
    return report


def run_interactive(args, tokenizer, output):
    from .qwen3_process_session import Qwen3ProcessSession, GenerationRejected

    count, failures = 0, 0
    with Qwen3ProcessSession(args.binary, args.worker, args.model, args.devices, output / "session",
                             utilization=args.gpu_memory_utilization, max_batch=args.max_batch,
                             max_batched_tokens=args.max_batched_tokens, cuda_graph=args.cuda_graph,
                             cuda_graph_padding=args.cuda_graph_padding, mtp=args.mtp, max_context_length=args.max_context_length) as session:
        print("模型已加载。每行一个独立请求，Ctrl-D 退出；不自动保留对话历史。", file=sys.stderr)
        for line in sys.stdin:
            prompt = line.rstrip("\r\n")
            if not prompt.strip():
                continue
            count += 1
            item = dict(status="FAIL", prompt=prompt)
            try:
                request = prepare_request(args.model.resolve(), tokenizer, prompt, raw=args.raw,
                    thinking=args.thinking, max_new_tokens=args.max_new_tokens, temperature=args.temperature,
                    top_k=args.top_k, top_p=args.top_p, seed=args.seed, eos_ids=args.eos_token_id,
                    ignore_eos=args.ignore_eos, stop_token_ids=getattr(args, "stop_token_id", None),
                    repeat_penalty=getattr(args, "repeat_penalty", 1.0))
                report = session.generate(request)
                text = tokenizer.decode(visible_tokens(request, report), skip_special_tokens=True,
                                        clean_up_tokenization_spaces=False)
                item.update(status="PASS", text=text, native=report)
                print(text, flush=True)
                print(f"request={count}, finish={report['finish_reason']}, tokens={len(report['token_ids'])}", file=sys.stderr)
            except (ValueError, GenerationRejected) as error:
                failures += 1
                item["status"] = "FAIL"
                item["error"] = f"{type(error).__name__}: {error}"
                print(f"request={count}, FAIL: {item['error']}", file=sys.stderr)
                if session.state != "ready":
                    raise
            except BaseException as error:
                item.update(status="FAIL", error=f"{type(error).__name__}: {error}")
                raise
            finally:
                (output / f"text-{count:06d}.json").write_text(json.dumps(item, ensure_ascii=False, indent=2))
    print(f"requests={count}, failed={failures}, logs={output}", file=sys.stderr)
    return dict(status="FAIL" if failures else "PASS", requests=count, failed_requests=failures,
                shutdown_complete=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prompt")
    mode.add_argument("--interactive", action="store_true", help="常驻模型，每行独立请求，EOF 退出")
    parser.add_argument("--binary", type=Path, default=ROOT / "build-process-tp-cu126/weaveinfer_tp_generate")
    parser.add_argument("--worker", type=Path, default=ROOT / "build-process-tp-cu126/weaveinfer_tp_worker")
    parser.add_argument("--devices", help="逻辑设备列表，Qwen3.5 稠密模型需显式指定")
    parser.add_argument("--mtp", type=int, default=0, help="每请求每轮预测上限，0 关闭，正数要求执行器支持")
    parser.add_argument("--no-cuda-graph-padding", dest="cuda_graph_padding", action="store_false",
                        help="仅按实际批次精确选图")
    parser.add_argument("--cuda-graph", action="store_true", help="显式启用普通 Decode 图，Qwen3.5 稠密模型按 TP 组共同规格执行")
    parser.add_argument("--gpu-memory-utilization", type=float, default=DEFAULT_GPU_MEMORY_UTILIZATION)
    parser.add_argument("--max_batch", "--max-batch", type=int, default=-1)
    parser.add_argument("--max_context_length", "--max-context-length", type=int, default=-1)
    parser.add_argument("--max_batched_tokens", "--max-batched-tokens", type=int, default=-1)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-k", type=int, default=0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--repeat-penalty", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--raw", action="store_true")
    parser.add_argument("--thinking", action="store_true")
    stop = parser.add_mutually_exclusive_group()
    stop.add_argument("--eos-token-id", type=int, action="append")
    stop.add_argument("--ignore-eos", action="store_true")
    parser.add_argument("--stop-token-id", type=int, action="append", help="指定停止 ID，可重复传入，独立于模型 EOS")
    parser.add_argument("--output", type=Path, default=Path("generation-results"), help="日志根目录；每次创建独立子目录")
    args = parser.parse_args()
    output = args.output.resolve() / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:8])
    output.mkdir(parents=True)
    result = dict(status="FAIL", command=shlex.join(sys.argv), prompt=args.prompt,
                  raw=args.raw, thinking=args.thinking, model=str(args.model.resolve()))
    try:
        if args.devices is None:
            if model_backend(args.model.resolve()) in QWEN35_EXECUTORS:
                raise ValueError("Qwen3.5 requires explicit --devices")
            args.devices = "0,1"
        # 只需要 tokenizer；禁止由此加载 torch 模型或下载远程代码。
        os.environ.setdefault("USE_TORCH", "0")
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(str(args.model.resolve()), local_files_only=True, trust_remote_code=False)
        if args.interactive:
            result.update(run_interactive(args, tokenizer, output))
            return 0 if result["status"] == "PASS" else 1
        request = prepare_request(args.model.resolve(), tokenizer, args.prompt, raw=args.raw,
            thinking=args.thinking, max_new_tokens=args.max_new_tokens, temperature=args.temperature,
            top_k=args.top_k, top_p=args.top_p, seed=args.seed, eos_ids=args.eos_token_id, ignore_eos=args.ignore_eos,
            stop_token_ids=args.stop_token_id, repeat_penalty=args.repeat_penalty)
        report = run_native(args.binary.resolve(), args.worker.resolve(), args.model.resolve(), request, args.devices, output,
                            utilization=args.gpu_memory_utilization, max_batch=args.max_batch,
                            max_batched_tokens=args.max_batched_tokens, cuda_graph=args.cuda_graph,
                            cuda_graph_padding=args.cuda_graph_padding, mtp=args.mtp, max_context_length=args.max_context_length)
        ids = report["token_ids"]
        text = tokenizer.decode(visible_tokens(request, report), skip_special_tokens=True,
                                clean_up_tokenization_spaces=False)
        result.update(status="PASS", text=text, native=report)
        print(text)
        print(f"finish={report['finish_reason']}, tokens={len(ids)}, logs={output}", file=sys.stderr)
    except Exception as error:
        result["status"] = "FAIL"
        result["error"] = f"{type(error).__name__}: {error}"
        print(f"FAIL: {result['error']}\nlogs={output}", file=sys.stderr)
    finally:
        (output / "response.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())

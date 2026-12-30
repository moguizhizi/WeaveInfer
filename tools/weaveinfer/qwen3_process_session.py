"""常驻多进程 TP 客户端。支持同一会话提交多个请求，兼容旧版串行协议。"""

from contextlib import ExitStack
import copy
import json
import math
import os
from pathlib import Path
import select
import shlex
import socket
import struct
import threading
import time
import warnings
import uuid

from . import process_admission
from .tp_process_utils import isolated_process, wait_case
from .tp_graph import validate_graph, validate_allreduce, validate_prefix, validate_prefix_directory
from .tp_load import validate_load
from .tp_session_io import (SessionResponses, decode_session_object, encode_session_frame,
                            generation_wire_request, matches_generation_request)
from . import worker_recovery
from .qwen3_limits import LEGACY_CONTEXT, MAX_CONTEXT_TOKENS
from .qwen3_process_chat import (BACKEND, SESSION_EXECUTORS, BATCH_EXECUTORS, QWEN3_BATCH_BACKEND,
                                 QWEN2_MOE_BATCH_BACKEND, QWEN35_MOE_BACKEND, DEFAULT_GPU_MEMORY_UTILIZATION,
                                 check_qwen35_process, gpu_memory_utilization, model_output_spec, qwen35_backend,
                                 check_compat_features, check_workers, check_empty_cache,
                                 check_generation_stop, token_finish,
                                 check_model_features, graph_arguments, mtp_arguments, schedule_arguments)

EMPTY = dict(active=False, tokens=0, capacity=0, device_bytes=0)


class GenerationRejected(RuntimeError):
    """单个请求被拒绝且 KV 已清理；同一会话可以继续处理下一个请求。"""

    def __init__(self, report, context_limit=LEGACY_CONTEXT):
        self.context_limit = context_limit  # 绑定拒绝发生时的副本上限，不能由共享页池大小推导。
        self.report = report
        super().__init__(report.get("error", "generation rejected"))


class GenerationInterrupted(GenerationRejected):
    """/** 故障前的生成被中断，原始回执记录已输出的步骤。已恢复的会话仍可接单。 */"""


class GenerationCancelled(GenerationRejected):
    """当前请求已在计算边界取消并释放 KV，模型和 worker 继续驻留。"""


class GenerationTimedOut(GenerationRejected):
    """/** 协调器确认本请求已到期且无遗留占用。原始应答由继承的 report 持有，会话仍可复用。 */"""


class GenerationCleanupError(RuntimeError):
    """/** 协调器未确认资源归还。保留原始请求报告，调用方不得按普通取消复用会话。 */"""

    def __init__(self, report):
        self.report = report  # 本次失败的最终应答，同时保留主错误、已确定的结束原因和归还异常。
        super().__init__(f"session failed: {report['error']} (request cleanup failed)")


def _capacity_evidence(capacity, load, expert):
    """/**
     * 从握手或重建时已校验的静态容量和负载构造本组只读快照，组内后续占用变化不影响裁决。
     * @param capacity 就绪回执的共同上限，无常驻容量协议时为空。
     * @param load 已按逻辑 Rank 核实的空闲负载。EP 必须提供逐卡总量。
     * @param expert 是否仅在归属卡保留请求状态。
     * @return 只保留已核实的字段，逐卡上限来自负载，不能信任应答自行指定的可选卡。
     */"""
    if capacity is None:
        return None
    snapshot = dict(page_tokens=capacity["page_tokens"], max_available_pages=capacity["max_available_pages"])
    if expert:
        snapshot["expert_pages"] = tuple(worker["total_pages"] for worker in load["workers"])
    return snapshot


def _check_kv_rejection(result, request, capacity):
    """/** 核对协调器的容量拒绝证据，禁止把缺页等待、一般参数错误或协议损坏当作永久超限。 */"""
    exceeded = result.get("error") == "kv_cache_capacity_exceeded"
    if not exceeded and "kv_rejection" not in result:
        return
    evidence = result.get("kv_rejection")
    restarted = result.get("worker_recovery", {}).get("kind") == "capacity"
    if (not exceeded or not capacity or not isinstance(evidence, dict) or result.get("admitted") is not restarted
            or result.get("cancelled") is not False or result.get("steps") != [] or result.get("status") != "FAIL"
            or result.get("reusable") is not True or "request_cleanup" in result or "token_ids" in result
            or "cache_after_generate" in result or ("worker_recovery" in result and not restarted)
            or ("request" in result and not matches_generation_request(request, result["request"]))
            or (restarted and ("request" not in result or result.get("finish_reason") != "error"))):
        raise RuntimeError("invalid KV rejection result")
    tokens = len(request["token_ids"])
    size = capacity["page_tokens"]
    maximum = max(capacity["expert_pages"]) if "expert_pages" in capacity else capacity["max_available_pages"]
    expected = dict(input_tokens=tokens, required_pages=(tokens + size - 1) // size,
                    max_available_pages=maximum, max_supported_input_tokens=maximum * size)
    if (evidence != expected or any(type(value) is not int for value in evidence.values())
            or evidence["required_pages"] <= maximum):
        raise RuntimeError("inconsistent KV rejection evidence")


def _check_cleanup(result, expected_uuid):
    """/**
     * 仅解析协调器单独上报的归还故障。故障和格式异常均由会话异常路径隔离。
     * @param result 已匹配本次会话序号、后端及 Worker 身份的最终应答。
     * @param expected_uuid 公共协议下发的内部 UUID，旧协议由协调器分配，传入 None。
     */"""
    info = result["request_cleanup"]
    if (not isinstance(info, dict) or result.get("status") != "FAIL" or result.get("reusable") is not False
            or not isinstance(result.get("error"), str) or not isinstance(info.get("error"), str)
            or info.get("finish_reason") not in ("eos", "length", "stop", "cancelled", "timeout", "error")
            or result.get("cancelled", False) is not (info["finish_reason"] == "cancelled")):
        raise RuntimeError("invalid request cleanup report")

    key, generation = info.get("uuid"), info.get("generation")
    if (not isinstance(key, str) or len(key) != 32 or any(c not in "0123456789abcdef" for c in key)
            or uuid.UUID(hex=key).version != 4 or (expected_uuid is not None and key != expected_uuid)
            or not isinstance(generation, str) or not 1 <= len(generation) <= 20 or generation.startswith("0")
            or not generation.isascii() or not generation.isdecimal() or int(generation) >= (1 << 64)):
        raise RuntimeError("invalid request cleanup identity")
    raise GenerationCleanupError(result)


def _valid_stopped_progress(result, request, vocab_size):
    """/**
     * 校验原生执行端已交付的有效前缀，禁止在终止回执中附带新的生成结果。
     * 组故障只能中断尚可继续的生成。已经进入收尾的请求保留原裁决，包括同一步的取消和超时。
     * @param result 已核对序号与 UUID 的终止应答。
     * @param request 原始生成参数，供核对步数上限和停止 Token。
     * @param vocab_size 启动时读取的文本词表大小，已交付的每步均须使用有效全局 ID。
     * @return 仅允许已准入请求保留合法的逐步记录。
     */"""
    steps = result.get("steps")
    if not isinstance(steps, list):
        return False
    interrupted = result.get("error") == worker_recovery.INTERRUPTED
    limit = request.get("max_new_tokens", 32)
    if interrupted and (type(limit) is not int or len(steps) >= limit):
        return False

    return (result.get("status") == "FAIL" and type(result.get("admitted")) is bool
            and "token_ids" not in result and "kv_rejection" not in result and "cache_after_generate" not in result
            and (result["admitted"] or not steps) and (not steps or len(steps) <= limit)
            and all(isinstance(step, dict) and type(step.get("token_id")) is int
                    and 0 <= step["token_id"] < vocab_size for step in steps)
            and not any(token_finish(request, step["token_id"]) for step in (steps if interrupted else steps[:-1])))


def _check_generation_rejection(result, request, vocab_size):
    """/**
     * 区分入队前拒绝与执行中失败，只有符合原提交的请求级错误才允许复用会话。
     * @param result 连续批处理的可复用失败回执，容量拒绝、取消和超时已由专门规则核验。
     * @param request 本次提交的原始参数。入队前可能因参数非法被拒绝，此时没有计算步骤。
     * @param vocab_size 本会话固定的文本词表大小。
     */"""
    if ("kv_rejection" in result or result.get("cancelled") is True or result.get("finish_reason") == "timeout"):
        return
    before_queue = result.get("admitted") is False and "request" not in result and "finish_reason" not in result
    error = result.get("error")
    if (not isinstance(error, str) or not error.strip() or result.get("cancelled") is not False
            or not _valid_stopped_progress(result, request, vocab_size)
            or (not before_queue and (result.get("finish_reason") != "error"
                                      or not matches_generation_request(request, result.get("request"))))):
        raise RuntimeError("invalid generation rejection")


def _check_kv_growth(result, request, capacity, vocab_size):
    """/**
     * 核对常驻页耗尽时已交付的采样步，禁止将临时缺页或首次拒绝当作已准入请求的增长错误。
     * @param result 已匹配身份和执行后端的回执，资源归还状态仍由公共会话核对。
     * @param request 原始请求，至少已交付一步且尚未命中停止条件。
     * @param capacity 就绪回执的单池上限，不使用当前空闲量或用户指定的最大生成量推算页数。
     * @param vocab_size 本会话固定的文本词表大小。
     */"""
    if result.get("error") != "next generation step exceeds resident KV capacity":
        if "kv_growth_rank" in result:
            raise RuntimeError("unexpected KV growth owner")
        return
    if (not capacity or result.get("finish_reason") != "error" or result.get("admitted") is not True
            or result.get("cancelled") is not False or not matches_generation_request(request, result.get("request"))
            or not _valid_stopped_progress(result, request, vocab_size)):
        raise RuntimeError("invalid KV growth result")
    steps = result["steps"]
    maximum = capacity["max_available_pages"]
    if "expert_pages" in capacity:
        rank = result.get("kv_growth_rank")
        if type(rank) is not int or not 0 <= rank < len(capacity["expert_pages"]):
            raise RuntimeError("invalid EP KV growth owner")
        maximum = capacity["expert_pages"][rank]
    elif "kv_growth_rank" in result:
        raise RuntimeError("unexpected KV growth owner")
    limit = capacity["page_tokens"] * maximum
    if (not steps or len(steps) >= request.get("max_new_tokens", 32)
            or token_finish(request, steps[-1]["token_id"])
            or len(request["token_ids"]) + len(steps) != limit + 1):
        raise RuntimeError("inconsistent KV growth evidence")


def _check_cancelled(result, request, sent, vocab_size):
    """/**
     * 连续批处理仅接受本次提交实际发出的取消。旧版入队前回执可以省略原始请求和结束原因。
     * @param result 归还故障另行隔离，普通回执随后仍须检查资源已清空和流式记录一致。
     * @param request 当前调用的生成参数。
     * @param sent 当前序号和 UUID 的取消帧已成功写入，包含回调异常触发的取消。
     * @param vocab_size 本会话固定的文本词表大小。
     */"""
    flag = result.get("cancelled", False)
    if (flag is False and result.get("finish_reason") != "cancelled"
            and result.get("error") not in ("generation cancelled", "request cancelled")):
        return
    if (flag is not True or not sent or not _valid_stopped_progress(result, request, vocab_size)
            or result.get("finish_reason", "cancelled") != "cancelled"
            or result.get("error") not in ("generation cancelled", "request cancelled")
            or ((result["admitted"] or "request" in result or "finish_reason" in result)
                and not matches_generation_request(request, result.get("request")))):
        raise RuntimeError("invalid request cancellation receipt")


def _check_timeout(result, request, deadline_ns, vocab_size):
    """/**
     * 核对已关联请求的到期回执。缺失、提前或矛盾的证据会触发会话隔离。
     * @param result 已匹配通信序号和请求 UUID 的最终应答。资源归还证据另行校验。
     * @param request 本次生成输入，尚未准入的请求不能带计算结果。
     * @param deadline_ns 服务入口的绝对单调纳秒时限，None 表示没有发送。
     * @param vocab_size 本会话固定的文本词表大小。
     */"""
    timed_out = result.get("finish_reason") == "timeout"
    error = result.get("error") == "request deadline exceeded"
    if not timed_out and not error and "deadline_ns" not in result:
        return
    if (not timed_out or not error or deadline_ns is None or result.get("deadline_ns") != str(deadline_ns)
            or time.monotonic_ns() < deadline_ns or result.get("cancelled") is not False
            or not matches_generation_request(request, result.get("request"))
            or not _valid_stopped_progress(result, request, vocab_size)):
        raise RuntimeError("invalid request deadline receipt")


class GenerationObserverError(RuntimeError):
    """Token 回调失败；已取消并读完原生结果，确认 KV 为空后保留会话。"""

    def __init__(self, report, error):
        self.report = report
        super().__init__(f"token observer failed: {type(error).__name__}: {error}")


class Qwen3ProcessSession:
    """/** 会话独占原生进程组和套接字。各调用独立等待，通信失败时回收整组，不自动重试。 */"""

    def __init__(self, binary, worker, model, devices, output, *, timeout=1800, trace=False, cuda_graph=False,
                 custom_allreduce=False, prefix_cache=False, environment=None, request_log=True, page_size=-1,
                 cache_tokens=-1, max_context_length=-1, chunked_prefill_size=-1, utilization=DEFAULT_GPU_MEMORY_UTILIZATION, online=False,
                 max_batch=-1, max_batched_tokens=-1, scheduling_policy="fcfs", admission_lookahead=8,
                 waiting_protection_ms=5000, snapshot_tokens=None, snapshot_pages=-1,
                 worker_restart_limit=None, worker_restart_interval_ms=None, cuda_graph_padding=True, mtp=0,
                 expert_routing=None, qwen3_batch=False, qwen2_moe_batch=False,
                 release_retry_limit=None, release_retry_interval_ms=None):
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("session timeout must be finite and positive")
        device_ids = [int(value) for value in devices.split(",")]
        if not device_ids or min(device_ids) < 0 or len(set(device_ids)) != len(device_ids):
            raise ValueError("devices must be distinct nonnegative indices")
        self.binary, self.worker, self.model = (Path(value).resolve() for value in (binary, worker, model))
        self.devices = device_ids
        # 启动前固定模型身份与全局词表上界，重建工作进程不得改变正在交付的 Token 编号范围。
        family, self._model_type, self._vocab_size = model_output_spec(self.model)
        if type(qwen3_batch) is not bool or (qwen3_batch and self._model_type != "qwen3"):
            raise ValueError("qwen3_batch requires a dense Qwen3 model and a boolean switch")
        if type(qwen2_moe_batch) is not bool or (qwen2_moe_batch and self._model_type != "qwen2_moe"):
            raise ValueError("qwen2_moe_batch requires a Qwen2 MoE model and a boolean switch")
        if qwen3_batch or qwen2_moe_batch:
            if prefix_cache or cuda_graph or custom_allreduce or mtp:
                raise ValueError("scheduled TP requires Eager without prefix cache, custom allreduce or MTP")
            family = QWEN3_BATCH_BACKEND if qwen3_batch else QWEN2_MOE_BATCH_BACKEND
        self._family = family  # 从模型配置及显式入口固定，启动、重建和关停都要核对。
        self._uses_executor = family in SESSION_EXECUTORS  # 只决定公共消息格式，不选择模型内部计算。
        self._expert_routing = expert_routing  # 本次进程组的固定路由，None 表示普通单卡或 TP。
        if expert_routing is not None and family != QWEN35_MOE_BACKEND:
            raise ValueError("expert routing requires the Qwen3.5 MoE executor")
        self.backend = (qwen35_backend(device_ids, cuda_graph=cuda_graph, family=family,
                                       expert_routing=expert_routing) if self._uses_executor else family)
        if expert_routing is not None and mtp:
            raise ValueError("Qwen3.5 MoE MTP requires a single GPU")
        self._release_retry = {}  # 显式设置时保存原生握手必须回显的两个整数。空字典沿用首次归还协议。
        if release_retry_limit is not None or release_retry_interval_ms is not None:
            worker_recovery.validate_release(release_retry_limit, release_retry_interval_ms)
            if not self._uses_executor:
                raise ValueError("release retry requires a resident process executor")
            self._release_retry.update(release_retry_limit=release_retry_limit,
                                       release_retry_interval_ms=release_retry_interval_ms)
        if worker_restart_limit is not None or worker_restart_interval_ms is not None:
            worker_recovery.validate(worker_restart_limit, worker_restart_interval_ms)
            if not self._uses_executor:
                raise ValueError("worker restart requires the resident Qwen3.5 process executor")
        self._restart_limit = worker_restart_limit  # 由原生协调器累计执行，服务只核验已协商的上限。
        self._restart_interval = worker_restart_interval_ms  # 毫秒，未开启重建时为 None。
        self._initial_workers = None  # 首次握手后固定，只有预热证据绑定这组 PID。
        self.worker_recovering = False  # 唯一读者收到隔离后置位，核实新组后清除，不能代替进程退出确认。
        self.worker_observer = None  # 普通 DP 监督器的事件唤醒回调，不取得会话提交锁。
        self.utilization = gpu_memory_utilization(family, utilization)  # 会话加载时固定，启动与卸载应答均需核对。
        if type(online) is not bool:
            raise ValueError("online must be boolean")
        self.online = online  # 仅服务入口置真。离线聊天也可使用常驻会话，不能用是否常驻推断场景。
        self.max_batch = max_batch  # 本次启动指定的并发上限，-1 让协调器根据硬件计算候选值。
        self.max_batched_tokens = max_batched_tokens  # 本次启动的每轮 Token 上限，启动和收尾核对同一值。
        self._schedule_flags = schedule_arguments(family, max_batch, max_batched_tokens, session=True)
        # 启动期固定的策略。非默认值必须由原生协调器确认，不能仅在服务端记账。
        self._admission = process_admission.settings(scheduling_policy, admission_lookahead, waiting_protection_ms)
        if self._admission != process_admission.DEFAULT_POLICY:
            if not self._uses_executor:
                raise ValueError("admission policy requires the Qwen3.5 process backend")
            self._schedule_flags += ["--scheduling-policy", scheduling_policy,
                                     "--admission-lookahead", str(admission_lookahead),
                                     "--waiting-protection-ms", str(waiting_protection_ms)]
        if self._uses_executor and (custom_allreduce or
                page_size not in (-1, 128)):
            raise ValueError("Qwen3.5 process requires FP16, page=128 and no custom allreduce")
        self._prefix_options = None  # 进程执行器的前缀参数，两个零表示默认保存策略。
        if (type(snapshot_pages) is not int or
                (snapshot_pages != -1 and not 1 <= snapshot_pages <= 2147483647 // 128) or
                (snapshot_tokens is not None and (type(snapshot_tokens) is not int or
                    not 1 <= snapshot_tokens <= 2147483647 or snapshot_tokens % 128 or snapshot_pages != -1))):
            raise ValueError("invalid Qwen3.5 snapshot interval")
        if self._uses_executor and prefix_cache:
            self._prefix_options = dict(snapshot_tokens=snapshot_tokens or 0,
                                        snapshot_pages=0 if snapshot_pages == -1 else snapshot_pages)
        elif snapshot_tokens is not None or snapshot_pages != -1:
            raise ValueError("snapshot interval requires Qwen3.5 prefix cache")
        if (type(chunked_prefill_size) is not int or
                (chunked_prefill_size != -1 and not 1 <= chunked_prefill_size <= 2147483647)):
            raise ValueError("chunked_prefill_size must be -1 or positive int32")
        self.chunked_prefill_size = chunked_prefill_size  # 单次 Prefill 的上限，-1 沿用协调器默认值。
        self.environment = dict(environment) if environment is not None else None
        self._model_features = None  # 当前会话加载时的能力快照，卸载时核对，旧协议无此字段。
        self._disk_prefix = False  # 从子进程启动配置读取，逐卡核对临时磁盘层是否生效。
        self._host_prefix = False  # 创建子进程时从实际传入的配置固定，父进程后续环境变化不影响本会话。
        self.output = Path(output).resolve()
        if self.environment is not None:
            from .hicache import WORKER_CONFIG
            self.environment.pop("WEAVEINFER_HICACHE_METRICS_DIR", None)
            if json.loads(self.environment.get(WORKER_CONFIG, "{}")).get("enable_metrics"):
                self.environment["WEAVEINFER_HICACHE_METRICS_DIR"] = str(self.output)
        if type(request_log) is not bool:
            raise ValueError('request_log must be boolean')
        self.request_log = request_log
        self._mtp_flags = mtp_arguments(family, mtp)  # 单次启动固定，自动重建时沿用。
        self.mtp = mtp  # 原始预测上限，所有加载报告都必须与本值匹配。
        self._graph_flags = graph_arguments(family, cuda_graph, cuda_graph_padding)  # 固定本次启动使用的原生图参数。
        self.cuda_graph_padding = cuda_graph_padding  # 组级策略，重建和卸载时仍须与启动配置一致。
        if type(custom_allreduce) is not bool or (custom_allreduce and len(device_ids) != 2):
            raise ValueError("custom_allreduce requires a boolean and TP=2")
        self.custom_allreduce = custom_allreduce
        if type(prefix_cache) is not bool:
            raise ValueError('prefix_cache must be boolean')
        for name, value in (('page_size', page_size), ('cache_tokens', cache_tokens)):
            if type(value) is not int or (value != -1 and not 1 <= value <= 2147483647):
                raise ValueError(f'{name} must be -1 or a positive int32')
        if (type(max_context_length) is not int or
                (max_context_length != -1 and not 1 <= max_context_length <= MAX_CONTEXT_TOKENS) or
                (cache_tokens > 0 and max_context_length > cache_tokens)):
            raise ValueError("invalid process max_context_length or insufficient KV capacity")
        self.max_context_length = max_context_length  # 显式值必须与启动回执一致，-1 允许协调器按容量收缩。
        self.page_size, self.cache_tokens = page_size, cache_tokens
        self.prefix_cache = prefix_cache
        self.cuda_graph = cuda_graph
        self._graph_state = None
        self._resident_load_limit = None  # v2 负载协议各卡共同页容量，握手或重建确认后可用。
        self._capacity_evidence = None  # 对应当前组的静态容量快照，换组时整体替换，旧结果继续引用原快照。
        self._retired_capacity = None  # 最近一次成功换组前的容量，仅供核实旧组已裁决、由新组交付的终态。
        self.timeout, self.trace = timeout, trace
        self.state = "new"
        # 只有隔离进程组退出且回收成功后才置位。会话不能重启，P/D 可据此清理失效的本地记录。
        self.process_group_reaped = False
        self.ready = self.shutdown = None
        self._stack = None
        self._lock = threading.Lock()  # 保护提交顺序及会话生命周期，旧版还需独占收发。
        self._next_id = 1  # 每条连接从 1 开始，只有正常命令消耗序号。
        self._responses = None  # 原生握手声明支持并发提交后接管接收，关闭时由 ExitStack 收回。
        self._idle = threading.Condition(self._lock)  # 管理命令等待已提交请求退出。
        self._active = set()  # 已提交且调用者尚未处理完应答的 UUID。
        self._barriers = 0  # 等待排空的管理命令数，非零时暂停新的生成提交。
        self._cancel_event = None
        self._cancel_sent = False
        self._observer_error = None

    def _receive(self, size, deadline):
        chunks = bytearray()
        while len(chunks) < size:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("session response deadline exceeded")
            self._send_cancel()
            # 有外部取消事件时及时转发，避免一次 50 ms 等待跨过整个回载阶段。
            interval = 0.001 if self._cancel_event is not None and not self._cancel_sent else 0.05
            if not select.select([self._socket], [], [], min(interval, remaining))[0]:
                continue
            self._socket.settimeout(remaining)
            chunk = self._socket.recv(min(65536, size - len(chunks)))
            if not chunk:
                raise RuntimeError(f"session disconnected; native logs: {self.output}")
            chunks.extend(chunk)
        return chunks

    def _send_cancel(self):
        requested = self._observer_error is not None or (self._cancel_event is not None and self._cancel_event.is_set())
        if requested and not self._cancel_sent:
            self._cancel_socket.send(struct.pack("!I", self._next_id))
            self._cancel_sent = True

    def _read(self, deadline):
        size = struct.unpack("!I", self._receive(4, deadline))[0]
        if not 0 < size <= 512 * 1024 * 1024:
            raise RuntimeError("invalid session response size")
        try:
            return decode_session_object(self._receive(size, deadline))
        except ValueError as error:
            raise RuntimeError(f"invalid session response: {error}") from error

    def _exchange(self, message, on_event=None, on_load=None):
        if self._responses is not None:
            ticket = self._responses.submit(message)
            self._next_id += 1
            return self._responses.wait(ticket)
        frame = encode_session_frame(message)
        deadline = time.monotonic() + self.timeout
        self._send_cancel()
        self._socket.settimeout(self.timeout)
        self._socket.sendall(frame)
        while True:
            result = self._read(deadline)
            if type(result.get("id")) is not int or result["id"] != message["id"]:
                raise RuntimeError("session response ID mismatch")
            # 同步会话也必须在更新负载、输出 Token 或交付终帧前核对本次提交。
            if "uuid" in message and result.get("uuid") != message["uuid"]:
                raise RuntimeError("executor response UUID mismatch")
            if result.get('event') == 'load':
                if on_load is None:
                    raise RuntimeError('unexpected KV load event')
                on_load(result)
                continue
            if result.get("event") != "token":
                break
            if on_event is None:
                raise RuntimeError("unexpected token event")
            on_event(result)
        self._next_id += 1
        return result

    def _observe_recovery(self, frame):
        """/**
         * 由唯一读者核实组事件，不等待生成调用者或触碰其提交锁。组身份和初始负载全部核验后才可准入。
         * @param frame 原生组事件，无请求序号。非法事件必须使本会话失效。
         */"""
        if self._restart_limit is None:
            raise RuntimeError("unsolicited worker recovery")
        with (self.output / "worker-events.jsonl").open("a", encoding="utf-8") as log:
            log.write(json.dumps(frame, ensure_ascii=False) + "\n")
        if worker_recovery.check_transition(self.ready, frame, self.worker_recovering):
            check_qwen35_process(frame, self.devices, self._process.pid, family=self._family,
                                 expert_routing=self._expert_routing,
                                 cuda_graph=self.cuda_graph,
                                 cuda_graph_padding=self.cuda_graph_padding, mtp=self.mtp, live=True, utilization=self.utilization,
                                 online=self.online, chunked_prefill_size=self.chunked_prefill_size,
                                 max_batch=self.max_batch, max_batched_tokens=self.max_batched_tokens,
                                 initial_workers=self._initial_workers)
            self._empty(frame["cache"])
            capacity = frame["kv_capacity"]
            pages = capacity.get("rank_pages")
            limit = capacity["max_available_pages"]
            load = validate_load(frame["load"], len(self.devices), idle=True,
                                 expert_parallel=self._expert_routing is not None,
                                 previous=self.load_state if pages is None else None, resident_limit=limit)
            if pages is not None and pages != [w["total_pages"] for w in load["workers"]]:
                raise RuntimeError("rebuilt KV load does not match rank capacities")
            for worker in self._workers:
                try:
                    if os.getpgid(worker["pid"]) == self._process.pid:
                        raise RuntimeError("old worker still in coordinator group")
                except ProcessLookupError:
                    pass
            if "nccl_libraries" in self.ready:
                from .v100_nccl import verify_process
                frame["nccl_libraries"] = [verify_process(w["pid"], w.get("nccl_version")) for w in frame["workers"]]
            self._workers = copy.deepcopy(frame["workers"])
            self._resident_load_limit = limit
            self._retired_capacity = self._capacity_evidence
            self._capacity_evidence = _capacity_evidence(capacity, load, self._expert_routing is not None)
            self.load_state = load
            self.ready = dict(frame, event="ready")
            self.worker_recovering = False
        else:
            self.worker_recovering = True

    def _notify_workers(self):
        """/** 读者发布隔离或恢复状态后再唤醒监督器。副本池在握手完成后才登记回调。 */"""
        notify = self.worker_observer
        if notify is not None:
            notify()

    def _observe_frame(self, result):
        """/** 按原生应答顺序核对副本级累计值，避免慢回调使计数看起来倒退。 */"""
        if result.get("event") in ("worker_group_unavailable", "worker_group_failed", "worker_group_ready"):
            self._observe_recovery(result)
            return
        # 有重建时必须在线序上验证应答，调用者执行慢回调期间可能已经切换了进程组。
        if self.worker_recovering:
            worker_recovery.check_stop(result, self.ready.get("worker_epoch"))
        if result.get("event") == "result":
            if self._restart_limit is not None and not worker_recovery.same(result.get("workers"), self._workers):
                raise RuntimeError("wrong worker generation in response")
            if not self.worker_recovering:
                worker_recovery.check_outcome(result, self.ready.get("worker_epoch"))
            if "worker_recovery" in result:
                detail = {key: result[key] for key in ("id", "uuid", "worker_recovery", "finish_reason")}
                with (self.output / "worker-events.jsonl").open("a", encoding="utf-8") as log:
                    log.write(json.dumps(dict(detail, event="request_recovery")) + "\n")
        if self._restart_limit is not None and result.get("event") in ("load", "result"):
            # 旧组已裁决的终态在重建后补交，增长上限仍属旧组。负载和新组重新准入用当前页池。
            # 唯一读者绑定快照，慢回调跨过后续换组也不会改变本帧证据。
            retired = result["event"] == "result" and result.get("worker_recovery", {}).get("kind") == "cleanup"
            result["_received_capacity"] = self._retired_capacity if retired else self._capacity_evidence
        if result.get("event") == "result" and result.get("reusable") is True:
            decodes = None
            if result.get("status") == "PASS":
                if self.ready.get("continuous_batching") and result.get("cancelled") is True:
                    raise RuntimeError("invalid request cancellation receipt")
                ids = result.get("token_ids")
                if not isinstance(ids, list) or not ids:
                    raise RuntimeError("invalid session generated output")
                decodes = len(ids) - 1
            self._check_graph(result, decodes=decodes)
        elif result.get("event") == "load":
            # 版本 2 的 complete 只表示本请求结束，同组其他请求仍可持有页。
            self.load_state = validate_load(result, len(self.devices),
                                            expert_parallel=self._expert_routing is not None,
                                            idle=self._resident_load_limit is None and result.get("phase") == "complete",
                                            running=result.get("phase") == "running", previous=self.load_state,
                                            resident_limit=self._resident_load_limit)
            if self._resident_load_limit is not None:
                result["_load_received_at"] = self.load_state["sampled_at"]

    def _wait_idle(self):
        """/** 调用者持有会话锁。排空已登记的生成请求，等待时允许它们完成退出。 */"""
        self._barriers += 1
        try:
            if not self._idle.wait_for(lambda: not self._active, timeout=self.timeout):
                raise TimeoutError("session busy: drain timed out")
        finally:
            self._barriers -= 1
            self._idle.notify_all()

    def _empty(self, cache):
        check_empty_cache(cache, len(self.devices), legacy=not self._uses_executor)

    def _check_features(self, report, *, reset):
        """/** 核对逐卡能力和有序交集。旧版协调器仅允许在未启用主机缓存时省略能力报告。 */"""
        if "model_features" not in report and not self._host_prefix and (not reset or self._model_features is None):
            return

        info = report.get("model_features")
        check_model_features(info, len(self.devices), graph=self.cuda_graph, padding=self.cuda_graph_padding)
        for rank, names in enumerate(info["ranks"]):
            if (("prefix_cache" in names) != (self._prefix_options is not None) or
                    ("host_prefix" in names) != self._host_prefix or
                    ("disk_prefix" in names) != self._disk_prefix):
                raise RuntimeError(f"invalid model features at rank {rank}")
        if reset:
            if info != self._model_features:
                raise RuntimeError("model features changed during session")
        else:
            self._model_features = copy.deepcopy(info)

    def _check_graph(self, report, *, reset=False, decodes=None, cleared=False):
        key = "graph_after_unload" if reset else "graph"
        if not self._uses_executor and report.get("event") in ("ready", "shutdown"):
            info = check_compat_features(report, self._model_type, len(self.devices),
                                         graph=self.cuda_graph, prefix=self.prefix_cache)
            if reset:
                if info != self._model_features:
                    raise RuntimeError("compatibility features changed during session")
            else:
                self._model_features = copy.deepcopy(info)
        elif self._uses_executor and report.get("event") in ("ready", "shutdown"):
            self._check_features(report, reset=reset)
            actual = report.get("prefix_cache")
            if (actual != self._prefix_options or (actual is not None and (
                    any(type(value) is not int for value in actual.values()) or
                    report.get("continuous_batching") != 1))):
                raise RuntimeError("Qwen3.5 prefix cache configuration mismatch")
        if self._uses_executor:
            # 会话图随模型持有。混排等批次可能执行 Eager，不能用输出长度推断图回放次数。
            expected = "decode_cuda_graph" if self.cuda_graph else "eager"
            required = self.cuda_graph or self._prefix_options is not None or len(self.devices) > 1
            if key in report or report.get("execution", None if required else "eager") != expected:
                raise RuntimeError("invalid Qwen3.5 execution mode")
            return
        if not self.cuda_graph and not self.custom_allreduce and not self.prefix_cache and key not in report:
            return  # Eager 客户端兼容旧原生报告；Graph 必须具有执行证据。
        expected = "decode_cuda_graph" if self.cuda_graph else "eager"
        if report.get("execution") != expected:
            raise RuntimeError("CUDA Graph execution mode mismatch")
        states = validate_graph(report.get(key), len(self.devices), self.cuda_graph)
        if self.prefix_cache or any('prefix_cache' in state for state in states):
            validate_prefix(states, len(self.devices), self.prefix_cache, previous=self._graph_state,
                            startup=not reset and self._graph_state is None, reset=reset, cleared=cleared,
                            prompt_tokens=len(report['request']['token_ids']) if decodes is not None else None)
        if self.custom_allreduce or any('allreduce' in state for state in states):
            ar = validate_allreduce(states, len(self.devices), self.custom_allreduce, previous=self._graph_state,
                                    require_progress=self.custom_allreduce and decodes is not None and decodes > 0)
            if self._graph_state is None and (ar[0]['custom_calls'] or ar[0]['nccl_calls']):
                raise RuntimeError('AllReduce counters not zero at startup')
        counts = ('captures', 'replays', 'warmups', 'eager_decodes')
        if reset or self._graph_state is None:
            if any(states[0][key] for key in counts):
                raise RuntimeError("CUDA Graph state not reset")
        else:
            before, after = self._graph_state[0], states[0]
            if any(after[key] < before[key] for key in counts):
                raise RuntimeError("CUDA Graph counters regressed")
            if decodes is not None:
                key = 'replays' if self.cuda_graph else 'eager_decodes'
                captures = int(decodes > 0) if self.cuda_graph else 0
                if after[key] - before[key] != decodes or after['captures'] - before['captures'] != captures:
                    raise RuntimeError("CUDA Graph decode count mismatch")
        self._graph_state = copy.deepcopy(states)

    @property
    def generation_suspended(self):
        """/** 供入口在选择副本时读取。隔离帧已收到但尚未核验时也不得反复领取执行位。 */"""
        return self.worker_recovering or (self._responses is not None and self._responses.suspended)

    def coordinator_fault(self):
        """/** 检查本地会话及组长状态，不提前回收组长，不发送探测指令。 */"""
        if self.state != "ready":
            return "session " + self.state
        try:
            # 不能用 Popen.poll() 抢先回收组长，否则清理时进程组编号可能已复用。
            if os.waitid(os.P_PID, self._process.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT) is not None:
                return "coordinator exited"
            if self._responses is not None and self._responses.failed:
                return "session reader failed"
            probe = select.poll()
            probe.register(self._socket, select.POLLRDHUP)
            if probe.poll(0):
                return "coordinator disconnected"
        except (OSError, ValueError):
            return "coordinator unavailable"
        return None

    def watch_disconnect(self, poller):
        """/** 监督线程只关心挂断和错误事件，正常消息仍由会话读取。 */"""
        poller.register(self._socket, select.POLLRDHUP)

    def interrupt_startup(self):
        """/** 停服时解除候选会话的握手等待。启动线程仍独占读操作和进程组清理。 */"""
        try:
            self._socket.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass  # 握手失败已经触发关闭，最终结果由回收路径核对。

    def discard_failed_group(self):
        """/** 副本停止准入且已无调用者后回收失联进程组，不向失效连接发送关机指令。 */"""
        with self._lock:
            if self.state in ("starting", "ready"):
                self._dispose("failed")
            if not self.process_group_reaped:
                raise RuntimeError("could not confirm coordinator group cleanup")

    def _dispose(self, state):
        self.state = "closing" if state == "closed" else state
        try:
            if self._stack is not None:
                stack, self._stack = self._stack, None
                stack.close()
                process = getattr(self, "_process", None)
                self.process_group_reaped = process is not None and process.returncode is not None
        except BaseException:
            self.state = "failed"
            raise
        self.state = state

    def start(self):
        """/**
         * 创建原生进程并立即返回，让多个 DP 副本的权重加载可以重叠。
         * 会话持有进程组和通信资源；调用者随后必须等待就绪或关闭会话。
         * 仅允许从 new 启动一次，启动异常会回收已创建的资源。
         * @return 处于 starting 状态的当前会话；失败通过异常报告。
         */"""
        with self._lock:
            if self.state != "new":
                raise RuntimeError("session cannot be restarted")
            self.state = "starting"
            self._stack = ExitStack()
            try:
                self.output.mkdir(parents=True, exist_ok=False)
                parent, child = socket.socketpair()
                self._socket = parent
                self._stack.callback(parent.close)
                self._stack.callback(child.close)
                cancel_parent, cancel_child = socket.socketpair(type=socket.SOCK_DGRAM)
                self._cancel_socket = cancel_parent
                cancel_parent.setblocking(False)
                self._stack.callback(cancel_parent.close)
                self._stack.callback(cancel_child.close)
                command = [str(self.binary), "--worker", str(self.worker), "--model", str(self.model),
                           "--devices", ",".join(map(str, self.devices)), "--session-fd", str(child.fileno()),
                           "--trace-logits", "1" if self.trace else "0", "--cancel-fd", str(cancel_child.fileno())]
                if self._uses_executor:
                    command += ["--model-type", SESSION_EXECUTORS[self._family]]
                    if self._expert_routing is not None:
                        count = str(len(self.devices))
                        command += ["--attention-dp", count, "--ep", count, "--dp-routing", self._expert_routing]
                    if self._restart_limit is not None:
                        command += ["--worker-restart-limit", str(self._restart_limit),
                                    "--worker-restart-interval-ms", str(self._restart_interval)]
                    for name, value in self._release_retry.items():
                        command += ["--" + name.replace("_", "-"), str(value)]
                    command += self._schedule_flags
                    if self.online:
                        command += ["--schedule-mode", "online"]
                    if self.utilization != DEFAULT_GPU_MEMORY_UTILIZATION:
                        command += ["--gpu-memory-utilization", str(self.utilization)]
                    if self.chunked_prefill_size > 0:
                        command += ["--chunked-prefill-size", str(self.chunked_prefill_size)]
                if self.page_size > 0:
                    command += ["--page-size", str(self.page_size)]
                if self.max_context_length > 0:
                    command += ["--max-context-length", str(self.max_context_length)]
                if self.cache_tokens > 0:
                    command += ["--tokens", str(self.cache_tokens)]
                command += self._graph_flags
                command += self._mtp_flags
                if self.custom_allreduce:
                    command += ["--custom-allreduce", "1"]
                if self.prefix_cache:
                    command += ["--prefix-cache", "1"]
                for unit in ("tokens", "pages"):
                    value = (self._prefix_options or {}).get("snapshot_" + unit)
                    if value:
                        command += ["--prefix-cache-snapshot-interval-" + unit, str(value)]
                (self.output / "command.txt").write_text(shlex.join(command) + "\n")
                stdout = self._stack.enter_context((self.output / "native.stdout.log").open("wb"))
                stderr = self._stack.enter_context((self.output / "native.stderr.log").open("wb"))
                # 先固定本次核对的配置，公共进程入口统一过滤服务凭据。
                environment = dict(self.environment if self.environment is not None else os.environ)
                if self._uses_executor:
                    from .hicache import WORKER_CONFIG
                    native_config = json.loads(environment.get(WORKER_CONFIG, "{}"))
                    if self._family in BATCH_EXECUTORS and (native_config or
                            "WEAVEINFER_WORKER_WEIGHT_OFFLOAD" in environment):
                        raise ValueError("scheduled TP requires resident weights without HiCache")
                    if self._family == QWEN35_MOE_BACKEND and native_config and (
                            not self.prefix_cache or
                            native_config.get("enable_hierarchical_cache") is not True or
                            native_config.get("enable_metrics") or native_config.get("reload_experiment") or
                            native_config.get("hicache_write_policy") not in ("write_through", "write_through_selective")):
                        raise ValueError("MoE HiCache requires prefix caching and a write-through policy")
                    self._disk_prefix = "hicache_disk_dir" in native_config
                    self._host_prefix = native_config.get("enable_hierarchical_cache") is True
                self._process = self._stack.enter_context(isolated_process(
                    command, pass_fds=(child.fileno(), cancel_child.fileno()), stdout=stdout, stderr=stderr,
                    env=environment))
                child.close()
                cancel_child.close()
                return self
            except BaseException:
                self._dispose("failed")
                raise

    def wait_ready(self):
        """/**
         * 等待并校验原生加载结果，确认 worker、KV 和执行后端后开放请求。
         * 仅接受 starting 状态；超时从本次等待开始计时，异常会回收整组进程。
         * @return 处于 ready 状态的当前会话；失败通过异常报告。
         */"""
        with self._lock:
            if self.state != "starting":
                raise RuntimeError(f"cannot wait for startup: session is {self.state}")
            try:
                self.ready = self._read(time.monotonic() + self.timeout)
                if (self.ready.get("event") != "ready" or self.ready.get("status") != "PASS" or
                        self.ready.get("backend") != self.backend or
                        not worker_recovery.same([self.ready.get("protocol"), self.ready.get("model_load_count")], [1, 1])):
                    raise RuntimeError("invalid session startup response")
                if self._expert_routing is not None and self.ready.get("load_stats") != 2:
                    raise RuntimeError("expert group requires resident load telemetry")
                if self._family in BATCH_EXECUTORS and (not self.ready.get("continuous_batching") or
                        "kv_capacity" not in self.ready or not self.ready.get("session_multiplex")):
                    raise RuntimeError(f"incomplete scheduled {self._model_type} session")
                if self._family == QWEN35_MOE_BACKEND and (
                        not self.ready.get("continuous_batching") or "kv_capacity" not in self.ready or
                        not self.ready.get("session_multiplex")):
                    raise RuntimeError("incomplete Qwen3.5 MoE resident capabilities")
                if self._uses_executor and len(self.devices) > 1 and not self.ready.get("continuous_batching"):
                    raise RuntimeError("missing Qwen3.5 multi-worker batching capability")
                process_admission.check_receipt(self.ready, self._admission)
                context = self.ready.get("context_limit", LEGACY_CONTEXT)
                if (type(context) is not int or not 0 < context <= MAX_CONTEXT_TOKENS or
                        (self.max_context_length > 0 and self.ready.get("context_limit") != self.max_context_length) or
                        (self.cache_tokens > 0 and "context_limit" in self.ready and context > self.cache_tokens)):
                    raise RuntimeError("process context limit mismatch")
                if "kv_capacity" in self.ready:
                    capacity = self.ready["kv_capacity"]
                    if (not self._uses_executor or not isinstance(capacity, dict)
                            or type(capacity.get("max_available_pages")) is not int
                            or not (context + 127) // 128 <= capacity["max_available_pages"] <= (2**31 - 1) // 128
                            or type(capacity.get("page_tokens")) is not int or capacity["page_tokens"] != 128):
                        raise RuntimeError(f"invalid TP{len(self.devices)} KV capacity")
                workers = self.ready.get("workers", [])
                if self._uses_executor:
                    check_qwen35_process(self.ready, self.devices, self._process.pid, family=self._family,
                                         expert_routing=self._expert_routing,
                                         cuda_graph=self.cuda_graph,
                                         cuda_graph_padding=self.cuda_graph_padding, mtp=self.mtp, live=True,
                                         utilization=self.utilization, online=self.online,
                                         chunked_prefill_size=self.chunked_prefill_size,
                                         max_batch=self.max_batch, max_batched_tokens=self.max_batched_tokens)
                else:
                    check_workers(workers, self.devices)
                environment = self.environment if self.environment is not None else os.environ
                v100 = any("V100" in str(w.get("gpu", "")) for w in workers)
                if v100 and environment.get("WEAVEINFER_V100_NCCL_CHECK") == "1":
                    from .v100_nccl import verify_process
                    self.ready["nccl_libraries"] = [
                        verify_process(w["pid"], w.get("nccl_version")) for w in workers]
                elif v100 and len(workers) == 1 and workers[0].get("nccl_version") == 22803:
                    warnings.warn("V100 TP1 加载了 NCCL 2.28.3，长时间运行可能导致主机内存持续增长。"
                                  "建议切换到 NCCL 2.29.7 cu12。", RuntimeWarning, stacklevel=2)

                self._workers = copy.deepcopy(workers)
                self._empty(self.ready.get("cache"))
                self._check_graph(self.ready)
                self.load_state = None
                self.load_observer = None
                if 'load_stats' in self.ready:
                    version = self.ready['load_stats']
                    if type(version) is not int or version not in (1, 2):
                        raise RuntimeError("invalid load telemetry version")
                    if version == 2:
                        if not self._uses_executor or not self.ready.get("session_multiplex") or "kv_capacity" not in self.ready:
                            raise RuntimeError("missing resident load capability")
                        self._resident_load_limit = self.ready["kv_capacity"]["max_available_pages"]
                    self.load_state = validate_load(self.ready.get('load'), len(self.devices), idle=True,
                                                    expert_parallel=self._expert_routing is not None,
                                                    resident_limit=self._resident_load_limit)
                self._capacity_evidence = _capacity_evidence(self.ready.get("kv_capacity"), self.load_state,
                                                              self._expert_routing is not None)
                multiplex = self.ready.get("session_multiplex", 0)
                if type(multiplex) is not int or multiplex not in (0, 1):
                    raise RuntimeError("invalid session multiplex capability")
                if self.ready.get("continuous_batching") and (not multiplex or "kv_capacity" not in self.ready):
                    raise RuntimeError("continuous batching requires multiplex and KV capacity")
                if "request_deadline" in self.ready and (
                        self.ready["request_deadline"] != "monotonic_ns" or not multiplex
                        or not self._uses_executor or "kv_capacity" not in self.ready):
                    raise RuntimeError("invalid request deadline capability")
                receipt = {k: self.ready[k] for k in ("release_retry_limit", "release_retry_interval_ms") if k in self.ready}
                if not worker_recovery.same(receipt, self._release_retry):
                    raise RuntimeError("inconsistent release retry configuration")
                worker_recovery.check_initial(self.ready, self._restart_limit, self._restart_interval)
                if self._restart_limit is not None:
                    self._initial_workers = copy.deepcopy(self._workers)
                (self.output / "ready.json").write_text(json.dumps(self.ready, ensure_ascii=False, indent=2))
                if multiplex:
                    self._responses = SessionResponses(self._socket, self.timeout, self._observe_frame,
                                                       worker_changed=self._notify_workers)
                    self._stack.callback(self._responses.stop)
                self.state = "ready"
                return self
            except BaseException:
                self._dispose("failed")
                raise

    def __enter__(self):
        self.start()
        return self.wait_ready()

    def generate(self, request, *, cancel_event=None, on_token=None, _uuid=None, priority=0, _deadline_ns=None):
        """同步生成；on_token 必须快速返回，回调异常会取消并排空结果后保留已清理的会话。"""
        if not self._lock.acquire(timeout=self.timeout):
            raise TimeoutError("session busy: waiting for previous request timed out")
        ticket = None
        try:
            if not self._idle.wait_for(lambda: not self._barriers, timeout=self.timeout):
                raise TimeoutError("session busy: management operation in progress")
            if self.state == "failed":
                raise worker_recovery.SubmissionUnavailable("session is failed")
            if self.state != "ready":
                raise RuntimeError(f"session is {self.state}")
            if self.worker_recovering:
                raise worker_recovery.SubmissionUnavailable("worker group is recovering")
            can_cancel = self._responses is not None or self.ready.get("cancellation") == "request_id_datagram"
            if cancel_event is not None and not can_cancel:
                raise RuntimeError("native session does not support cancellation; rebuild weaveinfer_tp_generate")
            if on_token is not None and (not callable(on_token) or self.ready.get("token_events") is not True or
                                        not can_cancel):
                raise ValueError("token callback requires native token events and cancellation support")
            # 先检查本地序列化；尚未提交的非法输入不能破坏正在复用的会话。
            request = generation_wire_request(decode_session_object(json.dumps(request, allow_nan=False)))
            message = dict(id=self._next_id, op="generate", request=request)
            if _deadline_ns is not None:
                if (type(_deadline_ns) is not int or not 0 < _deadline_ns < 2**63 - 1
                        or self.ready.get("request_deadline") != "monotonic_ns"):
                    raise ValueError("invalid or unsupported request deadline")
                message["deadline_ns"] = str(_deadline_ns)
            if type(priority) is not int or (priority and self._admission["policy"] != "priority"):
                raise ValueError("invalid request priority for scheduling policy")
            if priority:
                message["priority"] = str(priority)
            responses = self._responses
            if self._uses_executor or responses is not None:
                key = uuid.uuid4().hex if _uuid is None else _uuid
                parsed = uuid.UUID(key) if isinstance(key, str) else None
                if parsed is None or parsed.hex != key or parsed.version != 4:
                    raise ValueError("expected lowercase UUID v4")
                if key in self._active:
                    raise ValueError("duplicate active session UUID")
                message["uuid"] = key
            observer = self.load_observer
            if observer is not None:
                message['stream_load'] = True
            if on_token is not None:
                message["stream_tokens"] = True
            if len(json.dumps(message, ensure_ascii=False).encode("utf-8")) > 1024 * 1024:
                raise ValueError("session request exceeds 1 MiB")
            path = self.output / f"request-{self._next_id:06d}"
            if self.request_log:
                path.with_suffix(".json").write_text(json.dumps(request, ensure_ascii=False, indent=2))
            tokens = []
            loads = []
            observer_error = None

            def on_load(event):
                if (type(event.get('sequence')) is not int or event['sequence'] != len(loads) or
                        len(loads) >= 4096 or event.get('phase') not in ('running', 'complete') or
                        (loads and loads[-1]['phase'] == 'complete')):
                    raise RuntimeError('invalid or out-of-order KV load event')
                limit = self._resident_load_limit
                if responses is not None and self._restart_limit is not None:
                    limit = event["_received_capacity"]["max_available_pages"]
                state = validate_load(event, len(self.devices),
                                      expert_parallel=self._expert_routing is not None,
                                      idle=limit is None and event['phase'] == 'complete',
                                      running=event['phase'] == 'running',
                                      previous=self.load_state if responses is None else None, resident_limit=limit)
                if responses is None:
                    self.load_state = state
                elif self._resident_load_limit is not None:
                    # 慢流延迟消费时保留读者实际接收时刻，副本池据此丢弃过期状态。
                    state["sampled_at"] = event["_load_received_at"]
                loads.append(dict(state, sequence=event['sequence'], phase=event['phase']))
                observer(copy.deepcopy(state))

            def on_event(event):
                nonlocal observer_error
                if observer is not None and (not loads or loads[-1]['phase'] != 'running'):
                    raise RuntimeError('token event outside running KV load phase')
                token = event.get("token_id")
                if (type(event.get("index")) is not int or event["index"] != len(tokens) or
                        type(token) is not int or not 0 <= token < self._vocab_size or
                        len(tokens) >= request.get("max_new_tokens", 32) or len(tokens) >= self.ready.get("context_limit", LEGACY_CONTEXT) or
                        (tokens and token_finish(request, tokens[-1]))):
                    raise RuntimeError("invalid or out-of-order token event")
                tokens.append(token)
                if observer_error is None:
                    try:
                        on_token(token)
                    except Exception as error:
                        observer_error = error
                        if responses is None:
                            self._observer_error = error
                            self._send_cancel()
                        else:
                            responses.cancel(ticket)

            try:
                token_callback = on_event if on_token is not None else None
                load_callback = on_load if observer is not None else None
                if responses is None:
                    self._cancel_event, self._cancel_sent = cancel_event, False
                    result = self._exchange(message, token_callback, load_callback)
                else:
                    ticket = responses.submit(message)
                    self._active.add(ticket.uuid)
                    self._next_id += 1
                    self._lock.release()
                    try:
                        result = responses.wait(ticket, token_callback, load_callback, cancel_event)
                    finally:
                        self._lock.acquire()
                capacity = self._capacity_evidence
                if responses is not None and self._restart_limit is not None:
                    capacity = result.pop("_received_capacity")
                # 归还故障不会发送空闲负载事件，先保留归还证据，避免被缺少该事件的错误覆盖。
                # 重建期间只有已核实的请求级回收证据，不能伪造新组可用容量。
                stopped = result.get("worker_recovery", {}).get("kind") == "stopped"
                if observer is not None and "request_cleanup" not in result and not stopped:
                    if (not loads or loads[-1]['phase'] != 'complete' or
                            (result.get('status') == 'PASS' and len(loads) < 2)):
                        raise RuntimeError(f'missing final KV load statistics: {result.get("error", "invalid report")}')
                    result['load_samples'] = loads
                if self.request_log:
                    path.with_suffix(".response.json").write_text(json.dumps(result, ensure_ascii=False, indent=2))
                if self._uses_executor and result.get("uuid") != message["uuid"]:
                    raise RuntimeError("executor response UUID mismatch")
                if (result.get("event") != "result" or result.get("backend") != self.backend or
                        (self._restart_limit is None and (result.get("workers") != self._workers or any(
                            type(w[k]) is not int for w in result["workers"] for k in ("rank", "device", "pid")))) or
                        (self._uses_executor and (self.cuda_graph or len(self.devices) > 1) and
                            result.get("execution") != ("decode_cuda_graph" if self.cuda_graph else "eager"))):
                    raise RuntimeError(f"session failed: {result.get('error', 'invalid response')}")
                _check_kv_rejection(result, request, capacity)
                if "request_cleanup" in result:
                    _check_cleanup(result, message.get("uuid"))
                if ("worker_recovery" in result and result.get("status") == "FAIL" and "kv_rejection" not in result and
                        (not matches_generation_request(request, result.get("request"))
                         or not _valid_stopped_progress(result, request, self._vocab_size))):
                    raise RuntimeError("invalid interrupted generation progress")
                _check_kv_growth(result, request, capacity, self._vocab_size)
                _check_timeout(result, request, _deadline_ns, self._vocab_size)
                if self.ready.get("continuous_batching"):
                    _check_cancelled(result, request, ticket.cancel_sent, self._vocab_size)
                if result.get("reusable") is not True:
                    raise RuntimeError(f"session failed: {result.get('error', 'invalid response')}")
                if result.get("status") == "FAIL":
                    if self.ready.get("continuous_batching"):
                        _check_generation_rejection(result, request, self._vocab_size)
                    self._empty(result.get("cache_after_error"))
                elif result.get("status") == "PASS":
                    self._empty(result.get("cache_after_generate"))
                    ids = result.get("token_ids")
                    if not matches_generation_request(request, result.get("request")):
                        raise RuntimeError("invalid session generated output")
                    check_generation_stop(request, result, vocab_size=self._vocab_size)
                    if self._prefix_options is not None:
                        restored = result.get("restored_tokens")
                        # 抢占重入后，已提交的输出也可能成为输入，末尾仍须实际计算。
                        limit = len(request["token_ids"]) + len(ids) - 1
                        if (type(restored) is not int or not 0 <= restored < limit or
                                restored % (self._prefix_options["snapshot_tokens"] or 128)):
                            raise RuntimeError("invalid Qwen3.5 restored prefix length")
                else:
                    raise RuntimeError("invalid session result status")
                if responses is None:
                    self._check_graph(result, decodes=len(result["token_ids"]) - 1 if result["status"] == "PASS" else None)
                if on_token is not None:
                    expected = result.get("token_ids") if result["status"] == "PASS" else [step["token_id"] for step in result.get("steps", [])]
                    if (not isinstance(expected, list) or any(type(token) is not int for token in expected) or
                            tokens != expected):
                        raise RuntimeError("token events do not match final result")
            except worker_recovery.SubmissionUnavailable as error:
                # 登记前被隔离不影响其他在途请求。已经写入的调用绝不向上交付可改派信号。
                if responses is not None and ticket is None:
                    raise
                self._dispose("failed")
                raise RuntimeError("generation failed after submission") from error
            except worker_recovery.RequestRecoveryFailed as error:
                # 组级故障已终止读者。只保存已交付的片段，不构造空闲负载或成功输出。
                error.report["streamed_token_ids"] = tokens
                try:
                    if self.request_log:
                        path.with_suffix(".response.json").write_text(json.dumps(error.report, ensure_ascii=False, indent=2))
                finally:
                    self._dispose("failed")
                raise
            except BaseException:
                self._dispose("failed")
                raise
            if observer_error is not None:
                raise GenerationObserverError(result, observer_error) from observer_error
            if result["status"] == "FAIL":
                if result.get("cancelled") is True:
                    raise GenerationCancelled(result)
                if result.get("error") == worker_recovery.INTERRUPTED:
                    raise GenerationInterrupted(result)
                if result.get("finish_reason") == "timeout":
                    raise GenerationTimedOut(result)
                raise GenerationRejected(result, self.ready.get("context_limit", LEGACY_CONTEXT))
            return result
        finally:
            if ticket is not None:
                self._active.discard(ticket.uuid)
                self._idle.notify_all()
            elif self._responses is None:
                self._cancel_event = None
                self._observer_error = None
            self._lock.release()

    def pd_command(self, request):
        """/** 调用原生 PD 存储或计算入口；只供持有副本调度权的本地交接服务使用。 */"""
        with self._lock:
            self._wait_idle()
            if self.state != "ready" or self.ready.get("pd_storage_protocol") != 1:
                raise RuntimeError("native worker does not support PD storage protocol 1")
            try:
                result = self._exchange({"id": self._next_id, "op": "pd", "request": request})
                if result.get("event") != "pd_result" or result.get("status") != "PASS":
                    raise RuntimeError("invalid native PD response")
                return result["result"]
            except BaseException:
                self._dispose("failed")
                raise

    def prefix_directory(self):
        """/** 返回最近一次已校验的原生目录副本；调用方独占副本时使用，不查询GPU或推测缓存。 */"""
        if self.state != 'ready' or not self.prefix_cache or not self._graph_state:
            raise RuntimeError('prefix directory requires a ready prefix-cache session')
        directory = validate_prefix_directory(self._graph_state[0]['prefix_cache'], required=True)
        return copy.deepcopy(directory)

    def clear_prefix_cache(self):
        """串行等待当前请求结束后清空 GPU 快照，保留模型、规约器及累计计数。"""
        if not self._lock.acquire(timeout=self.timeout):
            raise TimeoutError('session busy: prefix cache clear timed out')
        try:
            self._wait_idle()
            if self.state != 'ready':
                raise RuntimeError(f'session is {self.state}')
            try:
                result = self._exchange(dict(id=self._next_id, op='clear_prefix_cache'))
                if result.get('event') != 'prefix_cache_cleared' or result.get('status') != 'PASS':
                    raise RuntimeError('prefix cache clear failed')
                self._empty(result.get('cache'))
                self._check_graph(result, cleared=True)
                (self.output / f'clear-{result["id"]:06d}.json').write_text(json.dumps(result, indent=2))
                return result
            except BaseException:
                self._dispose('failed')
                raise
        finally:
            self._lock.release()

    def close(self):
        with self._lock:
            try:
                self._wait_idle()
            except BaseException:
                self._dispose("failed")
                raise
            if self.state in ("closed", "failed"):
                return
            if self.worker_recovering:
                self._dispose("closed")
                return
            if self.state in ("new", "starting"):
                # 尚未完成 ready 握手，不能发送 shutdown 或继续等待权重加载。
                self._dispose("closed")
                return
            try:
                self.shutdown = self._exchange(dict(id=self._next_id, op="shutdown"))
                if (self.shutdown.get("event") != "shutdown" or self.shutdown.get("status") != "PASS" or
                    self.shutdown.get("shutdown_complete") is not True):
                    raise RuntimeError("session shutdown failed")
                if self._uses_executor:
                    process_admission.check_receipt(self.shutdown, self._admission)
                    if self.shutdown.get("admission_policy") != self.ready.get("admission_policy"):
                        raise RuntimeError("admission policy changed during session")
                    if self.shutdown.get("continuous_batching") != self.ready.get("continuous_batching"):
                        raise RuntimeError("Qwen3.5 continuous batching changed during session")
                    for name in ("worker_epoch", "initial_workers", "worker_restart_limit", "worker_restart_interval_ms"):
                        if not worker_recovery.same(self.shutdown.get(name), self.ready.get(name)):
                            raise RuntimeError("worker recovery changed during shutdown")
                    check_qwen35_process(self.shutdown, self.devices, self._process.pid, family=self._family,
                                         expert_routing=self._expert_routing,
                                         cuda_graph=self.cuda_graph,
                                         cuda_graph_padding=self.cuda_graph_padding, mtp=self.mtp, live=False,
                                         initial_workers=self._initial_workers,
                                         utilization=self.utilization, online=self.online,
                                         chunked_prefill_size=self.chunked_prefill_size,
                                         max_batch=self.max_batch, max_batched_tokens=self.max_batched_tokens)
                    if self.shutdown.get("startup_candidate") != self.ready.get("startup_candidate"):
                        raise RuntimeError("Qwen3.5 startup candidate changed during session")
                    if self.shutdown.get("startup_attempts") != self.ready.get("startup_attempts"):
                        raise RuntimeError("Qwen3.5 startup attempts changed during session")
                    if self.shutdown["workers"] != self._workers:
                        raise RuntimeError("Qwen3.5 worker changed during shutdown")
                elif "workers" in self.shutdown and not worker_recovery.same(self.shutdown["workers"], self._workers):
                    # 旧版兼容应答可省略名单。若提供，归还证据只能来自原工作进程。
                    raise RuntimeError("session worker changed during shutdown")
                self._empty(self.shutdown.get("cache_after_unload"))
                self._check_graph(self.shutdown, reset=True)
                if wait_case(self._process, min(30, self.timeout)) != 0:
                    raise RuntimeError("session exited with failure")
                self._dispose("closed")
                (self.output / "shutdown.json").write_text(json.dumps(self.shutdown, indent=2))
            except BaseException:
                self._dispose("failed")
                raise

    def __exit__(self, exc_type, exc, traceback):
        if exc_type is not None:
            with self._lock:
                self._dispose("failed")
        else:
            self.close()

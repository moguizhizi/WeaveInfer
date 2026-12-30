#!/usr/bin/env python3
"""进程后端 HTTP 入口，负责限流、转发、SSE 或非流式聊天和协作取消。"""

import argparse
import hmac
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
from pathlib import Path
import queue
import re
import select
import shlex
import signal
import socket
import sqlite3
import sys
import threading
import time
import uuid

from . import process_admission
from .process_dp import ReplicaUnavailable
from .worker_recovery import RequestRecoveryFailed, WorkerUnavailable
from .qwen3_limits import MAX_CONTEXT_TOKENS
from .qwen3_process_chat import (ROOT, QWEN35_EXECUTORS, DEFAULT_GPU_MEMORY_UTILIZATION, model_backend,
                                 compat_batch_family, compat_batch_options, model_identity,
                                 prepare_request, valid_repeat_penalty, visible_tokens)
from .qwen3_process_session import (BACKEND, GenerationCancelled, GenerationInterrupted, GenerationObserverError,
                                    GenerationRejected, GenerationTimedOut, Qwen3ProcessSession)


class HTTPError(ValueError):
    def __init__(self, status, message):
        self.status = status
        super().__init__(message)


def error_body(message):
    if isinstance(message, GenerationRejected) and "kv_rejection" in message.report:
        # 会话已将拒绝证据与请求、加载回执逐项核对。这里只适配 HTTP 格式。
        evidence = message.report["kv_rejection"]
        maximum = evidence["max_supported_input_tokens"]
        hint = f"输入长度超过当前推理副本的 KV Cache 容量上限，请将输入缩短至 {maximum} 个 Token 以内。"
        if maximum > message.context_limit:
            hint += f"当前入口的上下文另限 {message.context_limit} 个 Token，请同时为生成留出空间。"
        return dict(error=dict(code="kv_cache_capacity_exceeded", retryable=False, message=hint, **evidence))
    return dict(error=dict(message=str(message), type="request_error"))


def validate_payload(payload, model_name):
    """只接受明确支持的聊天语义；未知参数、工具和多模态均显式拒绝。"""
    if not isinstance(payload, dict):
        raise HTTPError(400, "request must be a JSON object")
    fields = {"model", "messages", "max_tokens", "temperature", "top_p", "top_k", "seed", "stream", "stream_options",
              "priority", "stop_token_ids", "repeat_penalty"}
    if set(payload) - fields:
        raise HTTPError(400, "unsupported fields: " + ", ".join(sorted(set(payload) - fields)))
    if payload.get("model") != model_name:
        raise HTTPError(404, "unknown model")
    if not valid_repeat_penalty(payload.get("repeat_penalty", 1.0)):
        raise HTTPError(400, "invalid repeat_penalty")
    stops = payload.get("stop_token_ids", [])
    if not isinstance(stops, list) or any(type(t) is not int or not 0 <= t <= 4294967295 for t in stops):
        raise HTTPError(400, "stop_token_ids must be a list of nonnegative integer IDs")
    if type(payload.get("priority", 0)) is not int:
        raise HTTPError(400, "priority must be an integer")
    if type(payload.get("stream", False)) is not bool:
        raise HTTPError(400, "stream must be boolean")
    if "stream_options" in payload:
        options = payload["stream_options"]
        if (not payload.get("stream") or not isinstance(options, dict) or
                set(options) - {"include_usage"} or type(options.get("include_usage", False)) is not bool):
            raise HTTPError(400, "stream_options only supports include_usage:boolean with stream=true")
    messages = payload.get("messages")
    if not isinstance(messages, list) or not messages or len(messages) > 64:
        raise HTTPError(400, "messages must contain 1..64 text messages")
    for index, message in enumerate(messages):
        if (not isinstance(message, dict) or set(message) != {"role", "content"} or
                message["role"] not in ("system", "user", "assistant") or
                not isinstance(message["content"], str) or not message["content"].strip()):
            raise HTTPError(400, "messages require role and nonempty text content")
        if message["role"] == "system" and index != 0:
            raise HTTPError(400, "system message is only allowed first")
        try:
            message["content"].encode("utf-8")
        except UnicodeError as error:
            raise HTTPError(400, "message content must be valid Unicode") from error
    dialogue = messages[1:] if messages[0]["role"] == "system" else messages
    if (not dialogue or dialogue[-1]["role"] != "user" or
            any(message["role"] != ("user" if i % 2 == 0 else "assistant") for i, message in enumerate(dialogue))):
        raise HTTPError(400, "messages must alternate user/assistant and end with user")
    for key, default, minimum, maximum in (("max_tokens", 32, 1, MAX_CONTEXT_TOKENS), ("top_k", 0, 0, 4294967295),
                                            ("seed", 0, 0, 4294967295)):
        value = payload.get(key, default)
        if type(value) is not int or not minimum <= value <= maximum:
            raise HTTPError(400, f"invalid {key}")
    for key, default in (("temperature", 0.0), ("top_p", 1.0)):
        value = payload.get(key, default)
        try:
            finite = type(value) in (int, float) and math.isfinite(value)
        except OverflowError:
            finite = False
        if not finite:
            raise HTTPError(400, f"invalid {key}")
        if (key == "temperature" and value < 0) or (key == "top_p" and not 0 < value <= 1):
            raise HTTPError(400, f"invalid {key}")


@dataclass
class Job:
    """/**
     * 保存进程推理 HTTP 服务中一个请求的排队、取消和响应状态。
     * ChatService 从接收到收尾持有此记录。HTTP 线程与转发线程通过事件及队列交互。
     * 原生推理由 session 执行，本对象不拥有模型权重或 GPU KV 内存。
     * done 表示请求已收尾，是否成功仍须查看 status 和 response。
     */"""

    id: str  # 外部 X-Request-ID；未提供时在 submit 中生成 UUID，同一时刻不能重复登记。
    payload: dict  # 通过入口校验后复制的请求 JSON，避免后续调用方修改原始对象。
    internal_uuid: str = field(default_factory=lambda: uuid.uuid4().hex, init=False)  # 通过入口校验后生成，随请求传递至资源回收。
    deadline: float  # 提交时计算的单调时钟绝对秒数，包含排队与执行时间。
    cancel: threading.Event = field(default_factory=threading.Event)  # 取消、断连或超时后置位，供调度及执行检查。
    native_cancel: threading.Event = field(default_factory=threading.Event, init=False)  # 仅显式取消或断连通知支持时限的会话。
    done: threading.Event = field(default_factory=threading.Event)  # 最终响应记录完成后置位，唤醒 HTTP 等待方。
    cancel_status: int = 499  # 取消的 HTTP 状态；默认 499，截止超时等原因可覆盖此值。
    cancel_reason: str = "request cancelled"  # 取消时写入的错误说明，与 cancel_status 一并返回。
    status: int = 0  # 最终 HTTP 状态码；0 表示尚未写入收尾结果。
    response: dict = field(default_factory=dict)  # 收尾时保存的成功响应或错误 JSON。
    native_id: int | None = None  # 原生执行报告中的请求编号；报告尚未返回时为 None。
    dp_rank: int | None = None  # DP 预约或执行报告确定的副本 rank；未选择或非 DP 时可为 None。
    dp_request_id: int | None = None  # DP 调度层的请求编号；不同于外部 id，未取得时为 None。
    created: int = field(default_factory=lambda: int(time.time()))  # Unix 时间戳（秒），用于 API 响应的 created。
    enqueued_at: float | None = None  # 入队时的单调时钟秒数，入队前为 None。
    dequeued_at: float | None = None  # 调度出队时的单调时钟秒数，出队前为 None。
    events: queue.Queue = field(default_factory=lambda: queue.Queue(maxsize=64))  # 最多缓存 64 条流式文本事件，供 HTTP 线程读取。
    reservation: dict | None = None  # 普通 DP 预约。负载策略在接收时登记，其他策略在分词后登记，尚未预约时为 None。


class IncrementalTextDecoder:
    """复用同一 tokenizer；保留 UTF-8 未完成字节产生的尾部替换字符，禁止修改已发送前缀。"""

    def __init__(self, tokenizer):
        self.tokenizer, self.ids, self.text = tokenizer, [], ""

    def push(self, token):
        self.ids.append(token)
        return self._decode(final=False)

    def finish(self):
        return self._decode(final=True)

    def _decode(self, final):
        text = self.tokenizer.decode(self.ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        if not final:
            text = text.rstrip("\ufffd")
        if not text.startswith(self.text):
            raise ValueError("tokenizer changed an already emitted text prefix")
        delta, self.text = text[len(self.text):], text
        return delta


class SubmissionHistory:
    """/** 保存单个 HTTP 服务实例内的取消定位信息，由 ChatService 的条件锁串行访问。

    最近的结束记录仅保存 UUID 与外部 ID。更早的提交只保留外部 ID 的歧义信息，
    不让结束记录的淘汰使旧客户端误取消同名新请求。实例关闭时释放临时索引。
    */"""

    def __init__(self, capacity=4096):
        self._capacity = capacity  # 内存中最多保留的结束记录数，按完成顺序淘汰。
        self._recent = OrderedDict()  # 已结束提交的 UUID -> 外部 ID，不持有请求或生成结果。
        # 空文件名表示 SQLite 私有临时库。只记录是否发生过多次提交，避免常驻所有历史请求。
        self._index = sqlite3.connect("", isolation_level=None, check_same_thread=False)  # 服务独占，仅在条件锁内访问。
        self._index.execute("CREATE TABLE submitted(id TEXT PRIMARY KEY, reused INTEGER) WITHOUT ROWID")
        self._available = True  # 索引出错后只允许精确匹配，禁止用残缺记录推断目标唯一。

    def contains(self, submission_id):
        return submission_id in self._recent

    def finish(self, job):
        self._recent[job.internal_uuid] = job.id
        if len(self._recent) > self._capacity:
            self._recent.popitem(last=False)
        if self._available:
            try:
                self._index.execute("INSERT INTO submitted VALUES (?, 0) ON CONFLICT(id) DO UPDATE SET reused=1",
                                    (job.id,))
            except sqlite3.Error:
                self._available = False

    def finished(self, request_id, submission_id, active):
        """/** 精确标识失配时只查原提交。旧入口必须同时排除已淘汰的同名历史。 */"""
        if submission_id is not None:
            return self._recent.get(submission_id) == request_id

        row = None
        if self._available:
            try:
                row = self._index.execute("SELECT reused FROM submitted WHERE id=?", (request_id,)).fetchone()
            except sqlite3.Error:
                self._available = False
        if not self._available:
            raise HTTPError(503, "submission history unavailable; provide X-Submission-ID")
        if row and (active or row[0]):
            raise HTTPError(409, "ambiguous request ID; provide X-Submission-ID")
        return bool(row) and request_id in self._recent.values()

    def close(self):
        self._available = False
        self._index.close()


class ChatService:
    """/** 按服务进程统计未结束请求。支持并发的会话直接转发，旧协议沿用有界队列。 */"""

    def __init__(self, session, tokenizer, model, model_name, output, *, queue_size=8, request_timeout=120,
                 max_inflight_requests=None, request_log=True):
        if type(request_log) is not bool:
            raise ValueError("request_log must be boolean")
        if max_inflight_requests is not None and (type(max_inflight_requests) is not int or max_inflight_requests < 1):
            raise ValueError("max_inflight_requests must be a positive integer")
        if (type(queue_size) is not int or queue_size < 1 or
                not math.isfinite(request_timeout) or request_timeout <= 0):
            raise ValueError("queue_size and request_timeout must be positive")
        if session.ready.get("cancellation") not in ("request_id_datagram", "round_boundary"):
            raise ValueError("native cancellation support required; rebuild weaveinfer_tp_generate")
        if session.ready.get("token_events") is not True:
            raise ValueError("native token events required; rebuild weaveinfer_tp_generate")
        self.session, self.tokenizer = session, tokenizer
        # 准入策略取自本次会话的回执。服务独占优先级凭据，未配置时仅允许默认优先级。
        self._priority_enabled = session.ready.get("admission_policy", {}).get("policy") == "priority"
        key = os.getenv(process_admission.PRIORITY_KEY) if self._priority_enabled else None
        if key and not re.fullmatch(r"[!-~]+", key):
            raise ValueError("invalid priority service key")
        self._priority_auth = "Bearer " + key if key else None  # 只供入口授权检查，禁止写入请求和执行日志。
        self.model, self.model_name, self.output = Path(model), model_name, Path(output)
        self._request_log = request_log  # 默认逐请求写入 HTTP 记录，关闭时仍维护取消历史和交付状态。
        self.queue_size, self.request_timeout = queue_size, request_timeout
        self._condition = threading.Condition()
        self.max_inflight_requests = max_inflight_requests  # 全部副本共用，None 时不限制未结束请求数。
        self._jobs = {}  # 本服务持有的单次提交，外部 ID 仅用于当前活动记录的检索。
        self._inflight = set()  # 已占名额的内部 UUID，收到最终结果或提交前失败才移除。
        self._history = SubmissionHistory()  # 结束记录和复用标记随服务实例销毁，由条件锁保护。
        self._active = {}  # 已转发或准备输入的请求，取消事件只通知对应调用者。
        self._queue = deque()  # 仅旧协议及未迁移的副本池使用，支持并发收发时保持为空。
        # 服务存活期间累计，仅显式启用后采集事件。所有计数由调度条件锁保护。
        self._metrics = {} if getattr(session, "enable_metrics", False) else None
        self._created = time.monotonic() if self._metrics is not None else None
        # HTTP 与模型文本接口可能共用一个实例。独立传入的分词器不占用模型侧的锁。
        shared = getattr(session, "_text_lock", None) if getattr(session, "hf_tokenizer", None) is tokenizer else None
        self._tokenizer_lock = shared if shared is not None else threading.Lock()
        self._stopping = False
        self.failure = None
        self._threads = []
        self._remaining = 0
        # 普通 DP 提供 HTTP 预预约；Attention DP/EP 在联合轮次队列内执行 load。
        # 策略同名不代表两类执行器都实现了普通 DP 的预约接口。
        self._dp_identity = getattr(session, "accepts_submission_uuid", False) is True  # 普通 DP 预约和执行沿用入口 UUID。
        self._load_routing = (getattr(session, 'routing', None) == 'load' and
                              callable(getattr(session, '_reserve', None)))
        # 普通 DP 只有全组确认并发能力才直接转交。仍复用负载预约和 UUID，无需等待前一个请求结束。
        self._direct = (session.ready.get("session_multiplex") == 1 and (not self._load_routing or self._dp_identity))
        # 会话握手后固定。支持截止时间时，服务仍抑制过期输出，但不把超时转成显式取消。
        self._native_deadlines = self._direct and session.ready.get("request_deadline") == "monotonic_ns"
        self._relays = set()  # 直接转发模式下尚未退出的调用线程，停服时与会话一同排空。
        self._deadline_thread = None  # 直接转发和负载预约共用单一的超时通知线程。
        try:
            with self._condition:
                consumers = 0 if self._direct else getattr(session, 'concurrency', 1)
                for rank in range(consumers):
                    thread = threading.Thread(target=self._run, args=(rank,), name=f"qwen3-http-scheduler-{rank}")
                    thread.start()
                    self._threads.append(thread)
                    self._remaining += 1
                if self._direct or self._load_routing:
                    self._deadline_thread = threading.Thread(target=self._expire, name='qwen3-http-deadlines')
                    self._deadline_thread.start()
        except BaseException:
            self.close()
            raise

    def submit(self, payload, request_id=None, *, authorization=()):
        # 固定用于权限检查的顶层字段，与后续转发同源。
        if isinstance(payload, dict):
            payload = dict(payload)
        validate_payload(payload, self.model_name)
        if payload.get("priority", 0):
            if not self._priority_enabled:
                raise HTTPError(400, "nonzero priority requires --scheduling-policy priority")
            if (not self._priority_auth or len(authorization) != 1 or not authorization[0].isascii()
                    or not hmac.compare_digest(authorization[0], self._priority_auth)):
                raise HTTPError(403, "not authorized to submit nonzero priority")
        request_id = request_id or uuid.uuid4().hex
        if not re.fullmatch(r"[A-Za-z0-9_.-]{1,64}", request_id):
            raise HTTPError(400, "X-Request-ID must contain 1..64 letters, digits, _, . or -")
        # 生成内部唯一日志名；用户重复使用已完成的外部 ID 不会覆盖历史记录。
        job = Job(request_id, json.loads(json.dumps(payload, allow_nan=False)), time.monotonic() + self.request_timeout)
        with self._condition:
            if self._stopping or self.failure is not None or self.session.state != "ready":
                raise HTTPError(503, "model service unavailable")
            if request_id in self._jobs:
                raise HTTPError(409, "request ID is already active or queued")
            if self.max_inflight_requests is not None and len(self._inflight) >= self.max_inflight_requests:
                raise HTTPError(503, "in-flight request limit reached")
            if job.internal_uuid in self._inflight or self._history.contains(job.internal_uuid):
                raise HTTPError(503, "internal request identity collision")
            if not self._direct:
                waiting = (sum(item.reservation['state'] == 'queued' for item in self._jobs.values())
                           if self._load_routing else len(self._queue))
                if waiting >= self.queue_size:
                    raise HTTPError(429, "request queue is full")
            if self._load_routing:
                identity = dict(_uuid=job.internal_uuid) if self._dp_identity else {}
                try:
                    job.reservation = self.session._reserve(job.cancel, job.deadline, **identity)
                except TimeoutError as error:
                    # 尚未登记请求。将选卡超时交付给客户端，避免连接层将它当作读写超时直接断开。
                    raise HTTPError(504, "request deadline exceeded before DP admission") from error
                except ReplicaUnavailable as error:
                    raise HTTPError(503, "no available DP replica") from error
                job.dp_rank, job.dp_request_id = job.reservation['rank'], job.reservation['id']
            self._jobs[request_id] = job
            self._inflight.add(job.internal_uuid)
            job.enqueued_at = time.monotonic()
            if self._direct:
                job.dequeued_at = job.enqueued_at
                self._active[job.id] = job
                relay = None
                try:
                    relay = threading.Thread(target=self._forward, args=(job,), name=f"tp-http-{job.internal_uuid[:8]}")
                    self._relays.add(relay)
                    relay.start()
                except Exception as error:
                    self._active.pop(job.id)
                    self._jobs.pop(job.id)
                    self._inflight.remove(job.internal_uuid)
                    self._relays.discard(relay)
                    if job.reservation is not None:
                        self.session._withdraw(job.reservation)
                    raise HTTPError(503, "cannot forward request") from error
            else:
                self._queue.append(job)
            self._condition.notify_all()
        return job

    def _expire(self):
        """/** 全部已接收请求共用一个超时线程，超时信号仅转交给原始提交。 */"""
        with self._condition:
            while not self._stopping:
                now = time.monotonic()
                if self._jobs and self.session.state not in ('ready', 'recovering'):
                    self.failure = 'native session unavailable' if self._direct else 'DP pool unavailable'
                    self._stopping = True
                    for job in list(self._jobs.values()):
                        self.cancel(job.id, 503, self.failure, expected_job=job)
                    self._condition.notify_all()
                    break
                for job in list(self._jobs.values()):
                    if job.deadline <= now and not job.cancel.is_set():
                        self.cancel(job.id, 504, 'request deadline exceeded', expected_job=job)
                pending = [job.deadline for job in self._jobs.values() if not job.cancel.is_set()]
                delay = max(0, min(pending) - time.monotonic()) if pending else None
                if self._load_routing and self._jobs:
                    delay = min(0.05, delay) if delay is not None else 0.05
                self._condition.wait(delay)

    def _finish(self, job, status, response):
        # 调用者持有 condition。迟到的旧提交不能归还同名新请求的名额。
        if self._jobs.get(job.id) is not job:
            return
        try:
            if job.reservation is not None:
                self.session._withdraw(job.reservation)
                job.dp_rank = job.reservation['rank']  # 仍未发送时可能已交给其他健康副本。
            if self._request_log:
                finished = time.monotonic()
                queue_end = finished if job.dequeued_at is None else job.dequeued_at
                timing = dict(enqueued_at=job.enqueued_at, dequeued_at=job.dequeued_at, finished_at=finished,
                              queue_ms=1000 * (queue_end - job.enqueued_at),
                              service_ms=None if job.dequeued_at is None else 1000 * (finished - job.dequeued_at))
                path = self.output / ("http-" + uuid.uuid4().hex + ".json")
                path.write_text(json.dumps(dict(id=job.id, uuid=job.internal_uuid, native_id=job.native_id,
                                                dp_rank=job.dp_rank, dp_request_id=job.dp_request_id,
                                                request=job.payload, status=status, response=response, timing=timing),
                                           ensure_ascii=False, allow_nan=False, indent=2))
        except Exception as error:
            self.failure = f"cannot persist HTTP result: {error}"
            status, response = 503, error_body("cannot persist request result")
        job.status, job.response = status, response
        self._history.finish(job)
        self._jobs.pop(job.id)
        self._inflight.remove(job.internal_uuid)
        job.done.set()
        self._condition.notify_all()

    def cancel_submission(self, request_id, submission_id=None):
        """/** 在同一临界区内核对提交身份和受理取消，返回 HTTP 状态及响应，不等待原生回执。 */"""
        with self._condition:
            job = self._jobs.get(request_id)
            if self._history.finished(request_id, submission_id, job is not None):
                return 200, dict(id=request_id, status="finished", cancellation_requested=False)
            if job is None or (submission_id is not None and job.internal_uuid != submission_id):
                raise HTTPError(404, "submission not found")
            self.cancel(request_id, expected_job=job)
            return 202, dict(id=request_id, cancellation_requested=True)

    def cancel(self, request_id, status=499, reason="request cancelled", *, expected_job=None):
        with self._condition:
            job = self._jobs.get(request_id)
            if job is None or (expected_job is not None and job is not expected_job):
                return False
            if job.cancel.is_set():
                return True
            job.cancel_status, job.cancel_reason = status, reason
            job.cancel.set()
            if status != 504:
                job.native_cancel.set()
            if self._active.get(job.id) is not job:
                self._queue.remove(job)
                self._finish(job, job.cancel_status, error_body(job.cancel_reason))
            elif job.reservation is not None:
                self.session._withdraw(job.reservation)
            return True

    def health(self):
        with self._condition:
            ready = not self._stopping and self.failure is None and self.session.state == "ready"
            return dict(status="ready" if ready else "unavailable", backend=self.session.ready.get('backend', BACKEND), model=self.model_name,
                        active_request_id=next(iter(self._active), None), active_request_ids=list(self._active),
                        queued_request_ids=[job.id for job in self._queue], queue_capacity=None if self._direct else self.queue_size,
                        inflight_requests=len(self._inflight), max_inflight_requests=self.max_inflight_requests,
                        direct_submission=self._direct,
                        workers=self.session.ready["workers"], model_load_count=self.session.ready.get('model_load_count', 1),
                        dp_size=getattr(self.session, 'dp_size', 1),
                        attention_dp_size=getattr(self.session, 'attention_dp_size', 1),
                        ep_size=getattr(self.session, 'ep_size', 1),
                        dp_routing=getattr(self.session, 'routing', 'round_robin'),
                        replicas=self.session.ready.get('replicas', []),
                        replica_faults=self.session.replica_faults() if self._dp_identity else [],
                        replica_load=self.session.load_snapshot() if self._load_routing else [])

    def _emit(self, job, text):
        # 回调不能阻塞原生事件读取；慢客户端取消当前请求并继续读取原生取消确认。
        if not text or job.cancel.is_set():
            return
        try:
            job.events.put_nowait(text)
        except queue.Full:
            self.cancel(job.id, 503, "stream consumer too slow", expected_job=job)

    def _generate(self, job):
        payload = job.payload
        with self._tokenizer_lock:
            request = prepare_request(self.model, self.tokenizer, None, messages=payload["messages"],
                max_new_tokens=payload.get("max_tokens", 32), temperature=payload.get("temperature", 0.0),
                top_k=payload.get("top_k", 0), top_p=payload.get("top_p", 1.0), seed=payload.get("seed", 0),
                stop_token_ids=payload.get("stop_token_ids"), repeat_penalty=payload.get("repeat_penalty", 1.0),
                coordinator_length_check=self._direct and (self._dp_identity or "kv_capacity" in self.session.ready))
        if job.cancel.is_set() or time.monotonic() >= job.deadline:
            raise HTTPError(job.cancel_status if job.cancel.is_set() else 504,
                            job.cancel_reason if job.cancel.is_set() else "request deadline exceeded")
        decoder = IncrementalTextDecoder(self.tokenizer) if payload.get("stream") else None

        submitted = job.deadline - self.request_timeout
        last_token = None
        if self._metrics is not None:
            with self._condition:
                self._metrics["requests"] = self._metrics.get("requests", 0) + 1
                self._metrics["queue_ns"] = self._metrics.get("queue_ns", 0) + int((time.monotonic() - submitted) * 1e9)

        def on_token(token):
            nonlocal last_token
            if self._metrics is not None:
                now = time.monotonic()
                key = "ttft" if last_token is None else "itl"
                elapsed = now - (submitted if last_token is None else last_token)
                with self._condition:
                    for suffix, delta in (("_ns", int(elapsed * 1e9)), ("_count", 1)):
                        self._metrics[key + suffix] = self._metrics.get(key + suffix, 0) + delta
                last_token = now
            if decoder is None or token in request.get("stop_token_ids", ()):
                return
            with self._tokenizer_lock:
                text = decoder.push(token)
            self._emit(job, text)

        timer = None
        if self._deadline_thread is None:
            timer = threading.Timer(max(0, job.deadline - time.monotonic()), self.cancel,
                                    args=(job.id, 504, "request deadline exceeded"), kwargs=dict(expected_job=job))
            timer.start()
        try:
            if self._dp_identity and job.reservation is None:
                job.reservation = self.session._reserve(job.cancel, job.deadline, request,
                                                        _uuid=job.internal_uuid, _accepted=True)
            identified = (self._direct or self._dp_identity or getattr(self.session, "accepts_round_uuid", False) is True
                          or getattr(self.session, "_dense_qwen35", False)
                          or getattr(self.session, "backend", None) in QWEN35_EXECUTORS)
            extra = {"_uuid": job.internal_uuid} if identified else {}
            if job.payload.get("priority", 0):
                extra["priority"] = job.payload["priority"]
            if self._native_deadlines:
                # 沿用提交时刻，排队、分词和等待写入均不延长时限。超时由协调器独立裁决。
                extra["_deadline_ns"] = math.ceil(job.deadline * 1_000_000_000)
            cancel_event = job.native_cancel if self._native_deadlines else job.cancel
            callback = on_token if decoder or self._metrics is not None else None
            if job.reservation is not None:
                report = self.session._generate_reserved(job.reservation, request, cancel_event=cancel_event,
                                                         on_token=callback, **extra)
            else:
                report = self.session.generate(request, cancel_event=cancel_event, on_token=callback, **extra)
            job.native_id = report["id"]
            job.dp_rank, job.dp_request_id = report.get('dp_rank'), report.get('dp_request_id')
        except (GenerationRejected, GenerationObserverError) as error:
            job.native_id = error.report["id"]
            job.dp_rank = error.report.get('dp_rank', job.dp_rank)
            job.dp_request_id = error.report.get('dp_request_id', job.dp_request_id)
            raise
        finally:
            if timer is not None:
                timer.cancel()
                timer.join()
        if decoder:
            try:
                with self._tokenizer_lock:
                    tail = decoder.finish()
                self._emit(job, tail)
            except ValueError as error:
                raise HTTPError(500, f"final text decoding failed: {error}") from error
            text = decoder.text
            if job.cancel.is_set():
                # 取消期间可能丢弃过增量；即使原生恰好已完成，也不能发送成功 DONE。
                raise HTTPError(job.cancel_status, job.cancel_reason)
        else:
            with self._tokenizer_lock:
                text = self.tokenizer.decode(visible_tokens(request, report), skip_special_tokens=True,
                                             clean_up_tokenization_spaces=False)
        return dict(id="chatcmpl-" + job.id, object="chat.completion", created=job.created, model=self.model_name,
                    choices=[dict(index=0, message=dict(role="assistant", content=text),
                                  finish_reason="stop" if report["finish_reason"] in ("eos", "stop") else "length")],
                    usage=dict(prompt_tokens=len(request["token_ids"]), completion_tokens=len(report["token_ids"]),
                               total_tokens=len(request["token_ids"]) + len(report["token_ids"])))

    def _dispatch_job(self, job):
        """/** 提交一次生成并等待本次收尾。取消通知本身不会归还入口名额。 */"""
        try:
            if self.failure is not None:
                raise HTTPError(503, "model service unavailable")
            if time.monotonic() >= job.deadline:
                raise HTTPError(504, "request deadline exceeded in queue")
            response, status = self._generate(job), 200
        except GenerationCancelled:
            status, response = job.cancel_status, error_body(job.cancel_reason)
        except (GenerationInterrupted, RequestRecoveryFailed) as error:
            status, response = 503, error_body(error)
        except WorkerUnavailable:
            status, response = 503, error_body("worker group temporarily unavailable")
        except ReplicaUnavailable:
            status, response = 503, error_body("DP replica unavailable; generation interrupted")
        except GenerationTimedOut as error:
            status, response = 504, error_body(error)
        except GenerationObserverError as error:
            status, response = 500, error_body(error)
        except HTTPError as error:
            status, response = error.status, error_body(error)
        except TimeoutError as error:
            status, response = 504, error_body(error)
            if self.session.state not in ('ready', 'recovering'):
                self.failure = str(error)
                status = 503
        except (GenerationRejected, ValueError) as error:
            if self.session.state not in ("ready", "recovering"):
                self.failure = str(error)
                status, response = 503, error_body("native session failed; inspect server logs")
            else:
                status, response = 400, error_body(error)
        except Exception as error:
            self.failure = str(error)
            status, response = 503, error_body("generation failed; inspect server logs")

        with self._condition:
            # 原生成功到文本交付之间仍可能收到取消或到达时限。所有入口在同一把锁内复核并收尾。
            if status == 200:
                if job.cancel.is_set():
                    status, response = job.cancel_status, error_body(job.cancel_reason)
                elif time.monotonic() >= job.deadline:
                    status, response = 504, error_body('request deadline exceeded')
            self._finish(job, status, response)
            self._active.pop(job.id, None)

    def _forward(self, job):
        """/** 向支持并发的会话直接转发，保持 HTTP 线程可处理断连和流式输出。 */"""
        try:
            self._dispatch_job(job)
        except BaseException as error:
            with self._condition:
                self.failure = str(error)
                self._finish(job, 503, error_body("request forwarding failed"))
                self._active.pop(job.id, None)
        finally:
            with self._condition:
                self._relays.discard(threading.current_thread())
                self._condition.notify_all()

    def _run(self, rank=0):
        job = None
        try:
            while True:
                with self._condition:
                    self._condition.wait_for(lambda: self._stopping or any(
                        not self._load_routing or item.dp_rank == rank for item in self._queue))
                    if self._stopping:
                        break
                    job = next(item for item in self._queue if not self._load_routing or item.dp_rank == rank)
                    self._queue.remove(job)
                    job.dequeued_at = time.monotonic()
                    self._active[job.id] = job
                self._dispatch_job(job)
                with self._condition:
                    job = None
                    if self.failure is not None:
                        break
        except BaseException as error:
            self.failure = str(error)
        finally:
            with self._condition:
                self._stopping = True
                if job is not None and job.id in self._active:
                    self._finish(job, 503, error_body('scheduler failed'))
                    self._active.pop(job.id, None)
                for request_id in list(self._jobs):
                    self.cancel(request_id, 503, 'model service stopped')
                self._remaining -= 1
                last = self._remaining == 0
                self._condition.notify_all()
            if last:
                try:
                    self.session.close()
                except BaseException as error:
                    self.failure = f"session cleanup failed: {error}"

    def close(self):
        with self._condition:
            self._stopping = True
            for request_id in list(self._jobs):
                self.cancel(request_id, 503, "server shutting down")
            relays = list(self._relays)
            self._condition.notify_all()
        # 取消不强行打断 NCCL；会话总超时负责失败时回收整个进程组。
        deadline = time.monotonic() + self.session.timeout + 40
        for thread in self._threads + relays:
            thread.join(max(0, deadline - time.monotonic()))
        if self._deadline_thread is not None and self._deadline_thread.ident is not None:
            self._deadline_thread.join(max(0, deadline - time.monotonic()))
        if (any(thread.is_alive() for thread in self._threads + relays)
                or (self._deadline_thread is not None and self._deadline_thread.is_alive())):
            raise RuntimeError("scheduler did not stop within session timeout")
        with self._condition:
            self._history.close()
        if not self._threads:
            self.session.close()
        if self.failure is not None or self.session.state != "closed":
            raise RuntimeError(self.failure or "session did not close cleanly")


class ChatHandler(BaseHTTPRequestHandler):
    """/** 每条连接只处理一次 HTTP 请求。可选中间回执和最终响应绑定同一个服务端提交。 */"""

    protocol_version = "HTTP/1.1"  # 允许客户端明确请求 102 回执，不复用连接。

    def log_message(self, format, *args):
        pass  # 每个已提交请求单独保存 JSON，避免并发 stderr 混入文本输出。

    def setup(self):
        super().setup()
        self.connection.settimeout(10)

    def _submission_headers(self, job):
        self.send_header("X-Request-ID", job.id)
        self.send_header("X-Submission-ID", job.internal_uuid)

    def _reply(self, status, body, job=None):
        data = json.dumps(body, ensure_ascii=False, allow_nan=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Connection", "close")
        if job is not None:
            self._submission_headers(job)
        if status == 429:
            self.send_header("Retry-After", "1")
        self.end_headers()
        self.wfile.write(data)

    def _disconnected(self):
        if not select.select([self.connection], [], [], 0)[0]:
            return False
        # 不支持流水化/复用连接；请求读完后客户端再发数据也视为放弃当前请求。
        self.connection.recv(1, socket.MSG_PEEK | socket.MSG_DONTWAIT)
        return True

    def _sse_data(self, value):
        data = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, allow_nan=False)
        self.wfile.write(("data: " + data + "\n\n").encode("utf-8"))
        self.wfile.flush()

    def _stream_reply(self, service, job):
        """逐条发送增量；成功结束必须等原生结果/KV 清理和审计落盘，错误流没有 DONE。"""
        started = False
        heartbeat = time.monotonic()

        def chunk(delta, finish=None):
            return dict(id="chatcmpl-" + job.id, object="chat.completion.chunk", created=job.created,
                        model=service.model_name, choices=[dict(index=0, delta=delta, finish_reason=finish)])

        def start():
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("X-Accel-Buffering", "no")
            self.send_header("Connection", "close")
            self._submission_headers(job)
            self.end_headers()
            self._sse_data(chunk(dict(role="assistant", content="")))

        def stopped():
            # 原生超时可能先于 HTTP 定时线程完成。已按时成功收尾的请求仍须排空有效文本。
            if not job.done.is_set() and not job.cancel.is_set() and time.monotonic() >= job.deadline:
                service.cancel(job.id, 504, "request deadline exceeded", expected_job=job)
            return job.cancel.is_set() or (job.done.is_set() and job.status in (499, 504))

        while True:
            if self._disconnected():
                service.cancel(job.id, 499, "client disconnected", expected_job=job)
                return
            if stopped():
                if job.done.wait(0.05):
                    break
                continue
            try:
                text = job.events.get(timeout=0.05)
            except queue.Empty:
                if job.done.is_set():
                    # done 可能在 get 超时与检查之间置位；必须再排空最后一个文本增量。
                    try:
                        text = job.events.get_nowait()
                    except queue.Empty:
                        break
                else:
                    if started and time.monotonic() - heartbeat >= 1:
                        self.wfile.write(b": keep-alive\n\n")
                        self.wfile.flush()
                        heartbeat = time.monotonic()
                    continue
            # 取队列和写响应头均可能阻塞。取消后不再启动新流或发送尚未交付的增量。
            if stopped():
                continue
            if not started:
                start()
                started = True
                if stopped():
                    continue
            self._sse_data(chunk(dict(content=text)))

        if job.status != 200:
            if started:
                self._sse_data(dict(error=dict(job.response["error"], code=job.status)))
            else:
                self._reply(job.status, job.response, job)
            return
        if not started:
            start()
        self._sse_data(chunk({}, job.response["choices"][0]["finish_reason"]))
        if job.payload.get("stream_options", {}).get("include_usage", False):
            usage = chunk({})
            usage.update(choices=[], usage=job.response["usage"])
            self._sse_data(usage)
        self._sse_data("[DONE]")

    def _dispatch(self):
        service = self.server.service
        if self.command == "GET" and self.path == "/metrics" and service._metrics is not None:
            from .hicache import metrics_text
            stats = service.session.hierarchical_cache_stats()
            with service._condition:
                stats.update(service._metrics, active_requests=len(service._active),
                             queued_requests=len(service._queue), uptime_seconds=time.monotonic()-service._created)
            data = metrics_text(stats).encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        if self.command == "GET" and self.path == "/health":
            body = service.health()
            return self._reply(200 if body["status"] == "ready" else 503, body)
        if self.command == "GET" and self.path == "/v1/models":
            return self._reply(200, dict(object="list", data=[dict(id=service.model_name, object="model", owned_by="weaveinfer")]))
        if self.command == "DELETE" and self.path.startswith("/v1/requests/"):
            request_id = self.path[len("/v1/requests/"):]
            keys = self.headers.get_all("X-Submission-ID", [])
            if len(keys) > 1:
                raise HTTPError(400, "only one X-Submission-ID is allowed")
            status, body = service.cancel_submission(request_id, keys[0] if keys else None)
            return self._reply(status, body)
        if self.command != "POST" or self.path != "/v1/chat/completions":
            raise HTTPError(404, "unknown endpoint")
        lengths = self.headers.get_all("Content-Length", [])
        if self.headers.get("Transfer-Encoding") or len(lengths) != 1 or not re.fullmatch(r"[0-9]+", lengths[0]):
            raise HTTPError(400, "one Content-Length is required; chunked requests are unsupported")
        if len(lengths[0]) > 6:
            raise HTTPError(413, "JSON body exceeds 65536 bytes")
        size = int(lengths[0])
        if not 0 < size <= 65536:
            raise HTTPError(413, "JSON body must contain 1..65536 bytes")
        if self.headers.get_content_type() != "application/json":
            raise HTTPError(415, "Content-Type must be application/json")
        raw = self.rfile.read(size)
        if len(raw) != size:
            raise HTTPError(400, "truncated request body")
        try:
            def pairs(items):
                result = {}
                for key, value in items:
                    if key in result:
                        raise ValueError("duplicate JSON key")
                    result[key] = value
                return result
            payload = json.loads(raw, object_pairs_hook=pairs)
        except (ValueError, UnicodeError, RecursionError) as error:
            raise HTTPError(400, "invalid JSON body") from error
        receipts = self.headers.get_all("X-Request-Receipt", [])
        if receipts and (receipts != ["1"] or self.request_version != "HTTP/1.1"):
            raise HTTPError(400, "early receipt requires HTTP/1.1 and X-Request-Receipt: 1")
        if "X-Submission-ID" in self.headers or len(self.headers.get_all("X-Request-ID", [])) > 1:
            raise HTTPError(400, "only one external X-Request-ID may be specified")
        request_id = self.headers.get("X-Request-ID")
        job = service.submit(payload, request_id, authorization=self.headers.get_all("Authorization", []))
        try:
            if service._direct:
                self.server.release_input(self.connection)
            if receipts:
                # 仅按需发送中间回执，在排队期间即可精确取消。最终 HTTP 状态仍由生成结果决定。
                self.send_response_only(102, "Processing")
                self._submission_headers(job)
                self.end_headers()
                self.wfile.flush()
            if payload.get("stream"):
                return self._stream_reply(service, job)
            while not job.done.wait(0.05):
                if self._disconnected():
                    service.cancel(job.id, 499, "client disconnected", expected_job=job)
                    return
                if time.monotonic() >= job.deadline:
                    service.cancel(job.id, 504, "request deadline exceeded", expected_job=job)
            self._reply(job.status, job.response, job)
        finally:
            if not job.done.is_set():
                service.cancel(job.id, 499, "client disconnected", expected_job=job)

    def handle_one_request(self):
        try:
            super().handle_one_request()
        except (ConnectionError, TimeoutError, OSError):
            pass
        finally:
            self.close_connection = True

    def do_GET(self):
        try:
            self._dispatch()
        except HTTPError as error:
            self._reply(error.status, error_body(error))

    do_POST = do_DELETE = do_GET


class ChatHTTPServer(ThreadingHTTPServer):
    """/** 限制未完成读入的连接数，已提交请求通过服务总数限制，控制请求可继续进入。 */"""
    daemon_threads = False

    def __init__(self, address, service):
        self.service = service
        self._slots = threading.BoundedSemaphore(service.queue_size + 8)
        self._connections = {}  # 连接到是否仍占读入名额，已转发连接仍须在停服时唤醒。
        self._connections_lock = threading.Lock()
        super().__init__(address, ChatHandler)

    def process_request(self, request, client_address):
        if not self._slots.acquire(blocking=False):
            try:
                request.settimeout(1)
                request.sendall(b"HTTP/1.1 503 Service Unavailable\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
            finally:
                self.shutdown_request(request)
            return
        try:
            with self._connections_lock:
                self._connections[request] = True
            super().process_request(request, client_address)
        except BaseException:
            with self._connections_lock:
                if self._connections.pop(request, False):
                    self._slots.release()
            raise

    def release_input(self, request):
        """/** 已登记的生成请求由入口总数限制，释放读入名额以继续接收取消和健康检查。 */"""
        with self._connections_lock:
            if self._connections.get(request):
                self._connections[request] = False
                self._slots.release()

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            with self._connections_lock:
                if self._connections.pop(request, False):
                    self._slots.release()

    def server_close(self):
        # 先唤醒仍在读请求体/等待客户端读取的线程，再由标准库 join。
        # 单纯 socket timeout 会被不断到达的零碎数据刷新，不能保证停服有界。
        self.socket.close()
        with self._connections_lock:
            connections = list(self._connections)
        for connection in connections:
            try:
                connection.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
        super().server_close()


def serve_model(session, tokenizer, model_path, model_name, output, *, host, port, queue_size, request_timeout,
                max_inflight_requests=None):
    """共用 HTTP 生命周期；退出前取消请求、回收 worker，并恢复调用者的信号处理器。"""
    stop = threading.Event()
    previous = {}
    service = server = None
    try:
        for signum in (signal.SIGTERM, signal.SIGINT):
            previous[signum] = signal.signal(signum, lambda *_: stop.set())
        service = ChatService(session, tokenizer, model_path, model_name, output,
                              queue_size=queue_size, request_timeout=request_timeout, max_inflight_requests=max_inflight_requests)
        try:
            server = ChatHTTPServer((host, port), service)
            server.timeout = 0.2
            ready = dict(host=host, port=server.server_address[1], logs=str(output),
                         model_factory='make_normal_llm_model' if getattr(session, 'tp_backend', None) == 'process' else None,
                         **service.health())
            (output / "ready.json").write_text(json.dumps(ready, indent=2))
            (output / "command.txt").write_text(shlex.join([sys.executable, *sys.argv]) + "\n")
            print(json.dumps(ready, ensure_ascii=False), flush=True)
            while not stop.is_set() and service.failure is None:
                server.handle_request()
        finally:
            try:
                service.close()
            finally:
                if server is not None:
                    server.server_close()
        (output / "shutdown.json").write_text(json.dumps(dict(status="PASS", shutdown_complete=True)))
        return 0
    except BaseException as error:
        (output / "failure.json").write_text(json.dumps(dict(status="FAIL", error=f"{type(error).__name__}: {error}")))
        raise
    finally:
        for signum, handler in previous.items():
            signal.signal(signum, handler)


def _supervised_model(args, output):
    """/**
     * 将独立 HTTP 入口适配至公共副本监督流程。模型、执行参数和逻辑卡顺序在首次启动前固定。
     * @param args 本次命令行解析结果，重建次数及间隔由副本池统一校验。
     * @param output 本次服务的日志目录，每个协调进程会话使用独立子目录。
     * @return 已完成就绪握手的单副本池，由服务在退出时关闭。
     */"""
    from .process_dp import ProcessDPModel
    from .util import make_normal_parser

    devices = [int(value) for value in args.devices.split(",")]
    options = make_normal_parser("HTTP").parse_args([str(args.model), "--tp-backend", "process",
                                                     "--tp", str(len(devices))])
    options.command = "serve"
    options.tp_compat_batch = getattr(args, "tp_compat_batch", False)
    options.tp_binary, options.tp_worker = str(args.binary), str(args.worker)
    options.tp_output, options.tp_timeout = str(output), args.session_timeout
    options.tp_queue_size, options.tp_request_timeout = args.queue_size, args.request_timeout
    options.gpu_mem_ratio = args.gpu_memory_utilization
    options.dp_restart_limit, options.dp_restart_interval_ms = args.dp_restart_limit, args.dp_restart_interval_ms
    options.cuda_graph, options.cuda_graph_padding, options.mtp = args.cuda_graph, args.cuda_graph_padding, args.mtp
    options.max_batch, options.max_batched_tokens = args.max_batch, args.max_batched_tokens
    options.max_context_length = args.max_context_length
    vars(options).update(process_admission.options(args))
    return ProcessDPModel(options, _single_devices=devices)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--model-name", default="qwen3")
    parser.add_argument("--binary", type=Path, default=ROOT / "build-process-tp-cu126/weaveinfer_tp_generate")
    parser.add_argument("--worker", type=Path, default=ROOT / "build-process-tp-cu126/weaveinfer_tp_worker")
    parser.add_argument("--mtp", type=int, default=0, help="每请求每轮预测上限，0 关闭，正数要求执行器支持")
    parser.add_argument("--no-cuda-graph-padding", dest="cuda_graph_padding", action="store_false",
                        help="仅按实际批次精确选图")
    parser.add_argument("--cuda-graph", action="store_true", help="显式启用普通 Decode 图，Qwen3.5 稠密模型按 TP 组共同规格执行")
    parser.add_argument("--tp-compat-batch", action="store_true", help="稠密 Qwen3 或 Qwen2 MoE 普通进程 TP 常驻组批")
    parser.add_argument("--devices", help="逻辑设备列表，Qwen3.5 稠密模型需显式指定")
    parser.add_argument("--gpu-memory-utilization", type=float, default=DEFAULT_GPU_MEMORY_UTILIZATION)
    parser.add_argument("--max_context_length", "--max-context-length", type=int, default=-1)
    parser.add_argument("--max_batch", "--max-batch", type=int, default=-1)
    parser.add_argument("--max_batched_tokens", "--max-batched-tokens", type=int, default=-1)
    process_admission.add_arguments(parser)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--queue-size", type=int, default=8)
    parser.add_argument("--max-inflight-requests", type=int, help="服务进程未结束请求总数上限，省略时不限")
    parser.add_argument("--request-timeout", type=float, default=120)
    parser.add_argument("--session-timeout", type=float, default=180)
    parser.add_argument("--dp-restart-limit", type=int, help="本次服务中协调器重建次数上限，须与间隔同时指定")
    parser.add_argument("--dp-restart-interval-ms", type=int, help="旧组回收确认至下一次重建的等待毫秒数")
    parser.add_argument("--output", type=Path, default=ROOT / "test/distributed/results/http-server")
    args = parser.parse_args()
    if args.devices is None:
        if args.tp_compat_batch:
            parser.error("--tp-compat-batch requires explicit --devices")
        if model_backend(args.model.resolve()) in QWEN35_EXECUTORS:
            parser.error("Qwen3.5 requires explicit --devices")
        args.devices = "0,1"
    if (not 0 <= args.port <= 65535 or args.queue_size < 1 or not args.model_name or
            (args.max_inflight_requests is not None and args.max_inflight_requests < 1) or
            not math.isfinite(args.request_timeout) or not math.isfinite(args.session_timeout) or
            not 0 < args.request_timeout <= args.session_timeout):
        parser.error("invalid port/queue/model name/timeouts; require 0 < request-timeout <= session-timeout")
    output = args.output.resolve() / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:8])
    output.mkdir(parents=True)
    (output / "command.txt").write_text(shlex.join([sys.executable, *sys.argv]) + "\n")
    try:
        os.environ["USE_TORCH"] = "0"
        if args.dp_restart_limit is not None or args.dp_restart_interval_ms is not None:
            with _supervised_model(args, output) as model:
                return serve_model(model, model.hf_tokenizer, model.model_path, args.model_name, output,
                                   host=args.host, port=args.port, queue_size=args.queue_size,
                                   request_timeout=args.request_timeout, max_inflight_requests=args.max_inflight_requests)

        compat = compat_batch_family(model_identity(args.model.resolve())[1]) if args.tp_compat_batch else None
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True, trust_remote_code=False)
        with Qwen3ProcessSession(args.binary, args.worker, args.model, args.devices, output / "session",
                                timeout=args.session_timeout, utilization=args.gpu_memory_utilization, cuda_graph=args.cuda_graph,
                                online=True, max_batch=args.max_batch, mtp=args.mtp, cuda_graph_padding=args.cuda_graph_padding,
                                max_context_length=args.max_context_length, max_batched_tokens=args.max_batched_tokens,
                                **compat_batch_options(compat),
                                **process_admission.options(args)) as session:
            return serve_model(session, tokenizer, args.model.resolve(), args.model_name, output,
                               host=args.host, port=args.port, queue_size=args.queue_size,
                               request_timeout=args.request_timeout, max_inflight_requests=args.max_inflight_requests)
    except Exception as error:
        (output / "failure.json").write_text(json.dumps(dict(status="FAIL", error=f"{type(error).__name__}: {error}")))
        print(f"FAIL: {error}; logs={output}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

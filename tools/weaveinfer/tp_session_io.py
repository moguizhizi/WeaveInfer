"""进程会话的 JSON 帧适配。只按已提交请求分发事件，调度和资源决策留在 C++。"""

import json
import math
import queue
import socket
import struct
import threading
import time

from . import worker_recovery


def _unique(pairs):
    """/**
     * 校验每层 JSON 对象的已解码键，避免覆盖原始提交或采样字段。
     * @param pairs 标准解码器产生的有序键值对。
     * @return 键唯一的字典，重复时拒绝整帧。
     */"""
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate session JSON key")
    return result


def _finite(text):
    """/**
     * 同时检查非标准常量及十进制指数溢出。
     * @param text 原始浮点数字面量。
     * @return 有限浮点值，无法表示时拒绝整帧。
     */"""
    value = float(text)
    if not math.isfinite(value):
        raise ValueError("invalid session JSON value")
    return value


def _check_unicode(value):
    """/**
     * 核实转义还原后的文本可无损返回 UTF-8，拒绝孤立代理码点。
     * @param value 已解码的 JSON 节点。
     */"""
    if isinstance(value, str):
        value.encode("utf-8")
    elif isinstance(value, dict):
        for key, item in value.items():
            key.encode("utf-8")
            _check_unicode(item)
    elif isinstance(value, list):
        for item in value:
            _check_unicode(item)


def decode_session_object(data):
    """/**
     * 在分发事件、更新负载或关联请求前解码一份 JSON 正文。
     * @param data 网络帧的 UTF-8 字节，或文件入口已解码的 JSON 文本。
     * @return 合法的顶层对象。编码、键和数字有歧义时抛出 ValueError。
     */"""
    text = data if isinstance(data, str) else data.decode("utf-8")
    result = json.loads(text, object_pairs_hook=_unique, parse_float=_finite, parse_constant=_finite)
    if not isinstance(result, dict):
        raise ValueError("session response must be object")
    if "\\u" in text or isinstance(data, str) and not data.isascii():
        _check_unicode(result)
    return result


_SAMPLING_NUMBERS = ("temperature", "top_p", "repeat_penalty")


def generation_wire_request(request):
    """/**
     * 对齐生成请求与 C++ 协调器实际使用的采样精度。json11 将超过 18 位的整数
     * （含符号）解析为 double。只转换这些采样参数，保留可原样回传的整数及离散字段。
     * @param request 调用者持有的生成参数，禁止改写。
     * @return 用于发送、记录和核对回执的浅副本，超出双精度范围时在提交前拒绝。
     */"""
    result = request.copy()
    for name in _SAMPLING_NUMBERS:
        value = result.get(name)
        if type(value) is int and (value >= 10**18 or value <= -(10**17)):
            try:
                result[name] = float(value)
            except OverflowError as error:
                raise ValueError(f"invalid {name}") from error
    return result


def matches_generation_request(request, echo):
    """/**
     * 按生成协议核对回显字段。浮点采样参数允许等值整数，布尔标志、计数和 ID 严格区分类型。
     * @param request 已发出的请求副本，数组为一维 Token ID 列表。
     * @param echo 响应携带的请求对象，缺失时为 None。
     * @return 字段、数值及类型均符合提交记录时为真。
     */"""
    if echo != request:
        return False
    for name, value in request.items():
        received = echo[name]
        if name in _SAMPLING_NUMBERS and type(value) in (int, float):
            if type(received) not in (int, float):
                return False
        elif type(value) is not type(received):
            return False
        elif isinstance(value, list) and any(type(a) is not type(b) for a, b in zip(value, received)):
            return False
    return True


def encode_session_frame(message):
    """/**
     * 统一生成常驻连接的请求帧。编码或长度错误必须在登记提交之前返回给调用者。
     * @param message 已确定提交序号的请求、取消或管理命令。
     * @return 网络序 uint32 正文长度与 UTF-8 JSON 正文。
     */"""
    data = json.dumps(message, ensure_ascii=False, allow_nan=False).encode("utf-8")
    if len(data) > 1024 * 1024:
        raise ValueError("session request exceeds 1 MiB")
    return struct.pack("!I", len(data)) + data


def token_finish(request, token):
    """/**
     * 按协调器的优先级判定输出是否终止，正常结果与重建故障使用相同规则。
     * @param request 本次提交的停止条件，EOS 和指定停止 ID 可重叠。
     * @param token 已接受的词表 ID。
     * @return 命中时返回 eos 或 stop，未命中返回 None。
     */"""
    if token in request.get("eos_token_ids", ()):
        return "eos"
    if token in request.get("stop_token_ids", ()):
        return "stop"
    return None


class _Pending:
    """/** 调用者持有的单次提交。接收线程投递消息，调用者独立消费至最终应答或断连。 */"""

    def __init__(self, message, timeout):
        self.sequence = message["id"]  # 当前连接递增序号，取消引用同一值。
        self.uuid = message.get("uuid")  # 生成命令的内部请求标识，控制命令为空。
        self.deadline = time.monotonic() + timeout  # 绝对截止时间，收到中间事件不续期。
        self.events = queue.Queue()  # 唯一读者按线序发布校验完成的单调时刻（秒）及应答或异常。
        self.exposed = False  # 隔离事件到达时已在提交表内，只有这类请求可以收到重建后的故障回执。
        self.streaming = message.get("stream_tokens") is True  # 只对显式流式提交核对已转交的步数。
        payload = message.get("request")
        self.limit = payload.get("max_new_tokens", 32) if isinstance(payload, dict) else 0  # 故障凭据的输出上限。
        # 仅借用本地请求副本的两项停止条件，保留到故障帧核对结束，不复制提示词或输出序列。
        self.stops = {k: payload[k] for k in ("eos_token_ids", "stop_token_ids")
                      if isinstance(payload, dict) and k in payload}
        self.steps = 0  # 唯一读者已按线序转交的 Token 事件数，不代表调用者已消费。
        self.last_token = None  # 读者转交前更新，未收到 Token 或未启用流式输出时没有末步证据。
        self.cancel_sent = False  # 仅调用线程置位，回调异常和外部取消共用一次通知。

    def matches_finish(self, kind, count, reason):
        """/**
         * 在向任何调用者交付故障记录前核实原结束原因。取消、超时或异常可先于停止条件裁定。
         * @param kind 原请求在故障时所处的阶段。
         * @param count 协调器已确认的输出步数，流式请求已经核对过事件数量。
         * @param reason 协调器保留的原结束原因。
         * @return 已知证据与原因相符时为真。非流式请求仅检查该原因能否发生。
         */"""
        if not count:
            return reason not in ("eos", "stop", "length")
        if not self.streaming:
            if reason == "eos":
                return bool(self.stops.get("eos_token_ids"))
            if reason == "stop":
                # EOS 优先。若所有指定停止 ID 同时属于 EOS，就不可能以 STOP 结束。
                return bool(set(self.stops.get("stop_token_ids", ())).difference(self.stops.get("eos_token_ids", ())))
            return True

        if type(self.last_token) is not int or not 0 <= self.last_token <= 4294967295:
            return False
        hit = token_finish(self.stops, self.last_token)
        if kind == "interrupted":
            return hit is None
        return reason not in ("eos", "stop", "length") or reason == (hit or "length")


class SessionResponses:
    """/** 一条常驻连接只有一个读者。按序号及 UUID 双重校验，协议损坏时唤醒全部等待者。 */"""

    def __init__(self, channel, timeout, observe, *, worker_changed=None):
        self._socket = channel  # 借用会话套接字，关闭由外层的 ExitStack 负责。
        self._socket.settimeout(timeout)
        self._timeout = timeout  # 单次请求期限，单位为秒。
        self._observe = observe  # 按应答到达顺序核对原生累计计数，不执行用户回调。
        self._worker_changed = worker_changed  # 校验并更新准入状态后在锁外通知副本监督器，独立读者可省略。
        self._writer = threading.Lock()  # 只保护一帧的写入，避免取消和新请求交错。
        self._lock = threading.Lock()  # 仅保护提交表和连接失败状态。
        self._pending = {}  # 序号到尚未收到最终应答的提交，出错时统一清空。
        self._error = None  # 首次接收失败后拒绝新提交。
        self._suspended = False  # 隔离帧与登记使用同一把锁。新组回执核验完成才重新允许生成。
        self._reader = threading.Thread(target=self._run, name="tp-session-reader", daemon=True)
        self._reader.start()  # ready 握手完成后接管全部响应，资源回收前必须退出。

    @property
    def failed(self):
        """/** 只读连接故障状态，不从共享套接字读取数据或等待应答。 */"""
        with self._lock:
            return self._error is not None

    @property
    def suspended(self):
        """/** 从收到隔离事件起阻止新的生成，覆盖记录和校验事件期间的窗口。 */"""
        with self._lock:
            return self._suspended

    def _send(self, frame):
        with self._writer:
            self._socket.sendall(frame)

    def submit(self, message):
        """/** 会话持有提交锁时调用。先登记再发送，避免小应答早于登记返回。 */"""
        frame = encode_session_frame(message)
        ticket = _Pending(message, self._timeout)
        with self._lock:
            if message.get("op") == "generate" and (self._error is not None or self._suspended):
                raise worker_recovery.SubmissionUnavailable(self._error or "worker group is recovering")
            if self._error is not None:
                raise RuntimeError(self._error)
            if ticket.sequence in self._pending:
                raise RuntimeError("duplicate session request id")
            self._pending[ticket.sequence] = ticket
        try:
            self._send(frame)
        except worker_recovery.SubmissionUnavailable as error:
            # 即使传输适配层报出同类错误，开始写入后也无法证明对端未收到指令。
            raise RuntimeError("session write outcome unknown") from error
        return ticket

    def cancel(self, ticket):
        """/** 只取消原提交，迟到的事件不得复用新命令序号。 */"""
        if ticket.cancel_sent:
            return
        with self._lock:
            if ticket.sequence not in self._pending:
                return
        self._send(encode_session_frame(dict(op="cancel", id=ticket.sequence, uuid=ticket.uuid)))
        ticket.cancel_sent = True

    def wait(self, ticket, on_event=None, on_load=None, cancel_event=None):
        """/** 在调用线程执行回调。按读者交付时刻判定通信超时，慢回调不延长收包期限。 */"""
        while True:
            if cancel_event is not None and cancel_event.is_set():
                self.cancel(ticket)
            remaining = max(0, ticket.deadline - time.monotonic())
            watch = cancel_event is not None and not ticket.cancel_sent
            try:
                # 到期后只取已入队的应答。调用者可能仍在处理上一条 Token，读者已收到终帧。
                received_at, result = ticket.events.get(timeout=min(0.001, remaining) if watch else remaining)
            except queue.Empty:
                if remaining == 0:
                    raise TimeoutError("session response deadline exceeded") from None
                continue
            if received_at >= ticket.deadline:
                raise TimeoutError("session response deadline exceeded")
            if isinstance(result, Exception):
                raise result
            event = result.get("event")
            if event not in ("token", "load"):
                return result
            callback = on_event if event == "token" else on_load
            if callback is None:
                raise RuntimeError(f"unexpected {event} event")
            callback(result)

    def _exact(self, size):
        data = bytearray()
        while len(data) < size:
            try:
                part = self._socket.recv(min(65536, size - len(data)))
            except socket.timeout:
                continue  # 空闲连接没有提交期限，活跃请求由调用线程独立计时。
            if not part:
                raise RuntimeError("session disconnected")
            data.extend(part)
        return data

    def _run(self):
        """/** 从字节流读取完整帧。出现未知序号或身份冲突时禁止猜测事件归属。 */"""
        try:
            while True:
                size = struct.unpack("!I", self._exact(4))[0]
                if not 0 < size <= 512 * 1024 * 1024:
                    raise RuntimeError("invalid session response size")
                result = decode_session_object(self._exact(size))
                if ("id" not in result and "uuid" not in result and
                        result.get("event") in ("worker_group_unavailable", "worker_group_ready", "worker_group_failed")):
                    if result["event"] == "worker_group_unavailable":
                        with self._lock:
                            self._suspended = True
                            for ticket in self._pending.values():
                                ticket.exposed = True
                    self._observe(result)
                    if result["event"] == "worker_group_ready":
                        with self._lock:
                            self._suspended = False
                    # 监督线程可能在收到通知后立即查询 suspended。先发布准入状态，避免空闲副本错过恢复。
                    if self._worker_changed is not None:
                        self._worker_changed()
                    continue
                if type(result.get("id")) is not int:
                    raise RuntimeError("invalid session response id")
                with self._lock:
                    ticket = self._pending.get(result["id"])
                if ticket is None or result.get("uuid") != ticket.uuid:
                    raise RuntimeError("session response ID or UUID mismatch")
                event = result.get("event")
                if "worker_recovery" in result and (not ticket.exposed or not ticket.uuid or event != "result"):
                    raise RuntimeError("unexpected worker recovery result")
                if ticket.uuid is not None and event not in ("token", "load", "result"):
                    raise RuntimeError("unexpected generation event")
                self._observe(result)
                if event == "token":
                    ticket.steps += 1
                    ticket.last_token = result.get("token_id")
                if event not in ("token", "load"):
                    with self._lock:
                        del self._pending[ticket.sequence]
                ticket.events.put((time.monotonic(), result))
                if event == "shutdown":
                    return
        except BaseException as error:
            with self._lock:
                # 先核实整组再通知各调用者，防止某一调用者关闭连接而丢失其他请求的故障原因。
                reports = {}
                if isinstance(error, worker_recovery.GroupFailure):
                    try:
                        reports = worker_recovery.failures(error, self._pending)
                    except Exception as invalid:
                        error = invalid
                self._error = f"session receive failed: {error}"
                received_at = time.monotonic()
                for ticket in self._pending.values():
                    ticket.events.put((received_at, reports.get(ticket.sequence) or RuntimeError(self._error)))
                self._pending.clear()
            # 协议错误也必须唤醒仅监听挂断的副本监督器，不能等下一条请求才发现读者已经退出。
            try:
                self._socket.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass

    def stop(self):
        """/** 回收进程前解除阻塞读取并等待唯一读者退出。 */"""
        try:
            self._socket.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        self._reader.join()

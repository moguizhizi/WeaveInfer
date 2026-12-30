"""常驻服务对原生 Worker 组重建的协议校验。重建和请求调度仍由 C++ 控制。"""

import json


class WorkerUnavailable(RuntimeError):
    """/** 当前 TP 组正在隔离，尚未提交的新请求可由服务入口返回暂时不可用。 */"""


class SubmissionUnavailable(WorkerUnavailable):
    """/** 仅在生成指令尚未登记或尝试写入时抛出。服务可保留原预约，发送中断及在途失败不得使用。 */"""


class RequestRecoveryFailed(WorkerUnavailable):
    """/** 故障组终止时交付给一个提交的错误。原记录用于审计，不能作为生成成功或资源已归还的证明。 */"""

    def __init__(self, report):
        self.report = report  # 原序号、UUID、已确认的输出步数和组故障，不持有原生资源。
        super().__init__("worker group recovery failed; generation terminated")


class GroupFailure(RuntimeError):
    """/** 读者核实事件来源后的组级终止通知。只在本次连接内按原提交表拆分一次。 */"""

    def __init__(self, frame, epoch):
        self.frame = frame  # 含重建尝试次数、故障详情及可选的逐请求记录。
        self.epoch = epoch  # 故障组原序号，不使用重建尝试号替代。
        super().__init__("worker group failed: " + frame["reason"])


def options(args):
    """/** 分别校验显式配置的组重建和本代归还重试参数，旧会话继续使用原协议。 */"""
    result = {}
    limit = getattr(args, 'worker_restart_limit', None)
    interval = getattr(args, 'worker_restart_interval_ms', None)
    if limit is not None or interval is not None:
        validate(limit, interval)
        result.update(worker_restart_limit=limit, worker_restart_interval_ms=interval)
    retries = getattr(args, 'release_retry_limit', None)
    spacing = getattr(args, 'release_retry_interval_ms', None)
    if retries is not None or spacing is not None:
        validate_release(retries, spacing)
        result.update(release_retry_limit=retries, release_retry_interval_ms=spacing)
    return result


def validate_release(limit, interval):
    """/** 常驻协调器使用 30 秒操作时限。间隔与次数均为正整数，最后一次查询须留出应答时间。 */"""
    if type(limit) is not int or type(interval) is not int or min(limit, interval) < 1 or limit * interval >= 30000:
        raise ValueError('set --release-retry-limit and --release-retry-interval-ms together below 30000 ms')


def validate(limit, interval):
    """/** 次数和间隔必须同时配置，与 C++ 入口使用相同的整数边界。 */"""
    if type(limit) is not int or not 1 <= limit <= 2147483647 or type(interval) is not int or not 0 <= interval <= 2147483647:
        raise ValueError('set positive --worker-restart-limit and nonnegative --worker-restart-interval-ms together')


def same(left, right):
    """/** 比较两个解码后的报告，防止布尔值和浮点数冒充整数标识。 */"""
    return json.dumps(left, sort_keys=True, allow_nan=False) == json.dumps(right, sort_keys=True, allow_nan=False)


def check_initial(report, limit, interval):
    """/** 绑定初始成员、累计次数上限及重建间隔，不允许原生端单方面开启。 */"""
    keys = ("worker_restart_limit", "worker_restart_interval_ms", "worker_epoch", "initial_workers")
    if limit is None:
        if any(key in report for key in keys):
            raise RuntimeError("unexpected worker restart policy")
        return
    capabilities = [report.get(k) for k in ("session_multiplex", "continuous_batching", "load_stats")]
    if (not same(capabilities, [1, 1, 2]) or
            not same([report.get(k) for k in keys], [limit, interval, 0, report["workers"]])):
        raise RuntimeError("worker restart handshake mismatch")


def check_transition(current, frame, recovering):
    """/**
     * 按唯一读者接收顺序核验故障和重建事件。重试可能跳过尝试号，不能倒退或越界。
     * @param current 最近一次完整通过握手或重建校验的报告。
     * @param frame 无请求序号的组级事件，不能转交给任一生成请求。
     * @param recovering 是否已收到当前组的不可用通知。
     * @return 新组待核验时返回 True，旧组退出时返回 False。失败或非法切换抛出异常。
     */"""
    event = frame["event"]
    epoch = current.get("worker_epoch")
    if (type(epoch) is not int or type(frame.get("coordinator_pid")) is not int or
            frame["coordinator_pid"] != current["coordinator_pid"]):
        raise RuntimeError("unexpected worker recovery origin")
    if event in ("worker_group_unavailable", "worker_group_failed"):
        final = event == "worker_group_failed"
        key = "worker_attempts" if final else "worker_epoch"
        fields = {"event", "coordinator_pid", key, "reason"}
        if final and "requests" in frame:
            fields.add("requests")
        if (set(frame) != fields or
                not isinstance(frame.get("reason"), str) or not frame["reason"] or recovering != final or
                type(frame[key]) is not int or not epoch <= frame[key] <= current["worker_restart_limit"] or
                (not final and frame[key] != epoch)):
            raise RuntimeError("invalid worker failure transition")
        if final:
            raise GroupFailure(frame, epoch)
        return False

    if (event != "worker_group_ready" or not recovering or type(frame.get("worker_epoch")) is not int or
            not epoch < frame["worker_epoch"] <= current["worker_restart_limit"]):
        raise RuntimeError("invalid worker recovery epoch")

    # 旧版就绪帧没有逐卡证明，只允许原容量。新版只放宽页数，页长和其余能力须保持一致。
    capacity = frame.get("kv_capacity")
    resized = isinstance(capacity, dict) and "rank_pages" in capacity
    if resized:
        from .qwen3_limits import LEGACY_CONTEXT, MAX_CONTEXT_TOKENS
        context = current.get("context_limit", LEGACY_CONTEXT)
        if type(context) is not int or not 0 < context <= MAX_CONTEXT_TOKENS:
            raise RuntimeError("invalid current context limit")
        pages = capacity["rank_pages"]
        if (not isinstance(pages, list) or not pages or len(pages) != len(current["workers"]) or
                any(type(n) is not int or not (context + 127) // 128 <= n <= (2**31 - 1) // 128 for n in pages) or
                type(capacity.get("max_available_pages")) is not int or min(pages) != capacity["max_available_pages"]):
            raise RuntimeError("invalid rebuilt KV capacity")

    def stable(data):
        fields = {k: v for k, v in data.items() if k not in
                  ("event", "worker_epoch", "workers", "load", "nccl_libraries")}
        if resized:
            fields["kv_capacity"] = {k: v for k, v in fields["kv_capacity"].items()
                                     if k not in ("max_available_pages", "rank_pages")}
        return fields

    def profiles(data):
        return [dict(w, pid=0) for w in data["workers"]]

    if ("nccl_libraries" in frame or not same(stable(current), stable(frame)) or
            not same(profiles(current), profiles(frame))):
        raise RuntimeError("worker recovery changed session capabilities")
    return True


INTERRUPTED = "generation interrupted by worker group failure"


def _check_generation(generation):
    """/** 资源代次按无前导零的 uint64 十进制文本传递。 */"""
    if (not isinstance(generation, str) or not 1 <= len(generation) <= 20 or generation.startswith("0")
            or not generation.isascii() or not generation.isdecimal() or int(generation) >= 1 << 64):
        raise RuntimeError("invalid interrupted resource generation")


def failures(error, pending):
    """/**
     * 整批核对失败记录后再按连接序号拆分。任何串号或进度矛盾都使整帧失效。
     * @param error 已核验来源和重建次数的最终组故障。
     * @param pending 读者在提交锁内借用的活动表，包含可能尚未交给调度器的提交。
     * @return 每个生成调用自己的错误。未登记项只报未确认，不推断有无资源占用。
     */"""
    rows = error.frame.get("requests", [])
    if not isinstance(rows, list) or len(rows) > len(pending):
        raise RuntimeError("invalid worker failure list")
    matched = {}
    for row in rows:
        if (not isinstance(row, dict) or type(row.get("id")) is not int or
                set(row) != {"id", "uuid", "kind", "generation", "admitted", "step_count", "finish_reason"}):
            raise RuntimeError("invalid worker failure record")
        ticket = pending.get(row["id"])
        if (ticket is None or not ticket.exposed or not ticket.uuid or row["uuid"] != ticket.uuid or
                row["id"] in matched):
            raise RuntimeError("invalid worker failure identity")
        _check_generation(row["generation"])
        kind, count, reason = row["kind"], row["step_count"], row["finish_reason"]
        if (kind not in ("waiting", "prefill", "interrupted", "cleanup") or
                type(row["admitted"]) is not bool or (not row["admitted"] and kind != "waiting") or
                type(ticket.limit) is not int or type(count) is not int or not 0 <= count <= ticket.limit or
                (kind == "interrupted" and count >= ticket.limit) or
                (reason == "length" and count != ticket.limit) or
                (ticket.streaming and count != ticket.steps) or (count and kind in ("waiting", "prefill")) or
                (kind != "cleanup" and reason != "error") or
                reason not in ("eos", "length", "stop", "cancelled", "timeout", "error") or
                not ticket.matches_finish(kind, count, reason)):
            raise RuntimeError("invalid worker failure progress")
        matched[row["id"]] = row

    reports = {}
    for seq, ticket in pending.items():
        if not ticket.uuid:
            continue
        if seq not in matched and ticket.steps:
            raise RuntimeError("missing worker failure progress")
        row = matched.get(seq, dict(id=seq, uuid=ticket.uuid, kind="unconfirmed", finish_reason="error"))
        report = dict(row, status="FAIL", reusable=False, error=str(error), worker_epoch=error.epoch,
                      worker_attempts=error.frame["worker_attempts"], coordinator_pid=error.frame["coordinator_pid"])
        reports[seq] = RequestRecoveryFailed(report)
    return reports


def check_stop(frame, epoch):
    """/** 只允许旧组已回收且未输出的请求在重建中结束。时限和取消凭据另由提交方核实。 */"""
    reason = frame.get("finish_reason")
    if (type(epoch) is not int or frame.get("event") != "result" or
            not same(frame.get("worker_recovery"), dict(kind="stopped", worker_epoch=epoch, old_group_reaped=True)) or
            frame.get("status") != "FAIL" or frame.get("steps") != [] or frame.get("reusable") is not True or
            type(frame.get("admitted")) is not bool or frame.get("cancelled") is not (reason == "cancelled") or
            reason not in ("cancelled", "timeout") or "token_ids" in frame or "request_cleanup" in frame):
        raise RuntimeError("invalid stop during worker recovery")


def check_outcome(frame, epoch):
    """/**
     * 按接收顺序检查故障前提交的终止回执。正常重算成功沿用普通生成结果。
     * @param frame 通过原请求编号和 UUID 核对的最终应答。
     * @param epoch 已核验的新组尝试号，未启用重建时为 None。
     */"""
    if "worker_recovery" not in frame:
        if frame.get("error") == INTERRUPTED:
            raise RuntimeError("missing interrupted generation identity")
        return
    info = frame["worker_recovery"]
    if (not isinstance(info, dict) or set(info) != {"kind", "generation", "worker_epoch"} or
            type(epoch) is not int or epoch <= 0 or type(info["worker_epoch"]) is not int or
            info["worker_epoch"] != epoch or frame.get("admitted") is not True or
            frame.get("reusable") is not True or frame.get("event") != "result"):
        raise RuntimeError("invalid worker recovery outcome")
    generation = info["generation"]
    _check_generation(generation)
    if info["kind"] == "capacity":
        if (frame.get("error") != "kv_cache_capacity_exceeded" or frame.get("finish_reason") != "error" or
                frame.get("status") != "FAIL" or frame.get("cancelled") is not False or frame.get("steps") != [] or
                "kv_rejection" not in frame):
            raise RuntimeError("invalid recovered capacity rejection")
    elif info["kind"] == "interrupted":
        if (frame.get("error") != INTERRUPTED or frame.get("finish_reason") != "error" or
                frame.get("status") != "FAIL" or frame.get("cancelled") is not False):
            raise RuntimeError("invalid interruption reason")
    elif (info["kind"] != "cleanup" or frame.get("error") == INTERRUPTED or
          frame.get("finish_reason") not in ("length", "eos", "stop", "error", "cancelled", "timeout") or
          (frame.get("status") == "PASS") != (frame["finish_reason"] in ("eos", "stop", "length"))):
        raise RuntimeError("invalid cleanup recovery reason")

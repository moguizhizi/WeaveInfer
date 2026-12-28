"""常驻服务对原生 Worker 组重建的协议校验。重建和请求调度仍由 C++ 控制。"""

import json


class WorkerUnavailable(RuntimeError):
    """/** 当前 TP 组正在隔离，尚未提交的新请求可由服务入口返回暂时不可用。 */"""


def options(args):
    """/** 仅转交显式指定的重建参数，不为旧会话注入默认值。 */"""
    limit = getattr(args, 'worker_restart_limit', None)
    interval = getattr(args, 'worker_restart_interval_ms', None)
    if limit is None and interval is None:
        return {}
    validate(limit, interval)
    return dict(worker_restart_limit=limit, worker_restart_interval_ms=interval)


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
        if (set(frame) != {"event", "coordinator_pid", key, "reason"} or
                not isinstance(frame.get("reason"), str) or not frame["reason"] or recovering != final or
                type(frame[key]) is not int or not epoch <= frame[key] <= current["worker_restart_limit"] or
                (not final and frame[key] != epoch)):
            raise RuntimeError("invalid worker failure transition")
        if final:
            raise RuntimeError("worker group failed: " + frame["reason"])
        return False

    if (event != "worker_group_ready" or not recovering or type(frame.get("worker_epoch")) is not int or
            not epoch < frame["worker_epoch"] <= current["worker_restart_limit"]):
        raise RuntimeError("invalid worker recovery epoch")

    def stable(data):
        return {k: v for k, v in data.items() if k not in ("event", "worker_epoch", "workers", "load", "nccl_libraries")}

    def profiles(data):
        return [dict(w, pid=0) for w in data["workers"]]

    if ("nccl_libraries" in frame or not same(stable(current), stable(frame)) or
            not same(profiles(current), profiles(frame))):
        raise RuntimeError("worker recovery changed session capabilities")
    return True


INTERRUPTED = "generation interrupted by worker group failure"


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
    if (not isinstance(generation, str) or not 1 <= len(generation) <= 20 or generation.startswith("0")
            or not generation.isascii() or not generation.isdecimal() or int(generation) >= 1 << 64):
        raise RuntimeError("invalid interrupted resource generation")
    if info["kind"] == "interrupted":
        if (frame.get("error") != INTERRUPTED or frame.get("finish_reason") != "error" or
                frame.get("status") != "FAIL" or frame.get("cancelled") is not False):
            raise RuntimeError("invalid interruption reason")
    elif (info["kind"] != "cleanup" or frame.get("error") == INTERRUPTED or
          frame.get("finish_reason") not in ("length", "eos", "error", "cancelled", "timeout") or
          (frame.get("status") == "PASS") != (frame["finish_reason"] in ("eos", "length"))):
        raise RuntimeError("invalid cleanup recovery reason")

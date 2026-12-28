#!/usr/bin/env python3
"""合成完成记录和原生 Worker 句柄分开验收，不触发本地构建。"""

from run_process_tp import run_case
from run_qwen35_batch import run_suite


HOST = {
    "instant_begin": "BEGIN 1 1", "later_begin": "BEGIN 4 1", "overlap": "BEGIN 4 1",
    "failed_begin": "REJECT BEGIN", "wrong_begin": "REJECT BEGIN", "busy_slot": "REJECT BEGIN",
    "instant_batch": "BATCH 1 2 7", "later_batch": "BATCH 4 2 7", "failed_batch": "REJECT BATCH",
    "wrong_row": "REJECT BATCH", "new_generation": "REJECT BATCH", "new_context": "REJECT BATCH",
    "preempt": "RELEASE 1 3", "wrong_release": "REJECT RELEASE", "mixed_release": "REJECT RELEASE",
    "idle": "IDLE 4 2", "partial": "IDLE 4 2", "disconnect": "DISCONNECT",
}

# 每个事件描述一次可观察的提交、探测、通信处理或结果交付。失败证据单独保存。
CASES = {
    "begin_now": ("begin ready publish", "ok"),
    "prefill_later": ("batch pending pending ready publish", "ok"),
    "preempt_later": ("release pending ready publish", "ok"),
    "begin_failed": ("begin pending error isolate", "ok"),
    "batch_failed": ("batch pending error isolate", "ok"),
    "prefetch": ("batch pending queued pending ready publish", "ok"),
    "old_frame": ("batch pending write pending ready publish", "ok"),
    "connection_lost": ("release pending disconnect isolate", "ok"),
    "no_reply": ("batch pending pending", "incomplete"),
    "queued_twice": ("batch pending queued queued ready publish", "overlap"),
    "hidden_error": ("begin pending error publish", "unconfirmed"),
    "slot_too_early": ("begin pending publish ready", "unconfirmed"),
    "preempt_too_early": ("release pending publish", "unconfirmed"),
    "double_submit": ("batch pending batch ready publish", "overlap"),
    "duplicate_result": ("batch ready publish publish", "terminal"),
    "retry_after_failure": ("batch error batch ready publish", "overlap"),
    "stale_result": ("batch pending changed ready publish", "stale"),
    "poll_after_done": ("release ready pending publish", "consumed"),
    "missing_isolation": ("begin pending disconnect", "incomplete"),
    "invalid_prefetch": ("begin pending queued ready publish", "unavailable"),
}


def classify(events):
    """/**
     * 检查一条合成操作历史的提交、完成和对外交付顺序。
     * @param events 单条本卡命令在各次探测及通信边界的有序事件。
     * @return 终结方式有效时返回 ok，否则返回第一处不一致。
     */"""
    command = events[0]
    status = "submitted"
    queued = changed = False
    for event in events[1:]:
        if status == "finished":
            return "terminal"
        if event in ("begin", "batch", "release"):
            return "overlap"
        if event in ("publish", "isolate"):
            if status != ("ready" if event == "publish" else "error"):
                return "unconfirmed"
            status = "finished"
            continue
        if status != "submitted":
            return "consumed"
        if event == "queued":
            if command != "batch":
                return "unavailable"
            if queued:
                return "overlap"
            queued = True
        elif event == "changed":
            changed = True
        elif event == "ready":
            if changed:
                return "stale"
            status = "ready"
        elif event in ("disconnect", "error"):
            status = "error"
        elif event not in ("pending", "write"):
            raise ValueError(f"unknown event {event}")
    return "ok" if status == "finished" else "incomplete"


def fixture(directory, name, row):
    """/** 保存完整事件序列和首次不一致，与逐项固定的期望比对。 */"""
    events, expected = CASES[name]
    verdict = classify(events.split())
    row.update(events=events.split(), expected=expected, verdict=verdict)
    if verdict != expected:
        raise ValueError(f"{name} {events} {verdict!r} expected {expected!r}")


def probe(args, directory, row, *, peer=False):
    """/** 用已有的原生程序验证正式句柄、活动表和本地控制连接，核对每个操作实际产生的证据。 */"""
    name = row["case"]
    command = [str(args.build.resolve() / "weaveinfer_executor_pending_check"), name]
    native = row["native"] = run_case(name, command, directory, 30, parse_json=False)
    output = (directory / f"{name}.stdout.log").read_text()
    row.update(observed=output, expected=HOST[name])
    if native["status"] != "PASS" or output != HOST[name] + "\n":
        raise ValueError(f"{name} host {native['status']} {output!r} expected {HOST[name]!r}")


if __name__ == "__main__":
    raise SystemExit(run_suite("本卡执行完成与结果归属", CASES, tuple(HOST), (), fixture, None, probe=probe))

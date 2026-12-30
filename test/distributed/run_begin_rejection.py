#!/usr/bin/env python3
"""逐卡复核首次初始化拒绝，区分合成证据、正式主机调度和真实进程设备检查。"""

from run_process_tp import run_case, worker_result_lines
from run_qwen35_batch import run_suite


INCOMPLETE = "ISOLATE incomplete initial request rejection"
CONFLICT = "ISOLATE inconsistent initial request rejection"
FRAME = "ISOLATE invalid executor failure frame"
SOURCE = "ISOLATE invalid executor failure source"
CASES = {
    "slots": "CONFIRMED 4", "tp1": "CONFIRMED 1", "tp4": "CONFIRMED 4", "partial": INCOMPLETE, "success": FRAME,
    "terminal": FRAME, "worker": SOURCE, "session": FRAME, "sequence": FRAME, "uuid": CONFLICT,
    "generation": CONFLICT, "scope": CONFLICT, "changed_reason": CONFLICT, "transient": CONFLICT,
    "retry": INCOMPLETE, "recompute": CONFLICT, "usage": CONFLICT,
}
HOST = {**CASES, "defer": "DEFERRED 4", "defer_cancel": "DEFERRED 3", "defer_wait": "DEFERRED 3",
        "untracked": "UNKNOWN", **dict.fromkeys(("direct", "round", "async", "cancel", "tie"), "PRESERVED 1 3")}
DEVICE = {"busy_tp1": 1, "busy_tp2": 2, "unregistered_tp1": 1, "duplicate_tp1": 1, "invalid_tp1": 1, "duplicate_tp2": 2, "invalid_tp2": 2}


def inspect(request, ranks, replies):
    """/**
     * 逐卡核对所有原初始化回执，只有全体明确拒绝才能保留其他请求。
     * @param request 首次命令或无效的前缀重试、抢占重算。
     * @param ranks 副本的参与卡总数。
     * @param replies 各连接的合成确认，保留模拟的损坏字段。
     * @return 预检拒绝可用的确认数或不可信的具体理由。
     */"""
    if len(replies) != ranks or request == "retry":
        return INCOMPLETE
    generation = 2 if request == "recompute" else 1
    reasons = set()
    for rank, item in enumerate(replies):
        if (item["kind"], item["session"], item["sequence"]) != ("reject", 19, 8):
            return FRAME
        if item["worker"] != rank:
            return SOURCE
        if (item["uuid"], item["generation"], item["scope"]) != (1, generation, "request"):
            return CONFLICT
        if generation != 1 or item["code"] not in ("invalid", "exists", "stale", "slots") or "usage" in item:
            return CONFLICT
        reasons.add(item["code"])
    return f"CONFIRMED {ranks}" if len(reasons) == 1 else CONFLICT


def fixture(directory, name, row):
    """/** 每项只改动一种证据，由独立判断与固定期望交叉核对。 */"""
    ranks = 1 if name == "tp1" else 4
    request = name if name in ("recompute", "retry") else "begin"
    replies = [dict(kind="reject", session=19, sequence=8, worker=i, uuid=1, generation=1, scope="request",
                    code="invalid") for i in range(ranks)]
    changes = dict(success=("kind", "success"), terminal=("kind", "terminal"), worker=("worker", 0),
                   session=("session", 20), sequence=("sequence", 9), uuid=("uuid", 2),
                   generation=("generation", 2), scope=("scope", "batch"), changed_reason=("code", "exists"),
                   usage=("usage", 0))
    if name in changes:
        field, value = changes[name]
        replies[-1][field] = value
    elif name == "partial":
        replies.pop()
    elif name == "slots":
        for reply in replies:
            reply["code"] = "slots"
    elif name == "transient":
        for reply in replies:
            reply["code"] = "capacity"
    verdict = inspect(request, ranks, replies)
    row.update(request=request, ranks=ranks, replies=replies, verdict=verdict)
    if verdict != CASES[name]:
        raise ValueError(f"{name} TP{ranks}: {verdict} expected {CASES[name]}")


def probe(args, directory, row, *, peer=False):
    """/** 调用已有的 C++ 主机程序或真实 Worker，保留标准输出、命令和退出状态。 */"""
    name = row["case"]
    build = args.build.resolve()
    command = [str(build / "weaveinfer_begin_rejection_check"), name.split("_tp")[0]]
    if name in DEVICE:
        command += [str(build / "weaveinfer_tp_worker"), str(args.model.resolve()), str(DEVICE[name])]
        row["world"] = DEVICE[name]
        row["backend"] = f"process/TP{DEVICE[name]}"
    native = row["native"] = run_case(name, command, directory, 600 if name in DEVICE else 30, parse_json=False)
    output = (directory / f"{name}.stdout.log").read_text()
    if native["status"] != "PASS":
        raise ValueError(f"{name} {row['backend']}: native check failed")
    if name in DEVICE:
        return name, "\n".join(worker_result_lines(output.splitlines()))
    if output != HOST[name] + "\n":
        raise ValueError(f"{name} host: {output!r} expected {HOST[name]!r}")


def verify_device(directory, name, output, row):
    """/** 退出码成功后还须明确核对失败组隔离，或确认既有请求保留及两个实际采样结果。 */"""
    if name == "unregistered_tp1":
        if output != "ISOLATED unregistered_qwen35_check":
            raise ValueError(f"{name} missing model identity: {output!r}")
        row["isolated"] = True
        return
    if name.startswith("busy_"):
        retry, output = output.splitlines()
        label, token = retry.split()
        if label != "READMITTED":
            raise ValueError(f"missing readmission: {retry}")
        row["readmitted_token"] = int(token)
    state, ranks, first, second, vocab = output.split()
    row.update(tokens=[int(first), int(second)], vocab=int(vocab))
    if "readmitted_token" in row and not 0 <= row["readmitted_token"] < int(vocab):
        raise ValueError(f"{name} invalid sample after release")
    if state != "RESUMED" or int(ranks) != DEVICE[name] or not all(0 <= t < int(vocab) for t in row["tokens"]):
        raise ValueError(f"{name} invalid continuation: {output!r}")


if __name__ == "__main__":
    raise SystemExit(run_suite("首次初始化拒绝与原请求续算", CASES, tuple(HOST), tuple(DEVICE), fixture,
                               verify_device, probe=probe, device_backend="process/TP1-TP2", device_warmup=0))

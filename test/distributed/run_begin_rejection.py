#!/usr/bin/env python3
"""逐卡复核首次初始化拒绝，区分合成证据、正式主机调度和真实进程设备检查。"""

import sys

from run_process_tp import run_case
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
    """/** 调用已有的 C++ 主机程序，保留标准输出、命令和退出状态。 */"""
    name = row["case"]
    build = args.build.resolve()
    command = [str(build / "weaveinfer_begin_rejection_check"), name]
    native = row["native"] = run_case(name, command, directory, 30, parse_json=False)
    output = (directory / f"{name}.stdout.log").read_text()
    if native["status"] != "PASS":
        raise ValueError(f"{name} {row['backend']}: native check failed")
    if output != HOST[name] + "\n":
        raise ValueError(f"{name} host: {output!r} expected {HOST[name]!r}")


if __name__ == "__main__":
    # 保留原启动入口。设备用例独立维护，主机及合成用例不依赖模型或设备运行环境。
    if any(x == "--model" or x.startswith("--model=") for x in sys.argv[1:]):
        from run_begin_device import main
        raise SystemExit(main())
    raise SystemExit(run_suite("首次初始化拒绝与原请求续算", CASES, tuple(HOST), (), fixture, None, probe=probe))

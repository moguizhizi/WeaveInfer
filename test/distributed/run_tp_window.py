#!/usr/bin/env python3
"""普通 TP 提前一轮。分别验证日志判读、正式主机通信与真实常驻进程的多请求输出。"""

from run_generation_rounds import audit_device, collect_device, require
from run_generation_stops import device as audit_stop
from run_process_tp import run_case
from run_qwen35_batch import run_suite

TAG = "WEAVEINFER_TP_AHEAD"
HOST = {**dict.fromkeys(("pair", "initial", "cancel", "all", "skew", "agree", "local_all", "four", "recompute"), "ok"),
        "first_only": "ok", "late_offer": "ok", "reverse": "ok", "duplicate_tail": "duplicate TP continuation reply",
        "stale": "session/sequence mismatch", "empty": "invalid local continuation mask",
        "resurrect": "invalid collective continuation mask", "bad_flag": "invalid collective continuation mask",
        "mask": "inconsistent TP continuation mask", "owner": "skipped continuation identity mismatch",
        "pages": "invalid executor progress or usage", "vocab": "inconsistent TP batch progress",
        "room": "incomplete TP available KV pages", "missing": "incomplete TP continuation replies"}
DEVICE = {f"tp{world}_{kind}": (world, kind == "stop") for world in (2, 4) for kind in ("regular", "stop")}
GUARDS = {"guarded_tp2": 2, "guarded_tp4": 4}
FIXTURES = {"log_pair": "", "log_four": "", "asymmetric": "", "eos": "", "two_windows": "",
            "foreign": "rank", "log_mask": "mask", "log_missing": "inconsistent", "late": "order", "count": "count",
            "different": "inconsistent", "different_mask": "inconsistent", "duplicate": "depth",
            "overlap": "order", "mismatch": "pending", "incomplete": "unfinished", "solo": "no early",
            "no_queue": "no early", "eos_lost": "stop", "extra_skip": "stop", "bad_frame": "frame"}


def verify(log, world, stop, row):
    """/**
     * 逐卡检查实际预取和完成记录。允许有卡稍后才取到计划，执行位置和跳过的行须完全一致。
     * @param log 同一常驻会话中的所有 Worker 日志。
     * @param world 本次部署的组内卡数。
     * @param stop 是否要求多请求批次只跳过一个命中停止条件的请求。
     * @param row 保存每卡提前读到的指令及实际完成情况。
     */"""
    records = row["rank_windows"] = [[] for _ in range(world)]
    queued = [None] * world
    early = False
    for line in log.splitlines():
        if not line.startswith(TAG):
            continue
        fields = line.split()
        require(len(fields) in (5, 6) and fields[0] == TAG and
                (fields[2], len(fields)) in (("queued", 5), ("completed", 6)), "frame")
        rank, seq, count = map(int, (fields[1], fields[3], fields[4]))
        require(0 <= rank < world, "rank")
        require(0 < count <= 3, "count")
        local = records[rank]
        require(seq >= (local[-1]["seq"] if local else 0) + 2, "order")
        if fields[2] == "queued":
            require(queued[rank] is None, "depth")
            queued[rank] = (seq, count)
            continue
        mask = int(fields[5])
        require(0 <= mask < 1 << count, "mask")
        require(queued[rank] is None or queued[rank] == (seq, count), "pending")
        seen = queued[rank] is not None
        local.append(dict(seq=seq, count=count, mask=mask, early=seen))
        early |= seen and count > 1
        queued[rank] = None

    require(not any(queued), "unfinished")
    actual = [[(entry["seq"], entry["count"], entry["mask"]) for entry in entries] for entries in records]
    require(all(items == actual[0] for items in actual), "inconsistent")
    require(early, "no early")
    skipped = [mask for _, count, mask in actual[0] if mask and count > 1]
    if stop:
        require(len(skipped) == 1 and skipped[0] in (1, 2, 4), "stop")
    else:
        require(not any(mask for _, _, mask in actual[0]), "stop")


def fixture(directory, name, row):
    """/** 各卡的日志独立生成，在后到卡上注入顺序、身份或撤销差异。 */"""
    world = 4 if name == "log_four" else 2
    stop = name in ("eos", "eos_lost")
    mask = 2 if name in ("eos", "extra_skip") else 0
    count = 1 if name == "solo" else 3
    pair = [f"queued 4 {count}", f"completed 4 {count} {mask}"]
    if name == "no_queue":
        pair = pair[1:]
    if name == "two_windows":
        pair += ["queued 6 2", "completed 6 2 0"]
    last = {"asymmetric": pair[1:], "foreign": pair, "log_mask": [pair[0], "completed 4 3 8"],
            "log_missing": [], "late": pair[::-1], "count": ["queued 4 4"], "different": ["completed 5 3 0"],
            "different_mask": ["completed 4 3 1"], "duplicate": [pair[0], *pair],
            "overlap": [*pair, "completed 5 1 0"], "mismatch": [pair[0], "completed 4 2 0"],
            "incomplete": [pair[0]], "bad_frame": ["completed 4 3"]}.get(name, pair)
    lines = [f"{TAG} {rank} {entry}" for rank in range(world - 1) for entry in pair]
    lines = [f"{TAG} {world if name == 'foreign' else world - 1} {entry}" for entry in last] + lines
    log = "\n".join(lines)
    (directory / "native.stderr.log").write_text(log)
    try:
        verify(log, world, stop, row)
    except AssertionError as error:
        require(FIXTURES[name] and str(error) == FIXTURES[name], str(error))
        row["expected_error"] = str(error)
    else:
        require(not FIXTURES[name], "missed invalid evidence")


def probe(args, directory, row, *, peer=False):
    """/** 主机用例复用正式协议和进程组事件循环。设备用例固定同组对照独立和并发生成。 */"""
    name = row["case"]
    if name in HOST:
        command = [str(args.build.resolve() / "weaveinfer_tp_window_check"), name, HOST[name]]
        result = row["native"] = run_case(name, command, directory, 30, parse_json=False)
        output = (directory / f"{name}.stdout.log").read_text()
        row.update(trace=output, expected=HOST[name])
        require(result["status"] == "PASS" and output == f"WINDOW {name} PASS\n", "native result")
        return
    if name in GUARDS:
        world = row["world"] = GUARDS[name]
        build = args.build.resolve()
        command = [str(build / "weaveinfer_begin_rejection_check"), "guarded",
                   str(build / "weaveinfer_tp_worker"), str(args.model.resolve()), str(world)]
        result = row["native"] = run_case(name, command, directory, 600, parse_json=False)
        require(result["status"] == "PASS", "guarded admission failed")
        return (None, None)
    world, stop = DEVICE[name]
    row.update(world=world, stop=stop)
    return collect_device(args, directory, row, world=world, stop_first=stop)


def device(directory, vocab, tokenizer, row):
    """/** 逐卡核对实际预取，结合协调器原始顺序验证跳过位置、设备输入槽和每个请求的输出。 */"""
    world = row["world"]
    if row["case"] in GUARDS:
        # 子进程继承标准输出，设备初始化也会写入日志。只接受一条完整的恢复回执。
        lines = (directory / f"{row['case']}.stdout.log").read_text().splitlines()
        replies = [line.split() for line in lines if line.startswith("RESUMED")]
        require(len(replies) == 1 and len(replies[0]) == 5, "missing or malformed guarded continuation")
        state, ranks, first, second, vocab = replies[0]
        row.update(tokens=[int(first), int(second)], vocab=int(vocab))
        require(state == "RESUMED" and int(ranks) == world and all(0 <= t < int(vocab) for t in row["tokens"]),
                "invalid guarded continuation")
        return
    require([(w["rank"], w["device"]) for w in row["ready"]["workers"]] == [(i, i) for i in range(world)],
            "wrong workers")
    log = (directory / "session" / "native.stderr.log").read_text()
    verify(log, world, row["stop"], row)
    (audit_stop if row["stop"] else audit_device)(directory, vocab, tokenizer, row)


if __name__ == "__main__":
    raise SystemExit(run_suite("普通 TP 提前续算", FIXTURES, HOST, (*DEVICE, *GUARDS), fixture, device,
                               probe=probe, device_backend="process/TP2,TP4"))

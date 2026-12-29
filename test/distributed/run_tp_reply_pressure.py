#!/usr/bin/env python3
"""普通 TP 单连接实际写端受阻时，核对受压卡续算、其他卡进度和最终生成。"""
import os
import re
import sys

from run_generation_rounds import collect_device, require
from run_process_tp import run_case
from run_qwen35_batch import run_suite
from run_tp_window import TAG, device as check_window, verify

REPLY = "WEAVEINFER_TP_REPLY"
PEER = "WEAVEINFER_TP_PEER"
HOST = {"pressure_root": "0", "pressure_peer": "1", "pressure_invalid": "2", "pressure_off": "0"}
DEVICE = {f"tp{w}_rank{r}": (w, r) for w in (2, 4) for r in (0, w - 1)}
FAULTS = {
    "short": "reply format", "bad_rank": "pressure rank", "zero": "sequence", "orphan": "window identity",
    "unknown": "reply format", "no_saturation": "no pressure proof", "duplicate": "duplicate reply",
    "pending_before": "reply order", "early_drain": "reply order", "lost_drain": "no pressure proof",
    "no_peer": "no pressure proof", "self": "peer rank", "extra_peer": "peer rank",
    "stale_peer": "peer window", "peer_short": "peer format", "peer_duplicate": "duplicate peer",
    "no_pending": "reply order", "stale_queue": "pending", "missing_window": "inconsistent",
    "only_one": "no early", "malformed": "reply format", "wrong_sequence": "window identity",
    "different_window": "no pressure proof",
}
FIXTURES = {**dict.fromkeys(DEVICE, ""), **FAULTS}


def pressure(log, world, target, row):
    """/**
     * 以首帧序号关联同一受压卡的实际 EAGAIN、待写、续算完成和前帧排空。
     * 不将其他窗口的收件或其他卡的完成当成本卡证据，不按日志推测设备运行时间。
     * @param log 本次会话全部原始 stderr，跨卡事件允许交错。
     * @param world 普通 TP 卡数。
     * @param target 只暂停该连接读事件的组内编号。
     * @param row 已通过逐卡续算一致性检查，追加各窗口和同窗口的快速卡证据。
     */"""
    windows = {x["seq"] - 1: x for x in row["rank_windows"][target]}
    events, peers = {}, {}
    for at, line in enumerate(log.splitlines()):
        if TAG in line:
            fields = line.split()
            require(fields[0] == TAG, "window format")
            if int(fields[1]) == target:
                seq = int(fields[3]) - 1
                events.setdefault(seq, {})[fields[2]] = at
        elif REPLY in line:
            match = re.fullmatch(rf"{REPLY} ([0-9]+) (saturated|pending|drain) ([0-9]+)", line)
            require(match, "reply format")
            require(int(match[1]) == target, "pressure rank")
            seq, stage = int(match[3]), match[2]
            require(0 < seq < 2**64 - 1, "sequence")
            require(seq in windows, "window identity")
            stages = events.setdefault(seq, {})
            require(stage not in stages, "duplicate reply")
            stages[stage] = at
        elif PEER in line:
            match = re.fullmatch(rf"{PEER} ([0-9]+) ([0-9]+) ([0-9]+)", line)
            require(match, "peer format")
            peer, seq = int(match[2]), int(match[3]) - 1
            require(int(match[1]) == target and peer < world and peer != target, "peer rank")
            require(seq in windows and windows[seq]["count"] > 1, "peer window")
            received = peers.setdefault(seq, [])
            require(peer not in received, "duplicate peer")
            received.append(peer)

    records = row["pressure_windows"] = []
    for seq, stages in events.items():
        others = peers.get(seq, [])
        record = dict(first=seq, events=stages, peers=others, proved=False)
        records.append(record)
        if "saturated" not in stages:
            continue
        require(windows[seq]["count"] > 1 and windows[seq]["early"] and
                "pending" in stages and stages["queued"] < stages["saturated"] < stages["pending"] < stages["completed"],
                "reply order")
        # 异步轮询也可能提前写完首帧，只有续算完成后仍需排空的窗口构成充分证据。
        if "drain" in stages:
            require(stages["completed"] < stages["drain"], "reply order")
            record["proved"] = bool(others)
    require(any(r["proved"] for r in records), "no pressure proof")


def fixture(directory, name, row):
    """/** 首帧 9 和续算 10 为一组，另附一组正常窗口检查错误关联。 */"""
    world, target = DEVICE.get(name, (4, 3))
    rank = f"{TAG} {target}"
    prefix = f"{REPLY} {target}"
    count = 1 if name == "only_one" else 2
    lines = [f"{rank} queued 10 {count}", f"{prefix} saturated 9", f"{prefix} pending 9",
             f"{rank} completed 10 {count} 0", f"{prefix} drain 9", f"{PEER} {target} {0 if target else 1} 10"]
    for peer in range(world):
        if peer != target:
            lines.append(f"{TAG} {peer} completed 10 {count} 0")
    if name == "different_window":
        lines[5] = f"{PEER} {target} 0 12"
        lines.extend(f"{TAG} {r} completed 12 2 0" for r in range(world))
    changes = {
        "short": (1, f"{prefix} saturated"), "bad_rank": (1, f"{REPLY} 0 saturated 9"),
        "zero": (1, f"{prefix} saturated 0"), "orphan": (1, f"{prefix} saturated 7"),
        "unknown": (1, f"{prefix} blocked 9"), "no_saturation": (1, ""), "lost_drain": (4, ""),
        "no_peer": (5, ""), "self": (5, f"{PEER} {target} {target} 10"),
        "extra_peer": (5, f"{PEER} {target} {world} 10"), "stale_peer": (5, f"{PEER} {target} 0 9"),
        "peer_short": (5, f"{PEER} {target} 0"), "no_pending": (2, ""), "missing_window": (6, ""),
        "stale_queue": (0, f"{rank} queued 8 2"), "malformed": (1, f"{prefix} saturated -1"),
        "wrong_sequence": (4, f"{prefix} drain 10"),
    }
    if name in changes:
        index, line = changes[name]
        lines[index] = line
    elif name == "duplicate":
        lines.append(lines[1])
    elif name == "peer_duplicate":
        lines.append(lines[5])
    elif name == "pending_before":
        lines[1], lines[2] = lines[2], lines[1]
    elif name == "early_drain":
        lines[3], lines[4] = lines[4], lines[3]
    log = "\n".join(lines)
    (directory / "native.stderr.log").write_text(log)
    try:
        verify(log, world, False, row)
        pressure(log, world, target, row)
    except AssertionError as error:
        require(FIXTURES[name] and str(error) == FIXTURES[name], str(error))
        row["detected"] = str(error)
        return
    require(not FIXTURES[name], "accepted invalid evidence")


def probe(args, directory, row, *, peer=False):
    """/** 主机使用两条真实流式连接。设备使用独立常驻组，并保留相同请求的单独生成。 */"""
    name = row["case"]
    if name in HOST:
        command = [str(args.build.resolve() / "weaveinfer_tp_window_check"), name,
                   "invalid reply pressure rank" if name == "pressure_invalid" else "ok"]
        env = dict(os.environ, WEAVEINFER_GENERATION_PROGRESS_TRACE="0" if name == "pressure_off" else "1",
                   WEAVEINFER_TEST_REPLY_PRESSURE="1", WEAVEINFER_TEST_REPLY_RANK=HOST[name])
        result = row["native"] = run_case(name, command, directory, 30, parse_json=False, environment=env)
        require(result["status"] == "PASS" and
                (directory / f"{name}.stdout.log").read_text() == f"WINDOW {name} PASS\n", "host verdict")
        if name in ("pressure_root", "pressure_peer"):
            target = int(HOST[name])
            log = (directory / f"{name}.stderr.log").read_text()
            require(f"{PEER} {target} {1 - target} 10" in log.splitlines(), "missing peer receipt")
        return
    world, target = DEVICE[name]
    row.update(world=world, target=target, stop=False)
    return collect_device(args, directory, row, world=world, pressure_rank=target)


def device(directory, vocab, tokenizer, row):
    """/** 先验收逐卡序号、真实输出和停止条件，再确认同一窗口的续算和独立收件。 */"""
    check_window(directory, vocab, tokenizer, row)
    log = (directory / "session" / "native.stderr.log").read_text()
    pressure(log, row["world"], row["target"], row)


if __name__ == "__main__":
    sys.exit(run_suite("普通 TP 回传受阻时的续算", FIXTURES, HOST, DEVICE, fixture, device,
                       probe=probe, device_backend="process/TP2,TP4"))

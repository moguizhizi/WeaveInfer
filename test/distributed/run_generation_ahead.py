#!/usr/bin/env python3
"""核对常驻单卡提前批次、独立回执、序号和输出。模拟日志只验证证据判定逻辑。"""

from run_generation_rounds import audit_device, collect_device, require
from run_process_tp import run_case
from run_qwen35_batch import run_suite

TAG = "WEAVEINFER_AHEAD"
HOST = ("ahead_pair", "ahead_cancel", "ahead_late", "ahead_eos", "ahead_all_stop", "ahead_length",
        "ahead_bad_position", "ahead_bad_skip", "ahead_stale_skip", "ahead_wire_pair", "ahead_wire_partial",
        "ahead_wire_initial", "ahead_wire_guard", "ahead_wire_closed", "ahead_wire_cancel",
        "ahead_wire_sequence", "ahead_reply_fast", "ahead_reply_drain", "ahead_reply_duplex",
        "ahead_reply_partial", "ahead_reply_overwrite", "ahead_reply_disconnect", "ahead_reply_expired",
        "ahead_reply_probe")
DEVICE = ("ahead_decode_gpu", "ahead_pressure_gpu")
FIXTURES = {"pair": "", "partial_coverage": "", "missing": "no early multi-request batch",
            "solo": "no early multi-request batch", "wrong_order": "sequence", "count": "batch mismatch",
            "duplicate": "window depth", "depth": "window depth", "wrong_sequence": "batch mismatch",
            "truncated": "framing", "skipped": "unexpected skip", "unfinished": "unconfirmed",
            "too_many": "capacity", "unknown": "framing", "overlap": "sequence",
            "delayed": "", "missing_drain": "missing drain", "early_drain": "unordered drain",
            "second_pending": "pending overlap", "foreign_drain": "unordered drain",
            "wrong_dependency": "reply dependency", "pressure_ok": "", "pressure_unproven": "no blocked send",
            "pressure_stale": "wrong blocked send"}


def verify(log, row):
    """/**
     * 检查 Worker 采样前实际取到完整帧的证据。未赶上提前读取的轮次允许正常完成。
     * @param log 同一 Worker 会话的原生日志。设备对照固定无取消、无 EOS、无超时。
     * @param row 保存每个完成批次的序号、行数与是否提前到达。
     */"""
    last = 0
    pending = None
    records = row["ahead"] = []
    delayed = row["delayed"] = []
    pressure = row["case"] == "ahead_pressure_gpu" or row["case"].startswith("pressure_")
    saturated = row["saturated"] = []
    previous = None
    for line in log.splitlines():
        if line.startswith("WEAVEINFER_REPLY"):
            tag, phase, raw = line.split()
            require(tag == "WEAVEINFER_REPLY" and phase in ("pending", "drain", "saturated"), "reply framing")
            seq = int(raw)
            if phase == "saturated":
                require(pressure and previous is None and pending and pending[0] == seq + 1 and pending[1] > 1
                        and seq > last and seq not in saturated, "wrong blocked send")
                saturated.append(seq)
            elif phase == "pending":
                require(previous is None and seq > last, "pending overlap")
                previous = seq
            else:
                require(seq == previous and last == seq + 1, "unordered drain")
                delayed.append(seq)
                previous = None
            continue
        if not line.startswith(TAG):
            continue
        fields = line.split()
        require(len(fields) >= 2 and fields[0] == TAG and
                (fields[1] == "queued" and len(fields) == 4 or fields[1] == "completed" and len(fields) == 5),
                "framing")
        seq, count = map(int, fields[2:4])
        require(1 <= count <= 16, "capacity")
        require(seq >= last + 2, "sequence")
        if fields[1] == "queued":
            require(pending is None, "window depth")
            pending = (seq, count)
            continue
        require(pending is None or pending == (seq, count), "batch mismatch")
        require(int(fields[4]) == 0, "unexpected skip")
        require(previous is None or seq == previous + 1, "reply dependency")
        records.append(dict(sequence=seq, rows=count, early=pending is not None))
        last, pending = seq, None
    require(pending is None, "unconfirmed")
    require(previous is None, "missing drain")
    require(any(item["early"] and item["rows"] > 1 for item in records), "no early multi-request batch")
    if pressure:
        require(saturated and set(saturated).issubset(delayed), "no blocked send")


def fixture(directory, name, row):
    """/** 每项只变更一种日志条件，检查拒绝原因和所有提前记录。 */"""
    pair = ["queued 10 2", "completed 10 2 0"]
    blocked = [pair[0], "reply pending 9", pair[1], "reply drain 9"]
    lines = {
        "pair": pair, "partial_coverage": ["completed 7 1 0", *pair, "completed 12 3 0"],
        "missing": [], "solo": ["queued 10 1", "completed 10 1 0"],
        "wrong_order": pair[::-1], "count": [pair[0], "completed 10 1 0"],
        "duplicate": [pair[0], *pair], "depth": [pair[0], "queued 12 2"],
        "wrong_sequence": [pair[0], "completed 12 2 0"], "truncated": ["queued 10"],
        "skipped": [pair[0], "completed 10 2 1"], "unfinished": [*pair, "queued 12 2"],
        "too_many": ["queued 10 17"], "unknown": ["submitted 10 2"], "overlap": [*pair, "queued 11 2"],
        "delayed": blocked, "missing_drain": blocked[:-1], "early_drain": [*blocked[:2], blocked[3], pair[1]],
        "second_pending": [*blocked[:2], "reply pending 10"], "foreign_drain": [*blocked[:-1], "reply drain 8"],
        "wrong_dependency": [pair[0], "reply pending 8", pair[1]],
        "pressure_ok": [pair[0], "reply saturated 9", *blocked[1:]],
        "pressure_unproven": blocked,
        "pressure_stale": [pair[0], "reply saturated 7", *blocked[1:]]
    }[name]
    log = "".join(f"WEAVEINFER_REPLY {line[6:]}\n" if line.startswith("reply ") else f"{TAG} {line}\n"
                  for line in lines)
    (directory / "native.stderr.log").write_text(log)
    try:
        verify(log, row)
    except AssertionError as error:
        row["rejection"] = str(error)
        if str(error) != FIXTURES[name]:
            raise
    else:
        require(not FIXTURES[name], "bad timeline accepted")


def device(directory, vocab, tokenizer, row):
    """/** 先核对逐请求实际生成和采样证据，再核对同一会话中的提前接收顺序。 */"""
    audit_device(directory, vocab, tokenizer, row)
    verify((directory / "session" / "native.stderr.log").read_text(), row)


def probe(args, directory, row, *, peer=False):
    """/** 设备入口使用正式在线会话，主机入口只使用已有 C++ 检查器。 */"""
    if args.model:
        return collect_device(args, directory, row)
    name = row["case"]
    command = [str(args.build.resolve() / "weaveinfer_tp_check"), "--control-only", "--case", name]
    result = row["native"] = run_case(name, command, directory, 20)
    require(result.get("status") == "PASS" and result.get("case") == name and result.get("reaped") is True and
            result.get("backend") == "process/control-only" and result.get("ahead_verified") is True,
            "missing continuation evidence")


if __name__ == "__main__":
    raise SystemExit(run_suite("单卡提前续算与撤销", FIXTURES, HOST, DEVICE, fixture, device, probe=probe))

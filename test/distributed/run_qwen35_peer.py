#!/usr/bin/env python3
"""检查同批成员退出前后的归属、回收顺序和另一个请求的真实续算轨迹。"""

import struct
import sys

import numpy as np

from generation_alignment import compare_generation_all
from qwen35_batch import SAMPLE, check_cache, generations, progress_file
from run_qwen35_batch import LAYOUT, run_suite
from run_qwen35_index import audit as audit_indices
from run_qwen35_progress import RANGE, cache_parts, tensor

# 1 为先退出的 A，2 为同批 B，3 为独立 B。每次重新启动检查器，资源代次均为一。
OWNERS = {1: (1, 1, 129), 2: (2, 1, 130), 3: (3, 1, 130)}
SEGMENTS = ((0, 128), (128, 2), (130, 1), (131, 1))
BATCHES = (((1, 0, 128), (2, 0, 128)), ((2, 128, 2), (1, 128, 1)),
           ((2, 130, 1),), ((2, 131, 1),)) + tuple(((3, *part),) for part in SEGMENTS)
REASONS = {"length": 3, "cancel": 4, "error": 6}
HOST = ("zero", "overflow", "limit", "phase", "duplicate", "no_key", "no_generation", "trace", "op", "multiple",
        "query_hit", "query_missing", "query_stale", "query_wrong_owner", "query_dirty", "query_missing_live",
        "query_slot", "query_scope", "query_suffix", "query_identity", "query_wrong_code", "query_short")
FIXTURES = {
    "length": "", "cancel": "", "error": "", "state_warning": "",
    "wrong_owner": "release order", "double_free": "release order", "early": "release order",
    "missing": "release order", "lost_pages": "release order", "wrong_reason": "release order",
    "unexpected_forward": "release order", "missing_rejection": "rejection evidence",
    "extra_rejection": "rejection evidence", "alias": "shared writable", "remap": "changed live pages",
    "reset": "wrong forward input", "wrong_suffix": "wrong retiring input", "history": "modified prior KV",
    "wrong_sample": "wrong sample identity", "missing_segment": "missing or extra cache",
    "truncated": "short tensor", "nonfinite": "non-finite tensor",
    "query_log_missing": "query evidence", "query_log_owner": "query evidence", "query_log_peer": "query evidence",
}


def prompt(ctx):
    """/** 两请求的首个完整页输入相同，随后 A 和 B 追加不同的 Token。 */"""
    return list(range(1000, 1128)) + ([2000] if ctx == 1 else [1128, 1129])


def check_events(directory, name, mode, layers):
    """/**
     * 从同一 Worker 的标准错误顺序核对实际前向和资源归还，检查未送入 Worker 的拒绝事件。
     * @param directory 该用例的日志目录。
     * @param name 日志文件名前缀。
     * @param mode A 退出的实际原因。
     * @param layers 模型配置对应的全量层序。
     * @return 三个上下文的回收记录。重复、乱序、提前清空 B 或多做前向时失败。
     */"""
    stdout = (directory / f"{name}.stdout.log").read_text().splitlines()
    rejected = [s for s in stdout if s.startswith("QWEN35_PEER_REJECTED")]
    if rejected != (["QWEN35_PEER_REJECTED 1 1"] if mode == "error" else []):
        raise ValueError("rejection evidence")
    queries = [s for s in stdout if s.startswith("QWEN35_QUERY ")]
    if queries != ["QWEN35_QUERY 2 2 mismatch", "QWEN35_QUERY 1 1 missing", "QWEN35_QUERY 2 1 live 130 1 2"]:
        raise ValueError(f"query evidence: {queries}")
    events = [line for line in (directory / f"{name}.stderr.log").read_text().splitlines()
              if line.startswith(("QWEN35_LAYERS", "QWEN35_RELEASE"))]
    visited = ",".join(f"{i}{k}" for i, k in enumerate(layers))
    expected = [f"QWEN35_LAYERS plan={layers}"]
    receipts = []
    for rnd, batch in enumerate(BATCHES):
        for ctx, start, count in batch:
            phase = "prefill" if start < OWNERS[ctx][2] else "decode"
            expected.append(f"QWEN35_LAYERS context={ctx} generation=1 phase={phase} start={start} "
                            f"count={count} layers={visited}")
        if rnd in (1, 3, 7):
            ctx = {1: 1, 3: 2, 7: 3}[rnd]
            reason = REASONS[mode] if ctx == 1 else 3
            end, slots, pages = (129, 1, 2) if ctx == 1 else (132, 0, 0)
            uuid = (bytes([ctx]) + bytes(15)).hex()
            expected.append(f"QWEN35_RELEASE {uuid} 1 {ctx} {reason} {end} 2 {slots} {pages}")
            receipts.append(dict(uuid=uuid, context=ctx, reason=reason, computed=end, released_pages=2,
                                 remaining_slots=slots, remaining_pages=pages))
    if events != expected:
        i = next((i for i, pair in enumerate(zip(events, expected)) if pair[0] != pair[1]),
                 min(len(expected), len(events)))
        raise ValueError(f"release order or payload at {i}: {events[i:i+1]} expected {expected[i:i+1]}")
    return receipts


def audit(directory, layout, vocab, decode, row):
    """/**
     * 检查前缀输入一致、后缀不同、退出回收及续算请求的独立参考结果。
     * @param directory 本次用例的设备记录目录。
     * @param layout 本卡层序和缓存逻辑形状。
     * @param vocab 有效词表大小。
     * @param decode 将生成 ID 转为文本的函数。
     * @param row 当前用例，按步骤保留诊断证据。
     */"""
    layers, kv, channels, matrix = layout
    row["receipts"] = check_events(directory, row["case"], row["exit_mode"], layers)
    row["compared_steps"] = audit_indices(directory, layers, vocab, batches=BATCHES, requests=OWNERS, retire={2: 1, 4: 2})
    expected = {progress_file(*item, owners=OWNERS) for batch in BATCHES for item in batch}
    if {path.name for path in directory.glob("progress_*")} != expected:
        raise ValueError("missing or extra cache records")
    for start, count in ((0, 128), (128, 1)):
        end = start + count
        with (directory / progress_file(1, start, count, owners=OWNERS)).open("rb") as stream:
            if (stream.read(RANGE.size) != RANGE.pack(bytes([1]) + bytes(15), 1, 1, start, end)
                    or stream.read(4 * count) != struct.pack(f"={count}I", *prompt(1)[start:end])):
                raise ValueError("wrong retiring input")
            for layer, kind in enumerate(layers):
                for label, fmt, fields, shape in cache_parts(kind, layer, end, kv, channels, matrix):
                    tensor(stream, fmt, fields, shape, f"{stream.name} layer={layer} part={label}",
                           allow_vk=label == "state")
            if stream.read(1):
                raise ValueError("trailing retiring tensor data")

    records = generations(directory, vocab, decode, batches=BATCHES, owners=OWNERS, inputs=prompt, outputs={2: 3, 3: 3})
    row["retired_tokens"] = records[1]["token_ids"]
    row["mixed"], row["solo"] = records[2]["token_ids"], records[3]["token_ids"]
    row["generation"] = compare_generation_all(records[2], records[3])
    for field in ("exact_status", "top5_status", "top5_near_tie_status", "accepted_by", "warning_count", "policy_version"):
        row[field] = row["generation"].get(field)
    row.update(check_cache(directory, layout, 2, records, reference=3, segments=SEGMENTS, owners=OWNERS))
    if row["generation"]["status"] != "PASS":
        raise ValueError("generation failed for peer B")


def fixture(directory, name, mode):
    """/**
     * 构造两个独占页请求的前向、拒绝及释放证据。独立参考允许复用已归还的页号。
     * @param directory 用例的空目录。
     * @param name 用例名，每项最多改变一个证据点。
     * @param mode 实际的退出原因。
     */"""
    order, kv, channels, matrix = LAYOUT
    log = ["QWEN35_LAYERS plan=LF"]
    replies = []
    for rnd, batch in enumerate(BATCHES):
        offset = 0
        for ctx, start, count in batch:
            tag, gen, length = OWNERS[ctx]
            uid = bytes([tag]) + bytes(15)
            end = start + count
            prefill = start < length
            phase = "prefill" if prefill else "decode"
            log.append(f"QWEN35_LAYERS context={ctx} generation=1 phase={phase} start={start} count={count} layers=0L,1F")
            step = end - length + 1
            previous = 0 if prefill else 30 + step - 1
            token = 30 + step if step > 0 else 0
            replies.append(f"{ctx} 1 {end} {token}")
            target = ctx == 2 and start == 130
            if token:
                scores = np.zeros(4096, dtype=np.float32)
                scores[token] = 1
                owner = bytes(16) if target and name == "wrong_sample" else uid
                path = directory / f"sample_{ctx}_1_{step}.bin"
                path.write_bytes(SAMPLE.pack(owner, token) + scores.tobytes())

            pages = ([2, 3] if ctx == 2 else [0, 1])[:(end + 127) // 128]
            if name == "alias" and ctx == 2 and not start:
                pages[0] = 0
            if target and name == "remap":
                pages[1] = 4
            header = f"{uid.hex()} 1 {ctx} {offset} {start} {count} {previous}"
            indices = "1 F " + " ".join(map(str, pages * 2))
            (directory / f"index_{ctx}_{start}.txt").write_text(f"{header}\n0 L 0 1\n{indices}\n")
            offset += count
            if target and name == "missing_segment":
                continue
            ids = prompt(ctx)[start:end] if prefill else [previous]
            if (target and name == "reset") or (ctx == 1 and start and name == "wrong_suffix"):
                ids[0] = 0
            with (directory / progress_file(ctx, start, count, owners=OWNERS)).open("xb") as stream:
                stream.write(RANGE.pack(uid, ctx, gen, start, end))
                stream.write(struct.pack(f"={count}I", *ids))
                for layer, kind in enumerate(order):
                    for label, fmt, fields, shape in cache_parts(kind, layer, end, kv, channels, matrix):
                        data = np.arange(np.prod(shape), dtype=np.float16)
                        if target and name == "history" and label == "K":
                            data[0] += 1
                        if target and name == "state_warning" and label == "state":
                            data[-1] += 1
                        if target and name == "nonfinite" and label == "conv":
                            data[0] = np.nan
                        stream.write(fmt.pack(*fields))
                        raw = data.tobytes()
                        stream.write(raw[:-1] if target and name == "truncated" and label == "V" else raw)
        if rnd == 1:
            receipt = ["QWEN35_RELEASE", "01" + "00" * 15, "1", "1", str(REASONS[mode]), "129", "2", "1", "2"]
            if name == "wrong_owner":
                receipt[1] = "02" + "00" * 15
            if name == "lost_pages":
                receipt[-1] = "0"
            if name == "wrong_reason":
                receipt[4] = "6"
            if name == "unexpected_forward":
                log.append(log[-1])
            if name != "missing":
                log.insert(len(log) - int(name == "early"), " ".join(receipt))
            if name == "double_free":
                log.append(log[-1])
        if rnd in (3, 7):
            log.append(f"QWEN35_RELEASE {ctx:02x}{'00' * 15} 1 {ctx} 3 132 2 0 0")
    rejected = (mode == "error" and name != "missing_rejection") or name == "extra_rejection"
    queries = ["QWEN35_QUERY 2 2 mismatch", "QWEN35_QUERY 1 1 missing", "QWEN35_QUERY 2 1 live 130 1 2"]
    if name == "query_log_missing":
        queries.pop(1)
    elif name == "query_log_owner":
        queries[0] = "QWEN35_QUERY 1 2 mismatch"
    elif name == "query_log_peer":
        queries[2] = "QWEN35_QUERY 2 1 live 131 1 2"
    if rejected:
        queries.insert(1, "QWEN35_PEER_REJECTED 1 1")
    (directory / f"{name}.stdout.log").write_text("\n".join(queries) + "\n")
    (directory / f"{name}.stderr.log").write_text("\n".join(log) + "\n")
    (directory / "results.txt").write_text("\n".join(replies) + "\n")


def check_fixture(directory, name, row):
    """/** 按单项预期核对证据缺失、隔离错误与单纯的张量数值告警。 */"""
    mode = name if name in REASONS else ("error" if name == "missing_rejection" else "cancel")
    fixture(directory, name, mode)
    row["exit_mode"] = mode
    try:
        audit(directory, LAYOUT, 4096, str, row)
    except ValueError as error:
        if not FIXTURES[name] or FIXTURES[name] not in str(error):
            raise
        row["reason"] = str(error)
        return
    warning = int(name == "state_warning")
    if (FIXTURES[name] or row["generation"]["accepted_by"] != "exact" or row["failed_elements"] != warning
            or row["max_abs_error"] != warning or row["skipped_segments"] or len(row["retired_tokens"]) != 1):
        raise AssertionError("incorrect peer verdict")


def check_device(directory, layout, vocab, decode, row):
    """/** 使用执行命令指定的退出原因核对设备证据。 */"""
    row["exit_mode"] = row["case"]
    audit(directory, layout, vocab, decode, row)


if __name__ == "__main__":
    sys.exit(run_suite("单卡同批请求退出与续算", FIXTURES, HOST, REASONS, check_fixture, check_device, peer=True))

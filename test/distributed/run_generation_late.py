#!/usr/bin/env python3
"""稠密单卡第二步已计算、应答延迟期间的取消与到期。单独核对同批两个有效请求。"""

from concurrent.futures import ThreadPoolExecutor
import json
import os
import struct
from threading import Barrier, Event
import time
from types import SimpleNamespace
import uuid

from qwen35_batch import SAMPLE
from run_generation_ahead import probe as host_probe
from run_generation_budget import audit_budget, audit_continuations, check_frames
from run_generation_rounds import audit_samples, require
from run_generation_stops import PROGRESS, verify_slots
from run_qwen35_batch import run_suite
from weaveinfer.qwen3_process_chat import QWEN35_BACKEND
from weaveinfer.qwen3_process_session import GenerationCancelled, GenerationTimedOut, Qwen3ProcessSession

DEVICE = ("late_cancel_gpu", "late_timeout_gpu")
HOST = ("ahead_late_timeout", "ahead_late_position", "ahead_late_pages")
FIXTURES = {
    "cancel": "", "timeout": "", "last": "", "early": "late timing", "sent_after": "late timing",
    "missing_notice": "revocation", "wrong_notice": "revocation", "duplicate": "revocation",
    "skip": "execution", "no_tail": "execution", "other_sequence": "execution",
    "wrong_owner": "tail owner", "wrong_row": "tail owner", "wrong_generation": "tail owner",
    "no_discard": "discard", "stale": "discard", "generated": "discard", "computed": "discard",
    "next_input": "discard", "wrong_reason": "termination", "late_token": "termination",
    "bad_deadline": "termination", "wrong_step": "termination", "not_released": "release",
    "early_release": "release", "leaked": "release", "wrong_context": "release", "release_reason": "release",
    "slot_reuse": "device mapping", "wrong_input": "device mapping", "no_sample": "missing device row",
    "corrupt_sample": "invalid late sample", "foreign_token": "misdirected first output",
    "extra_sample": "extra device row", "peer_changed": "misdirected output",
}


def probe(args, directory, row, *, peer=False):
    """/**
     * 已有正式设备程序在发送第二步回执前等待原序号的真实撤销帧，测试端不代发 Worker 指令。
     * @param args 显式传入模型和原生程序目录。
     * @param directory 会话、设备采样和归还证据所在的独立目录。
     * @param row 记录实际控制事件、原始应答和两请求独立对照。
     * @param peer 沿用公共启动器签名，本项固定三个请求。
     * @return 模型词表大小和本地分词器。
     */"""
    if not args.model:
        return host_probe(args, directory, row)
    from transformers import AutoTokenizer

    model, build = args.model.resolve(), args.build.resolve()
    cfg = json.loads((model / "config.json").read_text())
    tokenizer = AutoTokenizer.from_pretrained(str(model), trust_remote_code=False, local_files_only=True)
    key = row["target_uuid"] = uuid.uuid4().hex
    timeout = row["case"] == "late_timeout_gpu"
    row["cause"] = "timeout" if timeout else "cancelled"
    env = dict(os.environ, WEAVEINFER_GENERATION_PROGRESS_TRACE="1", WEAVEINFER_TEST_LATE_REPLY_UUID=key,
               WEAVEINFER_EXECUTOR_SAMPLE_TRACE_DIR=str(directory), WEAVEINFER_QWEN35_RELEASE_TRACE_DIR=str(directory))
    env.pop("WEAVEINFER_TEST_REPLY_PRESSURE", None)
    session = Qwen3ProcessSession(build / "weaveinfer_tp_generate", build / "weaveinfer_tp_worker", model, "0",
                                  directory / "session", environment=env, online=True, max_batch=3,
                                  max_batched_tokens=17, chunked_prefill_size=16)
    requests = [dict(token_ids=[3 + i + j % 23 for j in range(n)], max_new_tokens=12, temperature=0,
                     top_k=0, top_p=1, eos_token_ids=[]) for i, n in enumerate((35, 5, 7))]
    gate, cancel = Barrier(3, timeout=15), Event()
    stream = row["target_stream"] = []

    def observe(token):
        stream.append(token)
        if timeout or len(stream) != 1:
            return
        # 只阻塞本请求的测试回调，直到原生日志证明第二步已真实执行。通信读者仍独立接收。
        path = directory / "session" / "native.stderr.log"
        until = time.monotonic() + 6
        while f"WEAVEINFER_LATE ready {key} " not in path.read_text():
            require(time.monotonic() < until, "missing completed device step")
            time.sleep(0.02)
        row["stop_ns"] = time.monotonic_ns()
        cancel.set()

    def target():
        gate.wait()
        due = None
        if timeout:
            due = row["stop_ns"] = time.monotonic_ns() + 5_000_000_000
        try:
            session.generate(requests[0], cancel_event=None if timeout else cancel, on_token=observe,
                             _uuid=key, _deadline_ns=due)
        except (GenerationCancelled, GenerationTimedOut) as error:
            require(isinstance(error, GenerationTimedOut) == timeout and error.report["request"] == requests[0],
                    "unexpected stopped request")
            return error.report
        raise AssertionError("late output was accepted")

    def run(request, concurrent=False):
        if concurrent:
            gate.wait()
        tokens = []
        response = session.generate(request, on_token=tokens.append)
        require(response["token_ids"] == tokens and response["request"] == request, "peer stream")
        return response

    with session, ThreadPoolExecutor(3) as pool:
        row["ready"] = session.ready
        require(session.ready["backend"] == QWEN35_BACKEND and session.ready.get("continuous_batching") == 1,
                "batching unavailable")
        row["solo"] = [run(req) for req in requests[1:]]
        stopped = pool.submit(target)
        peers = [pool.submit(run, req, True) for req in requests[1:]]
        row["target"] = stopped.result()
        row["batch"] = [job.result() for job in peers]
    require(session.process_group_reaped, "native workers not reaped")
    return cfg.get("text_config", cfg)["vocab_size"], tokenizer


def verify_late(log, row):
    """/**
     * 检查真实计算、按行撤销、应答过滤和资源归还的因果顺序。
     * @param log 同一会话内协调器和 Worker 的联合进度记录。
     * @param row 保存原始证据。目标行的第二次设备前向与协调器确认的第一步分别计数。
     */"""
    a = row["target"]
    key, stream = row["target_uuid"], row["target_stream"]
    timeout = row["cause"] == "timeout"
    length = len(a["request"]["token_ids"])
    require(a["uuid"] == key and a["admitted"] is True and a["status"] == "FAIL" and a["reusable"] is True
            and a["finish_reason"] == row["cause"] and a["cancelled"] is (not timeout)
            and "token_ids" not in a and len(stream) == 1 and [s["token_id"] for s in a["steps"]] == stream
            and a.get("deadline_ns") == (str(row["stop_ns"]) if timeout else None), "termination")

    lines = log.splitlines()
    markers = [(i, line.split()) for i, line in enumerate(lines) if line.startswith("WEAVEINFER_LATE ")]
    require(len(markers) == 2 and [fields[1] for _, fields in markers] == ["ready", "revoked"], "revocation")
    (ready_at, start), (cancel_at, notice) = markers
    gen, seq, count, index, ns = map(int, start[3:])
    require(start[2] == key and gen == 1 and seq > 0 and count == 3 and 0 <= index < count, "tail owner")
    require(0 < ns < row["stop_ns"], "late timing")
    require(list(map(int, notice[2:])) == [seq, 1 << index], "revocation")
    executed = [i for i, line in enumerate(lines) if line.startswith(f"WEAVEINFER_AHEAD completed {seq} ")]
    require(len(executed) == 1 and executed[0] < ready_at and
            lines[executed[0]] == f"WEAVEINFER_AHEAD completed {seq} 3 0", "execution")

    turn = [idx for idx, kind, rid, generation, phase, pos, size, step, _ in row["continuations"]
            if rid == a["id"] and kind == "adopt" and (generation, phase, pos, size, step) == (1, "decode", length, 1, 2)]
    require(len(turn) == 1 and 0 < turn[0] < len(row["budgets"]), "tail owner")
    ids = [rid for kind, rid, *_ in row["budgets"][turn[0]] if kind == "planned"]
    require(len(ids) == len(set(ids)) == 3 and ids[index] == a["id"]
            and set(ids) == {r["id"] for r in [a, *row["batch"]]}, "tail owner")

    progress = []
    for i, line in enumerate(lines):
        if line.startswith(f"{PROGRESS} {key} "):
            _, _, gen, event, phase, *values = line.split()
            if int(values[2]) or event in ("skip", "discard"):
                progress.append((i, event, int(gen), phase, *map(int, values)))
    require([p[1] for p in progress] == ["submit", "submit", "forward", "sample", "discard"], "discard")
    first, tail, forward, sample, discard = progress
    require(first[2:7] == forward[2:7] == sample[2:7] and first[2:4] == (1, "prefill")
            and first[4] + first[5] == length and first[6] == 1 and sample[7:] == (length + 1, length, 1, stream[0])
            and tail[2:7] == discard[2:7] == (1, "decode", length, 1, 2)
            and discard[7:] == (length + 1, length, 1, -1) and sample[0] < cancel_at < discard[0], "discard")
    released = [(i, line.split()[2:]) for i, line in enumerate(lines) if line.startswith(f"QWEN35_RELEASE {key} ")]
    require(len(released) == 1 and released[0][0] > discard[0], "release")
    receipt = list(map(int, released[0][1]))
    require(receipt == [1, row["owners"][key][0], 5 if timeout else 4, length + 1, 1, 2, 2], "release")
    row.update(target_progress=progress, held_sequence=seq, revoked_position=index, release=receipt)


def device(directory, vocab, tokenizer, row):
    """/** 核对预算、实际执行帧和三组设备槽，仅对有效同伴执行完整的独立生成对照。 */"""
    log = (directory / "session" / "native.stderr.log").read_text()
    active = row["ready"]["startup_attempts"][-1]
    slots, tokens = active["max_batch"], active["max_batched_tokens"]
    row["budgets"] = audit_budget(log, (slots, tokens, row["ready"]["kv_capacity"]["max_available_pages"], slots))
    row["continuations"] = audit_continuations(log)
    frames = [list(map(int, line.split()[1:])) for line in log.splitlines()
              if line.startswith("WEAVEINFER_GENERATION_BATCH ")]
    check_frames(row["budgets"], frames, tokens)
    require([3, 0, 3] in frames, "missing shared decode")
    verify_slots(directory, row, late=row["target"])
    verify_late(log, row)
    audit_samples(directory, vocab, tokenizer, row, late=row["target"])


def fixture(directory, name, row):
    """/** 生成完整的两轮小词表记录。每个异常用例仅注入一个证据故障，复用设备验收入口。 */"""
    timeout = name in ("timeout", "bad_deadline")
    key = bytes([1] * 16).hex()
    reason = "timeout" if timeout else "cancelled"
    request = dict(token_ids=[1, 2, 3], max_new_tokens=2, temperature=0, top_k=0, top_p=1, eos_token_ids=[])
    a = dict(id=1, uuid=key, request=request, status="FAIL", finish_reason=reason, steps=[dict(token_id=4)],
             cancelled=not timeout, reusable=True, admitted=True)
    if timeout:
        a["deadline_ns"] = "51" if name == "bad_deadline" else "50"
    if name == "wrong_reason":
        a["finish_reason"] = "length"
    if name == "late_token":
        a["token_ids"] = [4, 5]
    if name == "wrong_step":
        a["steps"].append(dict(token_id=5))
    row.update(target=a, cause=reason, target_stream=[4], target_uuid=key, stop_ns=50,
               ready=dict(startup_attempts=[dict(max_batch=3, max_batched_tokens=17)],
                          kv_capacity=dict(max_available_pages=6)))
    row["batch"], row["solo"] = [], []
    for ctx in range(1, 6):
        uid = bytes([ctx] * 16)
        tokens = [4, 5] if ctx == 1 else [5, 6]
        if ctx > 1:
            row["batch" if ctx <= 3 else "solo"].append(
                dict(id=ctx, uuid=uid.hex(), request=request, status="PASS", finish_reason="length", token_ids=tokens))
        for step, value in enumerate(tokens, 1):
            if name == "no_sample" and (ctx, step) == (1, 2):
                continue
            if (name == "foreign_token" and (ctx, step) == (1, 1)) or (
                    name == "peer_changed" and (ctx, step) == (2, 2)):
                value = 7
            scores = [float(i == value) for i in range(8)]
            if name == "corrupt_sample" and (ctx, step) == (1, 2):
                scores[0] = 9.
            stem = f"{ctx}_1_{step}"
            data = SAMPLE.pack(uid, value) + struct.pack("=8f", *scores)
            (directory / f"sample_{stem}.bin").write_bytes(data)
            slot = (ctx - 1) % 3
            if name == "slot_reuse" and ctx == 2:
                slot = 0
            source = -1 if step == 1 else 2 if name == "wrong_input" and ctx == 1 else slot
            (directory / f"mapping_{stem}.txt").write_text(f"{source} {slot}\n")
    if name == "extra_sample":
        (directory / "sample_1_1_3.bin").write_bytes((directory / "sample_1_1_2.bin").read_bytes())
        (directory / "mapping_1_1_3.txt").write_text("0 0\n")

    index = 2 if name == "last" else 1
    order = [2, 3]
    order.insert(index, 1)
    lines = []
    for turn, size in enumerate((3, 1)):
        for j, rid in enumerate(order, 1):
            if turn:
                lines.extend(f"WEAVEINFER_CONTINUATION {kind} {rid} 1 decode 3 1 2 {j * 2 + i}"
                             for i, kind in enumerate(("draft", "adopt")))
            lines.append(f"WEAVEINFER_GENERATION_BUDGET planned {rid} 0 {17 - size * j} 3 0")
        lines.append(f"WEAVEINFER_GENERATION_BUDGET submit 0 0 {17 - 3 * size} 3 0")
    prefix = f"{PROGRESS} {key} 1 "
    lines.extend([prefix + "submit prefill 0 3 1 3 0 0 -1", prefix + "submit decode 3 1 2 4 0 0 -1",
                  "WEAVEINFER_GENERATION_BATCH 3 3 9", prefix + "forward prefill 0 3 1 4 3 0 -1",
                  prefix + "sample prefill 0 3 1 4 3 1 4"])
    if name != "no_tail":
        lines.append(f"WEAVEINFER_AHEAD completed {6 if name == 'other_sequence' else 5} 3 {int(name == 'skip')}")
    owner = "foreign" if name == "wrong_owner" else key
    gen = 2 if name == "wrong_generation" else 1
    pos = 0 if name == "wrong_row" else index
    ns = {"early": 50, "sent_after": 51}.get(name, 30)
    lines.append(f"WEAVEINFER_LATE ready {owner} {gen} 5 3 {pos} {ns}")
    if name != "missing_notice":
        lines += [f"WEAVEINFER_LATE revoked 5 {1 if name == 'wrong_notice' else 1 << pos}"] * (1 + (name == "duplicate"))
    lines.append("WEAVEINFER_GENERATION_BATCH 3 0 3")
    if name != "no_discard":
        discard = [PROGRESS, key, 1, "discard", "decode", 3, 1, 2, 4, 3, 1, -1]
        for mode, field in (("stale", 2), ("generated", 10), ("computed", 9)):
            if name == mode:
                discard[field] += 1
        lines.append(" ".join(map(str, discard)))
    if name == "next_input":
        lines.append(prefix + "submit decode 4 1 3 5 3 1 -1")
    if name != "not_released":
        context = 2 if name == "wrong_context" else 1
        code = 3 if name == "release_reason" else 5 if timeout else 4
        pages = 3 if name == "leaked" else 2
        record = f"QWEN35_RELEASE {key} 1 {context} {code} 4 1 2 {pages}"
        lines.insert(len(lines) - (name == "early_release"), record)

    session = directory / "session"
    session.mkdir()
    (session / "native.stderr.log").write_text("\n".join(lines))
    try:
        device(directory, 8, SimpleNamespace(decode=str), row)
    except AssertionError as error:
        row["rejected"] = str(error)
        if not FIXTURES[name] or FIXTURES[name] not in str(error):
            raise
    else:
        require(not FIXTURES[name], "accepted faulty evidence")


if __name__ == "__main__":
    raise SystemExit(run_suite("迟到续算应答与同批请求隔离", FIXTURES, HOST, DEVICE, fixture, device, probe=probe))

#!/usr/bin/env python3
"""第 23 组。普通 TP 的跨模型加载、交错应答、主动取消和会话复用。"""

from concurrent.futures import ThreadPoolExecutor
import os
import re
import struct
from threading import Barrier, Event
import uuid

from generation_alignment import compare_generation_all
from qwen35_batch import SAMPLE
from run_coordinator_recovery import queued
from run_http_admission import require
from run_mixed_recovery import progress
from run_process_tp import run_case
from run_qwen35_batch import run_suite
from run_qwen35_prefix import request
from weaveinfer.qwen3_process_chat import model_output_spec
from weaveinfer.qwen3_process_session import GenerationCancelled, Qwen3ProcessSession


WORLDS = {f"{path}_tp{world}": world for world in (1, 2, 4) for path in ("worker", "contract")}
BACKENDS = {"qwen3": "qwen3_batch", "qwen2_moe": "qwen2_moe_batch", "qwen3_5": "qwen35",
            "qwen3_5_moe": "qwen35_moe", "qwen3_5_moe_text": "qwen35_moe"}


HOST = {"clear_valid": "UNSUPPORTED 2", "clear_mixed": "ISOLATE invalid executor failure frame",
        "clear_fatal": "ISOLATE invalid executor failure frame", "clear_missing": "ISOLATE incomplete cache rejection",
        "clear_duplicate": "ISOLATE invalid executor failure source",
        "clear_wrong_op": "ISOLATE inconsistent cache rejection", "clear_usage": "ISOLATE inconsistent cache rejection"}


def check_load(log, world, row):
    """/** 按本次设备顺序核对每卡仅完成一次执行器加载，保留 Rank 与可见设备编号。 */"""
    ready = row["loads"] = sorted(re.findall(r"^WORKER_MANAGED_READY rank=(\d+) gpu=(\d+) ", log, re.M))
    require(ready == [(str(i), str(i)) for i in range(world)], "missing or duplicate executor load")
    kind = row["model_type"]
    selected = "qwen3_5_moe" if kind == "qwen3_5_moe_text" else kind
    native = row["case"].startswith("worker_")
    # 常驻会话包含一条基准、两对并发请求和一条复用对照。独立命令用例另按提交的请求对数校验。
    count = (4 if selected == "qwen3_5" else 2) if native else 2 + 2 * len(row["pairs"])
    records = row["lifetime"] = [line.split()[1:] for line in log.splitlines() if line.startswith("WORKER_EXECUTOR ")]
    require({int(r[0]) for r in records} == set(range(world)) and len({r[1] for r in records}) == world,
            "worker rank or process mismatch")

    for rank in range(world):
        events = [(int(pid), op, value) for r, pid, op, value in records if int(r) == rank]
        pid = events[0][0]
        if not native:
            require(pid == row["ready"]["workers"][rank]["pid"], "executor owner changed")
        require(pid > 0 and events[0] == (pid, "create", selected) and events[-1] == (pid, "unload", selected),
                "wrong factory or unload")
        live = begins = batches = peak = 0
        for actual, op, value in events[1:-1]:
            require(actual == pid and op in ("begin", "batch", "end"), "recreated worker or executor")
            if op == "batch":
                require(0 < int(value) <= live, "batch outside active request lifetime")
                batches += 1
            else:
                require(int(value) == live, "unexpected active request count")
                begins += op == "begin"
                live += 1 if op == "begin" else -1
                require(0 <= live <= 2, "invalid lifetime")
                peak = max(peak, live)
        require(live == 0 and peak == 2 and begins == count and batches > 1, "incomplete reuse")


def check_mixed_frames(log, dense, row):
    """/**
     * 独立按小端解析各卡从控制连接收到的普通双行混排帧，核对共用头、两份请求记录和实际归属。
     * @param log 仅本次真实指令用例的标准错误。测试 UUID 为固定值，不使用服务请求数据。
     * @param dense 稠密 4B 另含一个 512 位置的非末分块。
     * @param row 按 Worker PID 保存原始混排帧，便于按当前协议复算。
     */"""
    workers = {int(pid) for _, pid, op, _ in row["lifetime"] if op == "create"}
    frames = row["mixed_frames"] = {str(pid): [] for pid in workers}
    for pid, body in re.findall(r"^WORKER_MIXED_FRAME (\d+) ([0-9a-f]+)$", log, re.M):
        require(int(pid) in workers, "unknown frame source")
        frames[pid].append(body)
    incoming = next(iter(frames.values()))
    require(len(incoming) == (2 if dense else 1) and all(v == incoming for v in frames.values()),
            "missing, duplicate or inconsistent mixed frame")
    session = sequence = 0
    for i, body in enumerate(incoming):
        raw = bytes.fromhex(body)
        magic, version, kind, size, current, number = struct.unpack_from("<4I2Q", raw)
        require((magic, version, kind, size) == (0x46545031, 7, 45, len(raw) - 32) and
                current and (not session or current == session) and number > sequence, "invalid envelope")
        session, sequence = current, number
        require(struct.unpack_from("<2I", raw, 32) == (3, 2), "missing batch command or row")
        expected = [(bytes([1 + 2 * i]) + bytes(15), 1, 1, 2, 1, 2, 0),
                    (bytes([2 + 2 * i]) + bytes(15), 1, 0, 0, 512 if i else 3, 0 if i else 1, 0)]
        require(list(struct.iter_unpack("<16sQ3IQI", raw[40:])) == expected, "wrong per-request metadata")


def probe(args, directory, row, *, peer=False):
    """/** 按本地模型配置核对执行路径。两次同批提交分别以流式和非流式接收幸存请求。
     * @param args 本次实测的模型及程序目录。
     * @param directory 本次常驻会话的独立日志目录。
     * @param row 保留原始回执、身份、调度进度和输出证据。
     * @param peer 此套件不启动额外的对照模型。
     * @return 传给逐请求准确性比对的文本解码函数。
     */"""
    if row["case"] in HOST:
        name = row["case"]
        cmd = [str(args.build.resolve() / "weaveinfer_model_lifetime_check"), name]
        data = row["wire"] = run_case(name, cmd, directory, 30, parse_json=False)
        require(data["status"] == "PASS", data.get("reason", "host check failed"))
        row["verdict"] = (directory / f"{name}.stdout.log").read_text().strip()
        require(row["verdict"] == HOST[name], "wrong verification outcome")
        return
    world = WORLDS[row["case"]]
    build, model = args.build.resolve(), args.model.resolve()
    _, kind, vocab = model_output_spec(model)
    row.update(model_type=kind, vocab=vocab)
    if row["case"].startswith("worker_"):
        registered = "qwen3_5_moe" if kind == "qwen3_5_moe_text" else kind
        cmd = [str(build / "weaveinfer_qwen35_group_check"), str(build / "weaveinfer_tp_worker"),
               str(model), *map(str, range(world)), "--contract=" + registered]
        flags = row["environment"] = dict(WEAVEINFER_EXECUTOR_LIFETIME_TRACE="1", WEAVEINFER_TEST_MIXED_FRAME="1")
        data = row["wire"] = run_case(row["case"], cmd, directory, 300, environment=dict(os.environ, **flags))
        require(data["status"] == "PASS", data.get("reason", "worker command failed"))
        log = (directory / (row["case"] + ".stderr.log")).read_text()
        check_load(log, world, row)
        check_mixed_frames(log, registered == "qwen3_5", row)
        require(data["backend"] == "process/model-contract" and data["model_type"] == registered and
                data["vocab"] == vocab and data["shutdown"] and data["devices"] == list(range(world)) and
                data["states"] == [[rank, 3, 2, 2] for rank in range(world)] and
                len(data["samples"]) == 4 and all(0 <= t < vocab for t in data["samples"]),
                "wrong worker, request state, sample or shutdown")
        if registered in ("qwen3", "qwen2_moe"):
            require("cleared" not in data and all("prefix_cache" not in caps for caps in data["rank_features"]),
                    "unexpected compatibility prefix support")
            require(data.get("clear_rejection") == "scheduled TP prefix cache disabled", "wrong clear rejection")
            row["clear_cache_rejection"] = "PASS"
            row["clear_cache"] = "SKIP"
        else:
            require(data.get("cleared") is True, "missing cache clear")
            row["clear_cache"] = "PASS"
        return (None,)

    if BACKENDS[kind] == "qwen35_moe" and vocab == 16:
        row["synthetic"] = True
        decode = lambda ids: " ".join(map(str, ids))
    else:
        from transformers import AutoTokenizer
        decode = AutoTokenizer.from_pretrained(str(model), local_files_only=True, trust_remote_code=False).decode

    session = Qwen3ProcessSession(build / "weaveinfer_tp_generate", build / "weaveinfer_tp_worker", model,
                                  ",".join(map(str, range(world))), directory / "session",
                                  environment=dict(os.environ, WEAVEINFER_GENERATION_PROGRESS_TRACE="1",
                                                   WEAVEINFER_EXECUTOR_LIFETIME_TRACE="1",
                                                   WEAVEINFER_EXECUTOR_SAMPLE_TRACE_DIR=str(directory)),
                                  online=True, max_batch=2, max_batched_tokens=17, chunked_prefill_size=16,
                                  timeout=240, qwen3_batch=kind == "qwen3", qwen2_moe_batch=kind == "qwen2_moe")
    normal = request([7, 9, 5], 8)
    victim = request([2, 6, 3, 8], 96)
    pairs = row["pairs"] = []
    with session, ThreadPoolExecutor(max_workers=2) as pool:
        ready = row["ready"] = session.ready
        require(ready["backend"] == f"{BACKENDS[kind]}_process_tp{world}_eager" and ready["model_load_count"] == 1 and
                ready.get("continuous_batching") == 1 and
                [w["device"] for w in ready["workers"]] == list(range(world)), "unexpected execution path")
        features = ready["model_features"]
        require(len(features["ranks"]) == world and "gpu_sampling" in features["common"] and
                features["common"] == [name for name in features["ranks"][0]
                                       if all(name in names for names in features["ranks"])],
                "invalid per-rank feature intersection")
        row["baseline"] = session.generate(normal)
        for streaming in (True, False):
            stop, gate = Event(), Barrier(2, timeout=10)
            pair = dict(streaming=streaming, cancelled_events=[], peer_events=[],
                        cancel_key=uuid.uuid4().hex, peer_key=uuid.uuid4().hex)
            pairs.append(pair)

            def cancel_on_token(token):
                pair["cancelled_events"].append(token)
                stop.set()

            def submit(job, key, callback, signal=None):
                gate.wait()
                return session.generate(job, on_token=callback, cancel_event=signal, _uuid=key)

            cancelled = pool.submit(submit, victim, pair["cancel_key"], cancel_on_token, stop)
            other = pool.submit(submit, normal, pair["peer_key"], pair["peer_events"].append if streaming else None)
            pair["other"] = other.result()
            try:
                pair["unexpected"] = cancelled.result()
                raise AssertionError("missing cancellation")
            except GenerationCancelled as error:
                pair["cancelled"] = error.report

        row["reuse"] = session.generate(normal)
    row["reaped"] = session.process_group_reaped
    row["queued"] = queued(session.output)
    row["progress"] = progress(session.output)
    log = (session.output / "native.stderr.log").read_text()
    check_load(log, world, row)
    submitted = 0
    row["batches"] = []
    for line in log.splitlines():
        if line.startswith("WEAVEINFER_GENERATION_QUEUED "):
            submitted += 1
        elif line.startswith("WEAVEINFER_GENERATION_BATCH "):
            row["batches"].append((submitted, line))
    return (decode,)


def verify(directory, decode, row):
    """/** 核对每个请求的流、终态和提交身份，独立验收并发输出及取消后的再次生成。 */"""
    if row["case"].startswith("worker_"):
        return
    replies = [row["baseline"]]
    for pair in row["pairs"]:
        stopped, other = pair["cancelled"], pair["other"]
        require(stopped["uuid"] == pair["cancel_key"] and other["uuid"] == pair["peer_key"],
                "crossed request identities")
        require(stopped["admitted"] and stopped["cancelled"] and stopped["reusable"] and
                0 < len(pair["cancelled_events"]) < 96 and
                pair["cancelled_events"] == [step["token_id"] for step in stopped["steps"]],
                "incomplete cancellation evidence")
        require(pair["peer_events"] == (other["token_ids"] if pair["streaming"] else []), "crossed stream")
        replies.extend([stopped, other])
    replies.append(row["reuse"])
    keys = [item["uuid"] for item in replies]
    require(row["reaped"] and len(set(keys)) == len(replies) and {n for n, _ in row["batches"]} == {3, 5} and
            sorted(keys) == sorted(key for key, _, _ in row["queued"]) and set(keys) == set(row["progress"]),
            "missing batch, submission, progress or process cleanup")

    # 使用进程执行器实际采样行，逐请求打开 Top5 诊断会将混排拆成单请求。
    import numpy as np
    samples = {}
    for path in directory.glob("sample_*.bin"):
        _, context, generation, step = path.stem.split("_")
        with path.open("rb") as src:
            key, token = SAMPLE.unpack(src.read(SAMPLE.size))
        slot = key.hex(), int(step)
        require(int(context) > 0 and generation == "1" and slot not in samples and slot[0] in keys and
                path.stat().st_size == SAMPLE.size + row["vocab"] * 4, "invalid sample identity or shape")
        samples[slot] = token, path

    def record(result):
        steps = []
        for i, expected in enumerate(result["token_ids"], 1):
            token, path = samples[result["uuid"], i]
            require(token == expected, "crossed GPU sample")
            scores = np.fromfile(path, dtype=np.float32, offset=SAMPLE.size)
            steps.append(dict(token_id=token, logits=scores.tolist()))
        return dict(result, steps=steps, text=decode(result["token_ids"]))

    baseline = record(row["baseline"])
    comparisons = row["comparisons"] = []
    for result in [p["other"] for p in row["pairs"]] + [row["reuse"]]:
        comparisons.append(compare_generation_all(record(result), baseline))
    require(all(item["status"] == "PASS" for item in comparisons), "generation mismatch")


if __name__ == "__main__":
    raise SystemExit(run_suite("跨模型常驻组批与交错应答", (), tuple(HOST), tuple(WORLDS), None, verify,
                               probe=probe, device_worlds=WORLDS))

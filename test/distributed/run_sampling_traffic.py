#!/usr/bin/env python3
"""普通 TP 单行生成的采样通信取证。统计协议字节和集合通信逻辑载荷，不估算链路流量。"""
import argparse
import json
import os
from pathlib import Path
import re
import shlex
import sys

from generation_alignment import _native_top5
from run_process_tp import capture, save_report
from weaveinfer.qwen3_process_chat import qwen35_backend
from weaveinfer.qwen3_process_session import Qwen3ProcessSession

MARK = "WEAVEINFER_SAMPLING_TRAFFIC"
FIELDS = ("generation step rank world vocab begin columns width samples broadcast token ahead scores header body "
          "random ready safe").split()
OUTPUT = 8
MODES = ("greedy", "random", "top5")


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def audit(log, uid, tokens, world, vocab, mode, row, *, independent=False):
    """/**
     * 只核对一次独占会话中的单请求常规生成，不把模型加载、初始化和释放计入生成回执。
     * @param log 全部 Worker 的标准错误，各 Rank 之间允许乱序。
     * @param uid 已经由公开入口校验的请求 UUID，初始代次为 1。
     * @param tokens 已交付的完整 Token 序列，每张卡都必须严格相同。
     * @param world 普通 TP 组大小，单卡用作无集合通信的对照。
     * @param vocab 模型全局有效词表宽度。
     * @param mode 固定随机、贪心或带候选的贪心。协调器提取 Top5 前要先取得完整分数。
     * @param row 当前用例原始证据和汇总计数，单位为字节或调用次数。
     * @param independent 仅逐步核对模式为真，禁止把核对通信计作 Token 广播。
     */"""
    require(len(tokens) == OUTPUT and all(type(t) is int and 0 <= t < vocab for t in tokens), "invalid output")
    top5 = mode == "top5"
    records = row["records"] = []
    progress = [0] * world
    ahead = {}
    base, extra = divmod(vocab, world)
    width = base + bool(extra) if world > 1 else 0
    row.update(sampling_calls=0, token_bytes=0, score_bytes=0, control_bytes=0, reply_bytes=0,
               gather_peer_bytes=0, broadcast_peer_bytes=0)
    for line in log.splitlines():
        if MARK not in line:
            continue
        parts = line.split()
        require(len(parts) == len(FIELDS) + 2 and parts[0] == MARK and
                all(re.fullmatch("0|[1-9][0-9]{0,19}", x) for x in parts[2:]), "malformed record")
        entry = dict(zip(FIELDS, map(int, parts[2:]), strict=True))
        records.append(dict(uuid=parts[1], **entry))
        require(parts[1] == uid and entry["generation"] == 1, "request identity")
        rank, step = entry["rank"], entry["step"]
        require(entry["world"] == world and rank < world, "rank identity")
        require(step == progress[rank] + 1 and step <= OUTPUT, "step order")
        progress[rank] = step
        require(entry["vocab"] == vocab and entry["begin"] == rank * base + min(rank, extra) and
                entry["columns"] == base + (rank < extra) and entry["width"] == width, "gather layout")
        sampler = independent or rank == 0
        require(entry["samples"] == int(sampler) and entry["broadcast"] == int(world > 1 and not independent),
                "sampling role")
        require(entry["random"] == int(mode == "random" and sampler), "random stream")
        require(entry["token"] == tokens[step - 1], "rank token mismatch")
        tail = entry["ahead"]
        require(tail in (0, 1) and ahead.setdefault(step, tail) == tail and
                (not tail or (not top5 and step > 1 and not ahead[step - 1])), "frame type")
        count = vocab if top5 and rank == 0 else 0
        require(entry["scores"] == count, "returned scores")
        # 普通进度 68 B。根卡另有 ID 和分数个数，提前帧多 16 B，页容量可选 8 或 12 B。
        fixed = 68 + 8 * (rank == 0) + 16 * tail
        require(entry["safe"] <= entry["ready"] <= 1, "page fields")
        pages = 8 * entry["ready"] + 4 * entry["safe"]
        require(entry["header"] == 32 and entry["body"] == fixed + pages + count * 4, "frame bytes")
        reply = entry["header"] + entry["body"]
        result = 4 * (rank == 0)
        row["sampling_calls"] += entry["samples"]
        row["token_bytes"] += result
        row["score_bytes"] += 4 * count
        row["control_bytes"] += reply - result - 4 * count
        row["reply_bytes"] += reply
        # 每个接收者只计来自其他卡的部分，广播源的本地槽不重复统计。
        row["gather_peer_bytes"] += 4 * width * (world - 1)
        row["broadcast_peer_bytes"] += 4 * (rank != 0 and not independent)
    require(progress == [OUTPUT] * world, "missing rank or step")


def request(mode):
    """/** 三种模式共用提示和停止条件。固定随机流，诊断组只对贪心输出提取 Top5。 */"""
    data = dict(token_ids=list(range(3, 19)), temperature=0, top_k=0, top_p=1,
                max_new_tokens=OUTPUT, seed=7, eos_token_ids=[])
    if mode == "random":
        data.update(temperature=0.75, top_k=5, top_p=0.9)
    if mode == "top5":
        data.update(trace_top5=True)
    return data


def sampling_session(args, world, path, *, independent=False, reference_dir=None, timing=False, trial=None):
    """/** 诊断及计时使用同一配置和正式常驻入口。计时仅核对启动角色，禁用逐步取证和故障注入。 */"""
    devices = list(range(world))
    expected = qwen35_backend(devices)
    build, model = args.build.resolve(), args.model.resolve()
    config = json.loads((model / "config.json").read_text())
    vocab = config.get("text_config", config)["vocab_size"]
    env = {k: v for k, v in os.environ.items() if not k.startswith("WEAVEINFER_") or
           not (k.startswith(("WEAVEINFER_TEST_", "WEAVEINFER_BENCH_")) or "TRACE" in k or
                k in (MARK, "WEAVEINFER_WORKER_HICACHE", "WEAVEINFER_WORKER_WEIGHT_OFFLOAD",
                      "WEAVEINFER_CONTINUATION_TIMELINE", "WEAVEINFER_SAMPLING_PROFILE",
                      "WEAVEINFER_QWEN35_VERIFY_SCORES_DIR"))}
    if trial:
        require(trial in ("cpu", "independent") and (trial == "cpu" or timing) and
                not independent and not reference_dir and world in (2, 4), "invalid sampling trial")
        env["WEAVEINFER_BENCH_TP_SAMPLING"] = trial
    if reference_dir is not None:
        env["WEAVEINFER_EXECUTOR_SAMPLE_TRACE_DIR"] = str(reference_dir.resolve())
    if timing:
        require(not independent and reference_dir is None, "timing with verification")
        env["WEAVEINFER_SAMPLING_PROFILE"] = "1"
    else:
        env[MARK] = "1"
    if independent:
        env["WEAVEINFER_TEST_VERIFY_TP_SAMPLING"] = "1"
    session = Qwen3ProcessSession(build / "weaveinfer_tp_generate", build / "weaveinfer_tp_worker",
                                  model, ",".join(map(str, devices)), path, environment=env, online=True,
                                  request_log=False, max_batch=2, max_batched_tokens=128,
                                  chunked_prefill_size=128, cuda_graph=False, prefix_cache=False, mtp=0)
    return session, expected, vocab


def check_ready(ready, expected, world, meta, independent=False, trial=None):
    """/** 关联每个会话的设备顺序和运行时信息，不允许切换模型、执行方式或采样模式。 */"""
    require(ready["backend"] == expected and ready["execution"] == "eager" and
            ready.get("continuous_batching") == 1 and not ready.get("mtp") and
            "prefix_cache" not in ready and len(ready["workers"]) == world, "unexpected backend")
    require(ready.get("sampling_benchmark") == trial, "unexpected sampling benchmark")
    require(ready.get("sampling_audit") == ("independent_checked" if independent else None),
            "unconfirmed sampling mode")
    for rank, worker in enumerate(ready["workers"]):
        require(worker["rank"] == worker["device"] == rank, "unexpected rank")
        for name, value in (("gpu", worker["gpu"]), ("cuda", worker["cuda_runtime_version"])):
            require(value and meta[name].setdefault(str(rank), value) == value, "hardware mismatch")


def check_output(result, streamed, ready, expected, mode, vocab):
    """/** 对照流式交付、最终输出、逐步候选、原始输入、执行模式和参与卡。 */"""
    require(result["status"] == "PASS" and result["finish_reason"] == "length" and
            result["admitted"] is True and result["request"] == request(mode) and result["backend"] == expected and
            result["execution"] == "eager" and result["workers"] == ready["workers"] and
            result["trace_logits"] is False and streamed == result["token_ids"], "invalid stream or execution")
    for step, token in zip(result["steps"], streamed, strict=True):
        require(step["token_id"] == token and ("top5" in step) == (mode == "top5"), "wrong step")
        if mode == "top5":
            _native_top5(step, token, vocab)


def execute(args, world, mode, row, meta, *, independent=False, reference_dir=None, trial=None):
    """/** 仅显式取证会话开启日志，沿用正式稠密模型加载、采样、回传与流式输出。 */"""
    path = args.output / row["case"]
    session, expected, vocab = sampling_session(args, world, path, independent=independent,
                                                reference_dir=reference_dir, trial=trial)
    streamed = row["streamed"] = []
    row.update(model=str(args.model.resolve()), vocab=vocab, backend=expected, prompt_length=16, output_tokens=OUTPUT)
    with session:
        ready = row["ready"] = session.ready
        check_ready(ready, expected, world, meta, independent, trial)
        result = row["output"] = session.generate(request(mode), on_token=streamed.append)
    require(session.process_group_reaped, "worker leak")
    check_output(result, streamed, ready, expected, mode, vocab)
    log = (path / "native.stderr.log").read_text()
    audit(log, result["uuid"], streamed, world, vocab, mode, row, independent=independent)
    if not independent:
        require("WEAVEINFER_SAMPLE_AGREEMENT" not in log, "unexpected verification in deployment mode")
    return log


FAULTS = {
    "short": "malformed", "non_integer": "malformed", "old_uuid": "request identity",
    "old_generation": "request identity", "world": "rank identity", "rank": "rank identity",
    "order": "step order", "duplicate": "step order", "missing": "missing rank",
    "vocab": "gather layout", "begin": "gather layout", "columns": "gather layout",
    "width": "gather layout", "root": "sampling role", "receiver": "sampling role",
    "no_broadcast": "sampling role", "token": "rank token", "tail": "frame type",
    "initial": "frame type", "peer_scores": "returned scores", "root_scores": "returned scores",
    "random": "random stream", "pages": "page fields", "header": "frame bytes", "body": "frame bytes", "output": "invalid output",
}


def fixture(world, mode, fault, row):
    """/** 非均分词表、逆序收件、普通和提前帧，单项注入须命中预期拒绝原因。 */"""
    vocab, uid, top5 = 1001, "a" * 32, mode == "top5"
    tokens = list(range(OUTPUT))
    records = []
    for step, token in enumerate(tokens, 1):
        for rank in reversed(range(world)):
            tail = int(not top5 and step % 2 == 0)
            scores = vocab if top5 and rank == 0 else 0
            records.append([MARK, uid, 1, step, rank, world, vocab, rank * (vocab // world) + int(rank > 0),
                            vocab // world + int(world > 1 and not rank), (vocab // world + 1) if world > 1 else 0,
                            int(not rank), int(world > 1), token, tail, scores, 32,
                            (76 if not rank else 68) + 4 * scores + 16 * tail + 12, int(mode == "random" and not rank), 1, 1])
    first, root = records[0], records[world - 1]
    changes = {"non_integer": (first, 4, "-1"), "old_uuid": (root, 1, "b" * 32), "old_generation": (root, 2, 2),
               "world": (first, 5, 1), "rank": (root, 4, world), "order": (first, 3, 2),
               "vocab": (first, 6, vocab + 1), "begin": (first, 7, 0), "columns": (first, 8, 1),
               "width": (first, 9, vocab // world), "root": (root, 10, 0), "receiver": (first, 10, 1),
               "no_broadcast": (root, 11, 0), "token": (first, 12, 2), "tail": (records[world + 1], 13, 0),
               "initial": (first, 13, 1), "peer_scores": (first, 14, vocab), "root_scores": (root, 14, 5),
               "random": (first, 17, 1), "pages": (first, 18, 0), "header": (root, 15, 24), "body": (root, 16, 76)}
    if fault in changes:
        line, index, value = changes[fault]
        line[index] = value
    elif fault == "missing":
        records.pop()
    elif fault == "duplicate":
        records.append(first)
    elif fault == "short":
        first.pop()
    elif fault == "output":
        tokens[-1] = True
    log = "\n".join(" ".join(map(str, line)) for line in records)
    try:
        audit(log, uid, tokens, world, vocab, mode, row)
    except ValueError as error:
        if not fault or FAULTS[fault] not in str(error):
            raise
        row["detected"] = str(error)
        return
    require(not fault, "accepted invalid evidence")
    protocol = (116 + 112 * (world - 1)) * OUTPUT + (0 if top5 else 16 * world * (OUTPUT // 2))
    require(row["token_bytes"] == OUTPUT * 4 and row["sampling_calls"] == OUTPUT and
            row["score_bytes"] == (OUTPUT * 4004 if top5 else 0) and row["control_bytes"] == protocol and
            row["reply_bytes"] == protocol + 4 * OUTPUT + row["score_bytes"] and
            row["gather_peer_bytes"] == (vocab // world + 1) * world * (world - 1) * 4 * OUTPUT and
            row["broadcast_peer_bytes"] == (world - 1) * OUTPUT * 4, "unexpected byte accounting")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fixtures-only", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--build", type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--architecture")
    parser.add_argument("--world", type=int, choices=(1, 2, 4), action="append")
    args = parser.parse_args()
    worlds = args.world or [1, 2, 4]
    if len(set(worlds)) != len(worlds):
        parser.error("duplicate TP size")
    if not args.fixtures_only and not all((args.build, args.model, args.architecture)):
        parser.error("device evidence requires --model, --build and --architecture")
    cases = [(w, mode, "") for w in worlds for mode in MODES]
    if args.fixtures_only:
        cases.extend((4, "top5" if f == "root_scores" else "greedy", f) for f in FAULTS)
    meta = dict(report_title="普通 TP 采样通信核对", expected_case_count=len(cases), gpu={}, cuda={},
                git=capture(["git", "rev-parse", "HEAD"]), command=shlex.join([sys.executable, *sys.argv]),
                architecture=args.architecture or "无", warmup=0, iterations=1, repeats=1, seed=7,
                report_description="单请求单行采样。集合通信按其他 Rank 收到的逻辑载荷统计，不代表硬件链路流量。")
    if args.fixtures_only:
        meta.update(gpu="无", cuda="无", report_description="模拟通信和回执，仅验证判读。")
    rows = []
    for world, mode, fault in cases:
        name = "fault_" + fault if fault else f"tp{world}_{mode}_prompt16_output{OUTPUT}_eager_cache_off"
        row = dict(case=name, status="FAIL", backend="fixture" if args.fixtures_only else "pending")
        try:
            if args.fixtures_only:
                fixture(world, mode, fault, row)
            else:
                execute(args, world, mode, row, meta)
            row["status"] = "PASS"
        except Exception as error:
            row["reason"] = f"{type(error).__name__}: {error}"
        rows.append(row)
        (args.output / (name + ".json")).write_text(json.dumps(row, ensure_ascii=False, indent=2))
        status = save_report(args.output, rows, meta)
    return int(status != "PASS")


if __name__ == "__main__":
    raise SystemExit(main())

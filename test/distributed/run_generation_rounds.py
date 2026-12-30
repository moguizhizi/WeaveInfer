#!/usr/bin/env python3
"""Qwen3.5 稠密 TP1 连续批处理。分别检查客户端协商、原生调度器和设备生成，模拟结果不用于设备验收。"""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
import json
import os
from pathlib import Path
from unittest.mock import patch

from run_http_admission import require
from run_process_tp import run_case
from run_qwen35_batch import run_suite
from weaveinfer.qwen3_process_chat import QWEN35_BACKEND, check_qwen35_process, qwen35_backend, schedule_arguments
from weaveinfer.qwen3_process_session import Qwen3ProcessSession

SESSIONS = ("mux_round_auto", "mux_round_pair", "mux_round_one", "mux_round_no_mux", "mux_round_no_kv",
            "mux_round_changed")
ARGUMENTS = ("slot_16", "slot_17", "slot_floor", "slot_zero", "slot_legacy")
STARTUP = ("slot_first", "slot_only", "slot_warmup", "slot_fixed_tokens", "slot_fixed_batch", "slot_out_of_order",
           "slot_illegal_drop", "slot_wrong_chunk", "slot_bad_flag", "slot_wrong_start", "slot_missing_attempts")
HOST = ("round_join", "round_mix", "round_chunk", "round_rotation", "round_cancel", "round_sample_cancel",
        "round_eos", "round_trace", "round_observer", "round_overflow", "round_growth", "round_recompute",
        "round_requeue_cancel", "round_bad_pages", "round_bad_position", "round_bad_count", "round_end_failure",
        "round_slot_retry", "round_warmup_retry", "round_fixed", "round_slot_identity")


def session_case(directory, name, row):
    """/** 模拟协调器在两个请求到达后交错应答，核对正式入口参数、绑定身份、最终输出及关闭时的能力。 */"""
    cfg = dict(model_type="qwen3_5", text_config=dict(model_type="qwen3_5_text", vocab_size=16))
    (directory / "config.json").write_text(json.dumps(cfg))
    binary = Path(__file__).with_name("qwen35_entry_fixture.py").resolve()
    slots = {"mux_round_auto": -1, "mux_round_one": 1, "mux_round_changed": -1}.get(name, 2)
    session = Qwen3ProcessSession(binary, binary, directory, "0", directory / "logs", timeout=8,
                                  environment=dict(os.environ, CUDA_VISIBLE_DEVICES="0"),
                                  online=True, max_batch=slots, max_batched_tokens=7)
    expected = {"mux_round_no_mux": "requires multiplex", "mux_round_no_kv": "requires multiplex",
                "mux_round_changed": "batching changed"}.get(name)
    try:
        with session, ThreadPoolExecutor(max_workers=2) as pool:
            row["ready"] = session.ready
            require(session.ready["startup_attempts"][-1]["max_batch"] == (7 if slots < 0 else slots),
                    "wrong active slot count")
            jobs = [pool.submit(session.generate, dict(token_ids=[token], max_new_tokens=1)) for token in (1, 5)]
            row["outputs"] = [j.result(timeout=10)["token_ids"] for j in jobs]
            require(row["outputs"] == [[2], [6]], "response not matched to original input")
    except RuntimeError as error:
        if not expected or expected not in str(error):
            raise
        row["rejected"] = str(error)
    else:
        require(expected is None, "missing capability failure")
    require(session.process_group_reaped, "fixture process not reaped")


def fixture(directory, name, row):
    """/** 校验公开参数、常驻会话和启动记录。拒绝错误组合同样要保留对应证据。 */"""
    if name in SESSIONS:
        return session_case(directory, name, row)
    if name in ARGUMENTS:
        slots, tokens = {"slot_16": (16, 16), "slot_17": (17, 18), "slot_floor": (5, 4),
                         "slot_zero": (0, 8), "slot_legacy": (2, 8)}[name]
        try:
            flags = schedule_arguments("legacy" if name == "slot_legacy" else QWEN35_BACKEND,
                                       slots, tokens, session=True)
        except ValueError as error:
            reason = {"slot_17": "capacity", "slot_floor": "cover", "slot_zero": "positive int32",
                      "slot_legacy": "Qwen3.5 process backend"}.get(name)
            if not reason or reason not in str(error):
                raise
            row["rejected"] = str(error)
            return
        require(name == "slot_16" and flags == ["--max-batch", "16", "--max-batched-tokens", "16"], "bad flags")
        row["flags"] = flags
        return

    pid = os.getpid() + 1
    fixed = name == "slot_fixed_batch"
    first = dict(max_batch=4, max_batched_tokens=10, prefill_limit=10, status="slot_capacity",
                 reason="insufficient state", worker_pid=pid + 2)
    last = dict(max_batch=2, max_batched_tokens=10, prefill_limit=10, status="ready", worker_pid=pid + 1)
    attempts = [first, last]
    if name == "slot_first":
        last["max_batch"] = 4
        attempts = [last]
    if name == "slot_warmup":
        first["status"] = "capacity"
        last.update(max_batch=4, max_batched_tokens=5, prefill_limit=5)
    if name == "slot_out_of_order":
        first["status"] = "capacity"
    if name == "slot_illegal_drop":
        last["max_batch"] = 1
    if name == "slot_wrong_chunk":
        last["prefill_limit"] = 9
    if name == "slot_wrong_start":
        first["max_batch"] = 3
    report = dict(backend=QWEN35_BACKEND, model_type="qwen3_5", execution="eager", coordinator_pid=pid,
                  workers=[dict(rank=0, device=0, pid=pid + 1)], chunked_prefill_size=2048,
                  continuous_batching=True if name == "slot_bad_flag" else 1, startup_attempts=attempts,
                  startup_candidate=dict(mode="online", device_total_bytes=str(24 << 30),
                                         max_batch=4, max_batched_tokens=10))
    if name == "slot_missing_attempts":
        report.pop("startup_attempts")
    row["report"] = report
    valid = name in ("slot_first", "slot_only", "slot_warmup", "slot_fixed_tokens")
    try:
        check_qwen35_process(report, [0], pid, live=False, online=True, max_batch=4 if fixed else -1,
                             max_batched_tokens=10 if name == "slot_fixed_tokens" else -1)
    except RuntimeError as error:
        if valid or "startup" not in str(error):
            raise
        row["rejected"] = str(error)
        return
    require(valid, "accepted invalid admission limits")


@contextmanager
def submit_together(session, width, first):
    """/** 合成 MoE 短请求组使用一次写入，保留原始帧和提交顺序。真实组批仍由调度器决定。
     * @param session 独立常驻会话。每个请求先正常登记，写入只合并该组完整的生成帧。
     * @param width 请求数。会话提交锁保护帧顺序，收集时不能持锁等待其他发送者。
     * @param first 首帧已登记的通知，允许同组其他客户端提交。
     */"""
    frames = []
    send = session._responses._send

    def collect(frame):
        require(len(frames) < width and json.loads(frame[4:])["op"] == "generate", "unexpected frame")
        frames.append(frame)
        first.set()
        if len(frames) == width:
            send(b"".join(frames))

    with patch.object(session._responses, "_send", collect):
        yield
    require(len(frames) == width, "incomplete submission")


def collect_device(args, directory, row, *, sampling=None, world=1, stop_first=False, mtp=0, budget=17,
                   trace_scores=False, verification_batch=0, pressure_rank=None, qwen3_batch=False,
                   qwen2_moe_batch=False, moe_fixture=False):
    """/**
     * 使用同一常驻实例先独立生成，再并发提交相同输入。保留原始采样行及实际批次证据。
     * @param args 已有程序、模型目录和架构参数。
     * @param directory 本用例独占的证据目录。
     * @param row 写入各阶段输入、输出、提交身份和设备能力。
     * @param sampling 可选的逐请求采样参数。仅采样专项指定，独立生成与混排使用同一组输入。
     * @param world 本次会话绑定的设备数量，独立生成和并发生成始终使用同一组卡。
     * @param stop_first 是否校准 A 的首步 EOS，其他请求继续执行。
     * @param mtp 同一会话独立与并发请求共用的预测数量上限，零关闭。
     * @param budget 每轮 Token 的显式上限，预测专项用紧预算制造竞争。
     * @param trace_scores 仅投影检查启用，首个三请求验证批次另存每卡原始分数。
     * @param pressure_rank 仅 TP2、TP4 普通续算诊断使用的单个受压连接。默认所有连接正常读取。
     * @param qwen3_batch 显式验证稠密 Qwen3 公共批次入口，其他套件仍核对原执行器。
     * @param qwen2_moe_batch 显式核对普通 TP 专家执行器及独立的后端身份。
     * @param moe_fixture 采用用例内生成的单卡 MoE 小模型，直接以 Token ID 表示文本，仍使用真实进程及采样。
     * @param verification_batch 非零时启用验证图，用同一常驻会话分别并发提交长、短两组请求。
     * @return 本次模型的有效词表和本地分词器。
     */"""
    from threading import Barrier, Event

    model = (directory / "model" if moe_fixture else args.model).resolve()
    build = args.build.resolve()
    cfg = json.loads((model / "config.json").read_text())
    vocab = cfg.get("text_config", cfg)["vocab_size"]
    if moe_fixture:
        from types import SimpleNamespace
        require(world == 1 and verification_batch and vocab == 16, "invalid MoE verification fixture")
        tokenizer = SimpleNamespace(decode=lambda ids: " ".join(map(str, ids)))
    else:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(str(model), trust_remote_code=False, local_files_only=True)
    lengths = [3, 132] if row["case"] == "round_mixed_gpu" else [3, 5, 7]
    if mtp:
        lengths = [1, 1, 1]  # 使三个首块在最紧的预算内也能同时进入运行集合。
    stop_first = stop_first or row["case"] == "ahead_eos_gpu"
    if stop_first:
        # A 至少经过三块 Prefill，使 B、C 有时间加入同一运行集合。
        lengths = [35, 5, 7]
    requests = [dict(token_ids=[3 + i + j % 23 for j in range(n)], max_new_tokens=6, temperature=0,
                     top_k=0, top_p=1, eos_token_ids=[]) for i, n in enumerate(lengths)]
    if mtp:
        # 同时运行三个长短不一的请求，待短请求退出后复查长请求是否能恢复多位置验证。
        for request, length in zip(requests, (9, 15, 22), strict=True):
            request["max_new_tokens"] = length
    if verification_batch:
        require(mtp == 4 and verification_batch in (2, 3, 4), "verification test shape")
        # 先留足四个候选的位置，第二组反转提示顺序并将验证长度收窄到三。
        group = [dict(requests[0], token_ids=[i + 3]) for i in range(verification_batch)]
        requests = [dict(item, max_new_tokens=15) for item in group]
        requests.extend(dict(item, max_new_tokens=4) for item in reversed(group))
        # 先让短输出组的首行独占四轮 Prefill 预算，其他行可在此期间到达。
        # 第五轮每行恰剩一个输入位置，随后可共同验证两个候选，无需等待线程同时到达。
        leader = requests[verification_batch]
        leader["token_ids"] = leader["token_ids"] * (4 * budget + 1)
    if sampling is not None:
        for request, params in zip(requests, sampling, strict=True):
            request.update(params)
    if stop_first:
        for peer in requests[1:]:
            peer["max_new_tokens"] = 12
    env = dict(os.environ, WEAVEINFER_GENERATION_PROGRESS_TRACE="1",
               WEAVEINFER_EXECUTOR_SAMPLE_TRACE_DIR=str(directory))
    env.pop("WEAVEINFER_QWEN35_VERIFY_SCORES_DIR", None)
    if mtp:
        env["WEAVEINFER_QWEN35_MTP_TRACE"] = "1"
        if trace_scores:
            env["WEAVEINFER_QWEN35_VERIFY_SCORES_DIR"] = str(directory)
    # 压力用例单独创建会话，正常对照禁止继承外部的套接字故障注入。
    env.pop("WEAVEINFER_TEST_REPLY_PRESSURE", None)
    env.pop("WEAVEINFER_TEST_REPLY_RANK", None)
    env.pop("WEAVEINFER_TEST_LATE_REPLY_UUID", None)
    if pressure_rank is not None:
        require(world in (2, 4) and type(pressure_rank) is int and 0 <= pressure_rank < world and
                not (mtp or verification_batch or stop_first), "invalid pressure run")
        env.update(WEAVEINFER_TEST_REPLY_PRESSURE="1", WEAVEINFER_TEST_REPLY_RANK=str(pressure_rank))
        row["injection"] = f"WEAVEINFER_TEST_REPLY_PRESSURE=1 WEAVEINFER_TEST_REPLY_RANK={pressure_rank}"
    elif row["case"] == "ahead_pressure_gpu":
        env["WEAVEINFER_TEST_REPLY_PRESSURE"] = "1"
        row["injection"] = "WEAVEINFER_TEST_REPLY_PRESSURE=1"
    devices = list(range(world))
    concurrency = verification_batch or len(requests)
    # 仅传递测试命令显式指定的容量。省略时保持正式入口的默认预留与自动协商。
    capacity = {}
    if getattr(args, "gpu_memory_utilization", None) is not None:
        capacity["utilization"] = args.gpu_memory_utilization
    if getattr(args, "max_context_length", None) is not None:
        capacity["max_context_length"] = args.max_context_length
    session = Qwen3ProcessSession(build / "weaveinfer_tp_generate", build / "weaveinfer_tp_worker", model,
                                  ",".join(map(str, devices)), directory / "session", environment=env,
                                  online=True, max_batch=concurrency, cuda_graph=bool(verification_batch),
                                  max_batched_tokens=budget, chunked_prefill_size=budget if verification_batch else 16,
                                  timeout=60 if moe_fixture else 1800,
                                  mtp=mtp,
                                  qwen3_batch=qwen3_batch, qwen2_moe_batch=qwen2_moe_batch, **capacity)
    gate = Barrier(concurrency, timeout=15)

    started = Event()

    def run(i, concurrent):
        if concurrent:
            gate.wait()
            if verification_batch and i > verification_batch:
                require(started.wait(15), "missing first submission or Prefill load event")
        tokens = []
        result = session.generate(requests[i], on_token=tokens.append)
        require(result["token_ids"] == tokens and result["request"] == requests[i], "mismatched stream")
        return result

    with session, ThreadPoolExecutor(max_workers=concurrency) as pool:
        row["ready"] = session.ready
        expected = ("qwen35_moe_process_tp1_decode_graph" if moe_fixture else
                    f"qwen2_moe_batch_process_tp{world}_eager" if qwen2_moe_batch else
                    f"qwen3_batch_process_tp{world}_eager" if qwen3_batch else
                    qwen35_backend(devices, cuda_graph=bool(verification_batch)))
        require(session.ready.get("continuous_batching") == 1 and session.ready["backend"] == expected,
                "batching unavailable")
        if stop_first:
            calibration = row["calibration"] = session.generate(dict(requests[0], max_new_tokens=1))
            require(len(calibration["token_ids"]) == 1, "missing EOS calibration")
            requests[0]["eos_token_ids"] = list(calibration["token_ids"])
        row["solo"] = [run(i, False) for i in range(len(requests))]
        row["batch"] = []
        for start in range(0, len(requests), concurrency):
            if verification_batch and start and not moe_fixture:
                # 通过正式负载事件确认先行请求已计算，后续批次仍由调度器独立选择。
                session.load_observer = lambda state: started.set()
            together = moe_fixture and verification_batch and start
            with submit_together(session, concurrency, started) if together else nullcontext():
                jobs = [pool.submit(run, i, True) for i in range(start, start + concurrency)]
                row["batch"].extend(job.result() for job in jobs)
    require(session.process_group_reaped, "native workers not reaped")
    return vocab, tokenizer


def audit_device(directory, vocab, tokenizer, row):
    """/**
     * 校验实际批次规格、请求与采样行的一一对应，并逐请求执行生成三级比对。
     * @param directory 保留本次运行的 FP32 采样行与原生标准错误。
     * @param vocab 模型配置声明的全局词表长度。
     * @param tokenizer 本地分词器，只解码已生成的 Token。
     * @param row 用例结果，保留每个请求独立的判定等级及差异。
     */"""
    from run_generation_budget import audit_budget, audit_continuations, check_frames

    log = (directory / "session" / "native.stderr.log").read_text()
    loaded = row["ready"]["startup_attempts"][-1]
    slots = loaded["max_batch"]
    row["continuations"] = audit_continuations(log)
    row["budgets"] = audit_budget(log, (slots, loaded["max_batched_tokens"],
                                         row["ready"]["kv_capacity"]["max_available_pages"], slots))
    frames = row["frames"] = [list(map(int, line.split()[1:])) for line in log.splitlines()
                              if line.startswith("WEAVEINFER_GENERATION_BATCH ")]
    check_frames(row["budgets"], frames, loaded["max_batched_tokens"])
    require(all(2 <= n <= len(row["batch"]) and 0 <= p <= n and n <= size <= 17 for n, p, size in frames),
            "invalid native batch evidence")
    if row["case"] == "round_mixed_gpu":
        require(any(0 < p < n for n, p, _ in frames), "no mixed frame")
    else:
        require(any(n == 3 and p == 0 for n, p, _ in frames), "no three-request Decode")
    audit_samples(directory, vocab, tokenizer, row)


def audit_samples(directory, vocab, tokenizer, row, *, stop_first=False, late=None):
    """/**
     * 按请求 UUID 和生成步逐行比对正式采样记录，拒绝跨请求错配和多余采样。
     * @param directory 本次运行的独立证据目录。
     * @param vocab 实际有效词表长度。
     * @param tokenizer 本地解码器。
     * @param row 保存原始请求、输出和各请求独立的接受等级。
     * @param stop_first 首步停止专项仅允许第一个请求命中 EOS，单独检查校准记录。
     * @param late 迟到专项单列停止请求的两行设备记录，不把已丢弃的第二步算入成功输出。
     */"""
    import numpy as np
    from generation_alignment import compare_generation_all, validate_output
    from qwen35_batch import SAMPLE

    samples = {}
    for path in directory.glob("sample_*.bin"):
        _, context, generation, index = path.stem.split("_")
        require(int(context) > 0 and generation == "1" and path.stat().st_size == SAMPLE.size + vocab * 4,
                f"invalid sample shape or generation: {path}")
        with path.open("rb") as stream:
            uuid, token = SAMPLE.unpack(stream.read(SAMPLE.size))
        key = (uuid.hex(), int(index))
        require(key not in samples, "duplicate sample")
        samples[key] = (token, path)

    if late is not None:
        observed = row["target_samples"] = []
        for step in (1, 2):
            key = (late["uuid"], step)
            require(key in samples, "missing late sample")
            token, path = samples.pop(key)
            scores = np.fromfile(path, dtype=np.float32, offset=SAMPLE.size)
            require(np.isfinite(scores).all() and token == int(scores.argmax()), "invalid late sample")
            observed.append(token)
        require(observed[:1] == row["target_stream"], "misdirected first output")

    def record(output):
        steps = []
        for i, value in enumerate(output["token_ids"], 1):
            token, path = samples.pop((output["uuid"], i))
            require(token == value, f"misdirected output: {path}")
            scores = np.fromfile(path, dtype=np.float32, offset=SAMPLE.size)
            steps.append(dict(token_id=token, logits=scores.tolist()))
        return dict(output, steps=steps, text=tokenizer.decode(output["token_ids"]))

    if stop_first:
        calibration = row["calibration"]
        validate_output(record(calibration), 5)
        request = row["batch"][0]["request"]
        require(calibration["request"] == dict(request, max_new_tokens=1, eos_token_ids=[]) and
                calibration["token_ids"] == request["eos_token_ids"], "wrong EOS calibration")
    row["comparisons"] = [compare_generation_all(record(batch), record(solo), first_eos=stop_first and i == 0)
                          for i, (batch, solo) in enumerate(zip(row["batch"], row["solo"], strict=True))]
    require(not samples and all(r["status"] == "PASS" for r in row["comparisons"]), "generation mismatch or extra rows")


def probe(args, directory, row, *, peer=False):
    """/** 通过正式 C++ 控制流检查逐轮计划和回执。仅使用独立构建目录中已有的检查器。 */"""
    if args.model:
        return collect_device(args, directory, row)
    name = row["case"]
    command = [str(args.build.resolve() / "weaveinfer_tp_check"), "--control-only", "--case", name]
    result = run_case(name, command, directory, 20)
    row["result"] = result
    require(result.get("status") == "PASS" and result.get("case") == name and result.get("reaped") is True and
            result.get("backend") == "process/control-only" and result.get("round_verified") is True,
            f"missing scheduling evidence: {result}")


if __name__ == "__main__":
    raise SystemExit(run_suite("单卡生成运行集合与逐轮批次", SESSIONS + ARGUMENTS + STARTUP, HOST,
                               ("round_mixed_gpu", "round_decode_gpu"), fixture, audit_device, probe=probe))

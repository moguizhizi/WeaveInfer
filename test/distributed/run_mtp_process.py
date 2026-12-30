#!/usr/bin/env python3
"""Qwen3.5 稠密单卡预测与同配置普通 Decode 的进程入口对照。"""

import json
import os
import shlex
import shutil

from generation_alignment import compare_generation_all
from run_process_tp import case_process, wait_case
from run_qwen35_batch import cache_layout, run_suite
from run_qwen35_graph import build_fixture, inspect_run, require
from weaveinfer.qwen3_process_chat import check_mtp_report

DEVICE = {"one": (1, 8, 1, 0), "two": (37, 12, 2, 0), "page": (127, 10, 4, 0),
          "boundary": (128, 9, 5, 0), "chunk": (257, 12, 7, 0), "prefix": (127, 12, 4, 1),
          "no_budget": (128, 2, 3, 0), "no_decode": (201, 1, 3, 0),
          "row_short": (31, 8, 1, 0), "row_cross": (127, 12, 5, 0)}
FIXTURES = {"accept": "", "reject": "", "middle": "", "successive": "", "limit": "", "off": "",
            "stale": "identity", "duplicate": "identity", "late": "identity", "lost": "missing verification",
            "extra": "identity", "invalid": "draft", "too_many": "draft", "zero": "draft",
            "wrong_x": "input", "wrong_prefix": "accepted", "false_reject": "accepted",
            "over_keep": "range", "stale_kv": "KV", "stale_draft": "KV", "start": "range",
            "bad_config": "configuration", "no_tag": "capability", "changed_output": "sample token"}


WORK = {"work_reuse": "", "work_empty": "", "work_short": "coverage", "work_duplicate": "coverage",
        "work_spurious": "coverage", "work_rank": "binding", "work_owner": "binding",
        "work_generation": "binding", "work_step": "binding", "work_width": "binding",
        "work_limit": "binding", "work_bytes": "binding", "work_reset": "binding", "work_resize": "binding",
        "work_partial": "row count", "work_fused": "row path"}


def work_bytes(text, width):
    """/**
     * 按单卡模型维度独立计算一份最大宽度的验证中间张量，不含请求独占的隐状态与投影。
     * @param text 稠密文本模型原始配置。
     * @param width 验证上限，含一个真实输入。
     * @return 归一化、全注意力、线性注意力和 MLP 的 FP16 工作区字节数。
     */"""
    q = text["num_attention_heads"] * text["head_dim"]
    kv = text["num_key_value_heads"] * text["head_dim"]
    k = text["linear_num_key_heads"] * text["linear_key_head_dim"]
    v = text["linear_num_value_heads"] * text["linear_value_head_dim"]
    # 线性投影及卷积前后的两种排列合计五组 QKV，另有 Z、递归输出和两份 BA。
    linear = 5 * (2 * k + v) + 3 * v + 4 * text["linear_num_value_heads"]
    dense = 3 * (text["hidden_size"] + text["intermediate_size"])
    return 2 * width * (dense + 7 * q + 4 * kv + linear)


def check_work(log, row):
    """/** 对照独立重建的候选数、绝对步和模型预算，确认同一卡连续复用工作区。 */"""
    records = row["work_records"] = [list(map(int, line.split()[1:])) for line in log.splitlines()
                                     if line.startswith("QWEN35_VERIFY_WORK ")]
    require(len(records) == len(row["retention"]), "verification work coverage")
    if row["force_rows"]:
        require(records and row["linear_layers"] > 0, "missing row path")
    for use, (actual, entry) in enumerate(zip(records, row["retention"], strict=True), 1):
        width = 1 + len(entry["candidates"])
        maximum = min(row["requested"], 5) + 1
        require(2 <= width <= maximum and
                actual[:-1] == [0, 1, 1, entry["step"], width, maximum, row["work_bytes"], use],
                f"verification work binding at {use}")
        expected = width * row["linear_layers"]
        require(0 <= actual[-1] <= expected and actual[-1] % width == 0, f"row count at {use}")
        if row["force_rows"]:
            require(actual[-1] == expected, f"row path at {use}")


def work_fixture(directory, name, row):
    """/** 模拟最大宽度与短尾段共用本卡存储，负例只篡改一处证据。 */"""
    text = dict(hidden_size=16, intermediate_size=24, num_attention_heads=4, num_key_value_heads=2,
                head_dim=4, linear_num_key_heads=2, linear_num_value_heads=4,
                linear_key_head_dim=4, linear_value_head_dim=4)
    row.update(requested=3, work_bytes=work_bytes(text, 4), retention=[
        dict(step=2, candidates=[1, 2, 3]), dict(step=5, candidates=[0])])
    require(row["work_bytes"] == 3904, "workspace byte calculation")
    row.update(force_rows=name in ("work_reuse", "work_partial", "work_fused"), linear_layers=3)
    records = [[0, 1, 1, 2, 4, 4, 3904, 1, 12], [0, 1, 1, 5, 2, 4, 3904, 2, 6]]
    if name == "work_partial":
        records[1][-1] -= 1
    if name == "work_fused":
        records[1][-1] = 0
    if name in ("work_empty", "work_spurious"):
        row["retention"] = []
    if name == "work_empty":
        records.clear()
    if name == "work_short":
        records.pop()
    if name == "work_duplicate":
        records.append(records[-1])
    if name == "work_resize":
        records[-1][6] //= 2
    for i, kind in enumerate(("rank", "owner", "generation", "step", "width", "limit", "bytes", "reset")):
        if name == "work_" + kind:
            records[1][i] += -1 if kind == "reset" else 1
    log = "\n".join("QWEN35_VERIFY_WORK " + " ".join(map(str, values)) for values in records)
    (directory / "work.log").write_text(log)
    try:
        check_work(log, row)
    except ValueError as error:
        require(WORK[name] and WORK[name] in str(error), str(error))
        row["expected_error"] = str(error)
    else:
        require(not WORK[name], "missed verification work fault")


def history(logs, request, tokens, limit, vocab, row, *, expected_context=1):
    """/** 依据设备实际候选和采样输出，独立还原每次验证保留的前缀及下一次输入位置。 */"""
    step = 2
    # 预测数量只受事先知道的预算限制，不能从提前结束后的输出长度倒推候选数量。
    maximum = request.get("max_new_tokens", len(tokens))
    eos = request.get("eos_token_ids", [])
    records = row["retention"] = []
    for line in logs.splitlines():
        if not line.startswith("QWEN35_MTP "):
            continue
        context, generation, actual, start, end, pages, draft_kv, x, *drafts = map(int, line.split()[1:])
        require((context, generation, actual) == (expected_context, 1, step) and step <= len(tokens) and step < maximum, "identity")
        require(start == len(request["token_ids"]) + step - 2 and 1 <= end - start <= len(drafts) + 1, "range")
        require(len(drafts) == min(limit, maximum - step) and drafts and
                all(0 <= i < vocab for i in drafts), "draft")
        require(x == tokens[step - 2], "input")
        keep = end - start
        last = step + keep - 2
        require(last < len(tokens), "range")
        match = keep <= len(drafts) and tokens[last] == drafts[keep - 1]
        require(tokens[step - 1:last] == drafts[:keep - 1] and (not match or tokens[last] in eos), "accepted")
        require(pages == (end + 127) // 128 and draft_kv == end - 1, "KV")
        records.append(dict(step=step, start=start, x=x, candidates=drafts, end=end, accepted=keep - 1 + int(match),
                            main_pages=pages, draft_kv=draft_kv))
        step += keep
    require(step == len(tokens) + 1 if eos else step >= len(tokens), "missing verification")


def audit(directory, request, vocab, decode, row, *, replay=None, eos_step=None):
    """/** 两侧都要求正式进程后端、采样证据、回收和卸载成功，再执行逐级比对。 */"""
    eager = inspect_run(directory / "eager", request, vocab, decode, row["eager"], False, eos_step=eos_step)
    mtp = inspect_run(directory / "mtp", request, vocab, decode, row["mtp"], replay is not None, replay=replay, eos_step=eos_step)
    check_mtp_report(eager, 0)
    check_mtp_report(mtp, row["requested"])
    limit = min(row["requested"], 5)
    require(mtp["mtp_limit"] == limit, "capability")
    logs = (directory / "mtp/stderr.log").read_text()
    require("QWEN35_MTP_RANK" not in logs and (replay is not None or "QWEN35_MTP_DECODE" not in logs),
            "unexpected multi-rank or graph evidence")
    require("QWEN35_MTP" not in (directory / "eager/stderr.log").read_text(), "unexpected prediction")
    history(logs, request, mtp["token_ids"], limit, vocab, row)
    if "work_bytes" in row:
        check_work(logs, row)
        require("QWEN35_VERIFY_WORK " not in (directory / "eager/stderr.log").read_text(), "unexpected workspace")
    row["alignment"] = compare_generation_all(mtp, eager, eos_step=eos_step)
    require(row["alignment"]["status"] == "PASS", "alignment")


def fixture(directory, name, row):
    """/** 复用真实采样文件的模拟布局，只变更待检查的一项证据。 */"""
    if name in WORK:
        return work_fixture(directory, name, row)
    if name in ("middle", "successive", "off"):
        records, tokens = {
            "middle": ("QWEN35_MTP 1 1 2 127 129 2 128 0 1 2", [0, 1, 7, 5]),
            "successive": ("QWEN35_MTP 1 1 2 127 128 1 127 0 4 3\nQWEN35_MTP 1 1 3 128 130 2 129 1 2",
                           [0, 1, 2, 3]),
            "off": ("", [0, 1]),
        }[name]
        history(records, {"token_ids": [2] * 127}, tokens, 2, 8, row)
        return

    request = build_fixture(directory, "valid", row)
    path = directory / "mtp"
    shutil.copytree(directory / "eager", path)
    row["mtp"] = dict(exit_code=0)
    row["requested"] = 7 if name == "limit" else 1
    limit = min(5, row["requested"])
    report = json.loads((path / "stdout.log").read_text())
    caps = [] if name == "no_tag" else ["mtp", f"mtp_max_{limit}"]
    report.update(mtp=2 if name == "bad_config" else row["requested"], mtp_limit=limit,
                  model_features=dict(common=caps, ranks=[caps]))
    if name == "changed_output":
        report["token_ids"][0] = 3
    (path / "stdout.log").write_text(json.dumps(report))
    values = [1, 1, 2, 1, 3, 1, 2, 0, 0]
    changes = {"stale": (1, 2), "extra": (0, 2), "late": (2, 3), "start": (3, 2), "over_keep": (4, 4),
               "stale_kv": (5, 2), "stale_draft": (6, 3), "wrong_x": (7, 3), "wrong_prefix": (8, 1),
               "invalid": (8, 8)}
    if name in changes:
        index, value = changes[name]
        values[index] = value
    if name in ("false_reject", "reject"):
        values[4], values[6], values[8] = 2, 1, int(name == "reject")
    if name == "too_many":
        values.append(0)
    if name == "zero":
        values.pop()
        values[4] = 2
    line = "QWEN35_MTP " + " ".join(map(str, values)) + "\n"
    (path / "stderr.log").write_text(line * (0 if name == "lost" else 2 if name == "duplicate" else 1))
    try:
        audit(directory, request, 8, str, row)
    except (ValueError, RuntimeError) as error:
        if not FIXTURES[name] or FIXTURES[name] not in str(error):
            raise
        row["expected_error"] = str(error)
    else:
        require(not FIXTURES[name], "missed invalid evidence")


def probe(args, directory, row, *, peer=False, cases=DEVICE, progress=False, world=1, graph=False):
    """/** 使用同一输入、分块和页策略，显式启停公共预测参数。 */"""
    from transformers import AutoTokenizer

    model = args.model.resolve()
    config = json.loads((model / "config.json").read_text())
    vocab = config.get("text_config", config)["vocab_size"]
    decoder = AutoTokenizer.from_pretrained(str(model), trust_remote_code=False, local_files_only=True).decode
    length, count, requested, prefix = cases[row["case"]]
    request = dict(token_ids=[3 + i % 23 for i in range(length)], max_new_tokens=count,
                   temperature=0, top_k=0, top_p=1, eos_token_ids=[])
    row["requested"] = requested
    if world == 1:
        text = config.get("text_config", config)
        row.update(work_bytes=work_bytes(text, min(requested, 5) + 1),
                   linear_layers=cache_layout(text)[0].count("L"),
                   force_rows=cases is DEVICE and row["case"] in ("row_short", "row_cross"))
    for label in ("eager", "mtp"):
        generate(args, directory, row, request, label, world, prefix, graph=graph, progress=progress)
    return request, vocab, decoder


def generate(args, directory, row, request, label, world, prefix, *, graph=False, progress=False, model_type="qwen3_5"):
    """/**
     * 以独立的输入文件和日志启动一次正式进程，停止校准和两侧验收之间不共享设备上下文。
     * @param args 已有产物及本地模型目录。
     * @param directory 当前用例的独占目录。
     * @param row 保存每次运行的命令、环境和状态。
     * @param request 实际传入的提示 ID、停止条件和采样参数。
     * @param label 仅 mtp 启用预测，其他运行均为普通解码。
     * @param world 同一用例全部运行的 TP 规模。
     * @param prefix 前缀缓存开关。
     * @param graph 预测侧是否同时启用普通图。
     * @param progress 是否记录每层实际缓存。
     * @param model_type 正式进程的模型注册名，默认使用稠密执行器。
     */"""
    devices = ",".join(map(str, range(world)))
    model, build = args.model.resolve(), args.build.resolve()
    requested = row["requested"]
    prompt = directory / f"{label}.request.json"
    prompt.write_text(json.dumps(request))
    path = directory / label
    path.mkdir(mode=0o700)
    command = [str(build / "weaveinfer_tp_generate"), "--worker", str(build / "weaveinfer_tp_worker"),
               "--model", str(model), "--model-type", model_type, "--devices", devices, "--request", str(prompt),
               "--page-size", "128", "--tokens", "2048", "--chunked-prefill-size", "128",
               "--prefix-cache", str(prefix), "--cuda-graph", str(int(graph and label == "mtp"))]
    if label == "mtp":
        command.extend(["--mtp", str(requested)])
    clean = {k: v for k, v in os.environ.items() if not k.startswith("WEAVEINFER_QWEN35_") and k != "WEAVEINFER_TP"}
    settings = dict(WEAVEINFER_EXECUTOR_SAMPLE_TRACE_DIR=str(path), WEAVEINFER_QWEN35_MTP_TRACE="1",
                    WEAVEINFER_SKIP_WARMUP="0", WEAVEINFER_PREFIX_CACHE="0", WEAVEINFER_CUDA_GRAPH="0")
    if request.get("temperature", 0) > 0:
        # 普通分数回放无法还原拒绝后的补采样，随机验证改用候选和缓存保留记录。
        clean.pop("WEAVEINFER_EXECUTOR_SAMPLE_TRACE_DIR", None)
        settings.pop("WEAVEINFER_EXECUTOR_SAMPLE_TRACE_DIR")
    if world > 1 or graph:
        settings["WEAVEINFER_QWEN35_GRAPH_TRACE_DIR"] = str(path)
    if row.get("force_rows"):
        settings["WEAVEINFER_QWEN35_MTP_FUSED_LINEAR_SEQ"] = "0"
    if "verification_source" in row:
        # 同一用例两侧固定相同的融合开关和阈值，最终按写页前证据判定实际布局。
        settings.update(WEAVEINFER_CUDA_QWEN35_FUSED_ATTN_PREFILL="1",
                        WEAVEINFER_CUDA_QWEN35_FUSED_ATTN_PREFILL_MIN_BATCH=(
                            "1" if row["verification_source"] == -1 else "128"))
    if progress:
        settings["WEAVEINFER_QWEN35_PROGRESS_TRACE_DIR"] = str(path)
        if label == "mtp":
            settings["WEAVEINFER_QWEN35_KV_TRACE_DIR"] = str(path)
    info = row[label] = dict(command=shlex.join(command), environment=settings)
    with (path / "stdout.log").open("x") as stdout, (path / "stderr.log").open("x") as stderr:
        with case_process(command, stdout=stdout, stderr=stderr, env={**clean, **settings}) as proc:
            info["exit_code"] = wait_case(proc, 600)
    require(info["exit_code"] == 0, f"{label} process exit")


if __name__ == "__main__":
    raise SystemExit(run_suite("Qwen3.5 单卡 MTP 与普通 Decode", {**FIXTURES, **WORK}, (), DEVICE, fixture, audit,
                               probe=probe))

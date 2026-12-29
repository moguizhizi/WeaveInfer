#!/usr/bin/env python3
"""对照关闭预测与启用预测的实际停止位置、末次采样及保留范围。"""

import json
import struct

import run_mtp_process as process
import run_mtp_tp as tp
from qwen35_batch import SAMPLE
from run_qwen35_batch import run_suite
from run_qwen35_graph import EMPTY, inspect_run, require
from run_qwen35_tp_graph import inspect
from weaveinfer.qwen3_process_chat import check_mtp_report

DEVICE = {f"tp{world}_from{step}": (world, step) for world in (1, 2, 4) for step in (2, 4)}
FIXTURES = {"candidate": "", "correction": "", "bonus": "", "tp2": "", "tp4": "", "first_draft": "",
            "next_round": "", "later_disagreement": "final token",
            "wrong_reason": "complete successfully", "past_stop": "request", "early_stop": "first EOS",
            "no_stop": "first EOS", "more_samples": "sample files", "wrong_last": "final token",
            "overrun": "range", "extra_step": "identity", "short_draft": "draft", "lost": "missing verification",
            "bad_prefix": "accepted", "changed_id": "request", "non_root": "peer sample", "cleanup": "cleanup",
            "too_late": "invalid EOS step", "no_distinct": "no distinct"}


def choose(tokens, lower):
    """/** 从普通生成中选择此前从未出现的 ID，避免提前触发或与长度上限同时触发。 */"""
    for i in range(lower - 1, len(tokens) - 1):
        if tokens[i] not in tokens[:i]:
            return i + 1, tokens[i]
    raise ValueError("no distinct stop token before length limit")


def probe(args, directory, row, *, peer=False):
    """/** 先用同组独立定长生成确定停止 ID，再以完全相同的停止条件分别运行两条路径。 */"""
    from transformers import AutoTokenizer

    world, lower = DEVICE[row["case"]]
    tokenizer = AutoTokenizer.from_pretrained(str(args.model), local_files_only=True, trust_remote_code=False)
    config = json.loads((args.model / "config.json").read_text())
    vocab = config.get("text_config", config)["vocab_size"]
    request = dict(token_ids=tokenizer.encode("1, 2, 3, 4, 5,", add_special_tokens=False),
                   max_new_tokens=12, temperature=0, top_k=0, top_p=1, eos_token_ids=[])
    row["requested"] = 4
    process.generate(args, directory, row, request, "calibration", world, 0)
    data = directory / "calibration"
    if world == 1:
        report = inspect_run(data, request, vocab, tokenizer.decode, row["calibration"], False)
    else:
        report = inspect(data, request, world, vocab, tokenizer.decode, row["calibration"], False)
    check_mtp_report(report, 0)
    step, stop = choose(report["token_ids"], lower)
    request = dict(request, eos_token_ids=[stop])
    row.update(eos_step=step, stop_id=stop)
    for name in ("eager", "mtp"):
        process.generate(args, directory, row, request, name, world, 0)
    return request, world, vocab, tokenizer.decode


def audit(directory, request, world, vocab, decode, row):
    """/** 逐侧确认没有早停或越过停止位置，单列候选命中、纠正及额外输出三条分支的实际覆盖。 */"""
    step = row["eos_step"]
    if world == 1:
        process.audit(directory, request, vocab, decode, row, eos_step=step)
        records = row["retention"]
    else:
        tp.audit(directory, request, world, vocab, decode, row, eos_step=step)
        records = row["mtp"]["ranks"][0]["retention"]
    require(records and records[-1]["end"] == len(request["token_ids"]) + step - 1, "stop position")
    final = records[-1]
    keep = final["end"] - final["start"]
    if final["accepted"] == keep:
        row["stop_path"] = "candidate"
    elif keep > len(final["candidates"]):
        row["stop_path"] = "bonus"
    else:
        row["stop_path"] = "correction"


def build(directory, name, row):
    """/** 产生带真实分数文件格式的可控轨迹，每步的最大分数唯一，最后一个 ID 被指定为停止词。 */"""
    world = 4 if name == "tp4" else (2 if name in ("tp2", "wrong_last", "non_root", "later_disagreement") else 1)
    second = name in ("next_round", "later_disagreement")
    step = 5 if name == "bonus" or second else (2 if name == "first_draft" else 3)
    request = dict(token_ids=[5], max_new_tokens=step if name == "too_late" else 8,
                   temperature=0, top_k=0, top_p=1, eos_token_ids=[step - 1])
    row.update(requested=3, eos_step=step, stop_id=step - 1)
    for side in ("eager", "mtp"):
        path = directory / side
        path.mkdir()
        row[side] = dict(exit_code=0)
        fault = name if side == "mtp" else ""
        tokens = list(range(step + int(fault == "past_stop")))
        if fault == "early_stop":
            tokens[0] = step - 1
        if fault == "no_stop":
            tokens[-1] = 7
        caps = ["mtp", "mtp_max_3"] if side == "mtp" else []
        report = dict(status="PASS", finish_reason="length" if fault == "wrong_reason" else "eos",
                      request=dict(request, eos_token_ids=[0]) if fault == "changed_id" else request,
                      token_ids=tokens, trace_logits=False, chunked_prefill_size=128, model_type="qwen3_5",
                      execution="eager", backend=f"qwen35_process_tp{world}_eager",
                      workers=[dict(device=i, rank=i) for i in range(world)], model_features=dict(common=caps, ranks=[caps]*world),
                      cache_after_generate=EMPTY * world, cache_after_unload=EMPTY * world, shutdown_complete=fault != "cleanup")
        if side == "mtp":
            report.update(mtp=3, mtp_limit=3)
        (path / "stdout.log").write_text(json.dumps(report))
        for rank in range(world if world > 1 else 0):
            peer = path / f"rank_{rank}"
            peer.mkdir()
            if rank and fault == "non_root":
                (peer / "sample_1_1_1.bin").touch()
        for i, token in enumerate(tokens, 1):
            scores = [float(index == token) for index in range(8)]
            (path / f"sample_1_1_{i}.bin").write_bytes(SAMPLE.pack(bytes([1])*16, token) + struct.pack("=8f", *scores))
            (path / f"mapping_1_1_{i}.txt").write_text("-1 0" if i == 1 else "0 0")
        if fault == "more_samples":
            (path / f"sample_1_1_{step+1}.bin").touch()
        lines = []
        if side == "mtp" and name != "lost":
            candidates = {"bad_prefix": [6, 2, 3], "short_draft": [1, 2], "correction": [1, 7, 6]}.get(name, [1, 2, 3])
            end = step + int(name == "overrun")
            record = " ".join(map(str, [1, 1, 2, 1, end, 1, end - 1, 0, *candidates]))
            # 两次验证时，先在第二个候选处拒绝，续算时在第二个候选处命中停止 ID。
            rounds = [(2, "1 1 2 1 3 1 2 0 1 7 6"), (4, "1 1 4 3 5 1 4 2 3 4 5")] if second else [(step - 1, record)]
            for token, fields in rounds:
                for rank in range(world):
                    wrong = rank and token == step - 1 and name in ("wrong_last", "later_disagreement")
                    last = 7 if wrong else token
                    prefix = "QWEN35_MTP" if world == 1 else f"QWEN35_MTP_RANK {rank} {last}"
                    lines.append(f"{prefix} {fields}")
        (path / "stderr.log").write_text("\n".join(lines * (2 if name == "extra_step" else 1)))
    return request, world


def fixture(directory, name, row):
    """/** 只有预期的错误被检测到才接受故障用例，正常轨迹另核对停止分支。 */"""
    try:
        if name == "no_distinct":
            choose([0, 0, 0, 1], 2)
        request, world = build(directory, name, row)
        audit(directory, request, world, 8, str, row)
    except (RuntimeError, ValueError) as error:
        if not FIXTURES[name] or FIXTURES[name] not in str(error):
            raise
        row["expected_error"] = str(error)
    else:
        require(not FIXTURES[name], "missed invalid stop evidence")
        require(row["stop_path"] == (name if name in ("bonus", "correction") else "candidate"), "wrong branch")


if __name__ == "__main__":
    raise SystemExit(run_suite("MTP 逐 Token 停止", FIXTURES, (), DEVICE, fixture, audit, probe=probe,
                               device_backend="process/TP1,TP2,TP4"))

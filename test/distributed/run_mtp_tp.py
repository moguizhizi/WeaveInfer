#!/usr/bin/env python3
"""Qwen3.5 稠密 TP2、TP4 的多卡候选、接受结果、有效进度和正式生成对照。"""

import json
import struct

import run_mtp_process as process
from generation_alignment import compare_generation_all
from qwen35_batch import SAMPLE
from run_qwen35_batch import run_suite
from run_qwen35_graph import EMPTY, require
from run_qwen35_tp_graph import inspect
from weaveinfer.qwen3_process_chat import check_mtp_report

DEVICE = {f"tp{world}_{name}": (length, count, limit, prefix)
          for world in (2, 4) for name, length, count, limit, prefix in (
              ("one", 2, 6, 1, 0), ("page", 127, 9, 3, 0), ("chunk", 257, 11, 7, 0), ("prefix", 128, 9, 5, 1))}
FIXTURES = {"tp2": "", "tp4": "", "reject": "", "reordered": "", "remote_id": "",
            "peer_candidate": "inconsistent", "peer_result": "final token", "peer_pages": "KV",
            "peer_progress": "KV", "peer_accept": "accepted", "peer_start": "range", "peer_x": "input",
            "absent": "missing verification", "duplicate": "identity", "stale": "identity",
            "missing_caps": "capability", "unexpected": "unexpected", "unknown_rank": "rank",
            "peer_sample": "peer sample", "no_release": "cleanup", "no_rank": "directories",
            "too_many": "draft", "over_limit": "draft", "no_verification": "missing verification"}


def audit(directory, request, world, vocab, decode, row, *, replay=None, eos_step=None):
    """/**
     * 各卡日志允许交错，但同卡必须按生成步推进，所有卡的候选序列及本地槽中的最终输出均应一致。
     * @param directory 本次单请求的普通解码和 MTP 两侧目录。
     * @param request 两侧共用的贪心输入。默认关闭 EOS，停止专项指定相同停止 ID。
     * @param world 预期的实际参加卡数。
     * @param vocab 完整词表长度，不按本卡投影宽度限制候选 ID。
     * @param decode 模型本地分词器。
     * @param row 保存分卡证据和逐级生成比对结论。
     * @param eos_step 指定多步停止专项的实际输出长度。
     * @param replay 仅在启用普通图时传入已回放的输出下标，验证前向仍逐卡核对。
     */"""
    eager = inspect(directory / "eager", request, world, vocab, decode, row["eager"], False, eos_step=eos_step)
    mtp = inspect(directory / "mtp", request, world, vocab, decode, row["mtp"], replay is not None, replay=replay, eos_step=eos_step)
    check_mtp_report(eager, 0)
    check_mtp_report(mtp, row["requested"])
    limit = min(row["requested"], 5)
    require(mtp["mtp_limit"] == limit, "capability")
    require("QWEN35_MTP" not in (directory / "eager/stderr.log").read_text(), "unexpected prediction")
    rank_history(directory, request, world, vocab, mtp["token_ids"], limit, row["mtp"]["ranks"], replay)
    row["alignment"] = compare_generation_all(mtp, eager, eos_step=eos_step)
    require(row["alignment"]["status"] == "PASS", "alignment")


def rank_history(directory, request, world, vocab, tokens, limit, histories, replay=None):
    """按卡还原已验证前缀。贪心和随机策略都必须在每次广播后保留相同的进度和结果。"""
    streams = [[] for _ in range(world)]
    for line in (directory / "mtp/stderr.log").read_text().splitlines():
        if "QWEN35_MTP" not in line:
            continue
        if line.startswith("QWEN35_MTP_DECODE "):
            require(replay is not None, "unexpected graph")
            continue
        kind, rank, result, record = line.split(maxsplit=3)
        require(kind == "QWEN35_MTP_RANK" and 0 <= int(rank) < world, "rank")
        streams[int(rank)].append((int(result), "QWEN35_MTP " + record))

    for rank, records in enumerate(streams):
        info = histories[rank]
        process.history("\n".join(record for _, record in records), request, tokens, limit, vocab, info)
        for (result, _), item in zip(records, info["retention"]):
            item["last"] = result
            require(result == tokens[item["end"] - len(request["token_ids"])], "final token")
        require(info["retention"] == histories[0]["retention"], f"inconsistent verification rank={rank}")


def probe(args, directory, row, *, peer=False):
    """/** 在相同的设备组上分别运行普通解码与预测验证，不启用图回放。 */"""
    world = int(row["case"].split("_")[0][2:])
    request, vocab, decode = process.probe(args, directory, row, cases=DEVICE, world=world)
    return request, world, vocab, decode


def build_mtp_fixture(directory, name, row):
    """/** 模拟实际进程报告、全词表采样文件和各卡独立进度。每例只改变待核对的条件。 */"""
    world = 4 if name == "tp4" else 2
    request = dict(token_ids=[2], max_new_tokens=3, temperature=0, top_k=0, top_p=1, eos_token_ids=[])
    row["requested"] = 1
    # 候选 ID 7 对根卡属于远端词表。拒绝时保留一个位置，下一次普通解码补足输出。
    reject = name in ("reject", "peer_candidate", "peer_accept")
    token = 7 if name == "remote_id" else 0
    for label in ("eager", "mtp"):
        path = directory / label
        path.mkdir()
        row[label] = dict(exit_code=0)
        fault = name if label == "mtp" else ""
        caps = ["mtp", "mtp_max_1"] if label == "mtp" else []
        report = dict(status="PASS", finish_reason="length", token_ids=[token] * 3, trace_logits=False,
                      chunked_prefill_size=128, request=request, backend=f"qwen35_process_tp{world}_eager",
                      execution="eager", model_type="qwen3_5", workers=[dict(rank=i, device=i) for i in range(world)],
                      model_features=dict(common=caps, ranks=[caps] * world), cache_after_generate=EMPTY * world,
                      cache_after_unload=EMPTY * world, shutdown_complete=fault != "no_release")
        if label == "mtp":
            report.update(mtp=1, mtp_limit=1)
        if fault == "missing_caps":
            report["model_features"]["ranks"][-1] = []
        (path / "stdout.log").write_text(json.dumps(report))
        for step in range(1, 4):
            scores = [float(i == token) for i in range(8)]
            (path / f"sample_1_1_{step}.bin").write_bytes(SAMPLE.pack(bytes([1]) * 16, token) + struct.pack("=8f", *scores))
            (path / f"mapping_1_1_{step}.txt").write_text("-1 0" if step == 1 else "0 0")
        for rank in range(world - int(fault == "no_rank")):
            rank_path = path / f"rank_{rank}"
            rank_path.mkdir()
            if rank and fault == "peer_sample":
                (rank_path / "sample_1_1_1.bin").touch()
        lines = []
        for rank in range(world):
            if (label == "eager" and name != "unexpected") or fault == "no_verification" or (rank and fault == "absent"):
                continue
            fields = [rank, token, 1, 1, 2, 1, 3 - reject, 1, 2 - reject, token, 7 if reject else token]
            changes = {"unknown_rank": (0, world), "peer_result": (1, 7), "stale": (3, 2), "peer_start": (5, 2),
                       "peer_pages": (7, 2), "peer_progress": (8, 0), "peer_x": (9, 3), "peer_candidate": (10, 4),
                       "peer_accept": (10, 0), "over_limit": (10, 8)}
            if rank and fault in changes:
                index, value = changes[fault]
                fields[index] = value
            if rank and fault == "too_many":
                fields.append(3)
            lines.append("QWEN35_MTP_RANK " + " ".join(map(str, fields)))
            if rank and fault == "duplicate":
                lines.append(lines[-1])
        if fault == "reordered":
            lines.reverse()
        (path / "stderr.log").write_text("\n".join(lines))
    return request, world


def fixture(directory, name, row):
    """/** 核对模拟的多卡候选、采样和请求进度。 */"""
    request, world = build_mtp_fixture(directory, name, row)
    try:
        audit(directory, request, world, 8, str, row)
    except (RuntimeError, ValueError) as error:
        if not FIXTURES[name] or FIXTURES[name] not in str(error):
            raise
        row["expected_error"] = str(error)
    else:
        require(not FIXTURES[name], "missed invalid TP evidence")


if __name__ == "__main__":
    raise SystemExit(run_suite("Qwen3.5 多卡 MTP", FIXTURES, (), DEVICE, fixture, audit, probe=probe,
                               device_backend="process/TP2,TP4"))

#!/usr/bin/env python3
"""普通 TP 诊断组按请求、生成步和真实抽样值严格核对各卡独立采样。"""
import argparse
import json
from pathlib import Path
import re
import shlex
import sys

from run_device_sampling import draws
from run_process_tp import capture, run_case, save_report
from run_sampling_traffic import MARK, OUTPUT, audit, execute, request, require

PROOF = "WEAVEINFER_SAMPLE_AGREEMENT"
NO_DRAW = 2**64 - 1
HOST = ("greedy", "random", "uuid_first", "uuid_last", "generation", "step", "draw", "receiver", "token", "missing")
WARMUP = ("match", "diverged", "longer", "seed", "input", "reentry", "failed")
FAULTS = {
    "truncated": "malformed proof", "negative": "malformed proof", "uuid": "proof identity",
    "generation": "proof identity", "rank": "proof rank", "world": "proof rank", "step": "proof order",
    "missing": "incomplete proof", "duplicate": "proof order", "draw": "different draw", "greedy_draw": "different draw",
    "wrong_token": "different token", "size": "proof width", "no_sampler": "sampling role",
    "broadcast": "sampling role", "no_random": "random stream", "rank_token": "rank token",
    "early_reply": "unconfirmed reply", "sample_missing": "missing rank",
}


def confirm(log, uid, tokens, world, mode, row, *, warmup=False):
    """/**
     * 独立重放同种子的抽样值，要求每卡每步只有一次有效核对，并发生在对应完成回执之前。
     * @param log 单个常驻会话的全部 Worker 日志，跨卡相对顺序任意。
     * @param uid 入口生成的内部请求标识，本组无抢占且代次为一。
     * @param tokens 对外实际交付的定长序列，已经与逐卡采样回执核对。
     * @param world 本次 TP 规模。
     * @param mode 贪心不抽样，随机模式重放请求级 MT19937-64。
     * @param row 保存原始证据，逐步核对的额外逻辑通信量单列。
     * @param warmup 只核对独立计时组唯一的预热请求，禁止任何逐步回执日志和其他请求的证明。
     */"""
    require(world in (2, 4) and mode in ("random", "greedy"), "audit path")
    require(row["broadcast_peer_bytes"] == 0 and row["sampling_calls"] == OUTPUT * world, "sampling counts")
    expected = list(draws(request(mode)["seed"], OUTPUT)) if mode == "random" else [NO_DRAW] * OUTPUT
    seen = [0] * world
    receipts = [0] * world
    proofs = row["proofs"] = []
    lines = log.splitlines()
    require(sum(PROOF in line for line in lines) >= OUTPUT * world, "incomplete proof")
    for line in lines:
        if MARK in line:
            require(not warmup, "unexpected traffic in timing")
            # 行结构、组归属与对外结果已经由 audit 严格校验。
            rank, step = int(line.split()[4]), int(line.split()[3])
            require(seen[rank] == step, "unconfirmed reply")
            receipts[rank] = step
        if PROOF not in line:
            continue
        fields = line.split()
        require(len(fields) == 9 and fields[0] == PROOF and
                all(re.fullmatch("0|[1-9][0-9]{0,19}", x) for x in fields[2:]), "malformed proof")
        generation, step, rank, size, bits, token, width = map(int, fields[2:])
        proofs.append(fields[1:])
        require(fields[1] == uid and generation == 1, "proof identity")
        require(rank < world and size == world, "proof rank")
        require(step == seen[rank] + 1 and step <= OUTPUT and receipts[rank] == step - 1, "proof order")
        require(bits == expected[step - 1], "different draw")
        require(token == tokens[step - 1], "different token")
        require(width == 48, "proof width")
        seen[rank] = step
        if warmup:
            receipts[rank] = step
    require(seen == receipts == [OUTPUT] * world, "incomplete proof")
    row["verification_peer_bytes"] = len(proofs) * 48 * (world - 1)


def fixture(world, mode, fault, row):
    """/** 各卡分数均分，先记录核对，再记录各卡实际完成。反向收件不影响身份确认。 */"""
    uid = "a" * 32
    tokens = list(range(OUTPUT))
    bits = list(draws(7, OUTPUT)) if mode == "random" else [NO_DRAW] * OUTPUT
    lines = []
    width = 1024 // world
    for step, token in enumerate(tokens, 1):
        for rank in reversed(range(world)):
            lines.append([PROOF, uid, 1, step, rank, world, bits[step - 1], token, 48])
            lines.append([MARK, uid, 1, step, rank, world, 1024, rank * width, width, width,
                          1, 0, token, 0, 0, 32, 68 if rank else 76, int(mode == "random"), 0, 0])
    proof, sample = lines[:2]
    changes = {
        "negative": (proof, 6, -1), "uuid": (proof, 1, "b" * 32), "generation": (proof, 2, 2),
        "rank": (proof, 4, world), "world": (proof, 5, world + 1), "step": (proof, 3, 2),
        "draw": (proof, 6, NO_DRAW), "greedy_draw": (proof, 6, 0), "wrong_token": (proof, 7, 1),
        "size": (proof, 8, 40), "no_sampler": (sample, 10, 0), "broadcast": (sample, 11, 1),
        "no_random": (sample, 17, 0), "rank_token": (sample, 12, 1),
    }
    if fault in changes:
        entry, index, value = changes[fault]
        entry[index] = value
    elif fault == "truncated":
        proof.pop()
    elif fault == "early_reply":
        lines[:2] = [sample, proof]
    elif fault == "missing":
        lines.pop(-2)
    elif fault == "sample_missing":
        lines.pop()
    elif fault == "duplicate":
        lines.append(proof)
    log = "\n".join(" ".join(map(str, line)) for line in lines)
    try:
        audit(log, uid, tokens, world, 1024, mode, row, independent=True)
        confirm(log, uid, tokens, world, mode, row)
    except ValueError as error:
        if not fault or FAULTS[fault] not in str(error):
            raise
        row["detected"] = str(error)
        return
    require(not fault and row["verification_peer_bytes"] == 48 * OUTPUT * world * (world - 1)
            and row["token_bytes"] == 4 * OUTPUT, "verification accounting")


def main():
    parser = argparse.ArgumentParser()
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("--fixtures-only", action="store_true")
    choice.add_argument("--host-only", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--build", type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--architecture")
    parser.add_argument("--world", type=int, choices=(2, 4))
    args = parser.parse_args()
    if not args.fixtures_only and not (args.build and (args.host_only or (args.model and args.architecture))):
        parser.error("host checks require --build, device checks also require --model and --architecture")
    worlds = [args.world] if args.world else [2, 4]
    cases = [(w, mode, "") for w in worlds for mode in ("greedy", "random")]
    if args.fixtures_only:
        cases.extend((4, "greedy" if f == "greedy_draw" else "random", f) for f in FAULTS)
    elif args.host_only:
        cases = [(4, label, "") for label in HOST + WARMUP]
    meta = dict(report_title="普通 TP 逐卡独立采样诊断", expected_case_count=len(cases), gpu={}, cuda={},
                git=capture(["git", "rev-parse", "HEAD"]), command=shlex.join([sys.executable, *sys.argv]),
                architecture=args.architecture or "无", warmup=0, iterations=1, repeats=1, seed=7,
                report_description="诊断核对通信单独计量，设备组只检查严格一致性，不用于推断性能。")
    if args.fixtures_only or args.host_only:
        meta.update(gpu="无", cuda="无", report_description="仅离线判读。" if args.fixtures_only else "仅主机逻辑。")
    rows = []
    for world, mode, fault in cases:
        name = ("host_" + mode if args.host_only else "fault_" + fault if fault
                else f"tp{world}_{mode}_prompt16_output{OUTPUT}_eager_cache_off")
        row = dict(case=name, status="FAIL", backend="fixture" if args.fixtures_only else "pending")
        try:
            if args.fixtures_only:
                fixture(world, mode, fault, row)
            elif args.host_only:
                flag = "--warmup" if mode in WARMUP else "--agreement"
                command = [str(args.build.resolve() / "weaveinfer_tp_sampling_check"), flag, mode]
                result = row["native"] = run_case(name, command, args.output, 30)
                row["backend"] = "cpp/host"
                if mode in WARMUP:
                    require(result["status"] == "PASS" and result["warmup"] == mode and
                            result["accepted"] is (mode == "match") and result["checks"] == (1 if mode == "failed" else 2),
                            "wrong warmup verdict")
                else:
                    require(result["status"] == "PASS" and result["agreement"] == mode and
                            result["accepted"] is (mode in ("greedy", "random")) and
                            result["ranks"] == (3 if mode == "missing" else 4), "wrong host verdict")
            else:
                log = execute(args, world, mode, row, meta, independent=True)
                confirm(log, row["output"]["uuid"], row["streamed"], world, mode, row)
            row["status"] = "PASS"
        except Exception as error:
            row["reason"] = f"{type(error).__name__}: {error}"
        rows.append(row)
        (args.output / (name + ".json")).write_text(json.dumps(row, ensure_ascii=False, indent=2))
        status = save_report(args.output, rows, meta)
    return int(status != "PASS")


if __name__ == "__main__":
    raise SystemExit(main())

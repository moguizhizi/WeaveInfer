#!/usr/bin/env python3
"""普通 TP 采样逐卡复核。仅显式诊断会话回读同一行完整分数，无额外的模型前向。"""
import argparse
import json
from pathlib import Path
import shlex
import struct
import sys

from run_device_sampling import DRAW, RECORD, SAMPLE, audit_rows, choose, draws
from run_process_tp import capture, save_report
from run_sampling_agreement import confirm
from run_sampling_traffic import OUTPUT, execute, request, require

FAULTS = {
    "lost_rank": "rank directories", "extra_rank": "rank directories", "broadcast_peer": "unexpected file",
    "orphan": "unexpected file", "unknown": "unexpected file", "empty": "missing context", "truncated": "sample shape",
    "wrong_owner": "unexpected sample", "generation": "sample generation", "missing_cpu": "incomplete trace",
    "stale_cpu": "CPU reference", "wrong_cpu": "CPU reference", "wrong_gpu": "misdirected output",
    "wrong_source": "sample mapping", "wrong_slot": "sample mapping", "stale_draw": "random stream",
    "wrong_seed": "wrong sampling record", "unexpected_draw": "unexpected draw", "nonfinite": "invalid scores",
    "different_scores": "gathered row mismatch", "negative_zero": "gathered row mismatch",
    "missing_step": "incomplete trace", "wrong_count": "sampling calls", "wrong_scores": "device selection",
}


def prepare(directory, world, independent):
    """/** 每个用例创建独占目录，独立采样时预建各卡子目录，防止上下文编号冲突。 */"""
    directory.mkdir()
    if independent:
        for rank in range(world):
            (directory / f"rank{rank}").mkdir()


def verify(directory, world, independent, row):
    """/**
     * 逐卡重放请求随机流并复算 CPU 和 GPU 共同使用的分数。跨卡对齐按请求、代次和生成步，
     * 上下文编号与槽位仅在本卡内有效。比较汇总区有效列的原始字节，不能用相同 ID 替代。
     * @param directory 当前用例的独占目录，广播模式仅根卡写入。
     * @param world 本次普通 TP 的卡数。
     * @param independent 开启后每张卡都必须留下同输入参考记录。
     * @param row 含实际对外交付的输出、词表大小和独立统计的采样次数，原始步骤保持不变。
     */"""
    vocab, output = row["vocab"], row["output"]
    if independent:
        require({p.name for p in directory.iterdir()} == {f"rank{i}" for i in range(world)}, "rank directories")
    paths = [directory / f"rank{i}" for i in range(world)] if independent else [directory]
    require(row["sampling_calls"] == len(paths) * OUTPUT, "sampling calls")
    details = row["references"] = []
    rows = []
    for rank, path in enumerate(paths):
        record = dict(rank=rank, slots=2)
        details.append(record)
        files = list(path.iterdir())
        require(all(p.is_file() and p.name.startswith(("sample_", "sampling_", "reference_", "mapping_", "draw_"))
                    for p in files), "unexpected file")
        require(any(p.name.startswith("sample_") for p in files), "missing context")
        require(all(len(list(path.glob(pattern))) == OUTPUT for pattern in
                    ("sample_*.bin", "reference_*.bin", "mapping_*.txt", "sampling_*.bin")), "incomplete trace")
        audit_rows(path, vocab, [dict(output)], record)
        indexed = {}
        for item in record["selections"]:
            key = item["uuid"], item["generation"], item["step"]
            indexed[key] = path / f"sample_{item['context']}_{item['generation']}_{item['step']}.bin"
        require(len(files) == OUTPUT * (5 if output["request"]["temperature"] else 4), "unexpected file")
        require(len(indexed) == OUTPUT and (not rank or indexed.keys() == rows[0].keys()), "step identity")
        rows.append(indexed)

    row.update(reference_rows=OUTPUT * len(paths), diagnostic_score_bytes=OUTPUT * len(paths) * vocab * 4)
    if not independent:
        return
    total = different = failed = 0
    maximum = summed = 0.0
    for key, root in rows[0].items():
        baseline = root.read_bytes()[SAMPLE.size:]
        for rank, peer in enumerate(rows[1:], 1):
            actual = peer[key].read_bytes()[SAMPLE.size:]
            total += vocab
            if actual == baseline:
                continue
            for column, ((a,), (b,)) in enumerate(zip(struct.iter_unpack("=I", baseline),
                                                       struct.iter_unpack("=I", actual), strict=True)):
                if a != b:
                    different += 1
                    row.setdefault("first_difference", dict(rank=rank, identity=key, column=column,
                                                            root_word=a, peer_word=b))
                    delta = abs(struct.unpack_from("=f", baseline, column * 4)[0] -
                                struct.unpack_from("=f", actual, column * 4)[0])
                    failed += int(delta > 0)
                    maximum = max(maximum, delta)
                    summed += delta

    row.update(compared_elements=total, different_words=different, max_abs_error=maximum,
               mean_abs_error=summed / total, failed_elements=failed, numeric_threshold=0,
               numeric_status="WARNING" if failed else "PASS")
    # 集合通信只复制同一行。即使正负零数值相等，原始位不同时也无法证明数据对应关系。
    require(not different, "gathered row mismatch")


def fixture(directory, world, mode, independent, fault, row):
    """/** 构造跨卡上下文编号不同的同一请求，在最后一张采样卡注入单项损坏。 */"""
    req, uid = request(mode), bytes(range(16))
    ranks = world if independent else 1
    tokens = []
    random = list(draws(req["seed"], OUTPUT))
    for rank in range(ranks):
        path = directory / f"rank{rank}" if independent else directory
        ctx, slot = rank + 1, rank % 2
        for step in range(1, OUTPUT + 1):
            bits = random[step - 1] if mode == "random" else 0
            scores = [0., 0., -1., -2., -3., -4., -5., 0.]
            scores[step % 6] += 0.25
            token, _ = choose(scores, req, bits)
            if not rank:
                tokens.append(token)
            bad = fault if rank == ranks - 1 and step == OUTPUT else ""
            if bad == "missing_step" or fault == "empty" and rank == ranks - 1:
                continue
            if bad == "nonfinite":
                scores[-1] = float("nan")
            elif bad == "different_scores":
                scores[-2] -= 1
            elif bad == "negative_zero":
                scores[-1] = -0.
            elif bad == "wrong_scores":
                scores[-2] = 100
            stem = f"{ctx}_{1 + int(bad == 'generation')}_{step}"
            data = SAMPLE.pack(bytes(16) if bad == "wrong_owner" else uid, token ^ (bad == "wrong_gpu"))
            data += struct.pack("=8f", *scores)
            (path / f"sample_{stem}.bin").write_bytes(data[:-1] if bad == "truncated" else data)
            if bad != "missing_cpu":
                cpu = SAMPLE.pack(bytes(16) if bad == "stale_cpu" else uid, token ^ (bad == "wrong_cpu"))
                (path / f"reference_{stem}.bin").write_bytes(cpu)
            params = RECORD.pack(uid, 1, ctx, step, req["temperature"], req["top_k"], req["top_p"],
                                 req["seed"] + int(bad == "wrong_seed"))
            (path / f"sampling_{stem}.bin").write_bytes(params)
            source = -1 if step == 1 or bad == "wrong_source" else slot
            (path / f"mapping_{stem}.txt").write_text(f"{source} {2 if bad == 'wrong_slot' else slot}\n")
            if mode == "random" or bad == "unexpected_draw":
                draw = DRAW.pack(uid, 1, ctx, step, bits ^ (bad == "stale_draw"))
                (path / f"draw_{stem}.bin").write_bytes(draw)
    if fault == "lost_rank":
        path.rename(directory / "stale")
    elif fault in ("extra_rank", "broadcast_peer"):
        (directory / f"rank{ranks}").mkdir()
    elif fault in ("unknown", "orphan"):
        (path / ("sample_1.tmp" if fault == "orphan" else "unknown")).touch()
    row.update(vocab=8, output=dict(uuid=uid.hex(), token_ids=tokens, request=req),
               sampling_calls=ranks * OUTPUT + int(fault == "wrong_count"))
    try:
        verify(directory, world, independent, row)
    except (AssertionError, ValueError) as error:
        if not fault or FAULTS[fault] not in str(error):
            raise
        if fault in ("different_scores", "negative_zero"):
            mismatch = int(fault == "different_scores")
            require(row["different_words"] == 1 and row["failed_elements"] == mismatch and
                    row["max_abs_error"] == mismatch and row["mean_abs_error"] == mismatch / ((world - 1) * OUTPUT * 8)
                    and row["numeric_status"] == ("WARNING" if mismatch else "PASS"), "word statistics")
        row["detected"] = str(error)
        return
    require(not fault and row["reference_rows"] == ranks * OUTPUT and
            row["diagnostic_score_bytes"] == 32 * ranks * OUTPUT and
            row.get("compared_elements", 0) == (ranks - 1) * OUTPUT * 8, "reference accounting")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fixtures-only", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--build", type=Path)
    parser.add_argument("--architecture")
    parser.add_argument("--world", type=int, choices=(2, 4))
    args = parser.parse_args()
    if not args.fixtures_only and not (args.model and args.build and args.architecture):
        parser.error("device checks require --build, --model and --architecture")
    worlds = [args.world] if args.world else [2, 4]
    cases = [(w, mode, audit, "") for w in worlds for mode in ("greedy", "random") for audit in (False, True)]
    if args.fixtures_only:
        cases.extend((worlds[-1], "greedy" if f == "unexpected_draw" else "random", f != "broadcast_peer", f)
                     for f in FAULTS)
    meta = dict(report_title="普通 TP 同输入 CPU 参考采样", expected_case_count=len(cases), gpu={}, cuda={},
                git=capture(["git", "rev-parse", "HEAD"]), command=shlex.join([sys.executable, *sys.argv]),
                architecture=args.architecture or "无", warmup=0, iterations=1, repeats=1, seed=7,
                report_description="仅显式诊断。分数回读计入诊断开销，不作为协调器回传量或性能证据。")
    if args.fixtures_only:
        meta.update(gpu="无", cuda="无", report_description="仅离线判读。")
    rows = []
    for world, mode, independent, fault in cases:
        route = "independent" if independent else "broadcast"
        name = "fault_" + fault if fault else f"tp{world}_{route}_{mode}_prompt16_output{OUTPUT}_eager_cache_off"
        row = dict(case=name, status="FAIL", backend="fixture" if args.fixtures_only else "pending")
        try:
            directory = args.output / (name + "_samples")
            prepare(directory, world, independent)
            if args.fixtures_only:
                fixture(directory, world, mode, independent, fault, row)
            else:
                log = execute(args, world, mode, row, meta, independent=independent, reference_dir=directory)
                if independent:
                    confirm(log, row["output"]["uuid"], row["streamed"], world, mode, row)
                verify(directory, world, independent, row)
            row["status"] = "PASS"
        except Exception as error:
            row["reason"] = f"{type(error).__name__}: {error}"
        rows.append(row)
        (args.output / (name + ".json")).write_text(json.dumps(row, ensure_ascii=False, indent=2))
        status = save_report(args.output, rows, meta)
    return int(status != "PASS")


if __name__ == "__main__":
    raise SystemExit(main())

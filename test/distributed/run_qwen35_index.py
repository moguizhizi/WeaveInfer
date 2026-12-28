#!/usr/bin/env python3
"""核对 TP1 Worker 在批次换序、跨页及代次更替时的请求级缓存索引。"""

import argparse
import json
import math
import os
from pathlib import Path
import shlex
import subprocess
import sys
import traceback

from run_process_tp import capture, save_report
from sampling_evidence import audit_sampling, record

# 句柄对应 (UUID 首字节, 资源代次, Prompt 长度)。3 是同一个 UUID 再次准入的全新分配。
REQUESTS = {1: (1, 1, 127), 2: (2, 1, 128), 3: (1, 2, 127)}
# 逐轮指定 (句柄, 请求内起点, 本轮长度)，批内起点由各项长度独立确定。
BATCHES = (((1, 0, 127), (2, 0, 64)), ((2, 64, 64), (1, 127, 1)),
           ((1, 128, 1), (2, 128, 1)), ((2, 129, 1), (3, 0, 127)), ((3, 127, 1),))
LAYERS = "LLFLF"
RECEIPTS = ("receipt_repeat", "receipt_old", "receipt_wrong_key", "receipt_future", "receipt_missing",
            "receipt_pool", "receipt_peer", "receipt_duplicate", "receipt_extra", "receipt_shared")
PREEMPT = ("pause_running", "pause_retained", "pause_roundtrip", "pause_mixed", "pause_batch", "pause_truncated",
           "pause_marker", "pause_limit", "pause_generation", "pause_progress", "pause_usage", "pause_missing")
# 每条记录为 UUID 首字节、代次、已计算位置、采样步号。中间重算段不采样。
REENTRY = ((1, 1, 129, 1), (2, 1, 130, 1), (2, 1, 131, 2),
           (1, 2, 128, 0), (1, 2, 130, 2), (1, 2, 131, 3))
# 抢占专项在 A 重算并继续解码后再推进 B，显存专项保留原来六条记录的边界。
SAMPLING_REENTRY = REENTRY + ((2, 1, 132, 3),)


def reentry_sampling():
    """/** 依照两次准入顺序推导上下文和固定参数。A 重入后沿用初始参数，已接受的首步不再采样。 */"""
    for tag, generation, _, step in SAMPLING_REENTRY:
        if step:
            params = (3, math.nextafter(0.5, 1.0), 2**32 - 1) if tag == 1 else (17, 0.875, 0)
            yield record(tag, generation, 3 if generation == 2 else tag, step, *params)


def audit_reentry(directory, vocab, *, sampling_row=None):
    """/**
     * 核对抢占重入前后的采样步、设备贪心输出和同卡另一请求的推进。
     * @param directory 真实执行或模拟证据的独立目录。
     * @param vocab 模型有效词表大小。
     * @param sampling_row 抢占专项另核对诊断参数，显存专项未开启采样诊断时留空。
     * @return 通过核对的采样行数。缺失或冲突时抛出异常。
     */"""
    lines = (directory / "results.txt").read_text().splitlines()
    schedule = SAMPLING_REENTRY if sampling_row is not None else REENTRY
    if len(lines) != len(schedule):
        raise ValueError("missing reentry record")
    for expected, line in zip(schedule, lines):
        *identity, token, greedy = map(int, line.split())
        if tuple(identity) != expected:
            raise ValueError("wrong reentry progress")
        if not expected[-1]:
            if token or greedy != -1:
                raise ValueError("unexpected history sample")
        elif token != greedy or not 0 <= token < vocab:
            raise ValueError("wrong greedy result")
    if sampling_row is not None:
        audit_sampling(directory, reentry_sampling(), sampling_row)
    return sum(bool(step) for *_, step in schedule)


def reentry_fixture(directory, name, *, sampling=False):
    """生成单卡抢占重入的合成证据，负例分别损坏一处记录。"""
    schedule = SAMPLING_REENTRY if sampling else REENTRY
    rows = [[*row, 0 if not row[-1] else i, -1 if not row[-1] else i] for i, row in enumerate(schedule)]
    if name == "reentry_step":
        rows[4][3] = 1
    elif name == "reentry_peer":
        rows.pop(2)
    elif name == "reentry_history":
        rows[3][-1] = 0
    elif name == "reentry_greedy":
        rows[-1][-1] = 3
    (directory / "results.txt").write_text("".join(" ".join(map(str, row)) + "\n" for row in rows))
    if not sampling:
        return
    for filename, data in reentry_sampling():
        if name == "reentry_rounded" and filename == "sampling_3_2_2.bin":
            data = record(1, 2, 3, 2, 3, 0.5, 2**32 - 1)[1]
        (directory / filename).write_bytes(data)
    if name == "reentry_resampled":
        filename, data = record(1, 2, 3, 1, 3, math.nextafter(0.5, 1.0), 2**32 - 1)
        (directory / filename).write_bytes(data)


def layer_pages(lines, layers, end, name):
    """/** 对照本卡层序验证线性状态槽和全部 K、V 页，返回共同的物理页号序列。 */"""
    if len(lines) != len(layers) + 1 or "F" not in layers:
        raise ValueError(f"wrong layer count {name}")
    pages = None
    n = (end + 127) // 128
    for i, kind in enumerate(layers):
        rec = lines[i + 1].split()
        where = f"{name} layer={i}"
        if rec[:2] != [str(i), kind]:
            raise ValueError(f"wrong layer {where}")
        indices = tuple(map(int, rec[2:]))
        if kind == "L":
            if indices != (2 * i, 2 * i + 1):
                raise ValueError(f"wrong linear slots {where}")
            continue
        if len(indices) != 2 * n or indices[:n] != indices[n:] or min(indices) < 0 or len(set(indices)) != n:
            raise ValueError(f"invalid KV mapping {where}")
        if pages is not None and indices[:n] != pages:
            raise ValueError(f"inconsistent layer pages {where}")
        pages = indices[:n]
    return pages


def audit(directory, layers, vocab, *, batches=BATCHES, requests=REQUESTS, retire=None, shared=None):
    """/**
     * 对照进程组逐项回执与 Worker 在前向完成后采集的索引，检查请求和代次隔离。
     * @param directory 只包含一次运行的原始记录。
     * @param layers 模型配置给出的逐层类型。
     * @param vocab 有效词表大小，用于检查 Worker 反馈的 ID。
     * @param batches 各轮按提交顺序排列的上下文、起点与长度。
     * @param requests 以本次运行的上下文编号索引请求身份、代次和输入长度。
     * @param retire 在指定轮次开始前已归还的上下文编号，轮次从零开始。
     * @param shared 可选的只读整页，给出发布者与必须领取该页的上下文集合。其他页仍须独占。
     * @return 实际核对步数。覆盖错误、身份混淆和引用冲突直接失败。
     */"""
    if not {"L", "F"} == set(layers):
        raise ValueError("invalid layer plan")
    if retire is None:
        retire = {3: 1, 4: 2}
    expected = {f"index_{ctx}_{start}.txt" for batch in batches for ctx, start, _ in batch}
    if expected != {p.name for p in directory.glob("index_*.txt")}:
        raise ValueError("missing or extra index records")
    results = (directory / "results.txt").read_text().splitlines()
    if len(results) != len(expected):
        raise ValueError("wrong reply count")

    previous, sampled = {}, {}
    published = None
    checked = 0
    for rnd, batch in enumerate(batches):
        if rnd in retire:
            del previous[retire[rnd]]
        offset = 0
        for ctx, start, count in batch:
            name = f"index_{ctx}_{start}.txt"
            lines = (directory / name).read_text().splitlines()
            if len(lines) != 1 + len(layers):
                raise ValueError(f"wrong layer count {name}")
            tag, generation, prompt = requests[ctx]
            end = start + count
            identity = f"{tag:02x}" + "00" * 15
            header = lines[0].split()
            if not header or header[0] != identity or list(map(int, header[1:])) != [
                    generation, ctx, offset, start, count, sampled.get(ctx, 0)]:
                raise ValueError(f"wrong request, generation, offset or input {name}: {lines[0]}")
            fields = list(map(int, results[checked].split()))
            if len(fields) != 4 or fields[:3] != [tag, generation, end] or not 0 <= fields[3] < vocab:
                raise ValueError(f"wrong reply identity or progress {name}: {fields}")
            if end >= prompt:
                sampled[ctx] = fields[3]
            elif fields[3]:
                raise ValueError(f"intermediate prefill sampled {name}")

            pages = layer_pages(lines, layers, end, name)
            old = previous.get(ctx, ())
            if pages[:len(old)] != old:
                raise ValueError(f"changed live pages {name}")
            if shared and ctx == shared[0]:
                if start or end != 128 or published is not None:
                    raise ValueError("invalid prefix publisher")
                published = pages[0]
            if shared and ctx in shared[1] and pages[0] != published:
                raise ValueError(f"missing physical prefix {name}")
            for owner, peer in previous.items():
                if owner == ctx:
                    continue
                allowed = {published} if shared and owner in shared[1] and ctx in shared[1] else set()
                if set(pages).intersection(peer) != allowed:
                    raise ValueError(f"shared writable pages {name}")
            previous[ctx] = pages
            offset += count
            checked += 1
    return checked


def fixture(directory, fault):
    """合成包含两层全注意力和三层线性注意力的记录，一次仅注入一种错误。"""
    results = []
    for batch in BATCHES:
        offset = 0
        for ctx, start, count in batch:
            tag, gen, prompt = REQUESTS[ctx]
            end = start + count
            token = 100 * ctx + start if start >= prompt else 0
            reply = 100 * ctx + end if end >= prompt else 0
            results.append(f"{tag} {gen} {end} {reply}")
            pages = [0 if ctx in (1, 3) else 1]
            if end > 128:
                pages.append(ctx + 1)
            header = [f"{tag:02x}" + "00" * 15, gen, ctx, offset, start, count, token]
            if ctx == 3 and start == 0 and fault == "old_generation":
                header[1] = 1
            if ctx == 2 and start == 64:
                if fault == "offset":
                    header[3] = 127
                if fault == "wrong_uuid":
                    header[0] = "01" + "00" * 15
                if fault == "context":
                    header[2] = 1
                if fault == "moved":
                    pages[0] = 9
                if fault == "bad_reply":
                    results[-1] = "1 1 128 228"
            if ctx == 1 and start == 127 and fault == "wrong_token":
                header[-1] = 328
            if ctx == 2 and start == 0:
                if fault == "alias":
                    pages[0] = 0
                if fault == "early_sample":
                    results[-1] = "2 1 64 42"
            target = ctx == 1 and start == 128
            if target and fault == "duplicate":
                pages[1] = pages[0]
            lines = [" ".join(map(str, header))]
            for i, kind in enumerate(LAYERS):
                values = [2 * i, 2 * i + 1] if kind == "L" else pages * 2
                if target and i == 1 and fault == "swapped":
                    values.reverse()
                if target and i == 2 and fault == "kv":
                    values[-1] += 1
                if target and i == 4 and fault == "inconsistent":
                    values[0] = values[2] = 8
                if target and i == 4 and fault == "missing_layer":
                    continue
                lines.append(" ".join(map(str, [i, kind, *values])))
            if target and fault == "layer":
                lines[1], lines[2] = lines[2], lines[1]
            if not (target and fault == "missing"):
                (directory / f"index_{ctx}_{start}.txt").write_text("\n".join(lines) + "\n")
            offset += count
    if fault == "truncated":
        results.pop()
    (directory / "results.txt").write_text("\n".join(results) + "\n")


def native(args, directory, row):
    """仅运行指定目录内已有的协议检查器或正式进程组，不触发构建。"""
    build = args.build.resolve()
    cmd = [str(build / "weaveinfer_qwen35_index_check")]
    marker = "QWEN35_INDEX_PASS"
    env = os.environ.copy()
    if args.model:
        config = json.loads((args.model / "config.json").read_text())
        text = config.get("text_config", config)
        kinds = text.get("layer_types")
        layers = "".join("L" if (kinds[i] == "linear_attention" if kinds else
                                  (i + 1) % text["full_attention_interval"] != 0) else "F"
                         for i in range(text["num_hidden_layers"]))
        for key in ("WEAVEINFER_TP", "WEAVEINFER_QWEN35_THREAD_TP", "WEAVEINFER_QWEN35_KV_TRACE_DIR",
                    "WEAVEINFER_EXECUTOR_SAMPLE_TRACE_DIR",
                    "WEAVEINFER_QWEN35_CONV_TRACE_DIR", "WEAVEINFER_QWEN35_RECURRENT_TRACE_DIR"):
            env.pop(key, None)
        env.update(WEAVEINFER_QWEN35_INDEX_TRACE_DIR=str(directory), WEAVEINFER_SKIP_WARMUP="0",
                   WEAVEINFER_PREFIX_CACHE="0", WEAVEINFER_CUDA_GRAPH="0", WEAVEINFER_QWEN35_ENABLE_MTP="0")
        if row["case"] in ("tp1_reentry", "random_reentry"):
            env["WEAVEINFER_EXECUTOR_SAMPLE_TRACE_DIR"] = str(directory)
            random = row["case"] == "random_reentry"
            cmd.append("--random-reentry" if random else "--preempt-reentry")
            marker = "QWEN35_RANDOM_REENTRY_PASS" if random else "QWEN35_REENTRY_PASS"
        cmd.extend([str(build / "weaveinfer_tp_worker"), str(args.model.resolve()), str(directory / "results.txt")])
    elif row["case"] in PREEMPT:
        cmd.extend(["--preempt", row["case"]])
        marker = "QWEN35_PREEMPT_PASS " + row["case"]
    elif row["case"] in RECEIPTS:
        cmd.extend(["--receipt", row["case"]])
        marker = "QWEN35_RECEIPT_PASS " + row["case"]
    else:
        cmd.append("--protocol")

    row["command"] = shlex.join(cmd)
    with (directory / "stdout.log").open("x") as stdout, (directory / "stderr.log").open("x") as stderr:
        row["exit_code"] = subprocess.run(cmd, stdout=stdout, stderr=stderr, env=env, timeout=900).returncode
    if row["exit_code"] or marker not in (directory / "stdout.log").read_text().splitlines():
        raise RuntimeError("native check failed, inspect case stdout.log and stderr.log")
    if row["case"] == "random_reentry":
        # 正温度的参考值、步号和实际设备槽由采样专项核对。
        return
    if row["case"] == "tp1_reentry":
        row["compared_steps"] = audit_reentry(directory, text["vocab_size"], sampling_row=row)
    elif args.model:
        row["compared_steps"] = audit(directory, layers, text["vocab_size"])


def main():
    """分别生成合成记录、主机协议或真实设备的独立报告。"""
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--fixtures-only", action="store_true")
    mode.add_argument("--build", type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--architecture")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    out = args.output.resolve()
    if not out.is_dir() or (out / "summary.json").exists():
        parser.error("需要独立结果目录")
    if args.model and (not args.architecture or not args.build):
        parser.error("设备检查需要 --build 和 --architecture")

    cases = {"tp1_reorder" if args.model else "protocol": ""}
    if args.fixtures_only:
        cases = dict(reorder="", alias="shared writable", moved="changed live", swapped="wrong linear",
                     old_generation="wrong request", wrong_uuid="wrong request", context="wrong request",
                     wrong_token="wrong request", offset="wrong request", bad_reply="wrong reply identity",
                     early_sample="intermediate prefill", kv="invalid KV", duplicate="invalid KV",
                     inconsistent="inconsistent layer", missing_layer="wrong layer count", layer="wrong layer",
                     missing="missing or extra", truncated="wrong reply count", reentry_ok="",
                     reentry_step="wrong reentry progress", reentry_peer="missing reentry record",
                     reentry_history="unexpected history sample", reentry_greedy="wrong greedy result",
                     reentry_rounded="wrong sampling record", reentry_resampled="unexpected sampling record")
    elif not args.model:
        cases.update(dict.fromkeys(RECEIPTS, ""))
        cases.update(dict.fromkeys(PREEMPT, ""))
    else:
        cases["tp1_reentry"] = ""
    backend = "python/fixture" if args.fixtures_only else ("process/TP1" if args.model else "C++/protocol")
    meta = dict(report_title="Qwen3.5 请求级缓存索引", expected_case_count=len(cases),
                report_description=f"{backend} 请求归属与缓存索引检查。", git=capture(["git", "rev-parse", "HEAD"]),
                command=shlex.join([sys.executable, *sys.argv]), model=str(args.model), seed=0,
                gpu=capture(["nvidia-smi", "--query-gpu=name,uuid", "--format=csv,noheader"]) if args.model else "未使用",
                cuda=capture(["nvidia-smi"]) if args.model else "未使用", architecture=args.architecture or "无 GPU",
                warmup=int(bool(args.model)), iterations=1, repeats=1)
    rows = []
    for name, expected in cases.items():
        row = dict(case=name, backend=backend, status="FAIL")
        directory = out / name
        try:
            directory.mkdir(mode=0o700)
            if args.fixtures_only:
                reentry = name.startswith("reentry_")
                if reentry:
                    reentry_fixture(directory, name, sampling=True)
                else:
                    fixture(directory, name)
                try:
                    row["compared_steps"] = (audit_reentry(directory, 4096, sampling_row=row) if reentry
                                             else audit(directory, LAYERS, 4096))
                except ValueError as error:
                    if not expected or expected not in str(error):
                        raise
                    row.update(reason=str(error))
                else:
                    if expected:
                        raise AssertionError(f"expected rejection: {expected}")
            else:
                native(args, directory, row)
            row["status"] = "PASS"
        except Exception:
            row.update(reason=traceback.format_exc())
            traceback.print_exc()
        rows.append(row)
        (out / f"{name}.json").write_text(json.dumps(row, indent=2))
        status = save_report(out, rows, meta)
    return int(status != "PASS")


if __name__ == "__main__":
    raise SystemExit(main())

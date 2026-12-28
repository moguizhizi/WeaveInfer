#!/usr/bin/env python3
"""以四行、三行、四行连续解码核对真实行的身份、缓存、采样及补齐页隔离。"""

import re
import struct
import sys

import numpy as np

from generation_alignment import compare_generation_all, compare_generation_sampled_top5, validate_output
from qwen35_batch import SAMPLE, check_cache, generations, progress_file
from run_qwen35_batch import LAYOUT, run_suite
from run_qwen35_batch_graph import run_checks
from run_qwen35_graph import require
from run_qwen35_progress import RANGE, cache_parts
from sampling_evidence import RECORD, audit_sampling, record
from run_device_sampling import DRAW, audit_rows, choose, draws

LENGTHS = {1: 127, 2: 128, 3: 126, 4: 125, 5: 128}
OWNERS = {ctx: (ctx, 1, size) for ctx, size in LENGTHS.items()}
BATCHES = (tuple((ctx, 0, LENGTHS[ctx]) for ctx in (1, 2, 3, 4)),
           ((1, 127, 1), (2, 128, 1), (3, 126, 1), (4, 125, 1)),
           ((3, 127, 1), (1, 128, 1), (2, 129, 1)),
           ((5, 0, 128),), ((2, 130, 1), (3, 128, 1), (1, 129, 1), (5, 128, 1)))
SEGMENTS = {ctx: [(start, count) for batch in BATCHES for owner, start, count in batch if owner == ctx]
            for ctx in OWNERS}
HOST = ("minimum", "extra", "disabled", "small", "overflow")
FIXTURES = {"valid": "", "missing_ready": "lifecycle", "wrong_exact": "replays", "fake_padded": "replays",
            "missing_reserve": "reservation", "disabled_reserve": "reservation", "wrong_device": "lifecycle",
            "wrong_token": "input", "wrong_position": "input", "wrong_offset": "input", "page_alias": "pages",
            "pad_uses_real": "padding metadata", "real_uses_pad": "pages", "stale_tail": "padding metadata",
            "extra_graph": "graph files", "extra_sample": "unexpected sampling", "extra_mapping": "slot files",
            "stale_slot": "slot owner", "wrong_progress": "progress", "old_context": "sample identity",
            "wrong_input": "wrong forward input", "history": "modified prior KV", "bad_cache": "wrong progress",
            "conv_warning": "", "state_warning": "", "kv_warning": "", "extra_state": "cache files"}

RANDOM = {"random_valid": "", "draw_reset": "random stream", "draw_extra": "unexpected draw",
          "draw_greedy": "unexpected draw", "draw_replaced": "random stream", "draw_missing": "missing draw",
          "draw_step": "random stream", "draw_context": "random stream", "draw_seed": "sampling record",
          "draw_cpu": "CPU reference", "draw_slot": "wrong result slot", "draw_generation": "wrong allocation"}
FIXTURES.update(RANDOM)


def prompt(ctx):
    """/** 还原独立请求的固定输入，包括补入的新请求。 */"""
    return list(range(ctx * 100, ctx * 100 + LENGTHS[ctx]))


def parameters(ctx):
    """/** 第二个请求始终贪心，其余请求分别使用可复算的独立种子。 */"""
    values = (0, 0, 1, 0) if ctx == 2 else (0.75, 32, 0.875, 17 * ctx)
    return dict(zip(("temperature", "top_k", "top_p", "seed"), values))


def random_outputs(path, lines, steps, vocab, decode, side):
    """/** 按预定上下文与物理槽复算每个真实请求的采样，禁止尾行或已归还请求消耗随机数。 */"""
    outputs, allocations = {}, {}
    for ctx, parts in SEGMENTS.items():
        tag = bytes([ctx]) + bytes(15)
        request = dict(token_ids=prompt(ctx), max_new_tokens=len(parts), eos_token_ids=[], **parameters(ctx))
        ids = [int(line.split()[-1]) for line, item in zip(lines, steps, strict=True) if item[0] == ctx]
        outputs[ctx] = dict(uuid=tag.hex(), request=request, status="PASS", finish_reason="length",
                            text=decode(ids), token_ids=ids)
        for step in range(1, len(parts) + 1):
            allocations[tag, step] = (ctx, 1, min(ctx - 1, 3))
    side["slots"] = 4
    audit_rows(path, vocab, list(outputs.values()), side, allocations=allocations)
    return outputs


def inspect_run(path, label, vocab, decode, side, random):
    """/** 校验正式进程组的四行精确回放、尾行元数据及逐步采样，禁止为补齐行生成任何输出。 */"""
    require(side["exit_code"] == 0 and
            f"QWEN35_FOUR_PASS {label}" in (path / "stdout.log").read_text().splitlines(), "completion")
    padded = label == "padded"
    logs = side["events"] = [line for line in (path / "stderr.log").read_text().splitlines()
                             if "QWEN35_FOUR_GRAPH " in line]
    match = re.fullmatch(r"QWEN35_FOUR_GRAPH ready gpu=0 pages=(\d+) padding_page=(-?\d+)",
                         logs[0]) if len(logs) == 2 else None
    require(match, "lifecycle")
    pages, reserved = map(int, match.groups())
    require(pages >= 16 and reserved == (pages if padded else -1), "reservation")
    require(logs[1] == f"QWEN35_FOUR_GRAPH unloaded gpu=0 exact=2 padded={int(padded)}", "replays")

    outputs = read_samples(path, vocab, decode, side, random)
    steps = [item for batch in BATCHES for item in batch]
    require({p.name for p in path.glob("progress_*")} ==
            {progress_file(*item, owners=OWNERS) for item in steps}, "cache files")

    check_rows(path, path, pages, reserved, padded, outputs, side)
    return outputs


def read_samples(path, vocab, decode, side, random):
    """/** 以协调器逐项回执和根卡采样记录核对 5 个独立请求。 */"""
    steps = [item for batch in BATCHES for item in batch]
    lines = (path / "results.txt").read_text().splitlines()
    require([list(map(int, line.split()[:-1])) for line in lines] ==
            [[ctx, 1, start + count] for ctx, start, count in steps], "progress")
    if random:
        outputs = random_outputs(path, lines, steps, vocab, decode, side)
    else:
        outputs = generations(path, vocab, decode, batches=BATCHES, owners=OWNERS, inputs=prompt,
                              outputs={ctx: len(parts) for ctx, parts in SEGMENTS.items()})
        for output in outputs.values():
            validate_output(output, 5)
        audit_sampling(path, (record(ctx, 1, ctx, start + count - LENGTHS[ctx] + 1, 0, 1, 0)
                              for ctx, start, count in steps), side)
    side["token_ids"] = {ctx: output["token_ids"] for ctx, output in outputs.items()}
    return outputs


def check_rows(path, sample_path, pages, reserved, padded, outputs, side):
    """/** 核对本卡真实输入及页表。设备页编号仅在本卡比较，结果槽取自根卡证据。 */"""
    files = set(path.glob("graph_*"))
    mappings = set(sample_path.glob("mapping_*"))
    slots = side["slot_by_context"] = {}
    tables = {}
    for batch in BATCHES:
        if batch == BATCHES[2]:
            tables.pop(4)
        for ctx, start, count in batch:
            step = start + count - LENGTHS[ctx] + 1
            mapping = sample_path / f"mapping_{ctx}_1_{step}.txt"
            require(mapping in mappings, "slot files")
            mappings.remove(mapping)
            source, dest = map(int, mapping.read_text().split())
            require(0 <= dest < 4 and source == slots.get(ctx, -1) and dest == slots.get(ctx, dest) and
                    all(ctx == other or slot != dest or (ctx == 5 and other == 4)
                        for other, slot in slots.items()), "slot owner")
            slots[ctx] = dest
            if not start or (len(batch) == 3 and not padded):
                continue
            trace = path / f"graph_{ctx}_1_{start}_1_decode.bin"
            require(trace in files, "graph files")
            files.remove(trace)
            token, position, page, offset, *table = struct.unpack(f"=ffii{start // 128 + 1}i", trace.read_bytes())
            require(token == outputs[ctx]["token_ids"][step - 2] and position == start and offset == start % 128,
                    "input")
            old = tables.get(ctx, [])
            require(table[-1] == page and table[:len(old)] == old and 0 <= min(table) and max(table) < pages and
                    len(set(table)) == len(table) and
                    all(ctx == other or not set(table).intersection(used) for other, used in tables.items()), "pages")
            tables[ctx] = table
    if padded:
        tail = path / "graph_3_1_127_1_decode.bin.padding"
        require(tail in files and struct.unpack("=ffiii", tail.read_bytes()) == (0, 0, reserved, 0, reserved),
                "padding metadata")
        files.remove(tail)
    require(not files, "graph files")
    require(not mappings, "slot files")


def audit(directory, layout, vocab, decode, row):
    """/** 按请求对比关闭与启用补齐的生成轨迹及同输入的 KV、卷积历史和递归矩阵。 */"""
    random = row["case"] in RANDOM or row["case"] == "random_four"
    exact, padded = (inspect_run(directory / label, label, vocab, decode, row[label], random)
                     for label in ("exact", "padded"))
    compare = compare_generation_sampled_top5 if random else compare_generation_all
    row["alignment"] = {ctx: compare(padded[ctx], exact[ctx]) for ctx in OWNERS}
    row["cache"] = {ctx: check_cache(directory / "padded", layout, ctx, {ctx: padded[ctx], 0: exact[ctx]},
                                     reference=0, segments=SEGMENTS[ctx], owners=OWNERS,
                                     comparison_dir=directory / "exact") for ctx in OWNERS}
    require(all(item["status"] == "PASS" for item in row["alignment"].values()), "alignment")


def probe(args, directory, row, *, peer=False):
    """/** 通过已有进程组检查器执行两种配置，根据实际稠密模型配置还原本卡缓存布局。 */"""
    result = run_checks(args, directory, row, four=True)
    if result:
        config, decode = result
        kinds = config.get("layer_types")
        layers = "".join("L" if (kinds[i] == "linear_attention" if kinds else
                                  (i + 1) % config["full_attention_interval"] != 0) else "F"
                         for i in range(config["num_hidden_layers"]))
        matrix = (config["linear_num_value_heads"], config["linear_key_head_dim"], config["linear_value_head_dim"])
        channels = 2 * config["linear_num_key_heads"] * matrix[1] + matrix[0] * matrix[2]
        return (layers, (config["num_key_value_heads"], config["head_dim"]), channels, matrix), config["vocab_size"], decode


def random_sample(path, ctx, step, scores, fault):
    """/** 生成独立的模拟采样行，在缩批或重新补入时注入单项身份、抽样值或步数错误。 */"""
    tag = bytes([ctx]) + bytes(15)
    params = parameters(ctx)
    seed = params["seed"]
    stem = f"{ctx}_1_{step}"
    bits = list(draws(seed, step))[-1] if params["temperature"] else 0
    scores.fill(-30)
    scores[10:15] = [2, 2, 1.9, 1.8, 1.7]
    token, _ = choose(scores.tolist(), params, bits)
    active = ctx == 1 and step == 3
    replacement = ctx == 5 and step == 1
    if params["temperature"] and not (active and fault == "draw_missing"):
        actual = bits
        if active and fault == "draw_reset":
            actual = next(draws(seed, 1))
        if replacement and fault == "draw_replaced":
            actual = list(draws(parameters(4)["seed"], 3))[-1]
        (path / f"draw_{stem}.bin").write_bytes(DRAW.pack(
            tag, 1, ctx + int(active and fault == "draw_context"), step + int(active and fault == "draw_step"), actual))
    if active and fault in ("draw_extra", "draw_greedy"):
        extra = 2 if fault == "draw_greedy" else 4
        (path / f"draw_{extra}_1_3.bin").write_bytes(DRAW.pack(bytes([extra]), 1, extra, 3, bits))
    (path / f"reference_{stem}.bin").write_bytes(SAMPLE.pack(tag, token ^ int(active and fault == "draw_cpu")))
    (path / f"sampling_{stem}.bin").write_bytes(RECORD.pack(
        tag, 1, ctx, step, params["temperature"], params["top_k"], params["top_p"], seed + int(active and fault == "draw_seed")))
    return token


def build_fixture(directory, name, row):
    """/** 在合成的真实行、填充行和缓存证据上检查拒绝路径，不运行设备算子。 */"""
    layers, kv, channels, matrix = LAYOUT
    for label in ("exact", "padded"):
        path = directory / label
        path.mkdir()
        padded = label == "padded"
        fault = name if padded else ""
        row[label] = dict(exit_code=0)
        reserved = 16 if (padded and fault != "missing_reserve") or name == "disabled_reserve" else -1
        events = [f"QWEN35_FOUR_GRAPH ready gpu={int(fault == 'wrong_device')} pages=16 padding_page={reserved}",
                  f"QWEN35_FOUR_GRAPH unloaded gpu=0 exact={2 - int(fault == 'wrong_exact')} "
                  f"padded={int(padded and fault != 'fake_padded')}"]
        (path / "stdout.log").write_text(f"QWEN35_FOUR_PASS {label}")
        (path / "stderr.log").write_text("\n".join(events[int(fault == "missing_ready"):]))
        lines = []
        last = {}
        for batch in BATCHES:
            for ctx, start, count in batch:
                end = start + count
                step = end - LENGTHS[ctx] + 1
                token = 10 * ctx + step
                scores = -np.arange(4096, dtype=np.float32)
                scores[token] = 2
                if name in RANDOM:
                    token = random_sample(path, ctx, step, scores, fault)
                else:
                    filename, raw = record(ctx, 1, ctx, step, 0, 1, 0)
                    (path / filename).write_bytes(raw)
                lines.append(f"{ctx} 1 {end + int(fault == 'wrong_progress')} {token}")
                dest = 0 if ctx == 5 and fault == "draw_slot" else min(ctx - 1, 3)
                source = dest if start or (ctx == 5 and fault == "stale_slot") else -1
                (path / f"mapping_{ctx}_1_{step}.txt").write_text(f"{source} {dest}")
                identity = bytes([ctx]) + bytes(15)
                tag = bytes([4]) + bytes(15) if fault == "old_context" and ctx == 5 else identity
                generation = 2 if fault == "draw_generation" and ctx == 5 else 1
                (path / f"sample_{ctx}_{generation}_{step}.bin").write_bytes(SAMPLE.pack(tag, token) + scores.tobytes())
                if start and (len(batch) == 4 or padded):
                    table = [ctx, ctx + 5][:1 + start // 128]
                    if len(batch) == 3 and ctx == 1:
                        table[-1] = {"real_uses_pad": 16, "page_alias": 3}.get(fault, table[-1])
                    fields = (last[ctx] + int(fault == "wrong_token"), start + int(fault == "wrong_position"),
                              table[-1], start % 128 + int(fault == "wrong_offset"))
                    (path / f"graph_{ctx}_1_{start}_1_decode.bin").write_bytes(
                        struct.pack(f"=ffii{len(table)}i", *fields, *table))
                with (path / progress_file(ctx, start, count, owners=OWNERS)).open("xb") as stream:
                    stream.write(RANGE.pack(identity, ctx, 1, start, end + int(fault == "bad_cache")))
                    ids = [last[ctx] + int(fault == "wrong_input")] if start else prompt(ctx)
                    stream.write(struct.pack(f"={count}I", *ids))
                    for layer, kind in enumerate(layers):
                        for part, fmt, header, shape in cache_parts(kind, layer, end, kv, channels, matrix):
                            data = np.arange(np.prod(shape), dtype=np.float16).reshape(shape) + ctx
                            if ctx == 1 and step == 4:
                                if fault == "history" and part == "K":
                                    data.flat[0] += 1
                                if fault == {"conv": "conv_warning", "state": "state_warning", "K": "kv_warning"}.get(part):
                                    data.flat[-1] += 1
                            stream.write(fmt.pack(*header))
                            stream.write(data.tobytes())
                last[ctx] = token
        (path / "results.txt").write_text("\n".join(lines))
        if padded:
            page = 1 if fault == "pad_uses_real" else reserved
            (path / "graph_3_1_127_1_decode.bin.padding").write_bytes(
                struct.pack("=ffiii", int(fault == "stale_tail"), 0, page, 0, page))
            for case, extra in (("extra_graph", "graph_x"), ("extra_mapping", "mapping_x"),
                                ("extra_state", "progress_x"), ("extra_sample", "sampling_x")):
                if fault == case:
                    (path / extra).touch()


def fixture(directory, name, row):
    """/** 核对单卡合成证据及预定错误分类。 */"""
    build_fixture(directory, name, row)
    try:
        audit(directory, LAYOUT, 4096, str, row)
    except (ValueError, AssertionError) as exc:
        if not FIXTURES[name] or FIXTURES[name] not in str(exc):
            raise
        row["rejected"] = str(exc)
    else:
        require(not FIXTURES[name], "unexpected acceptance")
        require((row["cache"][1]["numeric_status"] == "WARNING") == name.endswith("_warning"), "tensor verdict")


if __name__ == "__main__":
    sys.exit(run_suite("Qwen3.5 四行图补齐隔离", FIXTURES, HOST, ("four_three_four", "random_four"),
                       fixture, audit, probe=probe))

"""按提交时的请求身份检查混合批次，逐请求与相同分块的独立执行对照。"""

import struct

import numpy as np

from generation_alignment import compare_generation_all
from run_qwen35_index import REQUESTS, audit as audit_indices
from run_qwen35_progress import RANGE, cache_parts, tensor
from sampling_evidence import audit_sampling, record

# (本卡上下文, 起点, 长度)。A 与 A2 复用 UUID，B 留在运行集合中跨过两次成员变化。
MIXED = (((1, 0, 127),), ((2, 0, 64), (1, 127, 1)), ((1, 128, 1), (2, 64, 64)),
         ((2, 128, 1),), ((2, 129, 1), (3, 0, 127)), ((3, 127, 1),))
# 独立执行使用新 UUID 和本卡上下文，输入、分块及生成长度与各自的混排请求一致。
SEGMENTS = {ctx: [(start, count) for batch in MIXED for owner, start, count in batch if owner == ctx]
            for ctx in REQUESTS}
SOLO = tuple(((ctx + 3, start, count),) for ctx, parts in SEGMENTS.items() for start, count in parts)
OWNERS = {**REQUESTS, **{ctx + 3: (ctx + 3, 1, length) for ctx, (_, _, length) in REQUESTS.items()}}
RETIRED = {3: 1, 5: 2, 6: 3, 9: 4, 13: 5}
SAMPLE = struct.Struct("=16sI")
# 换序与独立执行按相同输入配对。上下文 3 复用首个请求的 UUID，但使用新的参数。
SEEDS = {ctx: (0, 17, 2**32 - 1)[(ctx - 1) % 3] for ctx in OWNERS}


def batch_sampling():
    """/** 从提交计划推导应采样的行，尚未完成整个 Prefill 的请求不产生记录。 */"""
    for batch in MIXED + SOLO:
        for ctx, start, count in batch:
            tag, generation, length = OWNERS[ctx]
            if start + count >= length:
                yield record(tag, generation, ctx, start + count - length + 1, 0, 1.0, SEEDS[ctx])


def prompt(ctx):
    """/** 根据混排或独立执行的本卡上下文还原正式检查器构造的固定输入 ID。 */"""
    first = 1000 * ((ctx - 1) % 3 + 1)
    return list(range(first, first + OWNERS[ctx][2]))


def progress_file(ctx, start, count, *, owners=OWNERS):
    """/** 根据提交映射定位单次实际前向的缓存记录。 */"""
    _, generation, length = owners[ctx]
    phase = "prefill" if start < length else "decode"
    return f"progress_{ctx}_{generation}_{start}_{count}_{phase}.bin"


def generations(directory, vocab, decode, *, batches=MIXED + SOLO, owners=OWNERS, inputs=prompt, outputs=None):
    """/**
     * 按已核对的逐项回执恢复所有独立生成轨迹，检查完整词表和实际 ID。
     * @param directory Worker 诊断和协调器回执所在目录。
     * @param vocab 模型配置的有效词表大小。
     * @param decode 使用同一分词器将完整输出转换为文本的函数。
     * @param batches 提交的有序计算区间。
     * @param owners 本组请求身份、代次和输入长度。
     * @param inputs 根据上下文返回 Prompt ID。
     * @param outputs 指定要比对的上下文及生成长度，未指定时按换序用例核对全部请求。
     * @return 上下文到实际生成报告的映射。缺少分数、采样错位或分数非法时失败。
     */"""
    records = {ctx: dict(token_ids=[], steps=[]) for ctx in owners}
    expected = set()
    lines = iter((directory / "results.txt").read_text().splitlines())
    for batch in batches:
        for ctx, start, count in batch:
            token = int(next(lines).split()[-1])
            tag, generation, length = owners[ctx]
            if start + count < length:
                continue
            step = start + count - length + 1
            name = f"sample_{ctx}_{generation}_{step}.bin"
            expected.add(name)
            path = directory / name
            if not path.is_file() or path.stat().st_size != SAMPLE.size + 4 * vocab:
                raise ValueError(f"missing or truncated sample {name}")
            with path.open("rb") as stream:
                if stream.read(SAMPLE.size) != SAMPLE.pack(bytes([tag]) + bytes(15), token):
                    raise ValueError(f"wrong sample identity or output {name}")
                scores = np.fromfile(stream, dtype=np.float32)
            if not np.isfinite(scores).all() or int(scores.argmax()) != token:
                raise ValueError(f"invalid greedy scores {name}")
            records[ctx]["token_ids"].append(token)
            records[ctx]["steps"].append(dict(token_id=token, logits=scores.tolist()))
    if {p.name for p in directory.glob("sample_*")} != expected:
        raise ValueError("extra sample records")

    for ctx, entry in records.items():
        if outputs is not None and ctx not in outputs:
            continue
        response = outputs[ctx] if outputs is not None else (2 if ctx in (3, 6) else 3)
        if len(entry["token_ids"]) != response:
            raise ValueError(f"wrong sample count ctx={ctx}")
        request = dict(token_ids=inputs(ctx), max_new_tokens=response, temperature=0, top_k=0, top_p=1, eos_token_ids=[])
        entry.update(request=request, status="PASS", finish_reason="length", text=decode(entry["token_ids"]))
    return records


def check_cache(directory, layout, ctx, records, *, reference=None, segments=None, owners=OWNERS, restored=None, comparison_dir=None):
    """/**
     * 对照同请求的混排与单独前向，按逻辑坐标核对每段有效缓存。
     * @param directory 本次运行的原始证据目录。
     * @param layout 全模型层序以及本卡 KV、卷积和递归状态规格。
     * @param ctx 混排请求的上下文。
     * @param records 已验证采样 ID 和分数的生成轨迹。
     * @param reference 独立执行的上下文，换序场景默认比混排编号大三。
     * @param restored 可选的上下文到恢复证据的映射，首段由恢复产生时核实原始快照。
     * @param comparison_dir 独立运行同一上下文的对照目录。此时 reference 仅为结果字典的配对键。
     * @param segments 同请求的有序前向区间，默认取换序用例的分块计划。
     * @param owners 本次活动和已退出的请求映射。
     * @return 每个同历史张量的误差、首次差异和因输入分歧跳过的段。错位或历史被改写时失败。
     */"""
    layers, kv, channels, matrix = layout
    ref = ctx + 3 if reference is None else reference
    intervals = SEGMENTS[ctx] if segments is None else segments
    inputs = {n: records[n]["request"]["token_ids"] + records[n]["token_ids"][:-1] for n in (ctx, ref)}
    previous, details, skipped = {}, [], []
    total = failed = 0
    peak = absolute = 0.0
    first = None
    for start, count in intervals:
        end = start + count
        same = inputs[ctx][:end] == inputs[ref][:end]
        if not same:
            skipped.append(dict(start=start, count=count, reason="different input history"))
        paths = [restored[n] if not start and restored and n in restored else
                 directory / progress_file(n, start, count, owners=owners) for n in inputs
                 if comparison_dir is None or n == ctx]
        if comparison_dir is not None:
            paths.append(comparison_dir / paths[0].name)
        with paths[0].open("rb") as mixed, paths[1].open("rb") as solo:
            streams = {ctx: mixed, ref: solo}
            for n, stream in streams.items():
                handle = ctx if comparison_dir is not None else n
                tag, gen, _ = owners[handle]
                if stream.read(RANGE.size) != RANGE.pack(bytes([tag]) + bytes(15), handle, gen, start, end):
                    raise ValueError(f"wrong progress mapping {stream.name}")
                if stream.read(4 * count) != struct.pack(f"={count}I", *inputs[n][start:end]):
                    raise ValueError(f"wrong forward input {stream.name}")
            for layer, kind in enumerate(layers):
                for part, fmt, header, shape in cache_parts(kind, layer, end, kv, channels, matrix):
                    values = []
                    for n, stream in streams.items():
                        where = f"{stream.name} layer={layer} part={part}"
                        value = tensor(stream, fmt, header, shape, where, allow_vk=part == "state")
                        if kind == "F":
                            key = n, layer, part
                            if start and not np.array_equal(value[:start].view(np.uint16), previous[key]):
                                raise ValueError(f"modified prior KV {where}")
                            previous[key] = value.view(np.uint16)
                        values.append(value)
                    if not same:
                        continue
                    actual, target = values
                    diff = np.abs(actual.astype(np.float32) - target.astype(np.float32))
                    changed = int(np.count_nonzero(diff))
                    maximum, subtotal = float(diff.max()), float(diff.sum(dtype=np.float64))
                    detail = dict(layer=layer, part=part, start=start, end=end, shape=shape, failed_elements=changed,
                                  max_abs_error=maximum, mean_abs_error=subtotal / diff.size,
                                  numeric_status="WARNING" if changed else "PASS")
                    if changed and first is None:
                        pos = tuple(map(int, np.unravel_index((diff != 0).argmax(), shape)))
                        first = dict(detail, position=pos, mixed=float(actual[pos]), solo=float(target[pos]))
                    details.append(detail)
                    total += diff.size
                    failed += changed
                    absolute += subtotal
                    peak = max(peak, maximum)
            if mixed.read(1) or solo.read(1):
                raise ValueError(f"trailing tensor data ctx={ctx} start={start}")
    return dict(compared_elements=total, failed_elements=failed, max_abs_error=peak, mean_abs_error=absolute / total,
                numeric_status="WARNING" if failed else "PASS", threshold=0.0, first_diff=first,
                tensors=details, skipped_segments=skipped)


def audit(directory, layout, vocab, decode, row):
    """/**
     * 从进程证据核对批次缩放、换序、替换请求后的进度和独立生成结果。
     * @param directory 本次运行目录，要求恰好覆盖提交计划。
     * @param layout 模型混合层布局。
     * @param vocab 模型有效词表大小。
     * @param decode 统一输出解码函数。
     * @param row 当前用例的可持久化报告，保留逐请求结论，失败也不覆盖已取得的证据。
     */"""
    row["compared_steps"] = audit_indices(directory, layout[0], vocab, batches=MIXED + SOLO,
                                          requests=OWNERS, retire=RETIRED)
    expected = {progress_file(*item) for batch in MIXED + SOLO for item in batch}
    if {p.name for p in directory.glob("progress_*")} != expected:
        raise ValueError("missing or extra cache records")
    audit_sampling(directory, batch_sampling(), row)
    records = generations(directory, vocab, decode)
    for ctx, entry in records.items():
        entry["request"]["seed"] = SEEDS[ctx]
    checks = row["per_request"] = {}
    for ctx in REQUESTS:
        mixed, solo = records[ctx], records[ctx + 3]
        check = checks[ctx] = dict(key=OWNERS[ctx][:2], seed=SEEDS[ctx], mixed=mixed["token_ids"], solo=solo["token_ids"],
                                   mixed_text=mixed["text"], solo_text=solo["text"])
        check["generation"] = compare_generation_all(mixed, solo)
        check["cache"] = check_cache(directory, layout, ctx, records)
    caches = [check["cache"] for check in checks.values()]
    total = sum(c["compared_elements"] for c in caches)
    failed = sum(c["failed_elements"] for c in caches)
    row.update(compared_elements=total, failed_elements=failed, numeric_status="WARNING" if failed else "PASS",
               max_abs_error=max(c["max_abs_error"] for c in caches),
               mean_abs_error=sum(c["mean_abs_error"] * c["compared_elements"] for c in caches) / total)
    rejected = [ctx for ctx, check in checks.items() if check["generation"]["status"] != "PASS"]
    if rejected:
        raise ValueError(f"generation failed ctx={rejected}")

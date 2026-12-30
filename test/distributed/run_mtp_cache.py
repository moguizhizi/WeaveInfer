#!/usr/bin/env python3
"""在 MTP 实际保留的位置逐层对照同输入历史的普通 Decode 缓存。"""

import json
import struct

import numpy as np

import run_mtp_process as process
from qwen35_batch import SAMPLE
from run_qwen35_batch import cache_layout, run_suite
from run_qwen35_graph import require
from run_qwen35_kv import HEADER
from run_qwen35_progress import RANGE, cache_parts, tensor

DEVICE = {"single": (5, 6, 1, 0), "page": (127, 8, 5, 0), "chunk": (129, 8, 3, 0),
          "tail_fit": (122, 8, 5, 0), "new_page": (128, 8, 5, 0), "second_boundary": (255, 8, 5, 0)}
INPUT_CASES = {"input_rollback": "", "input_missing": "coverage", "input_short": "length",
               "input_real": "token", "input_candidate": "token", "input_stale": "position"}
PAGE_CASES = {"map_cross": "", "map_full": "", "map_reuse": "", "map_source": "source offset",
              "map_missing": "coverage", "map_extra": "coverage", "map_duplicate": "identity",
              "map_key": "copy", "map_rejected": "copy", "map_past": "moved page", "map_alias": "aliased",
              "map_capacity": "destination", "map_offset": "destination", "map_shape": "shape",
              "map_short": "length", "map_nan": "non-finite", "map_layer": "moved page"}
FIXTURES = {"same": "", "partial": "", "rejected": "", "changed_K": "", "changed_V": "", "changed_conv": "",
            "changed_state": "", "diverged": "", "missing": "coverage", "extra": "coverage",
            "owner": "identity", "range": "identity", "input": "input", "rewritten": "prior KV",
            "reference": "prior KV", "tail": "trailing", "layout": "wrong header", "nan": "non-finite",
            "short": "short tensor", "gap": "retention", "no_match": "no comparable"}


def ranges(length, outputs, retention):
    """/** 按实际保留前缀还原每次提交区间，末次单步不再预测。普通 Decode 逐步前进。 */"""
    steps = [(i, min(i + 128, length), "prefill") for i in range(0, length, 128)]
    end = length + outputs - 1
    pos = length
    if retention is not None:
        for item in retention:
            require(item["start"] == pos < item["end"] <= end, "retention")
            steps.append((pos, item["end"], "decode"))
            pos = item["end"]
        require(end - pos <= 1, "retention")
    return steps + [(i, i + 1, "decode") for i in range(pos, end)]


def trace(start, end, phase):
    """/** 每侧独立启动一个新进程和一个新请求，代次和本地上下文均为 1。 */"""
    return f"progress_1_1_{start}_{end - start}_{phase}.bin"


def snapshots(path, layout, inputs, steps):
    """/**
     * 逐段校验采样归属、实际输入和有效缓存，保留一份上段 KV 以检查已提交历史。
     * @param path 单侧的采样及缓存记录目录。
     * @param layout 根据模型配置独立计算的层序和本卡物理规格。
     * @param inputs 提示词及该侧实际回填的生成序列，不含最后一个输出。
     * @param steps 根据提交记录确定的区间。普通侧未对齐的中间步也需检查。
     * @return 每一段的结束位置及按层和分量索引的逻辑张量。
     */"""
    layers, kv, channels, matrix = layout
    require(set(layers) == {"F", "L"} and min(*kv, channels, *matrix) > 0, "hybrid layout")
    require({p.name for p in path.glob("progress_*")} == {trace(*s) for s in steps}, "coverage")
    with (path / "sample_1_1_1.bin").open("rb") as sample:
        owner, _ = SAMPLE.unpack(sample.read(SAMPLE.size))
    previous = {}
    for start, end, phase in steps:
        state = {}
        with (path / trace(start, end, phase)).open("rb") as stream:
            require(stream.read(RANGE.size) == RANGE.pack(owner, 1, 1, start, end), "identity")
            require(stream.read(4 * (end - start)) == struct.pack(f"={end-start}I", *inputs[start:end]), "input")
            for layer, kind in enumerate(layers):
                for part, fmt, head, shape in cache_parts(kind, layer, end, kv, channels, matrix):
                    key = layer, part
                    where = f"{stream.name} {key}"
                    value = tensor(stream, fmt, head, shape, where, allow_vk=part == "state")
                    if kind == "F" and start:
                        require(np.array_equal(value[:start].view(np.uint16), previous[key].view(np.uint16)),
                                f"modified prior KV {where}")
                    state[key] = value
            require(not stream.read(1), "trailing")
        previous = {key: value for key, value in state.items() if key[1] in ("K", "V")}
        yield end, state


def compare(directory, layout, prompt, row):
    """/** 只对齐已提交的相同输入前缀。生成三级接受不能证明两条输入完全相同。 */"""
    stats = row["cache"] = dict(threshold=0.0, tensors=[], skipped=[], compared_steps=[], first_diff=None)
    inputs = {name: prompt + row[name]["token_ids"][:-1] for name in ("mtp", "eager")}
    length = len(prompt)
    outputs = len(row["mtp"]["token_ids"])
    require(outputs == len(row["eager"]["token_ids"]), "output length")
    ordinary = snapshots(directory / "eager", layout, inputs["eager"], ranges(length, outputs, None))
    checks = {r["end"] for r in row["retention"]}
    stats["rollback_ends"] = [r["end"] for r in row["retention"] if r["accepted"] < len(r["candidates"])]
    for end, state in snapshots(directory / "mtp", layout, inputs["mtp"], ranges(length, outputs, row["retention"])):
        pos, reference = next(ordinary, (None, None))
        while pos is not None and pos < end:
            pos, reference = next(ordinary, (None, None))
        require(pos == end, "coverage")
        if inputs["mtp"][:end] != inputs["eager"][:end]:
            stats["skipped"].append(dict(end=end, reason="different input history"))
            continue
        stats["compared_steps"].append(end)
        phase = ("prefill" if end <= length else "rollback" if end in stats["rollback_ends"]
                 else "all_accepted" if end in checks else "decode")
        for (layer, part), value in state.items():
            ref = reference[layer, part]
            delta = np.abs(value.astype(np.float32) - ref.astype(np.float32))
            count = int(np.count_nonzero(delta))
            stats["tensors"].append(dict(end=end, phase=phase, layer=layer, part=part, shape=value.shape, failed_elements=count,
                                         max_abs_error=float(delta.max()), mean_abs_error=float(delta.mean(dtype=np.float64)),
                                         numeric_status="WARNING" if count else "PASS"))
            if count and stats["first_diff"] is None:
                index = tuple(map(int, np.unravel_index((delta != 0).argmax(), delta.shape)))
                stats["first_diff"] = dict(end=end, phase=phase, layer=layer, part=part, index=index,
                                           ordinary=float(ref[index]), mtp=float(value[index]))
    compared = stats["compared_steps"]
    stats["rollback_compared"] = [pos for pos in stats["rollback_ends"] if pos in compared]
    stats["rollback_continued"] = [pos for pos in stats["rollback_compared"] if pos < compared[-1]]
    stats["rollback_coverage"] = "observed" if stats["rollback_continued"] else "SKIP"
    require(checks.intersection(compared), "no comparable verification")
    stats["numeric_status"] = "WARNING" if stats["first_diff"] else "PASS"


def verify_inputs(path, row):
    """/**
     * 核对前向后回读的设备输入。每轮起点由上一次保留长度确定，验证宽度仍包含后续拒绝的位置。
     * @param path 单卡诊断目录。
     * @param row 保存从采样回执重建的历史和本次实际读到的输入。
     */"""
    runs = row["retention"]
    files = [f"verify_input_1_1_{r['start']}_{len(r['candidates'])+1}_decode.bin" for r in runs]
    require(runs and len(set(files)) == len(files) and
            {p.name for p in path.glob("verify_input_*")} == set(files), "verify input coverage")
    checked = row["verification_inputs"] = []
    expected = runs[0]["start"]
    for name, run in zip(files, runs, strict=True):
        tokens = [run["x"], *run["candidates"]]
        width = len(tokens)
        raw = (path / name).read_bytes()
        require(len(raw) == 8 * width, f"verify input length {name}")
        inputs, positions = np.frombuffer(raw, dtype=np.float32).reshape(2, width)
        require(np.isfinite(inputs).all() and np.array_equal(inputs, tokens), f"verify input token {name}")
        require(run["start"] == expected and np.array_equal(positions, np.arange(expected, expected + width)),
                f"verify input position {name}")
        checked.append(dict(start=expected, tokens=inputs.astype(int).tolist(), positions=positions.astype(int).tolist()))
        expected = run["end"]


def input_fixture(directory, name, row):
    """/** 首轮跨页并拒绝后缀，次轮缩短验证宽度，验证主模型实际起点回到保留边界。 */"""
    row["retention"] = [dict(start=127, x=15, candidates=[35, 45, 55], end=129),
                        dict(start=129, x=65, candidates=[75], end=130)]
    (directory / "verify_input_1_1_127_4_decode.bin").write_bytes(
        struct.pack("=8f", 15, 35, 45, 56 if name == "input_candidate" else 55, 127, 128, 129, 130))
    data = struct.pack("=4f", 15 if name == "input_real" else 65, 75, 131 if name == "input_stale" else 129, 130)
    if name != "input_missing":
        (directory / "verify_input_1_1_129_2_decode.bin").write_bytes(data[:-1] if name == "input_short" else data)
    try:
        verify_inputs(directory, row)
    except ValueError as error:
        require(INPUT_CASES[name] and INPUT_CASES[name] in str(error), str(error))
        row["expected_error"] = str(error)
    else:
        require(not INPUT_CASES[name], "missed input failure")


def verify_pages(path, layout, row):
    """/**
     * 在采样和回退之前逐位检查验证段的所有 K、V。被拒绝的后缀也必须与写页前一致。
     * @param path 当前侧独占的原始记录目录，单卡单请求、第一代上下文。
     * @param layout 从模型配置独立确定的层序、每卡 KV 头数和头宽。
     * @param row 按实际提交顺序保存保留位置和本次页表检查证据。
     */"""
    layers, (heads, width), *_ = layout
    full = [i for i, kind in enumerate(layers) if kind == "F"]
    runs = [(r["start"], 1 + len(r["candidates"]), r["end"]) for r in row["retention"]]
    files = [f"verify_kv_1_1_{start}_{count}_decode.bin" for start, count, _ in runs]
    require(full and runs and len(set(files)) == len(files) and
            {p.name for p in path.glob("verify_kv_*")} == set(files), "verify KV coverage")

    history = {}
    checked = row["verification_pages"] = []
    size = HEADER.size + 2 * heads * width
    for name, (start, count, keep) in zip(files, runs, strict=True):
        data = (path / name).read_bytes()
        require(len(data) == size * len(full) * count * 4, f"verify KV length {name}")
        pairs = {(layer, part, pos): {} for layer in full for part in range(2) for pos in range(start, start + count)}
        mapping = history.copy()
        for at in range(0, len(data), size):
            layer, part, pos, page, offset, capacity, h, d = HEADER.unpack_from(data, at)
            index = layer, part, pos
            source = page in (-1, -2)
            require(index in pairs and source not in pairs[index], f"verify KV identity {name} {index}")
            require((h, d) == (heads, width), f"verify KV shape {name} {index}")
            raw = data[at + HEADER.size:at + size]
            require(np.isfinite(np.frombuffer(raw, dtype=np.float16)).all(), f"non-finite KV {name} {index}")
            pairs[index][source] = raw
            if source:
                require(page == row["verification_source"], f"source layout {name} {index}")
                require((offset, capacity) == (pos - start, count), f"source offset {name} {index}")
                continue
            logical, within = divmod(pos, 128)
            require(0 <= page < capacity and offset == within, f"destination {name} {index}")
            require(mapping.setdefault(logical, page) == page, f"moved page {name} {index}")
        require(len(set(mapping.values())) == len(mapping), f"aliased pages {name}")

        for index, pair in pairs.items():
            require(pair[True] == pair[False], f"FP16 copy {name} {index}")
        checked.append(dict(start=start, width=count, kept=keep-start, page_map=mapping, exact_rows=len(pairs),
                            source_layout="HTD" if row["verification_source"] == -1 else "1THD"))
        history = {n: page for n, page in mapping.items() if n * 128 < keep}


def page_fixture(directory, name, row):
    """/** 两层、两头，用非连续页验证拒绝后重新申请新页和保留旧尾页两种情况。 */"""
    row["verification_source"] = -1 if name in ("map_full", "map_source") else -2
    start = 122 if name == "map_full" else 127
    keep = 128 if name == "map_reuse" else 129
    row["retention"] = [dict(start=start, end=min(keep, start + 6), candidates=[1] * 5),
                        dict(start=min(keep, start + 6), end=min(keep, start + 6) + 1, candidates=[2])]
    for step, record in enumerate(row["retention"]):
        begin = record["start"]
        count = 1 + len(record["candidates"])
        out = directory / f"verify_kv_1_1_{begin}_{count}_decode.bin"
        records = []
        for source in (True, False):
            for layer in (0, 2):
                for part in (0, 1):
                    for pos in range(begin, begin + count):
                        page = 6 if pos < 128 else (2 if step and name in ("map_reuse", "map_full") else 4)
                        header = [layer, part, pos, row["verification_source"] if source else page,
                                  pos-begin if source else pos % 128, count if source else 8, 2, 3]
                        values = np.arange(6, dtype=np.float16) + (pos + layer * 10 + part * 100)
                        if not step and source and name == "map_source":
                            header[4] += 1
                        if not source:
                            if name == "map_layer" and layer == 2:
                                header[3] = 1
                            if name == "map_past" and step:
                                header[3] = 2
                            if name == "map_alias":
                                header[3] = 6
                            if name == "map_capacity":
                                header[5] = 1
                            if name == "map_offset":
                                header[4] += 1
                            if name == "map_shape":
                                header[7] = 4
                            if name == "map_nan":
                                values[0] = np.nan
                            if (name == "map_key" and not part) or (name == "map_rejected" and part and pos == 132):
                                values[-1] += 1
                        records.append(HEADER.pack(*header) + values.astype(np.float16).tobytes())
        if name == "map_duplicate":
            records[-1] = records[-2]
        if name != "map_missing":
            out.write_bytes(b"".join(records) + (b"x" if name == "map_short" else b""))
    if name == "map_extra":
        (directory / "verify_kv_extra.bin").touch()
    try:
        verify_pages(directory, ("FLF", (2, 3)), row)
    except ValueError as error:
        require(PAGE_CASES[name] and PAGE_CASES[name] in str(error), str(error))
        row["expected_error"] = str(error)
    else:
        require(not PAGE_CASES[name], "missed KV failure")


def probe(args, directory, row, *, peer=False):
    """/** 只为本专项开启完整进度记录，使用正式生成入口和相同的分块限制。 */"""
    config = json.loads((args.model / "config.json").read_text())
    row["layout"] = cache_layout(config.get("text_config", config))
    # 负页号由写页前的实际形状产生。指定两例要求融合后按头排列，其余按位置直接写页。
    row["verification_source"] = -1 if row["case"] in ("tail_fit", "new_page") else -2
    return process.probe(args, directory, row, cases=DEVICE, progress=True)


def verify_rollback_copies(log, row):
    """/**
     * 按已提交前缀独立核对每次回退的快照序号和层数，拒绝漏报、错代或多余记录。
     * @param log 单卡执行器的原始标准错误文本，每次启动仅使用一个请求和一个代次。
     * @param row 已按真实输出验证保留长度的记录，保存复制结果供与普通 Decode 的数值对照分开判读。
     */"""
    copies = row["rollback_copies"] = []
    for line in log.splitlines():
        if not line.startswith("QWEN35_ROLLBACK_COPY "):
            continue
        handle, generation, start, slot, checked = map(int, line.split()[1:])
        copies.append(dict(handle=handle, generation=generation, start=start, slot=slot, checked=checked))
    expected = [dict(handle=1, generation=1, start=r["start"], slot=r["end"] - r["start"] - 1,
                     checked=2 * row["linear_layers"])
                for r in row["retention"] if r["end"] < r["start"] + len(r["candidates"]) + 1]
    require(copies == expected, f"rollback snapshot coverage: {copies} != {expected}")


def audit(directory, request, vocab, decode, row):
    """/** 先验证实际候选、保留长度和生成结果，再校验各层张量。 */"""
    process.audit(directory, request, vocab, decode, row)
    verify_rollback_copies((directory / "mtp" / "stderr.log").read_text(), row)
    verify_inputs(directory / "mtp", row)
    verify_pages(directory / "mtp", row["layout"], row)
    compare(directory, row["layout"], request["token_ids"], row)


def fixture(directory, name, row):
    """/** 模拟跨页验证、拒绝后续算和矩阵转置，单独破坏各类证据核对检查器结论。 */"""
    if name in INPUT_CASES:
        return input_fixture(directory, name, row)
    if name in PAGE_CASES:
        return page_fixture(directory, name, row)
    prompt = [5] * 127
    layout = ("FL", (1, 2), 4, (1, 2, 3))
    keep = 1 if name == "rejected" else 2
    row["retention"] = [dict(start=127, end=127 + keep, accepted=keep - 1,
                             candidates={"partial": [2, 6], "rejected": [6]}.get(name, [2]))]
    for label in ("eager", "mtp"):
        mixed = label == "mtp"
        path = directory / label
        path.mkdir()
        tokens = [1, 2, 3, 4][:keep + 2]
        if mixed and name in ("diverged", "no_match"):
            tokens[0 if name == "no_match" else keep] = 7
        row[label] = dict(token_ids=tokens)
        owner = bytes([1 + mixed]) * 16
        (path / "sample_1_1_1.bin").write_bytes(SAMPLE.pack(owner, tokens[0]))
        for start, end, phase in ranges(127, len(tokens), row["retention"] if mixed else None):
            hit = mixed and start == 127
            if hit and name == "missing":
                continue
            ids = (prompt + tokens)[start:end]
            if hit and name == "input":
                ids[-1] += 1
            with (path / trace(start, end, phase)).open("xb") as stream:
                stream.write(RANGE.pack(bytes(16) if hit and name == "owner" else owner,
                                        1, 1, start, end + (hit and name == "range")))
                stream.write(struct.pack(f"={len(ids)}I", *ids))
                for layer, kind in enumerate(layout[0]):
                    for part, fmt, head, shape in cache_parts(kind, layer, end, *layout[1:]):
                        value = np.arange(np.prod(shape), dtype=np.float16).reshape(shape)
                        if mixed and start >= 127 and name == "changed_" + part:
                            value.flat[(127 * 2) if kind == "F" else 0] += 1
                        if part == "K" and ((hit and name == "rewritten") or
                                            (not mixed and start == 127 and name == "reference")):
                            value.flat[0] += 1
                        if hit and name == "nan":
                            value.flat[0] = np.nan
                        if mixed and part == "state":
                            head = (*head[:-1], 9 if hit and name == "layout" else 1)
                            value = value.transpose(0, 2, 1)
                        stream.write(fmt.pack(*head))
                        data = value.tobytes()
                        stream.write(data[:-1] if part == "state" and hit and name == "short" else data)
                if hit and name == "tail":
                    stream.write(b"x")
    if name == "extra":
        (directory / "mtp/progress_extra.bin").touch()
    if name == "gap":
        row["retention"][0]["start"] += 1
    try:
        compare(directory, layout, prompt, row)
    except ValueError as error:
        if not FIXTURES[name] or FIXTURES[name] not in str(error):
            raise
        row["expected_error"] = str(error)
    else:
        stats = row["cache"]
        require(not FIXTURES[name], "missed fault")
        require(len(stats["skipped"]) == int(name == "diverged"), "unexpected skip")
        require((stats["rollback_coverage"] == "observed") == (name in ("partial", "rejected")), "rollback")
        if name.startswith("changed_"):
            require(stats["numeric_status"] == "WARNING" and stats["first_diff"]["part"] == name[8:], "numeric")
        else:
            require(stats["numeric_status"] == "PASS", "numeric")


if __name__ == "__main__":
    raise SystemExit(run_suite("Qwen3.5 单卡 MTP 有效前缀逐层对照",
                               (*FIXTURES, *PAGE_CASES, *INPUT_CASES), (), DEVICE, fixture, audit, probe=probe))

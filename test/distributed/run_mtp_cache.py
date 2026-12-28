#!/usr/bin/env python3
"""在 MTP 实际保留的位置逐层对照同输入历史的普通 Decode 缓存。"""

import json
import struct

import numpy as np

import run_mtp_process as process
from qwen35_batch import SAMPLE
from run_qwen35_batch import cache_layout, run_suite
from run_qwen35_graph import require
from run_qwen35_progress import RANGE, cache_parts, tensor

DEVICE = {"single": (5, 6, 1, 0), "page": (127, 8, 5, 0), "chunk": (129, 8, 3, 0)}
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
        for (layer, part), value in state.items():
            ref = reference[layer, part]
            delta = np.abs(value.astype(np.float32) - ref.astype(np.float32))
            count = int(np.count_nonzero(delta))
            stats["tensors"].append(dict(end=end, layer=layer, part=part, shape=value.shape, failed_elements=count,
                                         max_abs_error=float(delta.max()), mean_abs_error=float(delta.mean(dtype=np.float64)),
                                         numeric_status="WARNING" if count else "PASS"))
            if count and stats["first_diff"] is None:
                index = tuple(map(int, np.unravel_index((delta != 0).argmax(), delta.shape)))
                stats["first_diff"] = dict(end=end, layer=layer, part=part, index=index,
                                           ordinary=float(ref[index]), mtp=float(value[index]))
    compared = stats["compared_steps"]
    stats["rollback_compared"] = [pos for pos in stats["rollback_ends"] if pos in compared]
    stats["rollback_continued"] = [pos for pos in stats["rollback_compared"] if pos < compared[-1]]
    stats["rollback_coverage"] = "observed" if stats["rollback_continued"] else "SKIP"
    require(checks.intersection(compared), "no comparable verification")
    stats["numeric_status"] = "WARNING" if stats["first_diff"] else "PASS"


def probe(args, directory, row, *, peer=False):
    """/** 只为本专项开启完整进度记录，使用正式生成入口和相同的分块限制。 */"""
    config = json.loads((args.model / "config.json").read_text())
    row["layout"] = cache_layout(config.get("text_config", config))
    return process.probe(args, directory, row, cases=DEVICE, progress=True)


def audit(directory, request, vocab, decode, row):
    """/** 先验证实际候选、保留长度和生成结果，再校验各层张量。 */"""
    process.audit(directory, request, vocab, decode, row)
    compare(directory, row["layout"], request["token_ids"], row)


def fixture(directory, name, row):
    """/** 模拟跨页验证、拒绝后续算和矩阵转置，单独破坏各类证据核对检查器结论。 */"""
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
    raise SystemExit(run_suite("Qwen3.5 单卡 MTP 有效前缀逐层对照", FIXTURES, (), DEVICE, fixture, audit, probe=probe))

#!/usr/bin/env python3
"""普通 Decode 容量拒绝。检查同批真实回执、设备采样槽和前后各步的归属。"""
import math
import os
import re
import struct

from qwen35_batch import SAMPLE
from run_input_rejection import probe as host_probe
from run_process_tp import run_case, worker_result_lines
from run_qwen35_batch import run_suite
from run_qwen35_moe_forward import weights

HOST = ("decode_mixed", "decode_all", "decode_spare", "decode_guarded", "decode_draft",
        "decode_token", "decode_step", "decode_source", "decode_graph", "decode_expert",
        "decode_unknown", "decode_usage", "wire_decode_phase", "wire_decode_step", "wire_decode_pages")
DEVICE = ("decode_dense", "decode_moe", "moe_prefix_decode")
BAD = ("missing", "malformed", "wrong_owner", "bad_uuid", "extra_step", "old_generation", "change_context",
       "shared_context", "missing_map", "extra_map", "wrong_source", "wrong_target", "bad_token", "wrong_score",
       "not_finite", "bad_vocab", "changed_vocab", "lost_page", "advanced", "missing_first", "swapped",
       "changed_first", "changed_second", "changed_third", "early_stop", "extra_reply", "duplicate_record",
       "missing_reference", "wrong_reference", "extra_reference")
FIXTURES = ("valid_moe", "valid_dense", *BAD)


def audit(directory, name, lines, row):
    """/** 逐步核对同一行的控制应答、采样 ID、原始分数和槽位。被拒绝行只能留下首步。 */"""
    lines = worker_result_lines(lines)
    computed, pages = (130, 2) if name == "moe_prefix_decode" else (2, 1)
    if len(lines) != 7 or lines[3] != f"REJECT 2 {computed} {pages}" or lines[-1] != f"CHECKED {name}":
        raise ValueError("missing rejection, prior page or shutdown")
    vocab = int(lines[0].split()[-1])
    valid_vocab = vocab == 16 if name in ("decode_moe", "moe_prefix_decode") else 1003 < vocab <= 250000
    if not valid_vocab:
        raise ValueError("wrong model vocabulary")
    expected = {}
    for owner, line in zip((1, 2, 3), lines[:3]):
        token = int(line.split()[2])
        if line != f"FIRST {owner} {token} {vocab}":
            raise ValueError("wrong first sample")
        expected[owner, 1] = token
    for owner, line in zip((1, 3), lines[4:6]):
        second, third = map(int, line.split()[2:4])
        if line != f"CONTINUE {owner} {second} {third} {vocab}":
            raise ValueError("wrong continuation")
        expected[owner, 2], expected[owner, 3] = second, third

    root = directory / "samples"
    handles, seen, maps, references = {}, set(), set(), set()
    row.update(vocab=vocab, rejected=2, computed=computed, pages=pages, samples=[])
    for path in sorted(root.glob("sample_*.bin")):
        match = re.fullmatch(r"sample_([1-9][0-9]*)_1_([123])", path.stem)
        data = path.read_bytes()
        if not match or len(data) != SAMPLE.size + 4 * vocab:
            raise ValueError("bad sample frame or generation")
        key, token = SAMPLE.unpack_from(data)
        owner, handle, step = key[0], int(match[1]), int(match[2])
        pair = owner, step
        if (key[1:] != bytes(15) or pair in seen or expected.get(pair) != token or
                handles.setdefault(owner, handle) != handle):
            raise ValueError("foreign, duplicate or incorrect sample")
        seen.add(pair)
        scores = memoryview(data)[SAMPLE.size:].cast("f")
        if not all(map(math.isfinite, scores)) or token != max(range(vocab), key=scores.__getitem__):
            raise ValueError("invalid greedy decision for recorded logits")

        mapping = root / f"mapping_{handle}_1_{step}.txt"
        slot = owner - 1
        source = -1 if step == 1 else slot
        if not mapping.is_file() or mapping.read_text() != f"{source} {slot}\n":
            raise ValueError("changed source or target slot")
        maps.add(mapping)
        reference = root / f"reference_{handle}_1_{step}.bin"
        if not reference.is_file() or reference.read_bytes() != SAMPLE.pack(key, token):
            raise ValueError("missing or mismatched CPU sampling evidence")
        references.add(reference)
        row["samples"].append(dict(owner=owner, context=handle, step=step, token=token, source=source, slot=slot))
    if (seen != set(expected) or len(set(handles.values())) != 3 or set(root.glob("mapping_*.txt")) != maps or
            set(root.glob("reference_*.bin")) != references):
        raise ValueError("missing evidence, shared context or extra mapping")


def fixture(directory, case, row):
    """/** 每次修改一个证据，离线验证判读能发现请求错配、丢页和越界行再次采样。 */"""
    name = "decode_dense" if case == "valid_dense" else "decode_moe"
    vocab = 1024 if name == "decode_dense" else 16
    lines = [f"FIRST {owner} {owner} {vocab}" for owner in (1, 2, 3)]
    lines += ["REJECT 2 2 1", f"CONTINUE 1 4 7 {vocab}", f"CONTINUE 3 6 9 {vocab}", f"CHECKED {name}"]
    root = directory / "samples"
    root.mkdir()
    for owner in (1, 2, 3):
        count = 3 if owner != 2 else (2 if case == "extra_step" else 1)
        for step in range(1, count + 1):
            token = owner + (step - 1) * 3
            handle = 1 if case == "shared_context" and owner == 2 else owner
            epoch = 1
            slot = owner - 1
            source = -1 if step == 1 else slot
            key = bytes([owner]) + bytes(15)
            scores = [0.] * vocab
            scores[token] = 1.
            target = (owner, step) == (3, 2)
            if target:
                if case == "missing":
                    continue
                if case == "wrong_owner":
                    key = bytes([2]) + bytes(15)
                if case == "bad_uuid":
                    key = key[:-1] + b"x"
                if case == "old_generation":
                    epoch = 2
                if case == "change_context":
                    handle = 4
                if case == "wrong_source":
                    source -= 1
                if case == "wrong_target":
                    slot -= 1
                if case == "bad_token":
                    token = vocab
                if case == "wrong_score":
                    scores[0] = 2.
                if case == "not_finite":
                    scores[1] = float("nan")
            stem = f"{handle}_{epoch}_{step}"
            data = SAMPLE.pack(key, token) + struct.pack(f"={vocab}f", *scores)
            (root / f"sample_{stem}.bin").write_bytes(data[:-1] if target and case == "malformed" else data)
            if not target or case != "missing_reference":
                check = 0 if target and case == "wrong_reference" else token
                (root / f"reference_{stem}.bin").write_bytes(SAMPLE.pack(key, check))
            if not target or case != "missing_map":
                (root / f"mapping_{stem}.txt").write_text(f"{source} {slot}\n")
            if target and case == "duplicate_record":
                (root / "sample_5_1_2.bin").write_bytes(data)
    if case == "extra_reference":
        (root / "reference_2_1_2.bin").write_bytes(SAMPLE.pack(bytes([2]) + bytes(15), 1))
    if case == "extra_map":
        (root / "mapping_2_1_2.txt").write_text("1 1\n")
    changes = {"bad_vocab": (0, "FIRST 1 1 12"), "changed_vocab": (4, "CONTINUE 1 4 7 17"),
               "lost_page": (3, "REJECT 2 2 0"), "advanced": (3, "REJECT 2 3 1"),
               "changed_first": (1, "FIRST 2 0 16"), "changed_second": (4, "CONTINUE 1 2 7 16"),
               "changed_third": (5, "CONTINUE 3 6 8 16")}
    if case in changes:
        index, lines_value = changes[case]
        lines[index] = lines_value
    elif case == "swapped":
        lines[4], lines[5] = lines[5], lines[4]
    elif case == "missing_first":
        lines.pop(0)
    elif case == "early_stop":
        lines.pop()
    elif case == "extra_reply":
        lines.insert(5, "CONTINUE 2 5 8 16")
    (directory / "replies.txt").write_text("\n".join(lines) + "\n")
    try:
        audit(directory, name, lines, row)
    except ValueError as error:
        if case not in BAD:
            raise
        row["detected"] = str(error)
        return
    if case in BAD:
        raise ValueError(f"accepted {case}")


def probe(args, directory, row, *, peer=False):
    """/** 调用已构建的进程检查器。稠密型使用外部权重，MoE 独立生成小模型。 */"""
    name = row["case"]
    if name in HOST:
        return host_probe(args, directory, row, peer=peer)
    build = args.build.resolve()
    model = args.model.resolve()
    if name in ("decode_moe", "moe_prefix_decode"):
        weights(directory, "packed")
        model = directory / "model"
    (directory / "samples").mkdir()
    command = [str(build / "weaveinfer_input_rejection_check"), name, str(build / "weaveinfer_tp_worker"), str(model)]
    env = dict(os.environ, WEAVEINFER_EXECUTOR_SAMPLE_TRACE_DIR=str(directory / "samples"))
    result = row["native"] = run_case(name, command, directory, 900, parse_json=False, environment=env)
    if result["status"] != "PASS":
        raise ValueError(f"decode isolation failed {name}")
    return name, (directory / f"{name}.stdout.log").read_text().splitlines()


if __name__ == "__main__":
    raise SystemExit(run_suite("单卡 Decode 容量拒绝与同批续算", FIXTURES, HOST, DEVICE, fixture,
                               audit, probe=probe, device_warmup=0))

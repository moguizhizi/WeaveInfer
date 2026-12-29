#!/usr/bin/env python3
"""检查单卡贪心采样槽的写入、续算读取和跨代复用，正式用例沿用混排与独立执行对照。"""

import sys

from qwen35_batch import MIXED, OWNERS, RETIRED, SAMPLE, SOLO, audit
from run_qwen35_batch import LAYOUT, fixture, run_suite
from sampling_evidence import RECORD

HOST = ("slot_order", "slot_resume", "slot_reentry", "slot_alias", "slot_overflow", "slot_storage",
        "slot_stale", "slot_repeat", "slot_skip", "slot_zero", "slot_unready", "slot_count",
        "slot_finish_prefill", "slot_finish_alias", "slot_finish_base", "slot_finish_token")
FIXTURES = {"valid": "", "alternate": "", "missing": "missing mapping", "extra": "unexpected mapping",
            "wrong_step": "missing mapping", "wrong_generation": "missing mapping", "alias": "occupied slot",
            "out_of_range": "invalid slot", "prefill_read": "unexpected source", "cross_read": "unexpected source",
            "moved": "changed slot", "stale_read": "unexpected source", "truncated": "invalid mapping",
            "wrong_input": "wrong forward input", "cpu_missing": "missing CPU reference",
            "cpu_extra": "unexpected CPU reference", "cpu_wrong_id": "CPU reference mismatch",
            "cpu_wrong_owner": "wrong CPU reference identity", "cpu_short": "missing CPU reference",
            "cpu_wrong_generation": "missing CPU reference", "cpu_wrong_step": "missing CPU reference",
            "params_missing": "missing sampling record", "params_short": "missing sampling record",
            "params_extra": "unexpected sampling record"}
# 只修改一项数据，保留文件名与正确输出，确保参数错位不会被相同的贪心 ID 掩盖。
CORRUPT = {"params_owner": (0, bytes([2])), "params_generation": (1, 1), "params_context": (2, 2),
           "params_step": (3, 2), "params_temperature": (4, 0.125), "params_top_k": (5, 3),
           "params_top_p": (6, 0.875), "params_old_seed": (7, 0), "params_peer_seed": (7, 17)}
FIXTURES.update(dict.fromkeys(CORRUPT, "wrong sampling record"))


def check_device(directory, layout, vocab, decode, row):
    """/**
     * 逐轮核对设备读写位置和实际前向 ID，按回收边界解除占用，避免把上下文号当作设备下标。
     * @param directory 含进程组回执、Worker 采样和执行器实际输入证据的目录。
     * @param layout 模型的混合层布局。
     * @param vocab 词表有效大小。
     * @param decode 按本次模型的词表解码输出。
     * @param row 保存逐步映射、采样分数、生成结果和缓存比对。
     */"""
    expected, references, live = set(), set(), {}
    records = row["device_slots"] = []
    for turn, batch in enumerate(MIXED + SOLO):
        if turn in RETIRED:
            del live[RETIRED[turn]]
        for ctx, start, count in batch:
            tag, generation, length = OWNERS[ctx]
            if start + count < length:
                continue
            step = start + count - length + 1
            path = directory / f"mapping_{ctx}_{generation}_{step}.txt"
            expected.add(path.name)
            if not path.is_file():
                raise ValueError(f"missing mapping {path.name}")
            fields = path.read_text().split()
            if len(fields) != 2:
                raise ValueError(f"invalid mapping {path.name}")
            source, slot = map(int, fields)
            records.append(dict(turn=turn, context=ctx, generation=generation, step=step, source=source, slot=slot))
            if not 0 <= slot < 2:
                raise ValueError(f"invalid slot {path.name}")
            if source != (-1 if start < length else live[ctx]):
                raise ValueError(f"unexpected source {path.name}")
            if ctx in live and live[ctx] != slot:
                raise ValueError(f"changed slot {path.name}")
            if ctx not in live and slot in live.values():
                raise ValueError(f"occupied slot {path.name}")
            live[ctx] = slot

            cpu = directory / f"reference_{ctx}_{generation}_{step}.bin"
            references.add(cpu.name)
            if not cpu.is_file() or cpu.stat().st_size != SAMPLE.size:
                raise ValueError(f"missing CPU reference or wrong size {cpu.name}")
            owner, ref = SAMPLE.unpack(cpu.read_bytes())
            if owner != bytes([tag]) + bytes(15):
                raise ValueError(f"wrong CPU reference identity {cpu.name}")
            with (directory / f"sample_{ctx}_{generation}_{step}.bin").open("rb") as stream:
                gpu_owner, token = SAMPLE.unpack(stream.read(SAMPLE.size))
            records[-1].update(cpu_reference=ref, gpu_token=token)
            if gpu_owner != owner or ref != token:
                raise ValueError(f"CPU reference mismatch {cpu.name}")
    if {path.name for path in directory.glob("mapping_*")} != expected:
        raise ValueError("unexpected mapping")
    if {path.name for path in directory.glob("reference_*")} != references:
        raise ValueError("unexpected CPU reference")
    audit(directory, layout, vocab, decode, row)


def check_fixture(directory, name, row):
    """/**
     * 构造双槽读写证据，验证位置可互换、来源不可互换以及错误代次和证据缺失的拒绝行为。
     * @param directory 本用例独占的证据目录。
     * @param name 每次仅注入一个故障。
     * @param row 记录实际拒绝原因或完整对照结果。
     */"""
    fixture(directory, "input" if name == "wrong_input" else "complete")
    params = directory / "sampling_3_2_1.bin"
    if name in CORRUPT:
        values = list(RECORD.unpack(params.read_bytes()))
        index, replacement = CORRUPT[name]
        values[index] = replacement
        params.write_bytes(RECORD.pack(*values))
    elif name == "params_missing":
        params.unlink()
    elif name == "params_short":
        params.write_bytes(params.read_bytes()[:-1])
    elif name == "params_extra":
        (directory / "sampling_3_2_3.bin").write_bytes(params.read_bytes())

    for path in directory.glob("sample_*.bin"):
        with path.open("rb") as stream:
            header = stream.read(SAMPLE.size)
        dest = path.with_name(path.name.replace("sample_", "reference_"))
        if path.name == "sample_3_2_1.bin":
            owner, token = SAMPLE.unpack(header)
            if name == "cpu_missing":
                continue
            if name == "cpu_extra":
                (directory / "reference_9_1_1.bin").write_bytes(header)
            elif name == "cpu_wrong_id":
                header = SAMPLE.pack(owner, token + 1)
            elif name == "cpu_wrong_owner":
                header = SAMPLE.pack(bytes(16), token)
            elif name == "cpu_short":
                header = header[:-1]
            elif name == "cpu_wrong_generation":
                dest = directory / "reference_3_1_1.bin"
            elif name == "cpu_wrong_step":
                dest = directory / "reference_3_2_3.bin"
        dest.write_bytes(header)

    for ctx, steps in enumerate((3, 3, 2, 3, 3, 2), 1):
        slot = int(ctx == 2) ^ int(name == "alternate")
        for step in range(1, steps + 1):
            generation = OWNERS[ctx][1]
            source, dest = (-1 if step == 1 else slot), slot
            if ctx == 2 and step == 1:
                if name == "alias":
                    dest = 0
                elif name == "prefill_read":
                    source = 1
            if ctx == 2 and step == 2:
                if name == "cross_read":
                    source = 0
                elif name == "moved":
                    dest = 0
            if ctx == 3 and step == 1:
                if name == "missing":
                    continue
                if name == "wrong_generation":
                    generation -= 1
                elif name == "wrong_step":
                    step += 9
                elif name == "out_of_range":
                    dest = 2
                elif name == "stale_read":
                    source = 0
            record = str(source) if name == "truncated" and ctx == 6 and step == 2 else f"{source} {dest}"
            (directory / f"mapping_{ctx}_{generation}_{step}.txt").write_text(record + "\n")
    if name == "extra":
        (directory / "mapping_9_2_1.txt").touch()

    expected = FIXTURES[name]
    try:
        check_device(directory, LAYOUT, 4096, str, row)
    except ValueError as error:
        if not expected or expected not in str(error):
            raise
        row["rejected"] = str(error)
    else:
        if expected:
            raise AssertionError(f"accepted invalid device mapping {name}")


if __name__ == "__main__":
    sys.exit(run_suite("单卡设备采样槽与 Decode 输入映射", FIXTURES, HOST, ("tp1_device_mapping",),
                       check_fixture, check_device))

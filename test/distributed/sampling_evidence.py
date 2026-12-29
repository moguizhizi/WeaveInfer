"""按测试计划独立核对 Worker 从本代活动请求中读取的采样参数。"""

import struct

# UUID、代次、本卡上下文、生成步、温度、Top-K、Top-P、种子。固定小端，与宿主 ABI 无关。
RECORD = struct.Struct("<16sQQQdIdI")


def record(tag, generation, context, step, top_k, top_p, seed):
    """/** 测试 UUID 仅首字节非零，期望的温度总为零。返回诊断文件名及其完整预期内容。 */"""
    return (f"sampling_{context}_{generation}_{step}.bin",
            RECORD.pack(bytes([tag]), generation, context, step, 0.0, top_k, top_p, seed))


def audit_sampling(directory, expected, row):
    """/**
     * 逐字节核对每次采样的身份与参数。中间重算段、已归还请求不得产生额外记录。
     * @param directory 单个用例独占的 Worker 诊断目录。
     * @param expected 按提交顺序生成的文件名和内容，禁止重复的上下文、代次及步号组合。
     * @param row 在报告中保留逐步实际值，原始证据保留在本次运行目录。
     */"""
    seen = set()
    records = row["sampling_parameters"] = []
    for name, wanted in expected:
        if name in seen:
            raise ValueError(f"duplicate sampling step {name}")
        seen.add(name)
        path = directory / name
        if not path.is_file() or len(wanted) not in (RECORD.size, RECORD.size + 8) or path.stat().st_size != len(wanted):
            raise ValueError(f"missing sampling record or wrong size {name}")
        actual = path.read_bytes()
        if actual != wanted:
            raise ValueError(f"wrong sampling record {name} expected={wanted.hex()} actual={actual.hex()}")
        uuid, generation, context, step, temperature, top_k, top_p, seed = RECORD.unpack_from(actual)
        records.append(dict(uuid=uuid.hex(), generation=generation, context=context, step=step,
                            temperature=temperature, top_k=top_k, top_p=top_p, seed=seed))
        if len(actual) > RECORD.size:
            records[-1]["repeat_penalty"] = struct.unpack_from("<d", actual, RECORD.size)[0]
    if {p.name for p in directory.glob("sampling_*")} != seen:
        raise ValueError("unexpected sampling record")

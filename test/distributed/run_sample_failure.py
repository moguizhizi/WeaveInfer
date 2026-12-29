#!/usr/bin/env python3
"""验证普通 TP 组从非法分数到下一个独立采样请求的设备结果与逐卡证据。"""
import math
import struct

from run_device_sampling import choose, draws
from run_sampling_group import RECORD, NO_DRAW
from run_vocabulary_logits import pack, run_suite

INVALID = 2**32 - 1
MODES = ("broadcast_failure_greedy", "broadcast_failure_random")
CPU_MODE = "broadcast_failure_cpu"
FP32_MAX = float.fromhex("0x1.fffffep+127")
FIRST_SCORE = {16: math.nan, 17: math.inf, 19: -math.inf, 21: -FP32_MAX, 23: FP32_MAX}
FAULTS = {"wrong_reject": "sample outcome", "token_zero": "sample outcome", "stale": "sample outcome",
          "missing_peer": "result_1.bin", "lost_marker": "score layout", "wrong_next": "sample outcome",
          "draw": "sampler metadata", "peer_draw": "sampler metadata", "peer_sample": "sampler metadata",
          "short": "result length", "missing_record": "sampler length", "bad_next_score": "score layout"}


def matrix(devices):
    """/** 末卡实际分片提供非法分数或有限极值。CPU 参考广播仅用于多卡。 */"""
    cases = [((world, vocab, 2, 2), mode, None) for world in (1, 2, 4) if not devices or world <= len(devices)
             for vocab in FIRST_SCORE for mode in MODES]
    # 根卡 CPU 路径分别检查原始非有限、惩罚乘法和除法溢出。
    cases.extend(((world, vocab, 2, 2), CPU_MODE, None) for world in (2, 4)
                 if not devices or world <= len(devices) for vocab in (17, 21, 23))
    if not devices:
        cases.extend(((2, 17, 2, 2), MODES[1], fault) for fault in FAULTS)
    return cases


def prepare(directory, world, vocab, pad, rows):
    """/** 首请求的末列直接非法或经惩罚溢出，第二个请求无历史。填充不参与抽样。 */"""
    if rows != 2:
        raise ValueError("expected two requests")
    reference = [[float(i % 3) for i in range(vocab - 1)] + [FIRST_SCORE[vocab]],
                 [-float(i) for i in range(vocab - 1)] + [0.25]]
    (directory / "reference.bin").write_bytes(b"".join(map(pack, reference)))
    first = 0
    for rank in range(world):
        last = first + vocab // world + (rank < vocab % world)
        data = b"".join(pack(scores[first:last] + [999.] * pad) for scores in reference)
        (directory / f"input_{rank}.bin").write_bytes(data)
        first = last
    return reference


def expected(scores, mode):
    """/** 第二个请求使用独立随机流，首个请求的无效结果无权消耗该流。 */"""
    greedy = mode == MODES[0]
    bits = next(draws(42, 1))
    token = choose(scores, dict(temperature=0 if greedy else 1, top_k=3, top_p=0.61), bits)[0]
    return (NO_DRAW if greedy else bits), token


def simulate(directory, world, vocab, pad, rows, mode, fault):
    """/** 合成检查器记录供本地判定，按用例修改一项证据。 */"""
    reference = (directory / "reference.bin").read_bytes()
    bits, token = expected(struct.unpack_from(f"={vocab}f", reference, 4 * vocab), mode)
    for rank in range(world):
        result, sampler = bytearray(), bytearray()
        for i, value in enumerate((INVALID, token)):
            record = [1, int(rank == 0), 4096 if not rank else 0, rank, value, bits if not rank else NO_DRAW]
            if not rank and fault == "draw" and i:
                record[5] ^= 1
            if rank and not i:
                if fault == "peer_draw":
                    record[5] = bits
                if fault == "peer_sample":
                    record[1] = 1
                if fault == "wrong_reject":
                    record[4] = 1
                if fault == "token_zero":
                    value = 0
            if rank and i:
                if fault == "stale":
                    value = INVALID
                if fault == "wrong_next":
                    value ^= 1
            sampler.extend(RECORD.pack(*record))
            result.extend(struct.pack("=I", value) + reference[4 * vocab * i:4 * vocab * (i + 1)])
        if rank and fault == "lost_marker":
            result[4 * vocab:4 * vocab + 4] = pack([1.])
        if rank and fault == "bad_next_score":
            result[-1] ^= 1
        if rank and fault == "short":
            result.pop()
        if rank and fault == "missing_record":
            sampler.pop()
        if not (rank and fault == "missing_peer"):
            (directory / f"result_{rank}.bin").write_bytes(result)
        (directory / f"sampler_{rank}.bin").write_bytes(sampler)


def verify(directory, world, reference, mode, row):
    """/** 逐位核对搬运的 FP32 数据和两次结果，拒绝项只允许专用异常，独立项按固定种子精确比对。 */"""
    bits, token = expected(reference[1], mode)
    stride = (len(reference[1]) + 1) * 4
    errors = []
    row.update(expected_token=token, seed=42, rank_records=[])
    if math.isfinite(reference[0][-1]):
        penalty = 2.0 if reference[0][-1] < 0 else 0.5
        row.update(repeat_penalty=penalty, history=[[len(reference[0]) - 1], []])
    for rank in range(world):
        data = (directory / f"result_{rank}.bin").read_bytes()
        sampler = (directory / f"sampler_{rank}.bin").read_bytes()
        if len(data) != stride * 2:
            raise ValueError(f"result length rank={rank}")
        if len(sampler) != RECORD.size * 2:
            raise ValueError(f"sampler length rank={rank}")
        for i, record in enumerate(RECORD.iter_unpack(sampler)):
            step, role, size, slot, value, draw = record
            result = struct.unpack_from("=I", data, i * stride)[0]
            row["rank_records"].append(dict(rank=rank, request=i + 1, token=result, sampler=role, draw=draw))
            raw = data[i * stride + 4:(i + 1) * stride]
            if raw != pack(reference[i]):
                raise ValueError(f"score layout rank={rank} request={i + 1}")
            actual = struct.unpack(f"={len(reference[i])}f", raw)
            errors.extend(abs(x - y) for x, y in zip(reference[i], actual) if math.isfinite(x))
            if value != result or result != (token if i else INVALID):
                raise ValueError(f"sample outcome rank={rank} request={i + 1}")
            if (step, role, bool(size), slot, draw) != (1, int(rank == 0), rank == 0, rank, NO_DRAW if rank else bits):
                raise ValueError(f"sampler metadata rank={rank} request={i + 1}")
    row.update(compared_finite_elements=len(errors), max_abs_error=max(errors), abs_threshold=0.0,
               mean_abs_error=math.fsum(errors) / len(errors), failed_elements=sum(e > 0 for e in errors),
               numeric_status="WARNING" if any(errors) else "PASS")


if __name__ == "__main__":
    raise SystemExit(run_suite("非法分数广播及下一独立请求采样", matrix, FAULTS, simulate, verify,
                               prepare_inputs=prepare))

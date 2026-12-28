#!/usr/bin/env python3
"""核对普通 TP 广播及独立采样的执行卡、随机流、排序区和各卡结果。"""
import struct
import sys

from run_device_sampling import choose, draws
from run_vocabulary_logits import pack, run_suite, verify as verify_scores

RECORD = struct.Struct("=6Q")
NO_DRAW = 2**64 - 1
SHAPES = [(2, 16, 0, 3), (2, 17, 3, 3), (4, 256, 1, 3), (4, 1001, 0, 3)]
MODES = ("broadcast_greedy", "broadcast_initial", "broadcast_resume", "independent_resume")
FAULTS = {"extra_draw": "draw", "extra_sampler": "role", "peer_scratch": "workspace", "wrong_slot": "slot",
          "short": "length", "missing": "sampler_1.bin", "wrong_token": "sample ID",
          "stale": "step", "lost_root": "role", "wrong_root_draw": "draw"}


def matrix(devices):
    cases = [(shape, mode, None) for shape in SHAPES if not devices or shape[0] <= len(devices) for mode in MODES]
    if not devices:
        cases += [(SHAPES[1], "broadcast_resume", fault) for fault in FAULTS]
    return cases


def expected(scores, mode):
    """从原始请求种子重放已接受的前缀。贪心和仅接收的卡不持有随机状态。"""
    accepted = 7 if mode.endswith("_resume") else 0
    greedy = mode.endswith("_greedy")
    params = dict(temperature=0 if greedy else 1, top_k=3, top_p=0.61)
    bits = list(draws(42, accepted + len(scores)))[accepted:]
    ids = [choose(values, params, b)[0] for values, b in zip(scores, bits)]
    return accepted, [NO_DRAW] * len(scores) if greedy else bits, ids


def simulate(directory, world, vocab, pad, rows, mode, fault):
    """按实际分片文件重组输入，模拟每个 Rank 的记录，只破坏指定字段。"""
    scores = [[] for _ in range(rows)]
    for rank in range(world):
        count = vocab // world + (rank < vocab % world)
        data = (directory / f"input_{rank}.bin").read_bytes()
        for i in range(rows):
            scores[i].extend(struct.unpack_from(f"={count}f", data, 4 * i * (pad + count)))
    accepted, bits, ids = expected(scores, mode)
    for rank in range(world):
        active = rank == 0 or mode == "independent_resume"
        records, output = bytearray(), bytearray()
        for i in range(rows):
            token = ids[i]
            fields = [accepted + i + 1, int(active), 4096 if active else 0, rank, token, bits[i] if active else NO_DRAW]
            if rank == 1 and i == 1:
                if fault == "extra_draw":
                    fields[5] = bits[i]
                elif fault == "extra_sampler":
                    fields[1] = 1
                elif fault == "peer_scratch":
                    fields[2] = 4096
                elif fault == "wrong_slot":
                    fields[3] = 0
                elif fault == "wrong_token":
                    token ^= 1
                elif fault == "stale":
                    fields[0] -= 1
            if rank == 0 and i == 0:
                if fault == "lost_root":
                    fields[1] = 0
                elif fault == "wrong_root_draw":
                    fields[5] ^= 1
            records.extend(RECORD.pack(*fields))
            output.extend(struct.pack("=I", token) + pack(scores[i]))
        (directory / f"sampler_{rank}.bin").write_bytes(records)
        (directory / f"result_{rank}.bin").write_bytes(output)
    path = directory / "sampler_1.bin"
    if fault == "missing":
        path.unlink()
    elif fault == "short":
        path.write_bytes(path.read_bytes()[:-1])


def verify(directory, world, reference, mode, row):
    """按步核对每卡实际角色、排序分配与抽样整数。ID 不允许按候选集降级接受。"""
    accepted, bits, ids = expected(reference, mode)
    verify_scores(directory, world, reference, mode, row, ids)
    row["sampling_records"] = []
    for rank in range(world):
        data = (directory / f"sampler_{rank}.bin").read_bytes()
        if len(data) != len(reference) * RECORD.size:
            raise ValueError(f"sampler length rank={rank}")
        active = mode == "independent_resume" or rank == 0
        for i, record in enumerate(RECORD.iter_unpack(data)):
            step, samples, workspace, slot, token, draw = record
            row["sampling_records"].append(dict(rank=rank, step=step, sampler=samples, bytes=workspace,
                                                slot=slot, token=token, bits=None if draw == NO_DRAW else draw))
            checks = {"step": step == accepted + i + 1, "role": samples == int(active),
                      "workspace": bool(workspace) == active, "slot": slot == rank, "ID": token == ids[i],
                      "draw": draw == (bits[i] if active else NO_DRAW)}
            for label, passed in checks.items():
                if not passed:
                    raise ValueError(f"wrong {label} on rank={rank}, row={i}, record={record}")


if __name__ == "__main__":
    sys.exit(run_suite("TP 采样职责与结果广播", matrix, FAULTS, simulate, verify, sizes=(2, 4)))

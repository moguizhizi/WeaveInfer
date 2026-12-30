#!/usr/bin/env python3
"""M3-X2。以 Qwen3.5-4B 的实际首 Token 分层复核第二步的全词表条件分布。"""

from collections import Counter, defaultdict
import json
import random
import shutil

import numpy as np

from qwen35_batch import SAMPLE
from run_mtp_distribution import ALPHA, GROUPS, SIMULATIONS, SIZE, fresh_seeds, paired_samples
from run_qwen35_batch import run_suite
from run_qwen35_graph import require

VOCAB, SEED, SIM_SEED = 248320, 20270101, 7033


def probe(args, directory, row, *, peer=False):
    """/**
     * 检查实测路径和跟踪所需空间，使用独立于合成用例的配对种子。
     * @param args 正式进程构建和 4B 权重目录。
     * @param directory 运行目录，容纳普通生成的三步 FP32 目标分数。
     * @param row 保存两种模式的逐请求原始证据。
     * @param peer 套件的多卡开关，本项只用单卡。
     * @return 空元组，验证器通过证据文件和 row 获取数据。
     */"""
    model = args.model.resolve()
    config = json.loads((model / "config.json").read_text())
    text = config.get("text_config", config)
    require(config["model_type"] == "qwen3_5" and text["hidden_size"] == 2560 and text["vocab_size"] == VOCAB,
            "expected Qwen3.5-4B")
    trace_bytes = GROUPS * SIZE * 3 * (VOCAB * 4 + SAMPLE.size)
    require(shutil.disk_usage(directory).free >= trace_bytes + (17 << 30), "insufficient trace and reserve space")
    row.update(group_size=SIZE, groups=GROUPS, simulations=SIMULATIONS, threshold=ALPHA, seed=SEED,
               simulation_seed=SIM_SEED, vocab=VOCAB, trace_bytes=trace_bytes,
               prefix=[(7919 * i + 71) % 32000 for i in range(127)])

    used = set(fresh_seeds())
    used.update(random.Random(20261230).sample(range(1, 2**31 - 1), 1024))
    rng, seeds = random.Random(SEED), []
    while len(seeds) < GROUPS * SIZE:
        seed = rng.randrange(1, 2**31 - 1)
        if seed not in used:
            seeds.append(seed)
            used.add(seed)
    return paired_samples(args, directory, row, model, "qwen35_process_tp1_eager", VOCAB, seeds)


def targets(directory, samples):
    """/**
     * 核对每个普通样本第二步的 UUID、输出和全词表。每个首 Token 只保留一份路径索引。
     * @param directory 普通采样证据目录。
     * @param samples 同次会话的原始回复。
     * @return 首 Token 到参考分数文件的映射，相同历史有不同分数时拒绝合并。
     */"""
    pending = {s["uuid"]: s["tokens"] for s in samples}
    require(len(pending) == len(samples), "duplicate ordinary request")
    paths = {}
    for path in directory.glob("sample_*_1_2.bin"):
        raw = path.read_bytes()
        key, token = SAMPLE.unpack_from(raw)
        first, second, _ = pending.pop(key.hex())
        require(token == second and len(raw) == SAMPLE.size + VOCAB * 4, "invalid second-step sample")
        if first in paths:
            require(raw[SAMPLE.size:] == paths[first].read_bytes()[SAMPLE.size:], "inconsistent history")
        else:
            paths[first] = path
    require(not pending, "incomplete ordinary samples")
    return paths


def pearson(draws, probabilities):
    """/**
     * 用 sum(count² / expected) - n 计算每行的完整 Pearson 统计量，避免分配行数乘词表大小的计数表。
     * @param draws 形状 [重复次数, 层内样本数] 的第二步 Token ID，整数。
     * @param probabilities 单个首 Token 对应的全词表 FP64 概率。
     * @return 每行一个统计量，零计数项也通过归一化总量参与。
     */"""
    rows, n = draws.shape
    if n == 1:
        return 1.0 / probabilities[draws[:, 0]] - 1.0
    indices, counts = np.unique(draws + np.arange(rows, dtype=np.int64)[:, None] * VOCAB, return_counts=True)
    terms = counts.astype(np.float64) ** 2 / (n * probabilities[indices % VOCAB])
    return np.bincount(indices // VOCAB, weights=terms, minlength=rows) - n


def fit(paths, pairs):
    """/**
     * 按观测到的首 Token 固定层内样本数，每次只读一层的目标分数，两种路径共用模拟零分布。
     * @param paths 按首 Token 索引的普通生成第二步分数文件。
     * @param pairs 每层配对的普通采样及随机 MTP 第二步 Token。
     * @return 两组 Pearson 统计量、超过或等于实测值的次数和蒙特卡洛 p 值。
     */"""
    rng = np.random.default_rng(SIM_SEED)
    observed, simulated = np.zeros(2), np.zeros(SIMULATIONS)
    require(paths.keys() == pairs.keys(), "mismatched strata")
    for first, layer in sorted(pairs.items()):
        scores = np.fromfile(paths[first], dtype=np.float32, offset=SAMPLE.size).astype(np.float64)
        weights = np.exp(scores - scores.max())
        probabilities = weights / weights.sum()
        require(np.all(probabilities > 0) and np.all(np.isfinite(probabilities)), "invalid target")
        observed += pearson(np.asarray(layer, dtype=np.int64).T, probabilities)
        cdf = np.cumsum(probabilities)
        cdf /= cdf[-1]
        n = len(layer)
        block = max(1, 131072 // n)
        for begin in range(0, SIMULATIONS, block):
            view = simulated[begin:begin + block]
            draws = np.searchsorted(cdf, rng.random((view.size, n)), side="right")
            view += pearson(draws, probabilities)

    tests = {}
    for mode, statistic in zip(("reference", "mtp"), observed, strict=True):
        exceed = int(np.count_nonzero(simulated >= statistic))
        tests[mode] = dict(statistic=float(statistic), exceed=exceed, p_value=(1 + exceed) / (1 + SIMULATIONS))
    return tests


def audit(directory, row):
    """/**
     * 用验证记录辨别真实接受和拒绝，按配对请求核对缓存提交位置及历史，最后执行预先确定的分布检验。
     * @param directory 单卡正式会话日志目录。
     * @param row 写入分组计数、接受与拒绝数、实际分层数和两项检验结果。
     */"""
    ref, mtp = row["reference"], row["mtp"]
    logs = (directory / "mtp/native.stderr.log").read_text().splitlines()
    records = [list(map(int, s.split()[1:])) for s in logs if s.startswith("QWEN35_MTP ")]
    require(len(records) == len(ref) == len(mtp) == GROUPS * SIZE and len({s["uuid"] for s in mtp}) == len(mtp),
            "missing predictions or duplicate request")
    length = len(row["prefix"])
    pairs = defaultdict(list)
    for a, b, record in zip(ref, mtp, records, strict=True):
        context, gen, step, start, end, pages, draft_kv, first, candidate = record
        require(context > 0 and (gen, step, start) == (1, 2, length) and end in (length + 1, length + 2)
                and pages == (end + 127) // 128 and draft_kv == end - 1, "invalid commit")
        require(a["seed"] == b["seed"] and a["tokens"][0] == b["tokens"][0] == first, "unpaired histories")
        b.update(context=context, candidate=candidate, accepted=end == length + 2)
        require(0 <= candidate < VOCAB and b["accepted"] == (b["tokens"][1] == candidate), "candidate mismatch")
        pairs[first].append((a["tokens"][1], b["tokens"][1]))
    require(len({s["context"] for s in mtp}) == len(mtp), "duplicate verification")
    row["accepted"] = sum(s["accepted"] for s in mtp)
    row["rejected"] = len(mtp) - row["accepted"]
    row["strata"] = len(pairs)
    row["counts"] = {}
    for mode in ("reference", "mtp"):
        groups = row["counts"][mode] = []
        for i in range(0, len(ref), SIZE):
            counts = Counter(tuple(s["tokens"][:2]) for s in row[mode][i:i + SIZE])
            groups.append([(*key, count) for key, count in sorted(counts.items())])
    require(row["accepted"] and row["rejected"], "missing acceptance or rejection")
    row["tests"] = fit(targets(directory / "reference", ref), pairs)
    require(all(t["p_value"] >= ALPHA for t in row["tests"].values()), "conditional distribution mismatch")


if __name__ == "__main__":
    raise SystemExit(run_suite("4B 全词表第二步条件分布", (), (), ("paired_tp1",), None, audit,
                               device_backend="Qwen3.5-4B/TP1/Eager", probe=probe))

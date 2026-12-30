#!/usr/bin/env python3
"""固定首 Token 后比较普通采样与随机 MTP 的下一位置分布，限单卡合成 MoE。"""

import os
import random

import numpy as np

from qwen35_batch import SAMPLE
from run_qwen35_batch import run_suite
from run_qwen35_graph import require
from run_qwen35_moe_forward import weights
from weaveinfer.qwen3_process_session import Qwen3ProcessSession

GROUPS, SIZE, VOCAB = 4, 1024, 16
SIMULATIONS, ALPHA = 9999, 0.005


def fresh_seeds():
    """/** 两种模式共用同一批新种子，排除判据确认前已用于探索的所有种子。 */"""
    population = range(1, 2**31 - 1)
    exclude = set(random.Random(20261230).sample(population, 1024))
    rng = random.Random(20261231)
    seeds = []
    while len(seeds) < GROUPS * SIZE:
        seed = rng.randrange(1, 2**31 - 1)
        if seed not in exclude:
            seeds.append(seed)
            exclude.add(seed)
    return seeds


def targets(root, samples):
    """/** 用请求 UUID 关联普通采样第二步的 FP32 全词表，按第一步输出复核目标分布。 */"""
    pending = {s["uuid"]: s["tokens"] for s in samples}
    require(len(pending) == len(samples), "duplicate sample request")
    scores = {}
    for path in root.glob("sample_*_1_2.bin"):
        data = path.read_bytes()
        key, token = SAMPLE.unpack_from(data)
        tokens = pending.pop(key.hex())
        logits = np.frombuffer(data, dtype=np.float32, offset=SAMPLE.size)
        require(token == tokens[1] and logits.size == VOCAB and np.isfinite(logits).all(), "invalid reference")
        require(np.array_equal(scores.setdefault(tokens[0], logits), logits), "inconsistent history")
    require(not pending and len(scores) == VOCAB, "missing reference or first token")
    logits = np.stack([scores[i] for i in range(VOCAB)]).astype(np.float64)
    exp = np.exp(logits - logits.max(axis=1, keepdims=True))
    return exp / exp.sum(axis=1, keepdims=True)


def probe(args, directory, row, *, peer=False):
    """/** 同一组合成权重分别走两次正式常驻会话，保存逐请求种子、输出和真实预测记录。 */"""
    weights(directory, "mtp_packed")
    seeds = fresh_seeds()
    row.update(group_size=SIZE, groups=GROUPS, simulations=SIMULATIONS, threshold=ALPHA, seed=20261231)
    row["prefix"] = [(i % 23 + 3) % VOCAB for i in range(127)]
    return paired_samples(args, directory, row, directory / "model", "qwen35_moe_process_tp1_eager", VOCAB, seeds)


def paired_samples(args, directory, row, model, backend, vocab, seeds):
    """/**
     * 对同一模型的普通采样与 MTP 重放相同输入和种子，仅普通路径转储目标分数。
     * @param args 正式进程可执行文件所在的构建目录等参数。
     * @param directory 每项测试独占的原始记录目录。
     * @param row 携带固定前缀，返回逐样本输出和会话回收依据。
     * @param model 两个会话加载的同一份模型。
     * @param backend 要求实际命中的单卡执行路径。
     * @param vocab 有效词表大小，不计填充。
     * @param seeds 已排除探索样本的配对种子。
     * @return 空元组，复核只使用目录与上述记录。
     */"""
    inputs = row["prefix"]
    build = args.build.resolve()
    row["sessions"] = {}
    for mode, limit in (("reference", 0), ("mtp", 3)):
        root = directory / mode
        env = dict(os.environ, WEAVEINFER_QWEN35_MTP_TRACE="1")
        env.pop("WEAVEINFER_EXECUTOR_SAMPLE_TRACE_DIR", None)
        if not limit:
            env["WEAVEINFER_EXECUTOR_SAMPLE_TRACE_DIR"] = str(root)
        samples = row[mode] = []
        with Qwen3ProcessSession(build / "weaveinfer_tp_generate", build / "weaveinfer_tp_worker",
                                 model, "0", root, timeout=180, request_log=False, mtp=limit,
                                 max_context_length=512, environment=env) as session:
            require(session.ready.get("mtp_limit", 0) == limit and
                    session.ready["backend"] == backend, "unexpected backend")
            row["sessions"][mode] = dict(ready=session.ready)
            for i, seed in enumerate(seeds):
                request = dict(token_ids=inputs, max_new_tokens=3, temperature=1.0, top_k=0, top_p=1.0,
                               eos_token_ids=[], seed=seed)
                reply = session.generate(request)
                tokens = reply["token_ids"]
                require(len(tokens) == 3 and all(type(t) is int and 0 <= t < vocab for t in tokens), "output")
                samples.append(dict(seed=seed, tokens=tokens, uuid=reply["uuid"]))
                if (i + 1) % SIZE == 0:
                    print(mode, i + 1, flush=True)
        row["sessions"][mode].update(shutdown=session.shutdown, reaped=session.process_group_reaped)
        require(session.process_group_reaped, "unreaped sampling group")
    return ()


def fit(samples, target, seed):
    """/** 固定各首 Token 的出现次数，逐层模拟多项分布，合并所有层的 Pearson 统计量。 */"""
    grouped = np.zeros((GROUPS, VOCAB, VOCAB), dtype=np.int64)
    for i, sample in enumerate(samples):
        first, second, _ = sample["tokens"]
        grouped[i // SIZE, first, second] += 1

    rng = np.random.default_rng(seed)
    simulated = np.zeros(SIMULATIONS)
    observed = 0.0
    for counts, probabilities in zip(grouped.sum(axis=0), target, strict=True):
        total = int(counts.sum())
        expected = total * probabilities
        require(np.all(expected > 0), "invalid expected counts")
        observed += float(np.sum((counts - expected) ** 2 / expected))
        draws = rng.multinomial(total, probabilities, size=SIMULATIONS)
        simulated += np.sum((draws - expected) ** 2 / expected, axis=1)
    exceed = int(np.count_nonzero(simulated >= observed))
    return dict(counts=grouped.tolist(), statistic=observed, seed=seed, exceed=exceed,
                p_value=(1 + exceed) / (1 + SIMULATIONS))


def audit(directory, row):
    """/** 先确认两条路径的历史一致和 MTP 接受、拒绝均实际发生，再按预定阈值判定。 */"""
    ref, mtp = row["reference"], row["mtp"]
    target = targets(directory / "reference", ref)
    row["target"] = target.tolist()
    logs = (directory / "mtp/native.stderr.log").read_text().splitlines()
    records = [list(map(int, s.split()[1:])) for s in logs if s.startswith("QWEN35_MTP ")]
    require(len(records) == len(ref) == len(mtp) == GROUPS * SIZE, "missing predictions")
    for i, (a, b, record) in enumerate(zip(ref, mtp, records, strict=True)):
        ctx, gen, step, start, end, _, _, first, candidate = record
        require((ctx, gen, step, start) == (i + 2, 1, 2, 127) and end in (128, 129), "retention")
        require(a["seed"] == b["seed"] and a["tokens"][0] == b["tokens"][0] == first, "unpaired histories")
        b.update(candidate=candidate, accepted=end == 129)
        require(0 <= candidate < VOCAB and b["accepted"] == (candidate == b["tokens"][1]), "candidate")
    row["accepted"] = sum(s["accepted"] for s in mtp)
    row["rejected"] = len(mtp) - row["accepted"]
    row["tests"] = dict(reference=fit(ref, target, 7031), mtp=fit(mtp, target, 7032))
    require(row["accepted"] and row["rejected"], "missing acceptance or rejection")
    require(all(t["p_value"] >= ALPHA for t in row["tests"].values()), "conditional distribution mismatch")


if __name__ == "__main__":
    raise SystemExit(run_suite("随机 MTP 第二步条件分布", (), (), ("paired_tp1",), None, audit,
                               model_free=True, device_backend="synthetic MoE/TP1/Eager", probe=probe))

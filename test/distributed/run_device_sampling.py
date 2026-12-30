#!/usr/bin/env python3
"""稠密单卡正式会话采样。分开验证同一分数行的选择、随机流归属及独立自由生成的三级对照。"""

import json
import math
import struct
import sys
from itertools import accumulate
from types import SimpleNamespace

from generation_alignment import compare_generation_sampled_top5
from qwen35_batch import SAMPLE
from run_generation_rounds import collect_device
from run_http_admission import require
from run_qwen35_batch import run_suite
from run_qwen35_index import SAMPLING_REENTRY, native
from run_qwen35_memory import audit_budget, storage_layout
from sampling_evidence import RECORD, audit_sampling
from weaveinfer.qwen3_process_chat import prepare_request, text_config

DRAW = struct.Struct("<16sQQQQ")
DEVICE = {
    "penalty": ((0, 0, 1, 0), (0.8, 32, 0.875, 42), (1.5, 0, 1, 0)),
    "mixed_sampling": ((0, 0, 1, 0), (0.8, 32, 0.875, 42), (1.5, 0, 1, 0)),
    "full_sampling": ((0.5, 1, 1, 1), (1, 2**32 - 1, 0.97, 2**32 - 1), (2, 257, 0.75, 42)),
    "same_seed": ((0.75, 128, 1, 42), (0.75, 128, 1, 42), (1.5, 0, 0.5, 42)),
}
ENTRY = {"positive": "", "bool_p": "top_p", "bool_temperature": "temperature", "huge_t": "temperature",
         "bad_seed": "seed", "bad_k": "top_k", "zero_p": "top_p", "nan_temperature": "temperature"}
BUDGET = {"workspace": "", "wrong_stride": "sampling workspace", "wrong_vocab": "sampling workspace",
          "no_workspace": "sampling workspace", "empty_temp": "sampling workspace",
          "duplicate_workspace": "sampling workspace", "wrong_bytes": "sampling workspace",
          "unpaid": "startup balance", "double": "startup balance"}
TRACES = {"positive_draw": "", "greedy": "", "wrong_bits": "random stream", "wrong_step": "random stream",
          "extra_draw": "unexpected draw", "lost_draw": "missing draw", "changed_seed": "sampling record",
          "wrong_cpu": "CPU reference", "wrong_device": "device selection", "wrong_slot": "sample mapping",
          "wrong_uuid": "unexpected sample", "truncated": "sample shape", "nonfinite": "invalid scores",
          "misdirected": "misdirected output", "extra_sample": "unexpected sample"}
REENTRY = {"resumed": "", "reset_stream": "random stream", "peer_shift": "random stream",
           "old_generation": "wrong allocation", "resampled_history": "unexpected draw",
           "reused_input": "sample mapping", "peer_slot": "wrong result slot",
           "bad_progress": "reentry progress", "history_token": "unexpected history sample",
           "wrong_reference": "reentry reference", "missing_peer": "reentry count"}
FIXTURES = {**ENTRY, **BUDGET, **TRACES, **REENTRY}


def draws(seed, count):
    """/**
     * 独立推导 MT19937-64 首次转移的前 156 个 53 位抽样整数，仅用于本组短序列核对。
     * @param seed 输入请求的无符号 32 位种子。
     * @param count 需要的步数，不跨越第一次原地覆盖的源区。
     */"""
    require(0 <= count <= 156, "unsupported draw count")
    state = [seed]
    for i in range(1, 312):
        last = state[-1]
        state.append((6364136223846793005 * (last ^ (last >> 62)) + i) % 2**64)
    for i in range(count):
        joined = (state[i] & 0xffffffff80000000) | (state[i + 1] & 0x7fffffff)
        y = state[i + 156] ^ (joined >> 1) ^ (0xb5026f5aa96619e9 if joined & 1 else 0)
        y ^= (y >> 29) & 0x5555555555555555
        y ^= (y << 17) & 0x71d67fffeda60000
        y ^= (y << 37) & 0xfff7eee000000000
        y ^= y >> 43
        yield y >> 11


def choose(scores, params, bits, history=()):
    """/** 按已接受输出修正 FP32 行，再依次应用 Top-K 和 Top-P，返回选择和对应的前五项。 */"""
    require(len(scores) >= 5 and all(map(math.isfinite, scores)), "invalid scores")
    fp32 = struct.Struct("<f")
    penalty, = fp32.unpack(fp32.pack(params.get("repeat_penalty", 1.0)))
    if abs(penalty - 1) > 1e-6:
        scores = list(scores)
        for previous in history[-64:]:
            value = scores[previous]
            scores[previous], = fp32.unpack(fp32.pack(value * penalty if value < 0 else value / penalty))
            require(math.isfinite(scores[previous]), "invalid adjusted score")

    order = sorted(range(len(scores)), key=lambda i: -scores[i])
    peak = scores[order[0]]
    token = order[0]
    if params["temperature"] > 0:
        kept = order[:params["top_k"] or len(order)]
        weights = [math.exp((scores[i] - peak) / params["temperature"]) for i in kept]
        prefix = list(accumulate(weights))
        if params["top_p"] < 1:
            threshold = params["top_p"] * prefix[-1]
            length = next(i + 1 for i, value in enumerate(prefix) if value >= threshold)
            prefix = prefix[:length]
        target = (bits / 2**53) * prefix[-1]
        index = next((i for i, value in enumerate(prefix) if value > target), None)
        if index is None:
            index = max(i for i in range(len(prefix)) if weights[i] > 0)
        token = kept[index]

    def item(i):
        return dict(token_id=i, logit=scores[i])

    info = dict(format="native_top5_v1", vocab_size=len(scores), logits_max=peak,
                log_sum_exp=math.log(math.fsum(math.exp(x - peak) for x in scores)),
                candidates=[item(i) for i in order[:5]], sampled_token=item(token))
    return token, dict(token_id=token, top5=info)


def audit_rows(directory, vocab, outputs, row, *, allocations=None):
    """/**
     * 从对外输出独立推导每行的身份与固定参数，核对设备采样、参考 ID、槽位和 53 位整数。
     * @param directory 本次独占的原始采样目录。
     * @param vocab 配置中的有效词表列数。
     * @param outputs 按原请求聚合的输出，禁止教师强制。
     * @param row 保留逐步核对结果，不把单行算子一致性扩展成生成一致性。
     * @param allocations 指定抢占计划的各步上下文、代次和槽位。普通生成要求整个请求使用第一代。
     */"""
    owners = {bytes.fromhex(o["uuid"]): o for o in outputs}
    require(len(owners) == len(outputs) and all(len(key) == 16 for key in owners), "duplicate UUID")
    samples, contexts = {}, {}
    for path in directory.glob("sample_*.bin"):
        require(path.stat().st_size == SAMPLE.size + 4 * vocab, "sample shape")
        with path.open("rb") as f:
            uuid, token = SAMPLE.unpack(f.read(SAMPLE.size))
        _, ctx, generation, step = path.stem.split("_")
        ctx, step = int(ctx), int(step)
        require(uuid in owners and ctx > 0 and (uuid, step) not in samples,
                "unexpected sample")
        if allocations is None:
            require(generation == "1", "unexpected sample generation")
        else:
            require((uuid, step) in allocations and (ctx, int(generation)) == allocations[uuid, step][:2],
                    "wrong allocation")
        identity = uuid, int(generation)
        require(contexts.setdefault(identity, ctx) == ctx, "context changed")
        samples[uuid, step] = (ctx, int(generation), token, path)
    require(len(set(contexts.values())) == len(contexts) and {uuid for uuid, _ in contexts} == owners.keys(),
            "shared or missing context")

    params, expected = [], set()
    details = row["selections"] = []
    for uuid, output in owners.items():
        req = output["request"]
        require(len(output["token_ids"]) == req["max_new_tokens"], "missing or extra output")
        slots = {}
        steps = output["steps"] = []
        random = list(draws(req["seed"], req["max_new_tokens"]))
        for i, value in enumerate(output["token_ids"], 1):
            ctx, generation, token, path = samples.pop((uuid, i))
            stem = f"{ctx}_{generation}_{i}"
            require(path.name == f"sample_{stem}.bin" and token == value, "misdirected output")
            record = RECORD.pack(uuid, generation, ctx, i, req["temperature"], req["top_k"], req["top_p"], req["seed"])
            if req.get("repeat_penalty", 1) != 1:
                record += struct.pack("<d", req["repeat_penalty"])
            params.append((f"sampling_{stem}.bin", record))
            name = f"mapping_{stem}.txt"
            source, slot = map(int, (directory / name).read_text().split())
            if allocations is not None:
                require(slot == allocations[uuid, i][2], "wrong result slot")
            previous = slots.get(generation)
            require(0 <= slot < row["slots"] and source == (-1 if previous is None else previous)
                    and (previous is None or previous == slot), "sample mapping")
            slots[generation] = slot
            expected.add(name)
            bits = random[i - 1] if req["temperature"] > 0 else 0
            if req["temperature"] > 0:
                name = f"draw_{stem}.bin"
                require((directory / name).is_file(), "missing draw")
                require((directory / name).read_bytes() == DRAW.pack(uuid, generation, ctx, i, bits), "random stream")
                expected.add(name)
            scores = struct.unpack_from(f"={vocab}f", path.read_bytes(), SAMPLE.size)
            selected, evidence = choose(scores, req, bits, output["token_ids"][max(0, i - 65):i - 1])
            details.append(dict(uuid=uuid.hex(), context=ctx, generation=generation, slot=slot, source=source,
                                step=i, bits=bits, actual=token, expected=selected))
            require(token == selected, "device selection")
            name = f"reference_{stem}.bin"
            require((directory / name).read_bytes() == SAMPLE.pack(uuid, selected), "CPU reference")
            expected.add(name)
            steps.append(evidence)

    require(not samples, "unexpected sample")
    audit_sampling(directory, params, row)
    actual = {p.name for pattern in ("mapping_*", "reference_*", "draw_*") for p in directory.glob(pattern)}
    require(actual == expected, "unexpected draw, mapping or CPU evidence")


def synthetic(directory, name, row):
    """/** 构造同分和正负零行。手工指定已知种子的第一项和选择结果，逐个注入证据损坏。 */"""
    uuid = bytes(range(16))
    positive = name not in ("greedy", "extra_draw")
    temp = float(positive)
    req = dict(temperature=temp, top_k=3, top_p=0.5, seed=42, max_new_tokens=1, token_ids=[3], eos_token_ids=[])
    token = int(positive)
    scores = [0.0, -0.0, 0.0, -2.0, math.inf if name == "nonfinite" else -2.0]
    owner = bytes(16) if name == "wrong_uuid" else uuid
    sample = SAMPLE.pack(owner, token ^ (name == "wrong_device")) + struct.pack("=5f", *scores)
    (directory / "sample_1_1_1.bin").write_bytes(sample[:-1] if name == "truncated" else sample)
    if name == "extra_sample":
        (directory / "sample_1_1_2.bin").write_bytes(sample)
    (directory / "sampling_1_1_1.bin").write_bytes(RECORD.pack(uuid, 1, 1, 1, temp, 3, 0.5, 42 + (name == "changed_seed")))
    (directory / "reference_1_1_1.bin").write_bytes(SAMPLE.pack(uuid, token ^ (name == "wrong_cpu")))
    (directory / "mapping_1_1_1.txt").write_text("0 0" if name == "wrong_slot" else "-1 0")
    if (positive and name != "lost_draw") or name == "extra_draw":
        bits = (13930160852258120406 >> 11) ^ (name == "wrong_bits")
        (directory / "draw_1_1_1.bin").write_bytes(DRAW.pack(uuid, 1, 1, 1 + (name == "wrong_step"), bits))
    row["slots"] = 1
    output = dict(uuid=uuid.hex(), request=req, token_ids=[token ^ (name in ("misdirected", "wrong_device"))],
                  status="PASS", finish_reason="length", text=str(token))
    audit_rows(directory, 5, [output], row)
    row["comparison"] = compare_generation_sampled_top5(output, output)
    require(row["comparison"]["status"] == "PASS", "invalid synthetic comparison")


def budget(directory, name, row):
    """/** 两段各 512 字节，排序临时区 256 字节，另有单槽结果 4 字节。可用余额按原读数独立推导。 */"""
    workspace = "WORKER_SAMPLING_MEMORY vocab=33 stride=512 temporary=256 bytes=1280\n"
    changes = {"wrong_stride": ("stride=512", "stride=256"), "wrong_vocab": ("vocab=33", "vocab=34"),
               "empty_temp": ("temporary=256", "temporary=0"), "wrong_bytes": ("bytes=1280", "bytes=1279")}
    if name in changes:
        workspace = workspace.replace(*changes[name])
    managed = {"unpaid": 4, "double": 2564}.get(name, 1284)
    log = directory / "native.stderr.log"
    log.write_text(workspace * {"no_workspace": 0, "duplicate_workspace": 2}.get(name, 1) +
                   "WORKER_MEMORY gpu=0 total=32768 before=30000 after=9000 engine=29491 weights=8000 "
                   f"kv=16384 conv=0 recurrent=0 managed={managed} remaining={29491-24384-384-managed} "
                   "slots=1 conv_slot=128 recurrent_slot=256 conv_temp=0 recurrent_temp=0 reserved=384\n")
    audit_budget(log, (1024, 128, 256), 1, row, vocab=33)


def reentry_params(tag):
    """/** 预期参数仅按原请求标识选择，禁止从待核对的设备记录中推导。 */"""
    if tag == 1:
        return dict(temperature=1.5, top_k=3, top_p=math.nextafter(0.5, 1.0), seed=2**32 - 1)
    return dict(temperature=0.75, top_k=17, top_p=0.875, seed=0)


def reentry(directory, vocab, row):
    """/** 按约定的抢占计划核对两条连续随机流、第二代首次重算的输入和暂缓请求的最后一步。 */"""
    results = row["receipts"] = (directory / "results.txt").read_text().splitlines()
    require(len(results) == len(SAMPLING_REENTRY), "reentry count")
    outputs = row["requests"] = [dict(uuid=bytes([tag]).ljust(16, b"\0").hex(), token_ids=[],
                                      request=dict(reentry_params(tag), max_new_tokens=3)) for tag in (1, 2)]
    allocations = {}
    for line, expected in zip(results, SAMPLING_REENTRY, strict=True):
        *identity, token, reference = map(int, line.split())
        require(tuple(identity) == expected, "reentry progress")
        tag, generation, _, step = expected
        if not step:
            require(token == 0 and reference == -1, "unexpected history sample")
            continue
        require(0 <= token < vocab and token == reference, "reentry reference")
        output = outputs[tag - 1]
        output["token_ids"].append(token)
        allocations[bytes.fromhex(output["uuid"]), step] = (3 if generation == 2 else tag, generation, tag - 1)
    row["slots"] = 2
    audit_rows(directory, vocab, outputs, row, allocations=allocations)


def synthetic_reentry(directory, name, row):
    """/** 所有有效样本的唯一正权重均在 ID 0，专门验证输出相同也能发现错误取数或错用旧代。 */"""
    results = []
    for tag, generation, computed, step in SAMPLING_REENTRY:
        if not step:
            results.append(f"{tag} {generation} {computed} 0 {int(name == 'history_token')} -1")
            if name == "resampled_history":
                (directory / "draw_3_2_1.bin").write_bytes(bytes(DRAW.size))
            continue
        resumed = tag == 1 and step == 2
        peer = tag == 2 and step == 3
        results.append(f"{tag} {generation} {computed + (resumed and name == 'bad_progress')} {step} "
                       f"0 {int(resumed and name == 'wrong_reference')}")
        ctx = 3 if generation == 2 else tag
        if resumed and name == "old_generation":
            ctx, generation = 1, 1
        stem = f"{ctx}_{generation}_{step}"
        key = bytes([tag]).ljust(16, b"\0")
        header = SAMPLE.pack(key, 0)
        (directory / f"sample_{stem}.bin").write_bytes(header + struct.pack("=5f", 0, *([-10000] * 4)))
        (directory / f"reference_{stem}.bin").write_bytes(header)
        slot = 0 if peer and name == "peer_slot" else tag - 1
        source = -1 if step == 1 or (resumed and name != "reused_input") else slot
        (directory / f"mapping_{stem}.txt").write_text(f"{source} {slot}\n")
        p = reentry_params(tag)
        record = RECORD.pack(key, generation, ctx, step, p["temperature"], p["top_k"], p["top_p"], p["seed"])
        (directory / f"sampling_{stem}.bin").write_bytes(record)
        reset = (resumed and name == "reset_stream") or (peer and name == "peer_shift")
        bits = list(draws(p["seed"], step))[0 if reset else -1]
        (directory / f"draw_{stem}.bin").write_bytes(DRAW.pack(key, generation, ctx, step, bits))
    if name == "missing_peer":
        results.pop()
    (directory / "results.txt").write_text("\n".join(results) + "\n")
    reentry(directory, 5, row)


def fixture(directory, name, row):
    """/** 验证正式请求构造或合成证据的特定拒绝原因，不能替代实际执行。 */"""
    try:
        if name in BUDGET:
            budget(directory, name, row)
        elif name in TRACES:
            synthetic(directory, name, row)
        elif name in REENTRY:
            synthetic_reentry(directory, name, row)
        else:
            (directory / "config.json").write_text('{"model_type":"qwen3_5","vocab_size":16}')
            params = dict(temperature=0.5, top_p=0.75, top_k=7, seed=2**32 - 1)
            params.update({"bool_p": dict(top_p=True), "bool_temperature": dict(temperature=False),
                           "huge_t": dict(temperature=10**400), "bad_seed": dict(seed=-1),
                           "bad_k": dict(top_k=2**32), "zero_p": dict(top_p=0),
                           "nan_temperature": dict(temperature=math.nan)}.get(name, {}))
            tokenizer = SimpleNamespace(encode=lambda text, **kwargs: [1, 2, 3])
            request = row["request"] = prepare_request(directory, tokenizer, "text", raw=True, ignore_eos=True, **params)
            require(all(request[k] == v for k, v in params.items()), "sampling parameters changed")
    except (ValueError, AssertionError) as error:
        if not FIXTURES[name] or FIXTURES[name] not in str(error):
            raise
        row["rejected"] = str(error)
    else:
        require(not FIXTURES[name], "accepted invalid sampling evidence")


def probe(args, directory, row, *, peer=False):
    """/** 混排走正式常驻入口，抢占专项由检查器提交固定计划给正式进程组。两者均使用实际采样输出续算。 */"""
    if row["case"] == "random_reentry":
        native(args, directory, row)
        return text_config(json.loads((args.model / "config.json").read_text())), None
    sampling = [dict(temperature=t, top_k=k, top_p=p, seed=s) for t, k, p, s in DEVICE[row["case"]]]
    if row["case"] == "penalty":
        sampling[0]["repeat_penalty"] = 1.125
        sampling[1]["repeat_penalty"] = 1.25
    vocab, tokenizer = collect_device(args, directory, row, sampling=sampling)
    config = text_config(json.loads((args.model / "config.json").read_text()))
    require(vocab == config["vocab_size"], "vocabulary mismatch")
    return config, tokenizer


def device(directory, config, tokenizer, row):
    """/** 核对实际设备批次、工作区和每个请求的随机流。独立与混排自由生成分别按三级规则对照。 */"""
    if row["case"] == "random_reentry":
        return reentry(directory, config["vocab_size"], row)
    log = directory / "session" / "native.stderr.log"
    vocab = config["vocab_size"]
    slots = row["slots"] = row["ready"]["startup_attempts"][-1]["max_batch"]
    audit_budget(log, storage_layout(config), slots, row, vocab=vocab, require_peak=True,
                 context_tokens=row["ready"]["context_limit"])
    frames = row["frames"] = [list(map(int, line.split()[1:])) for line in log.read_text().splitlines()
                              if line.startswith("WEAVEINFER_GENERATION_BATCH ")]
    require(slots == 3 and any(n == 3 and p == 0 for n, p, _ in frames), "no concurrent Decode")
    outputs = row["solo"] + row["batch"]
    audit_rows(directory, vocab, outputs, row)
    for output in outputs:
        output["text"] = tokenizer.decode(output["token_ids"])
    comparisons = row["comparisons"] = [compare_generation_sampled_top5(batch, solo)
                                        for batch, solo in zip(row["batch"], row["solo"], strict=True)]
    require(len(comparisons) == slots and all(c["status"] == "PASS" for c in comparisons), "generation comparison")


if __name__ == "__main__":
    sys.exit(run_suite("单卡常驻会话与抢占重入的随机采样", FIXTURES, (), (*DEVICE, "random_reentry"),
                       fixture, device, probe=probe))

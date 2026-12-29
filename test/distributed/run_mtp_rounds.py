#!/usr/bin/env python3
"""常驻进程的多请求 MTP。交叉核对每轮扣账、执行区间、各卡保留位置和实际交付。"""

from run_generation_budget import TAG, audit_budget, check_frames
from run_generation_rounds import audit_samples, collect_device, require
from run_qwen35_batch import run_suite
from qwen35_batch import SAMPLE
from weaveinfer.qwen3_process_chat import check_mtp_report

PROGRESS = "WEAVEINFER_GENERATION_PROGRESS"
BATCH = "WEAVEINFER_GENERATION_BATCH"
VALID = ("mixed", "three", "single", "four", "reject", "reorder", "parallel_slots")
FAULTS = {
    "owner": "debit", "charge": "debit", "slots": "prediction charge", "pages": "prediction charge",
    "repeat": "unique plan", "unknown": "unique plan", "late": "balance", "zero": "prediction charge",
    "unplanned": "debit", "frame": "frame", "missing": "verification", "orphan": "verification",
    "peer": "agreement", "result": "broadcast", "rank": "rank", "duplicate": "duplicate",
    "generation": "generation", "count": "draft", "wrong_input": "input", "page": "cache",
    "tail": "cache", "prefix": "prefix", "invalid": "draft", "range": "range",
    "limit": "draft", "foreign": "context", "progress": "start", "resumed": "verification",
    "slot_alias": "slot overlap", "slot_range": "slot range", "slot_gap": "slot sequence",
    "slot_missing": "missing slot", "slot_count": "slot width", "slot_duplicate": "duplicate slot",
}
DEVICE = {f"tp{world}_tokens{budget}": (world, budget) for world in (1, 2, 4) for budget in (3, 5, 15)}


def inspect(log, world, limits, outputs, contexts, vocab, row):
    """/**
     * 把协调器的本轮账本、真实提交区间与逐卡保留前缀对应起来。用输出长度推回下一步位置。
     * @param log 一个常驻会话的原始标准错误。
     * @param world 参与该副本的卡数。
     * @param limits 并发、Token、KV 页和模型状态数。
     * @param outputs 按 UUID 保存的原始请求与完整交付结果。
     * @param contexts 从根卡采样行读出的本代上下文到 UUID 的映射。
     * @param vocab 全局有效词表大小。
     * @param row 保存每轮余额、每个请求的宽度和各卡实际验证位置。
     */"""
    rounds = row["budgets"] = audit_budget(log, limits)
    frames, plans, submitted = [], [], []
    evidence = [{} for _ in range(world)]
    slots = [{} for _ in range(world)]
    uses = [[0] * limits[0] for _ in range(world)]
    row["slot_uses"] = uses
    for line in log.splitlines():
        if line.startswith(BATCH + " "):
            frames.append(tuple(map(int, line.split()[1:])))
        elif line.startswith(PROGRESS + " "):
            _, key, generation, event, phase, *data = line.split()
            require(generation == "1" and key in outputs, "generation")
            if event == "submit":
                start, count, step, planned, computed, generated, _ = map(int, data)
                require(planned == start + count and computed == start, "submit range")
                submitted.append((key, phase, start, count, step, generated))
        elif line.startswith(TAG + " submit "):
            plans.append(submitted)
            submitted = []
        elif line.startswith("QWEN35_VERIFY_SLOT "):
            rank, ctx, generation, step, slot, use, count = map(int, line.split()[1:])
            require(0 <= rank < world and ctx in contexts and generation == 1, "slot identity")
            index = contexts[ctx], step
            require(index not in slots[rank], "duplicate slot")
            slots[rank][index] = slot, use, count
        elif line.startswith("QWEN35_MTP") and not line.startswith("QWEN35_MTP_DECODE "):
            tag, *fields = line.split()
            values = list(map(int, fields))
            rank, result = 0, None
            if world > 1:
                require(tag == "QWEN35_MTP_RANK", "rank")
                rank, result, *values = values
            require(0 <= rank < world and (world > 1 or tag == "QWEN35_MTP"), "rank")
            ctx, generation, step, *detail = values
            require(generation == 1, "generation")
            require(ctx in contexts, "context")
            index = contexts[ctx], step
            require(index not in evidence[rank], "duplicate verification")
            evidence[rank][index] = result, detail

    check_frames(rounds, frames, limits[1])
    require(not submitted and len(rounds) == len(plans), "incomplete frame")
    history = row["widths"] = {key: [] for key in outputs}
    done = dict.fromkeys(outputs, 0)
    bindings = {}
    retained = row["retained"] = []
    competing = set()
    handles = {key: handle for handle, key in contexts.items()}
    staged = row["equal_verifications"] = []
    parallel = False
    for events, batch in zip(rounds, plans, strict=True):
        ids = [entry[1] for entry in events if entry[0] == "planned"]
        require(len(ids) == len(batch), "missing plan")
        if any(e[0] == "prediction" for e in events):
            first = next(i for i, e in enumerate(events) if e[0] == "prediction")
            require(all(e[0] == "prediction" for e in events[first:-1]), "late basic plan")
        debit = {e[1]: events[i-1][3] - e[3] for i, e in enumerate(events) if e[0] == "prediction"}
        require(sum(cmd[3] for cmd in batch) == limits[1] - events[-1][3], "debit sum")
        decode = [cmd[3] for cmd in batch if cmd[1] == "decode"]
        occupied = [set() for _ in range(world)]
        parallel |= sum(width > 1 for width in decode) == 3
        if len(batch) == len(decode) > 1 and len(set(decode)) == 1 and decode[0] > 1:
            staged.append([(handles[key], step, width) for key, _, _, width, step, _ in batch])
        if len(batch) == len(decode) == 3 and max(decode) > 1 and "score_batch" not in row:
            # 从调度提交记录独立重建首个三请求验证批次，给投影专项核对最终矩阵的行偏移。
            row["score_batch"] = [dict(context=handles[key], start=start, step=step, width=width)
                                  for key, _, start, width, step, _ in batch]
        if len(decode) == 3 and 1 in decode and sum(decode) == limits[1]:
            competing.update((key, len(history[key])) for key, phase, _, width, _, _ in batch
                             if phase == "decode" and width == 1)
        for seq, (key, phase, start, width, step, generated) in zip(ids, batch, strict=True):
            require(bindings.setdefault(seq, key) == key and len(set(bindings.values())) == len(bindings), "owner")
            require(debit.get(seq, 0) == (width - 1 if phase == "decode" else 0), "debit owner")
            request, tokens = outputs[key]
            prompt = len(request["token_ids"])
            require(done[key] == start, "start")
            if phase == "prefill":
                done[key] += width
                require(not generated and done[key] <= prompt and step == int(done[key] == prompt), "prefill")
                continue
            require(phase == "decode" and step == generated + 1 == start - prompt + 2 and step >= 2, "step")
            require(1 <= width <= 5 and step + width - 1 <= request["max_new_tokens"], "draft limit")
            history[key].append(width)
            if width == 1:
                done[key] += 1
                continue

            index = key, step
            require(all(index in part for part in evidence), "missing verification")
            records = [part.pop(index) for part in evidence]
            require(all(r[1] == records[0][1] for r in records), "rank agreement")
            begin, end, pages, draft_kv, x, *drafts = records[0][1]
            require(begin == start and 1 <= end - start <= width and end < prompt + len(tokens), "range")
            require(len(drafts) == width - 1 and all(0 <= value < vocab for value in drafts), "draft")
            require(pages == (end + 127) // 128 and draft_kv == end - 1, "cache")
            require(x == tokens[step - 2], "input")
            accepted = end - start - 1
            last = step - 1 + accepted
            require(tokens[step-1:last] == drafts[:accepted] and
                    (accepted == len(drafts) or tokens[last] != drafts[accepted]), "accepted prefix")
            require(world == 1 or all(result == tokens[last] for result, _ in records), "broadcast")
            # 槽号属于本卡，不能要求不同 Rank 或同一请求的不同轮次使用相同编号。
            require(all(index in part for part in slots), "missing slot")
            assigned = [part.pop(index) for part in slots]
            for rank, (slot, use, count) in enumerate(assigned):
                require(0 <= slot < limits[0], "slot range")
                require(slot not in occupied[rank], "slot overlap")
                occupied[rank].add(slot)
                require(count == len(drafts), "slot width")
                uses[rank][slot] += 1
                require(use == uses[rank][slot], "slot sequence")
            retained.append(dict(uuid=key, step=step, ranks=records, slots=assigned))
            done[key] = end

    require(not any(evidence), "extra verification")
    require(all(done[key] == len(req["token_ids"]) + len(ids) - 1 for key, (req, ids) in outputs.items()), "progress")
    require(not any(slots), "extra slot")
    if row.get("verification_batch"):
        require(any(len(batch) == limits[0] for batch in staged), "missing full verification batch")
        return
    if limits[1] == 15:
        require(parallel and all(max(values) > 1 for values in uses), "missing parallel slots or reuse")
        return
    require(competing, "missing competing Decode rows")
    require(any(max(history[key][index:]) > 1 for key, index in competing), "no resumption")


def fixture(directory, name, row):
    """/** 三个请求在不同步结束，故障用例分别修改账本、执行区间或某一张卡的证据。 */"""
    world = {"single": 1, "four": 4}.get(name, 2)
    budget = 15 if name == "parallel_slots" or name.startswith("slot_") else 3 if name == "three" else 5
    outputs = {str(i): (dict(token_ids=[1], max_new_tokens=n), [i] * n)
               for i, n in enumerate((4, 6, 10), 1)}
    contexts = {int(k): k for k in outputs}
    done = dict.fromkeys(outputs, 0)
    log, proofs, storage = [], [], []
    uses = [[0] * 3 for _ in range(world)]
    while True:
        active = [key for key, (_, tokens) in outputs.items() if done[key] < len(tokens)]
        if not active:
            break
        prefill = not any(done.values())
        phase = "prefill" if prefill else "decode"
        free = budget
        for key in active:
            free -= 1
            log.append(f"{TAG} planned {key} 0 {free} 4 0")
        items = []
        for ordinal, key in enumerate(active):
            _, tokens = outputs[key]
            start = done[key]
            k = 0 if prefill else min(4, free, len(tokens) - start - 1)
            if k:
                free -= k
                log.append(f"{TAG} prediction {key} 0 {free} 4 0")
            width = k + 1
            items.append(f"{PROGRESS} {key} 1 submit {phase} {start} {width} {start+1} {start+width} {start} {start} -1")
            reject = name == "reject" and start == 1 and k
            done[key] += 1 if reject else width
            if k:
                end = done[key]
                fields = [int(key), 1, start + 1, start, end, 1, end - 1, int(key), *([int(key)] * k)]
                if reject:
                    fields[8] += 1
                proofs.append(fields)
                for rank in range(world):
                    slot = (ordinal + rank) % 3
                    uses[rank][slot] += 1
                    storage.append([rank, int(key), 1, start + 1, slot, uses[rank][slot], k])

        log.extend(items)
        log.append(f"{TAG} submit 0 0 {free} 4 0")
        if len(active) > 1:
            log.append(f"{BATCH} {len(active)} {len(active) if prefill else 0} {budget-free}")

    changes = {"owner": (2, 2), "charge": (4, 1), "slots": (3, 1), "pages": (5, 5),
               "unknown": (2, 7), "zero": (4, 2)}
    first = next(i for i, line in enumerate(log) if " prediction " in line)
    if name in changes:
        fields = log[first].split()
        index, value = changes[name]
        fields[index] = str(value)
        log[first] = " ".join(fields)
        if name == "charge":
            log[first+4] = f"{TAG} submit 0 0 1 4 0"
            log[first+5] = f"{BATCH} 3 0 4"
    elif name == "repeat":
        log.insert(first, log[first])
    elif name == "late":
        del log[first]
    elif name == "unplanned":
        log[first+1] = log[first+1].replace("decode 1 3 2 4", "decode 1 2 2 3")
    elif name == "frame":
        log[first+5] = f"{BATCH} 3 0 4"
    elif name == "progress":
        log[first+1] = log[first+1].replace("decode 1 3 2 4 1", "decode 2 3 2 5 2")

    if name == "orphan":
        proofs.append([1, 1, 99, 1, 2, 1, 1, 1, 1])
    if name == "missing":
        proofs.pop(0)
    if name == "resumed":
        proofs.pop()
    if name == "duplicate":
        proofs.append(proofs[0])
    if name == "reorder":
        proofs.reverse()
    edits = {"generation": (1, 2), "wrong_input": (7, 2), "page": (5, 2), "tail": (6, 1),
             "prefix": (8, 2), "invalid": (8, 8), "range": (4, 6), "foreign": (0, 20)}
    if name in edits:
        index, value = edits[name]
        proofs[0][index] = value
    if name == "count":
        proofs[0].pop()
    if name == "limit":
        outputs["1"][0]["max_new_tokens"] = 3
    for i, fields in enumerate(proofs):
        for rank in reversed(range(world)):
            data = fields.copy()
            token = data[0]
            if i == 0 and rank == 1:
                if name == "rank":
                    rank = world
                if name == "result":
                    token += 1
                if name == "peer":
                    data[-1] += 1
            tag = "QWEN35_MTP" if world == 1 else f"QWEN35_MTP_RANK {rank} {token}"
            log.append(tag + " " + " ".join(map(str, data)))
    if name == "slot_alias":
        storage[2][4] = storage[0][4]
    if name == "slot_range":
        storage[0][4] = 3
    if name == "slot_gap":
        storage[-1][5] += 1
    if name == "slot_missing":
        storage.pop()
    if name == "slot_count":
        storage[0][6] += 1
    if name == "slot_duplicate":
        storage.append(storage[0])
    log.extend("QWEN35_VERIFY_SLOT " + " ".join(map(str, fields)) for fields in reversed(storage))
    text = "\n".join(log)
    (directory / "native.stderr.log").write_text(text)
    try:
        inspect(text, world, (3, budget, 8, 3), outputs, contexts, 8, row)
    except (AssertionError, ValueError) as error:
        if name not in FAULTS or FAULTS[name] not in str(error):
            raise
        row["rejected"] = str(error)
    else:
        require(name in VALID, "missed invalid evidence")


def probe(args, directory, row, *, peer=False):
    """/** 一个真实会话先独立后并发，固定贪心、关闭 EOS、每个请求最多追加四个预测。 */"""
    world, budget = DEVICE[row["case"]]
    row.update(world=world, budget=budget)
    return collect_device(args, directory, row, world=world, mtp=4, budget=budget)


def device(directory, vocab, tokenizer, row):
    """/** 采样行按上下文还原成 UUID，逐请求对照同配置的独立生成和连续批处理结果。 */"""
    ready = row["ready"]
    check_mtp_report(ready, 4)
    require(ready["mtp_limit"] == 4, "capability")
    last = ready["startup_attempts"][-1]
    slots = row.get("verification_batch", 3)
    require((last["max_batch"], last["max_batched_tokens"]) == (slots, row["budget"]), "limits")
    contexts = {}
    for path in directory.glob("sample_*.bin"):
        _, ctx, generation, step = path.stem.split("_")
        with path.open("rb") as stream:
            key = SAMPLE.unpack(stream.read(SAMPLE.size))[0].hex()
        require(generation == "1" and int(step) > 0 and contexts.setdefault(int(ctx), key) == key, "context")
    outputs = {r["uuid"]: (r["request"], r["token_ids"]) for r in row["solo"] + row["batch"]}
    expected = slots * (4 if row.get("verification_batch") else 2)
    require(len(outputs) == len(contexts) == expected and set(outputs) == set(contexts.values()), "request identity")
    log = (directory / "session" / "native.stderr.log").read_text()
    inspect(log, row["world"], (slots, row["budget"], ready["kv_capacity"]["max_available_pages"], slots),
            outputs, contexts, vocab, row)
    audit_samples(directory, vocab, tokenizer, row)
    return contexts


if __name__ == "__main__":
    raise SystemExit(run_suite("MTP 多请求竞争和恢复", (*VALID, *FAULTS), (), DEVICE, fixture, device,
                               probe=probe, device_backend="process/TP1,TP2,TP4"))

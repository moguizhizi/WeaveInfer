#!/usr/bin/env python3
"""M3 第 20 组补测。用固定的非重复输入检查稠密随机 MTP 拒绝后各卡如何续算。"""

import json

from run_mtp_process import generate
from run_mtp_random import CASES, audit
from run_qwen35_batch import run_suite
from run_qwen35_graph import require

WORLDS = {f"tp{world}_{mode}": world for world in (1, 2, 4) for mode in ("full_vocab", "truncated")}


def probe(args, directory, row, *, peer=False):
    """/** 复用随机 MTP 的两组采样参数，给跨页后的拒绝和续算留足输出位置。 */"""
    config = json.loads((args.model / "config.json").read_text())
    require(config["model_type"] == "qwen3_5", "requires a dense Qwen3.5 checkpoint")
    vocab = config.get("text_config", config)["vocab_size"]
    world = WORLDS[row["case"]]
    _, temp, k, p, penalty = CASES[row["case"].split("_", 1)[1]]
    # 固定 ID 与请求种子，排除同一短周期前缀被连续预测命中的情形。
    prompt = [(7919 * i + 71) % 32000 for i in range(127)]
    require(max(prompt) < vocab, "prompt exceeds model vocabulary")
    request = dict(token_ids=prompt, max_new_tokens=32, temperature=temp, top_k=k, top_p=p,
                   repeat_penalty=penalty, seed=0, eos_token_ids=[])
    row["requested"] = 3
    generate(args, directory, row, request, "mtp", world, 0)
    return request, vocab, config["model_type"], world


def verify(directory, request, vocab, model_type, world, row):
    """/** 先核对逐卡候选与缓存，再按输出位置检查被拒候选未提交，后续验证使用补采样结果。 */"""
    audit(directory, request, vocab, model_type, world, row)
    records = row["ranks"][0]["retention"]
    row["accepted_candidates"] = sum(item["accepted"] for item in records)
    rejected = row["rejections"] = []
    for index, item in enumerate(records):
        accepted = item["accepted"]
        if accepted == len(item["candidates"]):
            continue
        # 步号从 1 开始，首次拒绝即停止本轮验证，剩余候选不计作拒绝。
        step = item["step"] + accepted
        candidate = item["candidates"][accepted]
        result = row["token_ids"][step - 1]
        require(result != candidate, "rejected token committed")
        continued = index + 1 < len(records)
        if continued:
            for rank in row["ranks"]:
                following = rank["retention"][index + 1]
                require(following["step"] == step + 1 and following["start"] == item["end"]
                        and following["x"] == result, "incorrect continuation after rejection")
        rejected.append(dict(step=step, candidate=candidate, replacement=result, continued=continued))
    require(any(event["continued"] for event in rejected), "no observed rejection followed by verification")


if __name__ == "__main__":
    raise SystemExit(run_suite("稠密随机 MTP 拒绝后续算", (), (), WORLDS, None, verify, probe=probe,
                               device_worlds=WORLDS))

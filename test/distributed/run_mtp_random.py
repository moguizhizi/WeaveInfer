#!/usr/bin/env python3
"""随机 MTP 正式进程检查。验证候选、输出位置和缓存回收，不用单条序列判定分布。"""
import json

from run_mtp_process import generate, history
from run_mtp_tp import build_mtp_fixture, rank_history
from run_process_tp import parse_report
from run_qwen35_batch import run_suite
from run_qwen35_graph import EMPTY, require
from weaveinfer.qwen3_process_chat import check_mtp_report

CASES = {
    "full_vocab": (12, 1.0, 0, 1.0, 1.0),
    "truncated": (12, 0.75, 20, 0.875, 1.125),
    "no_budget": (2, 0.75, 20, 0.875, 1.0),
}
WORLDS = {f"tp{world}_{case}": world for world in (1, 2, 4) for case in CASES}
FIXTURES = {"tp4": "", "reject": "", "no_verification": "missing verification", "changed_temp": "request or backend"}


def probe(args, directory, row, *, peer=False):
    """通过正式生成命令启用正温度与三步预测，固定请求种子和跨页输入。"""
    config = json.loads((args.model / "config.json").read_text())
    world = WORLDS[row["case"]]
    model_type = "qwen3_5_moe" if config.get("model_type", "").startswith("qwen3_5_moe") else "qwen3_5"
    require(model_type == "qwen3_5" or world == 1, "MoE MTP requires TP1")
    vocab = config.get("text_config", config)["vocab_size"]
    count, temp, k, p, penalty = CASES[row["case"].split("_", 1)[1]]
    request = dict(token_ids=[(3 + i % 23) % vocab for i in range(127)], max_new_tokens=count, temperature=temp,
                   top_k=k, top_p=p, seed=0, repeat_penalty=penalty, eos_token_ids=[])
    row["requested"] = 3
    generate(args, directory, row, request, "mtp", world, 0, model_type=model_type)
    return request, vocab, model_type, world


def audit(directory, request, vocab, model_type, world, row):
    """还原已接受的连续前缀和实际保留的缓存，检查无预算请求没有发起预测。"""
    path = directory / "mtp"
    report = parse_report((path / "stdout.log").read_text())
    check_mtp_report(report, row["requested"])
    require(request["temperature"] > 0, "expected random sampling")
    backend = "qwen35_moe" if model_type == "qwen3_5_moe" else "qwen35"
    require(report["status"] == "PASS" and report["finish_reason"] == "length" and
            report["backend"] == f"{backend}_process_tp{world}_eager" and report["model_type"] == model_type and
            len(report["model_features"]["ranks"]) == world and
            report["request"] == request and report["mtp_limit"] == row["requested"], "request or backend")
    tokens = row["token_ids"] = report["token_ids"]
    require(len(tokens) == request["max_new_tokens"] and all(type(i) is int and 0 <= i < vocab for i in tokens),
            "output length or vocabulary")
    require(report["cache_after_generate"] == report["cache_after_unload"] == EMPTY * world and
            report["shutdown_complete"] is True, "cleanup")
    histories = row["ranks"] = [{} for _ in range(world)]
    if world == 1:
        # 每例新建 Eager 进程。MoE 预热先申请并归还一个上下文，句柄递增且不复用。
        # 用预期分配顺序核对所有回执，不从待检的第一条回执反推身份。
        warmup_contexts = int(model_type == "qwen3_5_moe")
        history((path / "stderr.log").read_text(), request, tokens, row["requested"], vocab, histories[0],
                expected_context=warmup_contexts + 1)
    else:
        rank_history(directory, request, world, vocab, tokens, row["requested"], histories)
    require(bool(histories[0]["retention"]) == (request["max_new_tokens"] > 2), "unexpected prediction path")


def fixture(directory, name, row):
    """复用多卡报告夹具，禁止把温度被改写或未执行预测的普通请求记成随机验证成功。"""
    request, world = build_mtp_fixture(directory, name, row)
    request["temperature"] = 0.75
    path = directory / "mtp/stdout.log"
    report = parse_report(path.read_text())
    if name != "changed_temp":
        report["request"] = request
    path.write_text(json.dumps(report))
    try:
        audit(directory, request, 8, "qwen3_5", world, row)
    except (ValueError, RuntimeError) as error:
        if not FIXTURES[name] or FIXTURES[name] not in str(error):
            raise
        row["expected_error"] = str(error)
    else:
        require(not FIXTURES[name], "missed invalid evidence")


if __name__ == "__main__":
    raise SystemExit(run_suite("Qwen3.5 随机 MTP", FIXTURES, (), WORLDS, fixture, audit, probe=probe,
                               device_worlds=WORLDS))

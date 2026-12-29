#!/usr/bin/env python3
"""EP 输入上限、归属卡增长与故障换组。入口证据检查和 C++ 主机调度分开验收。"""
from run_expert_group import probe
from run_qwen35_batch import run_suite
from weaveinfer.qwen3_process_session import _capacity_evidence, _check_kv_growth, _check_kv_rejection
from weaveinfer.tp_load import validate_load

HOST = tuple("budget_input_" + name for name in ("single", "chunk", "reject", "wrong", "busy", "growth"))
HOST += tuple("budget_peer_" + name for name in ("full", "reverse", "tail", "bound", "busy", "cancel", "length"))
HOST += tuple("budget_guard_" + name for name in (
    "before", "boundary", "full", "best", "peer", "conflict", "cancel", "retry", "tp"))
REJECT = ("reject_max", "reject_min", "reject_sum", "reject_equal", "reject_tp", "reject_new_group")
GROW = ("grow_large", "grow_small", "grow_swapped", "grow_bad", "grow_negative", "grow_missing", "grow_bool",
        "grow_tp", "grow_tp_forged", "grow_wrong_error", "grow_new_group")
VALID = {"reject_max", "reject_tp", "reject_new_group", "grow_large", "grow_small", "grow_tp", "grow_new_group"}


def fixture(directory, name, row):
    """/**
     * 用空闲负载构造会话握手和换组快照，输入拒绝与生成耗尽使用不同上限。
     * @param directory 后台报告目录，原始用例保存在汇总记录中。
     * @param name 决定超限证据、请求长度和参与卡编号。
     * @param row 保存原始输入、回执和实际检测到的故障。
     */"""
    expert = name not in ("reject_tp", "grow_tp", "grow_tp_forged")
    workers = [dict(rank=i, total_pages=n, free_pages=n) for i, n in enumerate((16, 18))]
    load = validate_load(dict(workers=workers, kv_cache_usage=0), 2, idle=True,
                         resident_limit=16, expert_parallel=expert)
    advertised = dict(page_tokens=128, max_available_pages=16, expert_pages=[99])
    capacity = _capacity_evidence(advertised, load, expert)
    if name.endswith("new_group"):
        load["workers"][1].update(total_pages=17, free_pages=17)
        replacement = _capacity_evidence(advertised, load, expert)
        if capacity["expert_pages"] != (16, 18) or replacement["expert_pages"] != (16, 17):
            raise AssertionError("worker generations share the same capacity")
        row["previous"] = capacity
        capacity = replacement
    row["capacity"] = capacity
    if (expert and capacity["expert_pages"][0] != 16) or (not expert and "expert_pages" in capacity):
        raise AssertionError("accepted untrusted owner limits")
    result = row["response"] = dict(status="FAIL", cancelled=False, reusable=True)
    if name in REJECT:
        pages = {"reject_min": 16, "reject_sum": 34, "reject_tp": 16, "reject_new_group": 17}.get(name, 18)
        tokens = pages * 128 + int(name != "reject_equal")
        result.update(error="kv_cache_capacity_exceeded", steps=[], admitted=False,
                      kv_rejection=dict(input_tokens=tokens, required_pages=(tokens + 127) // 128,
                                        max_available_pages=pages, max_supported_input_tokens=pages * 128))
        reason = "inconsistent KV rejection evidence"
    else:
        pages = {"grow_small": 16, "grow_tp": 16, "grow_tp_forged": 16, "grow_new_group": 17}.get(name, 18)
        tokens = pages * 128
        result.update(error="next generation step exceeds resident KV capacity", finish_reason="error",
                      admitted=True, steps=[dict(token_id=7)])
        if name not in ("grow_missing", "grow_tp"):
            result["kv_growth_rank"] = {"grow_small": 0, "grow_swapped": 0, "grow_bool": True,
                                        "grow_bad": 2, "grow_negative": -1}.get(name, 1)
        reason = "invalid EP KV growth owner"
        if name == "grow_swapped":
            reason = "inconsistent KV growth evidence"
        if name in ("grow_tp_forged", "grow_wrong_error"):
            reason = "unexpected KV growth owner"
        if name == "grow_wrong_error":
            result["error"] = "unrelated failure"

    request = row["request"] = dict(token_ids=[1] * tokens, max_new_tokens=2)
    if name in GROW:
        result["request"] = request
    try:
        _check_kv_rejection(result, request, capacity)
        _check_kv_growth(result, request, capacity)
    except RuntimeError as error:
        if name in VALID or str(error) != reason:
            raise
        row["detected"] = str(error)
        return
    if name not in VALID:
        raise AssertionError("incorrect EP capacity evidence accepted")


if __name__ == "__main__":
    raise SystemExit(run_suite("专家组输入容量与归属卡增长", REJECT + GROW, HOST, (), fixture, None,
                               probe=probe, model_free=True))

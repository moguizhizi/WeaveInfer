#!/usr/bin/env python3
"""主机或磁盘回载前的显存页池容量保护，独立验收主机分配路径。"""

from run_process_tp import run_case
from run_qwen35_batch import run_suite

# 共同页数、已保护页数、回载目标页数、最小追加 Token、是否领取、K/V 淘汰数、实际领取总页数。
EXPECTED = {
    "reload_all":         [4, 0, 4,   1, 1, 2, 2, 4],
    "reload_partial":     [5, 2, 3,   1, 1, 1, 1, 5],
    "reload_immediate":   [4, 2, 2,   1, 1, 0, 0, 4],
    "reload_state":       [2, 2, 0,   1, 1, 0, 0, 2],
    "reload_state_short": [2, 2, 0, 769, 0, 0, 0, 0],
    "reload_exact":       [7, 2, 5, 128, 1, 3, 3, 7],
    "reload_cross":       [7, 2, 5, 129, 0, 0, 0, 0],
    "reload_short":       [8, 2, 6,   1, 0, 0, 0, 0],
    "reload_two":         [6, 2, 4, 129, 1, 2, 2, 6],
    "reload_key_busy":    [4, 2, 2,   1, 0, 0, 0, 0],
    "reload_value_busy":  [4, 2, 2,   1, 0, 0, 0, 0],
    "reload_free_busy":   [5, 2, 3,   1, 1, 2, 2, 5],
    "reload_logical":     [5, 2, 3,   1, 0, 0, 0, 0],
}
BAD = {
    "double_charge": ("reload_partial", 2, 5),
    "pre_eviction": ("reload_exact", 5, 4),
    "protected": ("reload_key_busy", 4, 1),
    "other_pool": ("reload_value_busy", 5, 1),
    "cross_page": ("reload_cross", 4, 1),
    "leak": ("reload_short", 7, 2),
    "wrong_count": ("reload_free_busy", 6, 1),
    "bool_count": ("reload_state", 4, True),
}


def verify(name, result):
    """/** 核对实际执行路径和两池的独立计数，禁止布尔值冒充整数。 */"""
    expected = EXPECTED[name.removeprefix("moe_")]
    values = result.get("pages")
    if (result.get("backend") != "worker/host" or result.get("scenario") != name or
            result.get("status") != "PASS" or values != expected or any(type(v) is not int for v in values)):
        raise AssertionError(f"{name} 应为 {expected}，实际 {result}")


def fixture(directory, name, row):
    """/** 独立计算两段最低需求，注入单项错误验证报告判读。 */"""
    case, index, bad = BAD.get(name, (name, None, None))
    count, kept, _, minimum = EXPECTED[case][:4]
    ready = 1 if case == "reload_free_busy" else 2
    safe = ready + 6 - kept
    if case in ("reload_key_busy", "reload_value_busy"):
        safe = ready
    if case == "reload_logical":
        safe = min(safe, 5 - kept)
    needed = count - kept
    ok = needed + (minimum + 127) // 128 <= safe
    retired = max(needed - ready, 0) if ok else 0
    values = [count, kept, needed, minimum, int(ok), retired, retired, count if ok else 0]
    if index is not None:
        values[index] = bad
    row["result"] = dict(backend="worker/host", scenario=case, pages=values, status="PASS")
    try:
        verify(case, row["result"])
    except AssertionError as error:
        if index is None:
            raise
        row["rejected"] = str(error)
    else:
        if index is not None:
            raise AssertionError("错误的回载记录被接受")


def host(args, directory, row, *, peer=False):
    """/** 使用已构建的 C++ 两池检查器，模拟传输保护，不提交设备复制。 */"""
    name = row["case"]
    command = [str(args.build.resolve() / "weaveinfer_kv_room_check"), name]
    row["result"] = run_case(name, command, directory, 20)
    verify(name, row["result"])


if __name__ == "__main__":
    raise SystemExit(run_suite("分层回载与后续最小输入的页池预检", (*EXPECTED, *BAD),
                               (*EXPECTED, *("moe_" + case for case in EXPECTED)), (), fixture, None, probe=host))

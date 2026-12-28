#!/usr/bin/env python3
"""加载期分块约束与逐轮预算。合成证据不加载主机检查器。"""

import sys

from run_process_tp import run_case
from run_qwen35_batch import run_suite

EXPECTED = {
    "legacy": [1, 1, 1, 1], "joint": [8, 192, 2, 193], "duplicate": [1], "zero": [1], "short": [1],
    "plain": [32, 1], "aligned": [0, 128, 256], "offset": [32, 32, 0], "tail": [20, 0, 20],
    "fragment": [128, 132, 0, 132, 135], "pressure": [0, 0, 256, 128, 20],
    "reserve": [12, 256, 16, 512], "admit": [256, 2, 20, 1],
    "tokens": [4, 131, 2, 1], "slots": [3, 130, 2, 1], "fixed": [1, 0],
    "direct": [256, 129, 1], "round": [2, 256, 20, 2, 64, 129], "invalid": [0],
}
BAD = {
    "by_length": ("offset", [128, 0, 0]), "discard_tail": ("tail", [0, 0, 128]),
    "unreachable": ("fragment", [256, 128, 128, 128, 128]),
    "overdraft": ("pressure", [256, 256, 256, 128, 20]), "wrong_rank": ("joint", [4, 64, 2, 65]),
    "incorrect_restore": ("reserve", [13, 256, 15, 512]), "one_page": ("admit", [1, 1, 1, 1]),
    "rewrite": ("fixed", [2, 1]), "early": ("round", [2, 256, 44, 2, 64, 85]),
    "missing_decode": ("direct", [256, 129]), "wrong_type": ("invalid", [False]),
    "truncated": ("short", []),
}


def verify(mode, report):
    """/** 检查命令身份、真实执行边界及逐轮长度或单轮账目。 */"""
    values = report.get("observed")
    if (report.get("backend") != "scheduler/host" or report.get("status") != "PASS"
            or report.get("scenario") != mode or values != EXPECTED[mode]
            or any(type(n) is not int for n in values)):
        raise AssertionError(f"{mode} 预期 {EXPECTED[mode]}，实际 {report}")


def host(args, directory, row, *, peer=False):
    """/** 主机程序调用正式编码、汇总及调度。不启动 GPU。 */"""
    mode = row["case"]
    row["result"] = run_case(mode, [str(args.build.resolve() / "weaveinfer_prefill_limits_check"), mode], directory, 20)
    verify(mode, row["result"])


def sizes(start, end, *, minimum=1, alignment=128, tail=1):
    """/** 枚举可到达的结束点，独立于 C++ 的向下取整算法。 */"""
    return [n for n in range(1, end - start + 1) if
            (n == end - start and n >= tail) or
            (n >= minimum and (start + n) % alignment == 0 and start + n + tail <= end)]


def fit(options, budget):
    """/** 在当前预算中选择能提交的最大实际长度。 */"""
    return max((n for n in options if n <= budget), default=0)


def observe(mode):
    """/** 从合法位置、容量和执行顺序构造模拟证据，不调用本地构建程序。 */"""
    if mode == "plain":
        steps = sizes(0, 1024, alignment=1)
        return [fit(steps, 32), min(steps)]
    if mode == "aligned":
        return [fit(sizes(0, 1024), n) for n in (127, 128, 300)]
    if mode in ("offset", "tail"):
        steps = sizes(96, 1024) if mode == "offset" else sizes(256, 276, minimum=128)
        return ([min(steps), fit(steps, 32), fit(steps, 31)] if mode == "offset" else
                [fit(steps, 32), fit(steps, 19), min(steps)])
    if mode == "fragment":
        a, b = (sizes(start, 260, minimum=32, tail=8) for start in (0, 128))
        return [fit(a, 256), min(b), fit(b, 128), fit(b, 132), max(min(sizes(0, n, minimum=32, tail=8))
                                                                  for n in range(8, 261))]
    if mode == "joint":
        boundary = next(n for n in range(8, 2049) if n % 64 == n % 96 == 0)
        return [8, boundary, 2, boundary + 1]
    if mode == "pressure":
        data = []
        for start, end, tokens, pages in ((0, 900, 255, 3), (0, 900, 512, 1), (0, 900, 512, 16),
                                          (128, 900, 512, 16), (128, 148, 512, 16)):
            steps = sizes(start, end, alignment=256)
            feasible = [n for n in steps if n <= min(tokens, 128 * pages)]
            data.append(fit(feasible, 128) or min(feasible, default=0))
        return data
    if mode == "reserve":
        return [16 - 2 - 2, 512 - 256, 16, 512]
    if mode == "admit":
        return [x for n in (900, 20) for count in [min(sizes(0, n, alignment=256))]
                for x in (count, (count + 127) // 128)]
    if mode == "tokens":
        return [4, 4 - 1 + 128, 2, 1]
    if mode == "slots":
        return [130 - 128 + 1, 130, 2, 1]
    if mode == "fixed":
        return [int(130 < 4 - 1 + 128), 0]
    if mode == "round":
        first = fit(sizes(0, 320), 300)
        remaining = 300 - first
        accepted = [n for end in (129, 20) if (n := fit(sizes(0, end), remaining))]
        return [len(accepted) + 1, first, *accepted, 2, 320 - first, 129]
    if mode == "direct":
        n = fit(sizes(0, 385), 300)
        return [n, 385 - n, 1]
    if mode == "invalid":
        return [int(bool(sizes(0, 7, tail=8)))]
    if mode == "legacy":
        return [1] * 4
    if mode in ("duplicate", "zero", "short"):
        return [1]
    raise ValueError(mode)


def fixture(directory, name, row):
    """/** 核对模拟输出，要求所有故意损坏的证据被拒绝。 */"""
    mode, override = BAD.get(name, (name, None))
    observed = observe(mode)
    row["result"] = dict(backend="scheduler/host", status="PASS", scenario=mode,
                         observed=override if override is not None else observed)
    try:
        verify(mode, row["result"])
    except AssertionError as error:
        if name not in BAD:
            raise
        row["rejected"] = str(error)
    else:
        if name in BAD:
            raise AssertionError("非法调度记录被接受")


if __name__ == "__main__":
    sys.exit(run_suite("进程后端 Prefill 分块约束与启动下限", (*EXPECTED, *BAD), tuple(EXPECTED), (), fixture, None, probe=host))

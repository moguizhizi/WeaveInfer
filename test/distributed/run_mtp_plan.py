#!/usr/bin/env python3
"""检查 MTP 混合计划、设备输入映射与错误拒绝。"""

from run_process_tp import run_case
from run_qwen35_batch import run_suite

EXPECTED = dict(off=1, single=5, pair=9, reverse=9, mixed=15, equal_verify=9, different_verify=9, plain_graph=3)
EXPECTED.update(random=9, random_stream=2)
EXPECTED.update(dict.fromkeys(("zero", "negative_size", "prefill", "trace", "no_step", "first", "no_position",
                               "ahead", "single_control", "repeat", "truncated", "swapped", "strip", "graph",
                               "over_limit", "disabled", "worker_limit", "no_guard", "lost_sample", "generation",
                               "wrong_step"), -1))


def probe(args, directory, row, *, peer=False):
    """/** 主机检查使用正式 C++ 批次编解码和设备槽映射，不创建 CUDA 上下文。 */"""
    name = row["case"]
    command = [str(args.build.resolve() / "weaveinfer_mtp_plan_check"), name]
    result = row["native"] = run_case(name, command, directory, 30, parse_json=False)
    output = (directory / f"{name}.stdout.log").read_text()
    row.update(trace=output, expected=EXPECTED[name])
    if result["status"] != "PASS" or output != f"PLAN {name} {EXPECTED[name]}\n":
        raise AssertionError(f"unexpected plan {name}: {output!r}")


if __name__ == "__main__":
    raise SystemExit(run_suite("进程 MTP 混合计划", (), tuple(EXPECTED), (), None, None, probe=probe))

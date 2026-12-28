#!/usr/bin/env python3
"""KV 抢占名单与正式调度流程。报告模拟和 C++ 主机回执分开运行，均不执行 GPU 前向。"""

import sys

from run_process_tp import run_case
from run_qwen35_batch import run_suite


PLANS = {
    "one": [4], "two": [4, 3], "one_survivor": [4, 3, 2], "split": [4, 3],
    "unhelpful": [3], "priority": [2], "readmitted": [1], "tie": [3], "unsafe": [3],
    "no_fit": [], "already_free": [], "last": [], "shared": [3], "shared_last": [3, 4],
    "shared_outside": [3, 2],
}
EXPECTED = {mode: dict(victims=plan) for mode, plan in PLANS.items()}
EXPECTED.update(
    missing_pool=dict(rejected="invalid KV preemption snapshot"),
    duplicate=dict(rejected="invalid KV preemption snapshot"),
    overflow=dict(rejected="KV preemption credit overflow"),
    flow_fcfs=dict(victim=2, resumes=1, tokens_1=[9, 10], tokens_2=[17, 18]),
    flow_priority=dict(victim=1, resumes=1, tokens_1=[9, 10], tokens_2=[17, 18]),
    flow_alone=dict(failure="next generation step exceeds resident KV capacity", tokens_1=[9], tokens_3=[25]),
    flow_incomplete=dict(victim=2, failure="rank=3 invalid executor progress or usage"),
)
BAD = {
    "wrong_order": ("two", dict(victims=[3, 4])),
    "double_count": ("shared_outside", dict(victims=[3, 4])),
    "split_match": ("split", dict(victims=[4])),
    "early_release": ("flow_incomplete", dict(resumes=1)),
    "lost_output": ("flow_priority", dict(tokens_2=[17])),
    "false_success": ("flow_alone", dict(victim=1)),
}
HOST = tuple("kv_preempt_" + mode for mode in EXPECTED)
FIXTURES = tuple(EXPECTED) + tuple(BAD)
EVIDENCE = set().union(*(data.keys() for data in EXPECTED.values()))


def verify(mode, data):
    """/** 结果必须包含场景所需的全部证据，不能在无解或归还失败时同时报告成功。 */"""
    actual = {field: data[field] for field in EVIDENCE if field in data}
    if actual != EXPECTED[mode]:
        raise AssertionError(f"{mode} 抢占名单、重算输出或拒绝原因不匹配 {actual!r}")


def fixture(directory, name, row):
    """/** 逐项检查正确报告和人为破坏的证据。本入口不运行 C++ 调度。 */"""
    mode, patch = BAD.get(name, (name, {}))
    row["result"] = data = dict(EXPECTED[mode], **patch)
    try:
        verify(mode, data)
    except AssertionError as error:
        if name not in BAD:
            raise
        row["rejected"] = str(error)
    else:
        if name in BAD:
            raise AssertionError("错误的抢占报告未被拒绝")


def host(args, directory, row, *, peer=False):
    """/** 使用已有主机检查器核实试算和 TP4 控制回执，保存逐请求输出或原始错误。 */"""
    name = row["case"]
    command = [str(args.build.resolve() / "weaveinfer_tp_check"), "--control-only", "--case", name]
    row["result"] = data = run_case(name, command, directory, 20)
    if (name not in HOST or data.get("case") != name or data.get("status") != "PASS" or
            data.get("backend") != "process/control-only" or data.get("reaped") is not True):
        raise AssertionError("主机检查失败或缺少回收证据")
    verify(name[len("kv_preempt_"):], data)


if __name__ == "__main__":
    sys.exit(run_suite("KV 抢占试算和逐卡归还", FIXTURES, HOST, (), fixture, None, probe=host))

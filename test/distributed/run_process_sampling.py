#!/usr/bin/env python3
"""检查已有 C++ 公共采样产物的单项输出。合成模式只验证报告判定。"""

import json

from run_process_tp import run_case
from run_qwen35_batch import run_suite

GOLDEN = {
    "greedy_tie": 1, "greedy_negative": 1, "uniform_left": 0, "uniform_boundary": 1,
    "uniform_below_boundary": 0, "uniform_right": 3, "top_p_boundary": 1, "top_p_above_boundary": 2,
    "top_p_below_boundary": 1, "top_k": 2, "top_k_then_p": 1, "top_k_larger_than_vocab": 1,
    "tiny_temperature": 1,
    "penalty_positive": 1, "penalty_negative": 1, "penalty_topk": 1, "penalty_window": 0,
    "penalty_zero": "invalid sampling parameters",
    **dict.fromkeys(("empty", "draw_one", "draw_negative", "draw_nan"), "invalid sampling input"),
    **dict.fromkeys(("nan_logits", "inf_logits"), "nonfinite logits"),
    **dict.fromkeys(("negative_temperature", "infinite_temperature", "zero_top_p", "large_top_p", "nan_top_p"),
                    "invalid sampling parameters"),
}
STREAMS = ("legacy", "seed_zero", "seed_max", "resume", "resume_last", "reorder", "ordinal",
           "zero_step", "repeat", "skip_step")
FIXTURES = {"valid_id": "", "valid_error": "", "valid_stream": "", "wrong_error": "sampling rejection",
            "wrong_id": "sampled token", "bool_id": "sampled token", "extra": "sampling identity",
            "wrong_stream": "stream identity", "missing": "draw count", "wrong_step": "draw step",
            "wrong_bits": "draw bits", "out_of_range": "draw bits", "duplicate": "draw count",
            "float_id": "sampled token", "failed_process": "native sampling failed"}


def audit(name, report):
    """/**
     * 校验单项原生证据。抽样随机数以 53 位整数的十进制字符串逐位比较。
     * @param name 调用方请求的黄金用例或随机流用例。
     * @param report 已核对进程退出码的原生结果。
     */"""
    if report.get("status") != "PASS":
        raise ValueError("native sampling failed")
    if name in GOLDEN:
        items = report.get("cases", [])
        if (len(items) != 1 or items[0].get("case") != name or items[0].get("status") != "PASS"
                or items[0].get("backend") != "coordinator_cpu_sampler" or items[0].get("failed_elements") != 0):
            raise ValueError("sampling identity")
        item, expected = items[0], GOLDEN[name]
        if isinstance(expected, str):
            if "actual" in item or item.get("error") != expected:
                raise ValueError("sampling rejection")
        elif type(item.get("actual")) is not int or item["actual"] != expected or "error" in item:
            raise ValueError("sampled token")
        return

    if name not in STREAMS or report.get("stream") != name:
        raise ValueError("stream identity")
    steps = {"resume_last": (1, 2048), "reorder": (1, 2, 3)}.get(name, (1, 2))
    draws = report.get("draws", [])
    if len(draws) != len(steps):
        raise ValueError("draw count")
    for step, draw in zip(steps, draws):
        if draw.get("step") != str(step):
            raise ValueError("draw step")
        actual = draw.get("actual")
        if (not isinstance(actual, str) or not actual.isascii() or not actual.isdecimal() or len(actual) > 16
                or not 0 <= int(actual) < 2**53 or actual != draw.get("expected")):
            raise ValueError("draw bits")


def fixture(directory, name, row):
    """/**
     * 只构造主机报告，不调用原生程序。
     * @param directory 本用例的独立日志目录。
     * @param name 指定证据或要注入的错误。
     * @param row 保存实际拒绝位置。
     */"""
    if name in ("valid_id", "wrong_id", "bool_id", "float_id", "extra", "valid_error", "wrong_error"):
        rejection = name.endswith("_error")
        key = "draw_one" if rejection else "greedy_tie"
        item = dict(case=key, backend="coordinator_cpu_sampler", failed_elements=0, status="PASS")
        if rejection:
            item["error"] = "invalid sampling input" if name == "valid_error" else "allocation failed"
        else:
            item["actual"] = {"bool_id": True, "wrong_id": 0, "float_id": 1.0}.get(name, 1)
        report = dict(status="PASS", cases=[item] * (2 if name == "extra" else 1))
    else:
        key = "resume_last"
        draws = [dict(step="1", actual="0", expected="0"), dict(step="2048", actual="79", expected="79")]
        report = dict(status="PASS", stream=key, draws=draws)
        if name == "wrong_stream":
            report["stream"] = "legacy"
        elif name == "missing":
            draws.pop()
        elif name == "duplicate":
            draws.append(draws[-1])
        elif name == "wrong_step":
            draws[1]["step"] = "2"
        elif name == "wrong_bits":
            draws[1]["actual"] = "78"
        elif name == "out_of_range":
            draws[1].update(actual=str(2**53), expected=str(2**53))
        elif name == "failed_process":
            report["status"] = "FAIL"

    (directory / "input.json").write_text(json.dumps(report))
    try:
        audit(key, report)
    except ValueError as error:
        if str(error) != FIXTURES[name]:
            raise
        row["rejected"] = str(error)
    else:
        if FIXTURES[name]:
            raise AssertionError(f"invalid sampling report accepted: {name}")


def probe(args, directory, row, *, peer=False):
    """/**
     * 从指定构建目录启动已有主机检查器，不启动 Worker、不构建。
     * @param args 含已有产物所在目录。
     * @param directory 单个用例的日志路径。
     * @param row 记录完整命令、种子、证据及失败原因。
     * @param peer 统一运行接口的保留参数。
     */"""
    name = row["case"]
    binary = args.build.resolve() / "weaveinfer_tp_sampling_check"
    if name in STREAMS:
        row["seed"] = {"seed_max": 2**32 - 1, "seed_zero": 0}.get(name, 42)
    mode = "--case" if name in GOLDEN else "--stream"
    result = row["native"] = run_case(name, [str(binary), mode, name], directory, 30)
    audit(name, result)


if __name__ == "__main__":
    raise SystemExit(run_suite("进程公共 CPU 采样与请求随机流", FIXTURES, (*GOLDEN, *STREAMS), (),
                               fixture, None, probe=probe))

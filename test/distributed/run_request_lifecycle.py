#!/usr/bin/env python3
"""分开执行已有 C++ 生命周期契约和 Python 常驻会话故障注入，均不触发编译。"""

import argparse
import json
import os
from pathlib import Path
import shlex
import sys
import traceback

from run_process_tp import capture, run_case, save_report
from weaveinfer.qwen3_process_session import GenerationCleanupError, Qwen3ProcessSession

HOST = (
    "finish_created", "finish_waiting", "finish_empty", "finish_error", "finish_cancel",
    "finish_timeout", "finish_eos", "finish_stop", "finish_length", "session_eos_length",
    "session_cancel_eos", "session_eos_cleanup", "session_cancel_cleanup", "session_observer_cleanup",
    "resource_late_allocation", "resource_rejected", "resource_draining", "resource_lost_release",
    "resource_resume_drain", "resource_lost_allocation", "allocation_split", "allocation_fused",
    "phase_direct", "phase_bounds", "phase_opening", "phase_decode", "phase_ahead",
    "preempt_retain", "preempt_chunk", "preempt_stale", "preempt_cancel", "preempt_lost",
    "preempt_prefix", "preempt_cold",
    "history_initial", "history_input", "history_count", "history_wire", "history_receipt",
)
# 每个有效报告分别核对触发收尾的原因和上层异常。非法报告不能进入普通取消路径。
VALID = {
    "cleanup_after_cancel": ("cancelled", "generation cancelled"),
    "cleanup_after_eos": ("eos", "release rejected"),
    "cleanup_after_error": ("error", "observer stopped"),
    "cleanup_no_log": ("cancelled", "generation cancelled"),
}
INVALID = {
    "cleanup_wrong_uuid": "identity", "cleanup_zero": "identity", "cleanup_overflow": "identity",
    "cleanup_missing_error": "report", "cleanup_reason": "report", "cleanup_reusable": "report",
    "cleanup_conflict": "report",
}


def fixture(name, root):
    """/**
     * 从正式 Python 会话发送请求，模拟协调器只替换应答。检验后续请求被拒及子进程回收。
     * @param name 单个归还故障或协议异常。
     * @param root 独立的模型配置及进程日志目录，模拟分支不加载模型。
     * @return 失败诊断及隔离状态。错误类型或证据不匹配时抛异常。
     */"""
    root.mkdir()
    config = dict(model_type="qwen3_5", text_config=dict(model_type="qwen3_5_text", vocab_size=16))
    (root / "config.json").write_text(json.dumps(config))
    binary = Path(__file__).with_name("qwen35_entry_fixture.py").resolve()
    session = Qwen3ProcessSession(binary, binary, root, "0", root / "logs", timeout=15,
                                  request_log=name != "cleanup_no_log", environment=dict(os.environ, CUDA_VISIBLE_DEVICES="0"))
    key = "00112233445546778899aabbccddeeff"
    prompt = dict(token_ids=[1], max_new_tokens=1)
    try:
        with session:
            session.generate(prompt, _uuid=key)
    except GenerationCleanupError as exc:
        if name not in VALID:
            raise
        reason, primary = VALID[name]
        info = dict(uuid=key, generation="1", finish_reason=reason, error="release rejected")
        if exc.report["error"] != primary or exc.report["request_cleanup"] != info:
            raise AssertionError("lost primary or cleanup failure") from exc
        evidence = dict(error=primary, request_cleanup=info)
    except RuntimeError as exc:
        if name not in INVALID or str(exc) != "invalid request cleanup " + INVALID[name]:
            raise
        evidence = dict(error=str(exc))
    else:
        raise AssertionError("accepted failed cleanup")

    if session.state != "failed" or not session.process_group_reaped:
        raise AssertionError("unconfirmed session not isolated")
    try:
        session.generate(prompt)
    except RuntimeError as exc:
        if str(exc) != "session is failed":
            raise
    else:
        raise AssertionError("reused failed session")
    reports = list((root / "logs").glob("*.response.json"))
    if name == "cleanup_no_log":
        if reports:
            raise AssertionError("unexpected request log")
    elif len(reports) != 1 or json.loads(reports[0].read_text()).get("uuid") != key:
        raise AssertionError("missing failure evidence")
    return dict(evidence, reaped=True)


def main():
    """/** 单独汇总主机契约或会话模拟，未运行的类别不计入验收。 */"""
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--fixtures-only", action="store_true")
    mode.add_argument("--build", type=Path, help="含已构建 weaveinfer_executor_check 的目录")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    out = args.output.resolve()
    if not out.is_dir() or (out / "summary.json").exists():
        parser.error("需要新建结果目录")
    cases = (*VALID, *INVALID) if args.fixtures_only else HOST
    if not 0 < len(cases) == len(set(cases)) <= 50:
        parser.error("用例数量或名称错误")
    meta = dict(report_title="进程请求生命周期", expected_case_count=len(cases),
                command=shlex.join([sys.executable, *sys.argv]), git=capture(["git", "rev-parse", "HEAD"]),
                gpu="未使用", cuda="未使用", architecture="Python 模拟" if args.fixtures_only else "主机契约",
                warmup=0, iterations=1, repeats=1)
    rows = []
    for name in cases:
        if args.fixtures_only:
            row = dict(case=name, backend="python/session", status="FAIL")
            try:
                row.update(status="PASS", result=fixture(name, out / name))
            except Exception:
                row["reason"] = traceback.format_exc()
                traceback.print_exc()
        else:
            row = run_case(name, [str(args.build.resolve() / "weaveinfer_executor_check"), name], out, 15)
        (out / (name + ".json")).write_text(json.dumps(row, ensure_ascii=False, indent=2))
        rows.append(row)
        status = save_report(out, rows, meta)
    return int(status != "PASS")


if __name__ == "__main__":
    sys.exit(main())

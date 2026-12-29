#!/usr/bin/env python3
"""运行中单步 KV 增长诊断。模拟协调器检查真实会话的失败交付与复用，原生检查另用已有产物。"""

import json
import os
from pathlib import Path
import sys

from run_process_tp import run_case
from run_qwen35_batch import run_suite
from weaveinfer.qwen3_process_session import GenerationRejected, Qwen3ProcessSession


VERDICTS = {
    "tail": (511, 4, "writable"), "fits": (384, 3, "writable"), "busy": (384, 4, "busy"),
    "full": (512, 4, "exceeded"), "max_position": (2**32 - 1, 2**32 - 1, "exceeded"),
    "bad_total": (384, 5, "inconsistent KV occupancy"), "bad_held": (384, 2, "inconsistent KV occupancy"),
    "unconfirmed": (384, 4, "missing KV page size"),
}
DIRECT = ("direct_plain", "direct_ready", "direct_safe")
HOST = tuple("kv_progress_" + key for key in (*VERDICTS, *DIRECT))
BROKEN = {key: "invalid KV growth result" for key in (
    "waiting", "flag", "wrong_request", "wrong_reason", "new_output", "bad_token")}
BROKEN.update({key: "inconsistent KV growth evidence" for key in ("short", "over", "no_steps", "stopped", "limit")})
BROKEN["active"] = "invalid KV state"
FIXTURES = tuple("resident_growth_" + key for key in ("tp1", "tp4", "stream", *BROKEN))


def fixture(directory, name, row):
    """/** 通过真实常驻会话接收模拟结果，错误证据须隔离，确认收尾后仍能完成下一请求。 */"""
    mode = name[len("resident_growth_"):]
    devices = "0" if mode == "tp1" else "2,0,3,1" if mode == "tp4" else "1,0"
    binary = Path(__file__).with_name("qwen35_entry_fixture.py").resolve()
    config = dict(model_type="qwen3_5", text_config=dict(model_type="qwen3_5_text", vocab_size=16))
    (directory / "config.json").write_text(json.dumps(config))
    session = Qwen3ProcessSession(binary, binary, directory, devices, directory / "logs", timeout=8,
                                  environment=dict(os.environ, CUDA_VISIBLE_DEVICES=devices))
    length = {"short": 2047, "over": 2049, "stream": 2047}.get(mode, 2048)
    request = dict(token_ids=[1] * length, max_new_tokens=1 if mode == "limit" else 3)
    if mode == "stopped":
        request["eos_token_ids"] = [7]
    row["streamed"] = streamed = []
    try:
        with session:
            row["ready"] = session.ready
            try:
                session.generate(request, on_token=streamed.append if mode == "stream" else None)
            except GenerationRejected as error:
                row["error"] = report = error.report
                expected = [7, 8] if mode == "stream" else [7]
                if (mode in BROKEN or report.get("finish_reason") != "error" or "kv_rejection" in report or
                        report.get("admitted") is not True or session.state != "ready" or
                        [step["token_id"] for step in report["steps"]] != expected or
                        streamed != (expected if mode == "stream" else [])):
                    raise AssertionError("错误增长回执被接受或丢失已交付进度")
            else:
                raise AssertionError("错误增长回执被当作成功生成")
            row["next"] = session.generate(dict(token_ids=[2], max_new_tokens=1))
            if row["next"]["token_ids"] != [3] or row["next"]["workers"] != row["ready"]["workers"]:
                raise AssertionError("未在同一组 Worker 继续生成")
    except RuntimeError as error:
        if mode not in BROKEN or BROKEN[mode] not in str(error) or session.state != "failed":
            raise
        row["isolated"] = str(error)
    if not session.process_group_reaped:
        raise AssertionError("未确认回收模拟进程组")


def probe(args, directory, row, *, peer=False):
    """/** 主机检查使用正式常驻页池上限，并区分暂不可用、单步超限与资源异常。 */"""
    name = row["case"]
    command = [str(args.build.resolve() / "weaveinfer_tp_check"), "--control-only", "--case", name]
    row["result"] = result = run_case(name, command, directory, 20)
    if (result.get("status") != "PASS" or result.get("case") != name or result.get("reaped") is not True or
            result.get("backend") != "process/control-only"):
        raise AssertionError("KV 增长检查未正常完成")
    mode = name[len("kv_progress_"):]
    if mode in DIRECT:
        if (result.get("failure") != "next generation step exceeds resident KV capacity" or
                result.get("delivered") != [9, 10] or result.get("next") != [9, 10] or
                result.get("batches") != 4 or result.get("releases") != 2):
            raise AssertionError("单请求增长超限时的已交付输出、资源归还或会话复用异常")
        return
    observed = tuple(result.get(field) for field in ("computed", "occupied", "verdict"))
    if observed != VERDICTS[mode]:
        raise AssertionError(f"KV 增长诊断错误 {observed!r}")


if __name__ == "__main__":
    sys.exit(run_suite("运行中请求 KV 增长诊断", FIXTURES, HOST, (), fixture, None, probe=probe))

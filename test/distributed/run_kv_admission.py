#!/usr/bin/env python3
"""核对单卡入队前的容量拒绝。模拟模式走正式 HTTP 和常驻会话，主机模式仅调用已有检查器。"""

from contextlib import contextmanager
import json
import os
from pathlib import Path
import sys

from run_http_admission import call, payload, require, serving
from run_process_tp import run_case
from run_qwen35_batch import run_suite
from weaveinfer.qwen3_process_session import Qwen3ProcessSession

BROKEN = ("kv_http_missing", "kv_http_wrong_pages", "kv_http_wrong_demand", "kv_http_wrong_length",
          "kv_http_non_integer", "kv_http_spurious")
FIXTURES = (*BROKEN, "kv_http_json", "kv_http_sse", "kv_http_equal", "kv_http_context", "kv_http_legacy",
            "kv_http_bad_limit", "kv_http_large")
HOST = ("resident_below", "resident_equal", "resident_over", "resident_fragment", "resident_decode",
        "resident_unknown", "resident_restore", "resident_after_use")


@contextmanager
def check_shutdown(name, row):
    """/** 协议错误必须在响应和关闭两个位置均可观测，且不允许掩盖其他断言。 */"""
    try:
        yield
    except RuntimeError as error:
        expected = "invalid KV rejection result" if name == "kv_http_missing" else "inconsistent KV rejection evidence"
        if name not in BROKEN or str(error) != expected or error.__context__ or not row.get("isolated"):
            raise
        row["shutdown_error"] = str(error)
    else:
        require(name not in BROKEN, "failed session closed as healthy")


def fixture(directory, name, row):
    """/** 传递实际分词结果，模拟协调器上报的容量和拒绝。核对结构化错误、会话复用或隔离。 */"""
    binary = Path(__file__).with_name("qwen35_entry_fixture.py").resolve()
    config = dict(model_type="qwen3_5", text_config=dict(model_type="qwen3_5_text", vocab_size=16, eos_token_id=15))
    (directory / "config.json").write_text(json.dumps(config))
    session = Qwen3ProcessSession(binary, binary, directory, "0", directory / "logs", timeout=8,
                                  environment=dict(os.environ, CUDA_VISIBLE_DEVICES="0"))
    if name == "kv_http_bad_limit":
        try:
            with session:
                raise AssertionError("accepted invalid KV capacity")
        except RuntimeError as error:
            require("invalid TP1 KV capacity" in str(error) and session.process_group_reaped, str(error))
        return

    size = 2048 if name in ("kv_http_context", "kv_http_equal", "kv_http_spurious") else 2049
    if name == "kv_http_large":
        size = 8192
    with check_shutdown(name, row), session, serving(directory, session, 1) as (service, server):
        service.tokenizer.apply_chat_template.side_effect = lambda messages, **kw: (
            [1] * size if messages[0]["content"] == "A" else [3])
        data = payload(stream=name == "kv_http_sse")
        if name == "kv_http_context":
            data["max_tokens"] = 2
        status, response = call(server, "A", data)
        row.update(http_status=status, response=response)
        require(service.health()["inflight_requests"] == 0, "leaked admission slot")
        if name in BROKEN:
            require(status == 503 and session.state == "failed" and session.process_group_reaped,
                    "untrusted refusal must fail closed")
            require("kv_cache_capacity_exceeded" not in str(response), "invalid verdict exposed to client")
            row["isolated"] = True
        else:
            if name == "kv_http_equal":
                require(status == 200 and response["usage"]["prompt_tokens"] == 2048, "rejected exact capacity")
            elif name in ("kv_http_context", "kv_http_legacy"):
                require(status == 400 and "code" not in response["error"], "misreported input validation")
                if name == "kv_http_legacy":
                    require(not (directory / "logs/request-000001.json").exists(), "legacy length check bypassed")
            else:
                expected = dict(code="kv_cache_capacity_exceeded", input_tokens=2049, required_pages=17,
                                max_available_pages=16, max_supported_input_tokens=2048, retryable=False,
                                message="输入长度超过当前推理副本的 KV Cache 容量上限，请将输入缩短至 2048 个 Token 以内。")
                if name == "kv_http_large":
                    expected.update(input_tokens=8192, required_pages=64, max_available_pages=48,
                                    max_supported_input_tokens=6144,
                                    message="输入长度超过当前推理副本的 KV Cache 容量上限，请将输入缩短至 6144 个 Token 以内。"
                                            "当前入口的上下文另限 2048 个 Token，请同时为生成留出空间。")
                require(status == 400 and response == dict(error=expected), "incorrect permanent rejection")
            status, response = call(server, "B", payload("B"))
            require(status == 200 and response["choices"][0]["message"]["content"] == "3", "recovery failed")
    require(session.process_group_reaped, "unreaped fixture")


def probe(args, directory, row, *, peer=False):
    """/** 主机检查器实际调用 C++ 入队与生成，核对模拟 Worker 的收发次数。 */"""
    name = row["case"]
    command = [str(args.build.resolve() / "weaveinfer_tp_check"), "--control-only", "--case", name]
    result = run_case(name, command, directory, 20)
    row["result"] = result
    rejected = name in ("resident_over", "resident_fragment", "resident_after_use", "resident_restore")
    if (result.get("status") != "PASS" or result.get("case") != name or result.get("reaped") is not True
            or result.get("backend") != "process/control-only" or result.get("rejected") is not rejected
            or result.get("resident_verified") is not True or result.get("begun") != int(name == "resident_after_use")):
        raise AssertionError(f"missing admission evidence: {result}")


if __name__ == "__main__":
    if any(arg == "--model" or arg.startswith("--model=") for arg in sys.argv[1:]):
        sys.exit("仅支持 HTTP 模拟和主机检查")
    sys.exit(run_suite("单卡 KV 容量检查与错误回执", FIXTURES, HOST, (), fixture, None, probe=probe))

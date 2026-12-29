#!/usr/bin/env python3
"""核对稠密进程加载能力、逐卡交集和请求必要能力拒绝路径。"""
import json
import sys
from unittest.mock import Mock, patch

from run_process_tp import run_case
from run_qwen35_batch import run_suite
from run_qwen35_prefix import fixture as entry
from run_qwen35_validation import fixture as checkpoint, check_fixture
from weaveinfer.qwen3_process_chat import prepare_request
from weaveinfer.qwen3_process_server import HTTPError, validate_payload


INVALID = {f"caps_{name}": "invalid model features at rank" for name in (
    "missing", "prefix", "host", "duplicate", "invalid", "overlong", "oversized", "empty", "not_string")}
INVALID.update({f"caps_{name}": "invalid model feature report" for name in ("count", "null", "extra", "lost")})
INVALID.update(caps_wrong_common="inconsistent common model features", caps_order="inconsistent common model features",
               caps_changed="model features changed", host_missing="invalid model feature report")
TEXT = ("chat_text", "chat_image", "chat_extra", "raw_image", "raw_messages", "http_image", "http_text")
FIXTURES = TEXT + tuple("resident_prefix_" + name for name in ("caps_single", "caps_multi", "caps_four", *INVALID))
HOST = tuple("caps_" + name for name in (
    "single", "common", "optional", "prefix", "missing", "required", "chunk", "preempt", "unasked",
    "mixed", "short", "zero", "count", "duplicate", "name", "overlong", "trailing", "greedy", "sample",
    "disk", "disk_partial", "disk_without_host"))


def text_input(directory, name, row):
    """/** 文本模板故意忽略图片。图文请求必须在调用模板前拒绝，纯文本必须保留原输入。 */"""
    (directory / "config.json").write_text(json.dumps(
        dict(model_type="qwen3_5", text_config=dict(model_type="qwen3_5_text", vocab_size=16))))
    image = dict(type="image_url", image_url=dict(url="test-image"))
    content = [dict(type="text", text="hello"), image] if name.endswith("_image") else "hello"
    messages = [dict(role="user", content=content)]
    if name == "chat_extra":
        messages[0]["image"] = image
    tokenizer = Mock(chat_template="text only")
    tokenizer.apply_chat_template.return_value = [2, 4]
    try:
        if name.startswith("http_"):
            validate_payload(dict(model="text", messages=messages), "text")
        raw = name.startswith("raw_")
        result = prepare_request(directory, tokenizer, content if raw else None, raw=raw,
                                 messages=None if name == "raw_image" else messages, ignore_eos=True)
    except ValueError as error:
        if name.endswith("_text"):
            raise
        if name.startswith("http_"):
            if not isinstance(error, HTTPError) or error.status != 400 or "text content" not in str(error):
                raise
        elif "process text model requires" not in str(error):
            raise
        tokenizer.apply_chat_template.assert_not_called()
        tokenizer.encode.assert_not_called()
        row.update(detected=str(error))
        return
    if not name.endswith("_text") or result["token_ids"] != [2, 4]:
        raise AssertionError("unrequested fallback")
    tokenizer.apply_chat_template.assert_called_once()
    if tokenizer.apply_chat_template.call_args.args != (messages,):
        raise AssertionError("text changed before tokenization")
    row.update(request=result)


def fixture(directory, name, row):
    """/** 从公开服务入口接收模拟回执，逐项核对本卡能力和组内可用能力。 */"""
    if name in TEXT:
        return text_input(directory, name, row)
    name = name.removeprefix("resident_prefix_")
    devices = (0,) if name == "caps_single" else (2, 0, 3, 1) if name == "caps_four" else (1, 0)
    with patch("weaveinfer.hicache.available_host_bytes", return_value=64 << 30):
        entry(directory, "resident_prefix_" + name, row, devices=devices, invalid=INVALID)
    if name in INVALID:
        if INVALID[name] not in row.get("detected", ""):
            raise AssertionError("missing rejection")
        return
    info = row["ready"]["model_features"]
    if (len(info["ranks"]) != len(devices) or "optional_on_root" in info["common"] or
            ("optional_on_root" in info["ranks"][0]) != (len(devices) > 1) or
            any("optional_on_root" in rank for rank in info["ranks"][1:])):
        raise AssertionError("lost rank-specific features")


def probe(args, directory, row, *, peer=False):
    """/** 使用已有 C++ 校验入口，通过真实分片生成回执并检查整组回滚及请求准入。 */"""
    mode = row["case"]
    world = 2
    if mode in ("caps_single", "caps_greedy", "caps_sample"):
        world = 1
    elif mode in ("caps_optional", "caps_host_shortage", "caps_disk_shortage"):
        world = 4
    model = directory / "model"
    checkpoint(model, world, "valid")
    row.update(check_fixture(model, world, "valid"))
    command = [str(args.build.resolve() / "weaveinfer_qwen35_validation_check"), str(model), str(world), mode]
    result = row["native"] = run_case(mode, command, directory, 30)
    if result["status"] != "PASS" or result.get("backend") != "process/host-validation":
        raise RuntimeError(result.get("reason", "incorrect native capability path"))


if __name__ == "__main__":
    sys.exit(run_suite("逐卡加载能力与必要能力校验", FIXTURES, HOST, (), fixture, None, probe=probe))

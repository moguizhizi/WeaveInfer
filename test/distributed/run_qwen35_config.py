#!/usr/bin/env python3
"""用独立的小型 HF 文件核对进程端 Qwen3.5 稠密模型的本卡计划，不编译或启动 GPU。"""
import argparse
import json
from pathlib import Path
import shlex
import sys
import traceback
from types import SimpleNamespace

from run_executor_contract import write_checkpoint
from run_process_tp import capture, run_case, save_report


CASES = (
    "cfg_flat", "cfg_interval", "cfg_reverse", "cfg_rope", "cfg_untied",
    "cfg_tp2_rank0", "cfg_tp2_rank1", "cfg_tp2_groups",
    "cfg_null_text", "cfg_unknown", "cfg_outer_moe", "cfg_text_moe", "cfg_quant", "cfg_bad_dim",
    "cfg_conflict", "cfg_tie", "cfg_theta", "cfg_odd", "cfg_sections", "cfg_scaling",
    "cfg_heads", "cfg_layer_count", "cfg_wrong_layer", "cfg_experts", "cfg_ambiguous",
    "cfg_extra_layer", "cfg_mixed_prefix", "cfg_conflict_theta", "cfg_tp2_limit", "cfg_bad_rank",
)

# 使用同一个主机检查器验证加载帧和逐卡限额，无需创建权重文件。
UTILIZATION = ("util_default", "util_slots", "util_roundtrip", "util_combined", "util_cards",
               "util_full", "util_marker", "util_truncated", "util_invalid", "util_nonfinite",
               "util_redundant", "util_wrong_operation")

# 文本配置、外层配置、生成配置、期望的 EOS 列表或拒绝原因。分词固定返回词表最后一个 ID。
SERVICE_CASES = {
    "service_nested": ({"eos_token_id": 2}, {"eos_token_id": 8}, {}, [2]),
    "service_outer": ({}, {"eos_token_id": [3, 4, 3]}, {}, [3, 4]),
    "service_generation": ({"eos_token_id": 2}, {}, {"eos_token_id": 5}, [5]),
    "service_eos_bounds": ({}, {"eos_token_id": 16}, {}, "outside model vocabulary"),
    "service_prompt_bounds": ({"vocab_size": 15, "eos_token_id": 2}, {}, {}, "outside model vocabulary"),
    "service_outer_moe": ({}, {"num_experts": 4}, {}, "expected unquantized dense"),
    "service_nested_moe": ({"num_experts_per_tok": 2}, {}, {}, "expected unquantized dense"),
    "service_quantized": ({"quantization_config": {}}, {}, {}, "expected unquantized dense"),
}


def check_service(directory, name):
    """通过正式 Python 文本入口检查配置选择和词表边界，固定分词结果，不加载原生库。"""
    from weaveinfer.qwen3_process_chat import QWEN35_BACKEND, model_backend, prepare_request

    directory.mkdir()
    text, outer, generation, expected = SERVICE_CASES[name]
    config = dict(model_type="qwen3_5", text_config={"vocab_size": 16, **text}, **outer)
    (directory / "config.json").write_text(json.dumps(config), encoding="utf8")
    if generation:
        (directory / "generation_config.json").write_text(json.dumps(generation), encoding="utf8")
    tokenizer = SimpleNamespace(eos_token_id=None, encode=lambda *args, **kwargs: [15])
    row = dict(case=name, status="PASS", backend="process/python-config", expected=expected)
    try:
        if model_backend(directory) != QWEN35_BACKEND:
            raise RuntimeError("unexpected backend")
        request = prepare_request(directory, tokenizer, "prompt", raw=True)
    except ValueError as exc:
        if not isinstance(expected, str) or expected not in str(exc):
            raise
        return dict(row, observed_error=str(exc))
    if request["token_ids"] != [15] or request["eos_token_ids"] != expected:
        raise AssertionError(f"unexpected request {request}, expected {expected}")
    return dict(row, request=request)


def adapt_checkpoint(name, root, shapes):
    """每个用例独立生成配置和张量形状。所有分片范围由正式 C++ 加载器计算。"""
    text = root["text_config"]
    prefix = "model.language_model."
    if name == "cfg_flat":
        root.pop("text_config")
        text.pop("model_type")
        root.update(text)
        for key in list(shapes):
            if key.startswith(prefix):
                shapes["model." + key[len(prefix):]] = shapes.pop(key)
    elif name == "cfg_interval":
        del text["layer_types"]
        text["full_attention_interval"] = 2
        root["tie_word_embeddings"] = text.pop("tie_word_embeddings")
    elif name == "cfg_reverse":
        text["layer_types"].reverse()
        text["full_attention_interval"] = 2
        original = shapes.copy()
        shapes.clear()
        for key, shape in original.items():
            if ".layers.0." in key:
                key = key.replace(".layers.0.", ".layers.1.")
            elif ".layers.1." in key:
                key = key.replace(".layers.1.", ".layers.0.")
            shapes[key] = shape
    elif name == "cfg_rope":
        del text["partial_rotary_factor"]
        text["rope_parameters"] = dict(rope_theta=10000000, partial_rotary_factor=1, mrope_section=[1, 0, 1])
        text["rope_scaling"] = dict(type="linear", factor=2)
    elif name == "cfg_untied":
        text["tie_word_embeddings"] = False
        shapes["lm_head.weight"] = [16, 8]
    elif name in ("cfg_tp2_rank0", "cfg_tp2_rank1", "cfg_tp2_groups"):
        text.update(linear_num_key_heads=2, linear_key_head_dim=2, vocab_size=15)
        shapes[prefix + "embed_tokens.weight"] = [15, 8]
        if name == "cfg_tp2_rank1":
            text["tie_word_embeddings"] = False
            shapes["lm_head.weight"] = [15, 8]
        if name == "cfg_tp2_groups":
            text.update(num_key_value_heads=2, linear_num_value_heads=4, linear_value_head_dim=2)
            for projection in ("k", "v"):
                shapes[prefix + f"layers.1.self_attn.{projection}_proj.weight"] = [8, 8]
            linear = prefix + "layers.0.linear_attn."
            shapes[linear + "norm.weight"] = [2]
            for key in ("in_proj_a.weight", "in_proj_b.weight", "A_log", "dt_bias"):
                shapes[linear + key][0] = 4
    elif name == "cfg_null_text":
        root["text_config"] = None
    elif name == "cfg_unknown":
        text["model_type"] = "qwen3_5_moe_text"
    elif name == "cfg_outer_moe":
        root["num_experts"] = 4
    elif name == "cfg_text_moe":
        text["num_experts_per_tok"] = 2
    elif name == "cfg_quant":
        text["quantization_config"] = {"bits": 4}
    elif name == "cfg_bad_dim":
        text["hidden_size"] = 8.5
    elif name == "cfg_conflict":
        root["hidden_size"] = 16
    elif name == "cfg_tie":
        root["tie_word_embeddings"] = False
    elif name == "cfg_theta":
        text["rope_theta"] = 0
    elif name == "cfg_odd":
        text["partial_rotary_factor"] = 0.25
    elif name == "cfg_sections":
        text["mrope_section"] = [1, 1, 1]
    elif name == "cfg_scaling":
        text["rope_parameters"] = dict(rope_type="unknown")
    elif name == "cfg_heads":
        text["linear_num_key_heads"] = 3
    elif name == "cfg_layer_count":
        text["layer_types"].pop()
    elif name == "cfg_wrong_layer":
        text["layer_types"].reverse()
    elif name == "cfg_experts":
        shapes[prefix + "layers.0.mlp.experts.0.down_proj.weight"] = [8, 12]
    elif name == "cfg_ambiguous":
        shapes["model.embed_tokens.weight"] = [16, 8]
    elif name == "cfg_extra_layer":
        shapes[prefix + "layers.2.input_layernorm.weight"] = [8]
    elif name == "cfg_mixed_prefix":
        shapes["model.layers.0.input_layernorm.weight"] = [8]
    elif name == "cfg_conflict_theta":
        root["rope_theta"] = 10000
        text["rope_parameters"] = dict(rope_theta=10000000)
    elif name not in ("cfg_tp2_limit", "cfg_bad_rank"):
        raise ValueError(name)


def write_case(directory, name):
    """多卡用例同时覆盖分片索引，每个文件的字节区间按照修改后的形状生成。"""
    base = "weights_sharded" if name.startswith("cfg_tp2_") else "weights_single"
    write_checkpoint(directory, base, adapt=lambda root, shapes: adapt_checkpoint(name, root, shapes))


def main():
    """按用例执行已构建的主机检查器，运行或校验失败时仍保存报告并返回非零状态。"""
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--build", type=Path, help="已有的 C++ 主机契约检查器所在目录")
    mode.add_argument("--service-only", action="store_true", help="仅校验 Python 文本入口")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    out = args.output.resolve()
    if not out.is_dir() or (out / "summary.json").exists():
        parser.error("需要全新的结果目录")
    if len(CASES) + len(UTILIZATION) + len(SERVICE_CASES) > 50:
        parser.error("配置用例超过 50 项")
    cases = SERVICE_CASES if args.service_only else (*CASES, *UTILIZATION)
    title = "Qwen3.5 服务入口配置" if args.service_only else "Qwen3.5 稠密模型配置与本卡加载计划"
    meta = dict(report_title=title, expected_case_count=len(cases),
                git=capture(["git", "rev-parse", "HEAD"]), command=shlex.join([sys.executable, *sys.argv]),
                gpu="未使用", cuda="未使用", architecture="未编译" if args.service_only else "CPU",
                warmup=0, iterations=1, repeats=1)
    rows = []
    for name in cases:
        try:
            directory = out / (name + "_fixture")
            if args.service_only:
                rows.append(check_service(directory, name))
            else:
                binary = args.build.resolve() / "weaveinfer_executor_check"
                cmd = [str(binary), name]
                if name not in UTILIZATION:
                    write_case(directory, name)
                    cmd.append(str(directory))
                rows.append(run_case(name, cmd, out, 10))
        except Exception:
            backend = "process/python-config" if args.service_only else "process/contract"
            rows.append(dict(case=name, backend=backend, status="FAIL", reason=traceback.format_exc()))
        (out / (name + ".json")).write_text(json.dumps(rows[-1], indent=2, ensure_ascii=False), encoding="utf8")
    return int(save_report(out, rows, meta) != "PASS")


if __name__ == "__main__":
    sys.exit(main())

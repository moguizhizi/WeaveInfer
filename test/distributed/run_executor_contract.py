#!/usr/bin/env python3
"""仅运行已构建的主机侧契约与进程控制测试，独立于 GPU 生成验收。"""
import argparse
import json
import math
import os
from pathlib import Path
import shlex
import struct
import sys
import traceback

from run_process_tp import capture, run_case, save_report


def write_checkpoint(directory, name, *, adapt=None):
    """保存两层稠密模型的最小文件夹具，仅验证格式和布局，不生成推理结果。"""
    directory.mkdir()
    text = dict(model_type="qwen3_5_text", hidden_size=8, intermediate_size=12, vocab_size=16,
                num_hidden_layers=2, layer_types=["linear_attention", "full_attention"],
                head_dim=4, partial_rotary_factor=0.5, num_attention_heads=2, num_key_value_heads=1,
                max_position_embeddings=2048,
                linear_num_key_heads=1, linear_num_value_heads=2, linear_key_head_dim=4,
                linear_value_head_dim=4, linear_conv_kernel_dim=4, tie_word_embeddings=name != "weights_missing")

    prefix = "model.language_model."
    shapes = {prefix + "embed_tokens.weight": [16, 8], prefix + "norm.weight": [8],
              "model.visual.patch_embed.proj.weight": [2, 3, 2, 2, 2]}
    for layer in range(2):
        base = prefix + f"layers.{layer}."
        common = {"input_layernorm.weight": [8], "post_attention_layernorm.weight": [8],
                  "mlp.gate_proj.weight": [12, 8], "mlp.up_proj.weight": [12, 8],
                  "mlp.down_proj.weight": [8, 12]}
        shapes.update({base + key: shape for key, shape in common.items()})
    linear = {"in_proj_qkv.weight": [16, 8], "in_proj_z.weight": [8, 8],
              "in_proj_a.weight": [2, 8], "in_proj_b.weight": [2, 8],
              "conv1d.weight": [16, 4, 1] if name == "weights_conv" else [16, 1, 4],
              "A_log": [2], "dt_bias": [2], "norm.weight": [4], "out_proj.weight": [8, 8]}
    full = {"q_proj.weight": [16, 8], "k_proj.weight": [4, 8], "v_proj.weight": [4, 8],
            "o_proj.weight": [8, 8], "q_norm.weight": [4], "k_norm.weight": [4]}
    shapes.update({prefix + "layers.0.linear_attn." + key: shape for key, shape in linear.items()})
    shapes.update({prefix + "layers.1.self_attn." + key: shape for key, shape in full.items()})

    root = dict(model_type="qwen3_5", text_config=text)
    if adapt is not None:
        adapt(root, shapes)
    config = json.dumps(root)
    if name == "weights_duplicate":
        config = config.replace('"hidden_size": 8', '"hidden_size": 8, "hidden_size": 8')
    (directory / "config.json").write_text(config, encoding="utf8")

    shards = ["part1.safetensors", "part2.safetensors"] if name in ("weights_sharded", "weights_index") else [
        "model.safetensors"]
    mapping = {}
    for i, file in enumerate(shards):
        header = {}
        offset = 0
        for key in list(shapes)[i::len(shards)]:
            shape = shapes[key]
            size = math.prod(shape) * 2
            dtype = "I16" if name == "weights_dtype" and not offset else "BF16"
            header[key] = dict(dtype=dtype, shape=shape, data_offsets=[offset, offset + size])
            mapping[key] = file
            offset += size
        data = json.dumps(header).encode()
        data += b" " * (-len(data) % 8)
        payload = bytes(offset - int(name == "weights_truncated"))
        (directory / file).write_bytes(struct.pack("<Q", len(data)) + data + payload)
    if len(shards) > 1:
        if name == "weights_index":
            mapping[prefix + "embed_tokens.weight"] = shards[1]
        (directory / "model.safetensors.index.json").write_text(json.dumps(dict(weight_map=mapping)), encoding="utf8")


def main():
    """为每一条协议或控制用例收集原始日志以及独立结果。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    out, build = args.output.resolve(), args.build.resolve()
    if not out.is_dir() or (out / "summary.json").exists():
        parser.error("需要全新的结果目录")
    contracts = ("decode_roundtrip", "truncated_frame", "unexpected_tail", "stale_generation",
                 "stale_step", "bad_progress", "stale_cleanup", "single_consumer", "unregistered_model",
                 "duplicate_registration", "cancel_before_admit", "worker_isolation",
                 "qwen3_lifecycle", "qwen3_stateless", "qwen3_cancel_reuse", "qwen3_failed_batch", "qwen3_stale_batch",
                 "qwen3_wrong_shard", "qwen3_stale_sample", "qwen3_stale_release", "generation_chunks")
    generation = ("generation_seeded", "generation_eos", "generation_observer", "generation_cancel",
                  "generation_reload", "generation_stale", "generation_cleanup", "generation_borrowed")
    weights = ("weights_single", "weights_sharded", "weights_truncated", "weights_index", "weights_dtype",
               "weights_conv", "weights_missing", "weights_duplicate")
    controls = ("out_of_order_error", "wait_peer_exit", "partial_header_peer_exit", "partial_payload_peer_exit",
                "buffered_error_exit", "current_error_exit", "partial_error_exit", "stale_error_exit",
                "nonzero_exit", "signal_exit", "reply_then_exit", "stall", "shutdown_order")
    rows = []
    meta = dict(report_title="进程执行器与通信契约", expected_case_count=len(contracts) + len(controls) + len(weights) + len(generation),
                git=capture(["git", "rev-parse", "HEAD"]), command=shlex.join([sys.executable, *sys.argv]),
                gpu="n/a", cuda="n/a", architecture="control-only", warmup=0, iterations=1, repeats=1)
    try:
        for name in contracts:
            rows.append(run_case(name, [str(build / "weaveinfer_executor_check"), name], out, 10))
        for name in weights:
            directory = out / (name + "_fixture")
            write_checkpoint(directory, name)
            rows.append(run_case(name, [str(build / "weaveinfer_executor_check"), name, str(directory)], out, 10))
        fixture = out / "control_exit_worker.py"
        fixture.write_bytes(Path(__file__).with_name("control_exit_worker.py").read_bytes())
        fixture.chmod(0o700)
        peer = out / "generation_contract_worker.py"
        peer.write_bytes(Path(__file__).with_name(peer.name).read_bytes())
        peer.chmod(0o700)
        for name in generation:
            command = [str(build / "weaveinfer_executor_check"), name, str(peer)]
            env = dict(os.environ, WEAVEINFER_TEST_GENERATION=name)
            rows.append(run_case(name, command, out, 30, environment=env))
        for mode in controls:
            barrier = out / mode
            barrier.mkdir()
            command = [str(build / "weaveinfer_tp_check"), "--worker", str(fixture),
                       "--devices", "0,1", "--control-only", "--case", "watch_" + mode]
            env = dict(os.environ, WEAVEINFER_TEST_EXIT_MODE=mode, WEAVEINFER_TEST_EXIT_DIR=str(barrier))
            rows.append(run_case(mode, command, out, 45, environment=env))
    except Exception:
        rows.append(dict(case="runner", backend="process/contract", status="FAIL", reason=traceback.format_exc()))
    finally:
        status = save_report(out, rows, meta)
    return int(status != "PASS")


if __name__ == "__main__":
    sys.exit(main())

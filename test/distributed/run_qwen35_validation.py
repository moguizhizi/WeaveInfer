#!/usr/bin/env python3
"""构造小型文件并分别验收输入、主机分片复核或已有的 TP1 GPU Worker 拒绝路径。"""
import argparse
import json
import math
from pathlib import Path
import shlex
import struct
import sys
import traceback

from run_executor_contract import write_checkpoint
from run_process_tp import capture, run_case, save_report
from run_qwen35_config import adapt_checkpoint

PREFIX = "model.language_model.layers."
GATE = PREFIX + "0.mlp.gate_proj.weight"
CONV = PREFIX + "0.linear_attn.conv1d.weight"
KEY = PREFIX + "1.self_attn.k_proj.weight"
FILES = [(1, name) for name in ("missing_file", "truncated_file", "offset", "dtype", "full", "linear", "mlp")]
INPUTS = FILES + [(1, "valid"), (2, "valid"), (4, "valid")]
HOST = INPUTS + [(2, name) for name in ("duplicate", "column", "extra", "missing", "local_conv", "swap_gate", "precision")] + [
    (4, "rollback_failure"), (4, "duplicate"), (1, "writer_failure"), (1, "truncated"),
    (1, "trailing"), (1, "vocab"), (1, "capacity_exact"), (1, "capacity_short"),
    (4, "kv_per_rank"), (4, "kv_equal"), (4, "kv_above"), (2, "kv_missing"),
    (2, "kv_peer_short"), (4, "kv_slots"), (4, "kv_conflict"), (2, "kv_bad_frame")]


def fixture(directory, world, mode):
    """各 Rank 共用同一目录。TP2 复制一个 KV 头，TP4 将两个 KV 头分别复制到两卡。"""
    def adapt(root, shapes):
        if world == 2:
            adapt_checkpoint("cfg_tp2_rank1", root, shapes)
        elif world == 4:
            adapt_checkpoint("cfg_tp2_groups", root, shapes)
            root["text_config"].update(num_attention_heads=4, linear_num_key_heads=4, linear_key_head_dim=1)
            shapes[PREFIX + "1.self_attn.q_proj.weight"] = [32, 8]
            shapes[PREFIX + "1.self_attn.o_proj.weight"] = [8, 16]
        if mode == "full":
            del shapes[KEY]
        elif mode == "linear":
            shapes[CONV] = [16, 4, 1]
        elif mode == "mlp":
            shapes[GATE] = [8, 12]

    kind = "weights_sharded" if world > 1 or mode == "missing_file" else "weights_single"
    if mode in ("dtype", "truncated_file"):
        kind = "weights_dtype" if mode == "dtype" else "weights_truncated"
    write_checkpoint(directory, kind, adapt=adapt)
    if mode == "missing_file":
        (directory / "part2.safetensors").unlink()
    elif mode == "offset":
        path = directory / "model.safetensors"
        data = path.read_bytes()
        end = 8 + struct.unpack_from("<Q", data)[0]
        header = json.loads(data[8:end])
        header[GATE]["data_offsets"][1] = len(data) + 1
        encoded = json.dumps(header).encode()
        encoded += b" " * (-len(encoded) % 8)
        path.write_bytes(struct.pack("<Q", len(encoded)) + encoded + data[end:])


def check_fixture(directory, world, mode):
    """独立检查落盘文件中的具体损坏位置，禁止把文件构造成功记成加载器拒绝成功。"""
    faults = []
    text = json.loads((directory / "config.json").read_text())["text_config"]
    if text["num_attention_heads"] < world or text["linear_num_key_heads"] < world:
        raise ValueError("not enough heads for TP")
    index = directory / "model.safetensors.index.json"
    files = json.loads(index.read_text())["weight_map"] if index.exists() else {}
    tensors = {}
    for path in sorted(directory.glob("*.safetensors")):
        data = path.read_bytes()
        start = 8 + struct.unpack_from("<Q", data)[0]
        header = json.loads(data[8:start])
        cursor = 0
        for key, entry in header.items():
            if key in tensors or (files and files[key] != path.name):
                raise ValueError("unexpected tensor mapping " + key)
            shape = tensors[key] = entry["shape"]
            if entry["dtype"] != "BF16":
                if entry["dtype"] != "I16" or not key.endswith("embed_tokens.weight"):
                    raise ValueError("unexpected precision " + key)
                faults.append("dtype")
            end = cursor + 2 * math.prod(shape)
            if entry["data_offsets"] != [cursor, end]:
                if key != GATE or entry["data_offsets"][1] <= len(data) - start:
                    raise ValueError("unexpected byte range " + key)
                faults.append("offset")
            cursor = end
        if cursor + start != len(data):
            if cursor + start != len(data) + 1:
                raise ValueError("unexpected file size")
            faults.append("truncated_file")

    if files and set(tensors) != set(files):
        if {files[k] for k in set(files) - set(tensors)} != {"part2.safetensors"}:
            raise ValueError("unexpected missing shard")
        faults.append("missing_file")
    else:
        if KEY not in tensors:
            faults.append("full")
        elif tensors[KEY] != [4 * text["num_key_value_heads"], 8]:
            raise ValueError("wrong KV dimensions")
        if tensors[CONV] == [16, 4, 1]:
            faults.append("linear")
        elif tensors[CONV] != [16, 1, 4]:
            raise ValueError("wrong convolution dimensions")
        if tensors[GATE] == [8, 12]:
            faults.append("mlp")
        elif tensors[GATE] != [12, 8]:
            raise ValueError("wrong Gate dimensions")
    if faults != ([mode] if (world, mode) in FILES else []):
        raise ValueError(f"unexpected input faults {faults}")
    return dict(tensor_count=len(tensors), input_faults=faults)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--fixtures-only", action="store_true")
    mode.add_argument("--build", type=Path)
    parser.add_argument("--device", type=int)
    parser.add_argument("--architecture")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    gpu = args.device is not None
    if gpu and (args.device < 0 or not args.build or not args.architecture):
        parser.error("GPU 拒绝检查需要 --build、--architecture 与非负 --device")
    out = args.output.resolve()
    if not out.is_dir() or (out / "summary.json").exists():
        parser.error("需要全新的结果目录")
    if len(INPUTS) + len(HOST) + len(FILES) > 50:
        parser.error("单脚本累计用例超过 50")
    cases = INPUTS if args.fixtures_only else (FILES if gpu else HOST)
    backend = "fixtures" if args.fixtures_only else ("worker-rejection" if gpu else "host-validation")
    meta = dict(report_title="Qwen3.5 权重校验 " + backend, expected_case_count=len(cases),
                report_description="仅验证测试输入" if args.fixtures_only else
                ("正式 TP1 Worker 加载拒绝及进程回收" if gpu else "主机加载和模拟多卡回执，不执行 GPU 前向"),
                git=capture(["git", "rev-parse", "HEAD"]), command=shlex.join([sys.executable, *sys.argv]),
                gpu=capture(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"]) if gpu else "未使用",
                cuda=capture(["nvidia-smi"]) if gpu else "未使用",
                architecture=args.architecture if gpu else ("未编译" if args.fixtures_only else "CPU"),
                warmup=0, iterations=1, repeats=1)
    rows = []
    for world, fault in cases:
        name = f"validation_tp{world}_{fault}"
        row = dict(case=name, backend="process/" + backend, status="FAIL")
        try:
            directory = out / (name + "_fixture")
            fixture(directory, world, fault)
            row.update(check_fixture(directory, world, fault))
            if args.fixtures_only:
                row.update(status="PASS")
            else:
                build = args.build.resolve()
                command = [str(build / "weaveinfer_qwen35_validation_check"), str(directory), str(world), fault]
                if gpu:
                    command += [str(build / "weaveinfer_tp_worker"), str(args.device)]
                row.update(run_case(name, command, out, 100 if gpu else 20))
                if row["backend"] != "process/" + backend:
                    raise RuntimeError("unexpected validation backend")
        except Exception:
            row.update(status="FAIL", reason=traceback.format_exc())
        rows.append(row)
        (out / (name + ".json")).write_text(json.dumps(row, indent=2, ensure_ascii=False))
    return int(save_report(out, rows, meta) != "PASS")


if __name__ == "__main__":
    sys.exit(main())

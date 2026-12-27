#!/usr/bin/env python3
"""对照手工列出的 TP2、TP4 分配，检查稠密模型的本卡投影、门控、卷积与 MLP。"""
import argparse
import json
import math
import os
from pathlib import Path
import shlex
import sys
import traceback

from run_process_tp import capture, run_case, save_report
from run_qwen35_weights import ROOT, fixture, reference, verify

# 每行依次为 Q 头数、KV 头区间、线性 K 头数、MLP 宽度。线性 V 与 K 的比例固定为 2。
PLANS = {
    "tp2_groups": ((4, 2), ((0, 2), (2, 1)), (2, 1), (7, 6)),
    "tp2_copy": ((2, 1), ((0, 1), (0, 1)), (1, 1), (7, 6)),
    "tp4_copy": ((1, 1, 1, 1), ((0, 1), (0, 1), (1, 1), (1, 1)), (1, 1, 1, 1), (4, 3, 3, 3)),
    "tp4_uneven": ((1, 1, 2, 2), ((0, 1), (0, 1), (1, 1), (2, 1)), (2, 1, 1, 1), (4, 3, 3, 3)),
}
FIELDS = ("queries", "kv", "keys", "values", "mlp")


def checkpoint(directory, variant):
    """按全局尺寸生成两层权重，所有 Rank 使用相同的源字节。"""
    queries, kv_ranges, keys, widths = PLANS[variant]
    q, kv, k, m = sum(queries), max(start + count for start, count in kv_ranges), sum(keys), sum(widths)
    v = 2 * k
    channels = 4 * k + 2 * v

    def adapt(root, shapes):
        root["text_config"].update(num_attention_heads=q, num_key_value_heads=kv, intermediate_size=m,
                                   linear_num_key_heads=k, linear_num_value_heads=v,
                                   linear_key_head_dim=2, linear_value_head_dim=2)
        for i in range(2):
            base = ROOT + f"layers.{i}.mlp."
            shapes[base + "gate_proj.weight"] = [m, 8]
            shapes[base + "up_proj.weight"] = [m, 8]
            shapes[base + "down_proj.weight"] = [8, m]
        full = {"q_proj.weight": [8 * q, 8], "k_proj.weight": [4 * kv, 8],
                "v_proj.weight": [4 * kv, 8], "o_proj.weight": [8, 4 * q]}
        linear = {"in_proj_qkv.weight": [channels, 8], "in_proj_z.weight": [2 * v, 8],
                  "in_proj_b.weight": [v, 8], "in_proj_a.weight": [v, 8], "conv1d.weight": [channels, 1, 4],
                  "A_log": [v], "dt_bias": [v], "norm.weight": [2], "out_proj.weight": [8, 2 * v]}
        shapes.update({ROOT + "layers.0.linear_attn." + key: shape for key, shape in linear.items()})
        shapes.update({ROOT + "layers.1.self_attn." + key: shape for key, shape in full.items()})

    fixture(directory, variant, len(queries), adapt=adapt)


def intervals(variant, rank):
    """仅 KV 可重复，其余区间都由手工给定的各卡宽度累加得出。"""
    q, kv, k, m = PLANS[variant]

    def local(widths, ratio=1):
        return [ratio * sum(widths[:rank]), ratio * widths[rank]]

    # 一层全注意力，每个 KV 头在 2048 个位置分别存储四个 FP16 的 K 和 V。
    # 一层线性注意力，每个 K 头对应 8 个卷积通道、2 份 2×2 的递归矩阵。
    return dict(queries=local(q), kv=list(kv[rank]), keys=local(k), values=local(k, 2), mlp=local(m),
                kv_bytes=32768 * kv[rank][1], channels=8 * k[rank], projection=16 * k[rank],
                conv_bytes=64 * k[rank], recurrent_bytes=16 * k[rank])


def selection(variant, part):
    """用原始文件中的全局编号枚举每个源的行或列，独立验证各投影之间的对应关系。"""
    k = sum(PLANS[variant][2])

    def take(group, width=1, offset=0):
        first, count = part[group]
        return range(offset + width * first, offset + width * (first + count))

    def select(key, shape, world, rank):
        rows, cols = range(shape[0]), range(math.prod(shape[1:]))
        if key.endswith("norm.weight"):
            return rows, cols
        if key.endswith("embed_tokens.weight"):
            return range(16 * rank // world, 16 * (rank + 1) // world), cols
        if ".mlp." in key:
            return (rows, take("mlp")) if key.endswith("down_proj.weight") else (take("mlp"), cols)
        if ".self_attn." in key:
            if key.endswith("o_proj.weight"):
                return rows, take("queries", 4)
            return (take("queries", 8) if key.endswith("q_proj.weight") else take("kv", 4)), cols
        if key.endswith(("conv1d.weight", "in_proj_qkv.weight")):
            return [*take("keys", 2), *take("keys", 2, 2 * k), *take("values", 2, 4 * k)], cols
        if key.endswith("out_proj.weight"):
            return rows, take("values", 2)
        if key.endswith("in_proj_z.weight"):
            return take("values", 2), cols
        if key.endswith(("A_log", "dt_bias", "in_proj_a.weight", "in_proj_b.weight")):
            return take("values"), cols
        raise AssertionError(f"unexpected weight {key}")

    return select


def check_shapes(expected, part):
    """对照本卡头数和通道数复核融合后尺寸，报告原始投影位置。"""
    q, kv, k, v, m = (part[field][1] for field in FIELDS)
    dims = {"1.self_attn.mergeqkv.weight": [8 * (q + kv), 8], "1.self_attn.o_proj.weight": [8, 4 * q],
            "0.linear_attn.in_proj_qkvzba.weight": [4 * k + 6 * v, 8],
            "0.linear_attn.conv1d.weight": [4 * k + 2 * v, 1, 4], "0.linear_attn.out_proj.weight": [8, 2 * v]}
    for layer in (0, 1):
        dims[f"{layer}.mlp.gateup_proj.weight"] = [2 * m, 8]
        dims[f"{layer}.mlp.down_proj.weight"] = [8, m]
    for suffix, shape in dims.items():
        actual = expected[ROOT + "layers." + suffix][0]
        if actual != shape:
            raise AssertionError(f"{suffix}: {actual} expected {shape}")

    def tensor(name):
        return expected[ROOT + "layers." + name][0]

    # 从实际切片重建状态大小，排除 Q 和门控，只保留每个位置写入的 K、V。
    kv_width = tensor("1.self_attn.mergeqkv.weight")[0] - 2 * tensor("1.self_attn.o_proj.weight")[1]
    conv = tensor("0.linear_attn.conv1d.weight")
    v_width = tensor("0.linear_attn.out_proj.weight")[1]
    demand = dict(kv_bytes=kv_width * 2048 * 2, conv_bytes=math.prod(conv) * 2,
                  channels=conv[0], projection=tensor("0.linear_attn.in_proj_qkvzba.weight")[0],
                  recurrent_bytes=v_width * 2 * 2)
    if any(part[key] != size for key, size in demand.items()):
        raise AssertionError(f"inconsistent local state sizes: {demand}, expected {part}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--fixtures-only", action="store_true")
    mode.add_argument("--build", type=Path, help="已有检查器的目录")
    parser.add_argument("--devices", help="逗号分隔的两个或四个设备号")
    parser.add_argument("--architecture", help="设备检查器实际编译架构")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    out = args.output.resolve()
    devices = [] if args.devices is None else [int(d) for d in args.devices.split(",")]
    if devices and (not args.build or len(devices) not in (2, 4) or len(set(devices)) != len(devices)
                    or min(devices) < 0 or not args.architecture):
        parser.error("设备核对需要 --build、--architecture 和两个或四个不同的非负设备号")
    if not out.is_dir() or (out / "summary.json").exists():
        parser.error("需要全新的结果目录")

    backend = "fixtures" if args.fixtures_only else ("device" if devices else "host")
    cases = [(variant, rank, None) for variant, (q, *_) in PLANS.items()
             if not devices or len(q) <= len(devices) for rank in range(len(q))]
    if backend == "host":
        cases.extend(("tp2_groups", 0, "partition_" + field) for field in FIELDS)
    meta = dict(report_title="Qwen3.5 稠密分片 " + backend, expected_case_count=len(cases),
                report_description="仅核对夹具和独立参考。" if args.fixtures_only else "逐卡检查权重加载，不执行前向。",
                git=capture(["git", "rev-parse", "HEAD"]), command=shlex.join([sys.executable, *sys.argv]),
                gpu=capture(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"]) if devices else "未使用",
                cuda=capture(["nvidia-smi"]) if devices else "未使用",
                architecture=args.architecture if devices else ("CPU" if args.build else "未编译"),
                warmup=0, iterations=1, repeats=1)
    rows = []
    for variant, rank, fault in cases:
        name = "reject_" + fault if fault else f"{variant}_r{rank}_{backend}"
        directory, dump = out / (name + "_fixture"), out / (name + "_actual")
        world = len(PLANS[variant][0])
        row = dict(case=name, backend=backend, status="FAIL")
        try:
            checkpoint(directory, variant)
            part = intervals(variant, rank)
            select = selection(variant, part)
            expected, positions = reference(directory, world, rank, bool(devices), select=select)
            check_shapes(expected, part)
            if args.fixtures_only:
                converted, other = reference(directory, world, rank, True, select=select)
                check_shapes(converted, part)
                size = sum(width for _, _, width in positions)
                if positions != other or size != sum(len(data) for _, data in expected.values()):
                    raise AssertionError("inconsistent reference byte count")
                row.update(status="PASS", source_bytes=size, tensors=len(converted))
            else:
                dump.mkdir()
                binary = "weaveinfer_qwen35_device_check" if devices else "weaveinfer_qwen35_weight_check"
                cmd = [str(args.build.resolve() / binary), str(directory), str(dump), str(world), str(rank),
                       "1", str(devices[rank] if devices else 0)]
                if fault:
                    cmd.append(fault)
                row = run_case(name, cmd, out, 60, environment=dict(os.environ, WEAVEINFER_WEIGHT_OFFLOAD_TRACE="1"))
                if row["status"] == "PASS":
                    if fault:
                        if row.get("observed_error") != "invalid dense projection partition":
                            raise AssertionError("missing projection rejection")
                    else:
                        actual = json.loads((dump / "partition.json").read_text())
                        if actual != part:
                            raise AssertionError(f"expected {part}, got {actual}")
                        if devices:
                            meta["cuda_runtime"] = row["cuda_runtime"]
                        row.update(verify(out, name, dump, expected, positions, rank, 1))
            row.update(partition=part)
        except Exception:
            row.update(status="FAIL", reason=traceback.format_exc())
        rows.append(row)
        (out / (name + ".json")).write_text(json.dumps(row, indent=2, ensure_ascii=False))
    return int(save_report(out, rows, meta) != "PASS")


if __name__ == "__main__":
    sys.exit(main())

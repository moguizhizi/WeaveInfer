#!/usr/bin/env python3
"""Qwen3.5 稠密预测网络的源张量、切片、融合次序和加载前后字节检查。"""

import os

from run_process_tp import run_case
from run_qwen35_batch import run_suite
from run_qwen35_config import adapt_checkpoint
from run_qwen35_weights import ROOT, fixture, reference, selected, verify

VARIANTS = {
    "flat": (1, 0), "untied": (1, 0),
    "groups0": (2, 0), "groups1": (2, 1), "shared0": (2, 0), "shared1": (2, 1),
}
FAILURES = {
    "no_config": "requires one dense prediction layer",
    "two_layers": "requires one dense prediction layer",
    "conflict": "conflicting Qwen3.5 parameter: mtp_num_hidden_layers",
    "no_fc": "missing tensor: mtp.fc.weight",
    "narrow_fc": "unexpected shape: mtp.fc.weight",
    "no_k": "missing tensor: mtp.layers.0.self_attn.k_proj.weight",
    "experts": "unsupported Qwen3.5 text tensor: mtp.layers.0.mlp.experts.",
    "receipt": "weight slice mismatch: mtp.fc.weight",
}
HOST = (*VARIANTS, "start", "off", *FAILURES)


def make(directory, name):
    """/** 复制夹具全注意力的磁盘形状。逐元素内容由夹具按全局顺序另外生成。 */"""
    world, rank = VARIANTS.get(name, (1, 0))

    def adapt(root, shapes):
        text = root["text_config"]
        if name != "no_config":
            text["mtp_num_hidden_layers"] = 2 if name == "two_layers" else 1
        if name == "conflict":
            root["mtp_num_hidden_layers"] = 0
        if name in ("flat", "untied"):
            adapt_checkpoint("cfg_" + name, root, shapes)
        elif world > 1:
            adapt_checkpoint("cfg_tp2_groups" if name.startswith("groups") else "cfg_tp2_rank1", root, shapes)
        base = ("model." if name == "flat" else ROOT) + "layers.1."
        shapes.update({"mtp.layers.0." + key[len(base):]: size
                       for key, size in shapes.items() if key.startswith(base)})
        for suffix in ("norm", "pre_fc_norm_hidden", "pre_fc_norm_embedding"):
            shapes["mtp." + suffix + ".weight"] = [8]
        if name != "no_fc":
            shapes["mtp.fc.weight"] = [8, 8 if name in ("narrow_fc", "off") else 16]
        if name == "no_k":
            del shapes["mtp.layers.0.self_attn.k_proj.weight"]
        if name == "experts":
            shapes["mtp.layers.0.mlp.experts.0.down_proj.weight"] = [8, 12]

    fixture(directory, name, world, adapt=adapt)
    return world, rank


def part(key, shape, world, rank):
    """/** FC 和输入归一化完整复制，其他参数按对应全注意力层的每个源元素定位。 */"""
    if key == "mtp.fc.weight" or key.startswith("mtp.pre_fc_norm_"):
        return selected(key, shape, 1, 0)
    return selected(key, shape, world, rank)


def expected(directory, world, rank, device, *, off=False):
    """/** 独立核对预测网络的源和目标全集，关闭时不读取任何预测权重。 */"""
    tensors, locations = reference(directory, world, rank, device, select=part, extra_targets=12)
    prefix = "mtp.layers.0."
    shapes = {key: dims for key, (dims, _) in tensors.items() if key.startswith("mtp.")}
    if len(shapes) != 12 or len({key for key, _, _ in locations if key.startswith("mtp.")}) != 15:
        raise AssertionError("missing prediction tensors")
    if off:
        for key in shapes:
            del tensors[key]
        for pos in list(locations):
            if pos[0].startswith("mtp."):
                del locations[pos]
    elif (shapes["mtp.fc.weight"] != [8, 16] or
          shapes[prefix + "mlp.gateup_proj.weight"] != [24 // world, 8] or
          shapes[prefix + "self_attn.mergeqkv.weight"] != [24 if world == 1 else 16, 8]):
        raise AssertionError(f"invalid prediction reference: {shapes}")
    return tensors, locations


def check_fixture(directory, name, row):
    """/** 从磁盘原始精度与独立转换后的预期值分别核对读取位置。 */"""
    model = directory / "model"
    world, rank = make(model, name)
    raw, spans = expected(model, world, rank, False)
    cast, converted = expected(model, world, rank, True)
    if converted != spans or set(raw) != set(cast):
        raise AssertionError("conversion changed source coverage")
    for key, (shape, data) in cast.items():
        size = 2 if len(shape) == 2 else 4
        for n in shape:
            size *= n
        if size != len(data) or shape != raw[key][0]:
            raise AssertionError(f"incorrect converted size: {key}")
    row.update(tensors=len(cast), world=world, rank=rank, spans=len(spans))


def probe(args, directory, row, *, peer=False):
    """/** 使用正式加载器核对源位置与每个目标的字节。错误须包含本项预期张量或配置诊断。 */"""
    name = row["case"]
    model, dump = directory / "model", directory / "dump"
    world, rank = make(model, name)
    dump.mkdir()
    device = bool(args.architecture)
    binary = "weaveinfer_qwen35_device_check" if device else "weaveinfer_qwen35_weight_check"
    command = [str(args.build.resolve() / binary), str(model), str(dump), str(world), str(rank), "2", "0"]
    if name != "off":
        command.append("mtp_" + name if name in ("receipt", "start") else "mtp")
    result = row["native"] = run_case(name, command, directory, 60, parse_json=name not in FAILURES,
                                      environment=dict(os.environ, WEAVEINFER_WEIGHT_OFFLOAD_TRACE="1"))
    if name in FAILURES:
        error = (directory / f"{name}.stderr.log").read_text()
        if result["status"] != "FAIL" or FAILURES[name] not in error or list(dump.glob("*.bin")):
            raise AssertionError(f"unexpected rejection: {result}")
        row["observed_error"] = error
        return
    if result["status"] != "PASS":
        raise AssertionError(result)
    tensors, positions = expected(model, world, rank, device, off=name == "off")
    if name == "start":
        if set(tensors) != {f.stem for f in dump.glob("*.bin")}:
            raise AssertionError("incorrect startup tensor list")
        for key, (shape, data) in tensors.items():
            if ((dump / (key + ".bin")).read_bytes() != data or
                    list(map(int, (dump / (key + ".dims")).read_text().split())) != shape):
                raise AssertionError(f"incorrect prefetched weight: {key}")
    else:
        row.update(verify(directory, name, dump, tensors, positions, rank, 2))
    return ()


def check_device(directory, row):
    """/** 回读由检查器同步完成，必须取得实际 CUDA 版本。 */"""
    if not row["native"].get("cuda_runtime"):
        raise AssertionError("missing CUDA runtime")


if __name__ == "__main__":
    raise SystemExit(run_suite("稠密预测网络加载", tuple(VARIANTS), HOST, (*VARIANTS, "start"),
                               check_fixture, check_device, probe=probe, model_free=True,
                               device_backend="process/单卡回读指定 TP 分片", device_warmup=0))

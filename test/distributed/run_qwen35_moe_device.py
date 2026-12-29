#!/usr/bin/env python3
"""Qwen3.5 MoE 单卡加载，独立核对 EP 各 Rank 的设备内容，不执行多卡通信。"""
import json
import math
import shutil
import struct

from run_process_tp import run_case
from run_qwen35_batch import run_suite
from run_qwen35_moe_shards import setup, expected

VALID = ("single", "flat", "mixed", "empty_rank", "packed_ep4_rank0", "split_ep4_rank3")
BAD = ("extra", "alias", "omitted", "overlap", "offset", "charge", "precision", "shape", "swapped", "corrupt")
DEVICE = (*VALID, "packed_ep4_rank1", "packed_ep4_rank2", "packed_ep4_rank3",
          "split_ep4_rank0", "split_ep4_rank1", "split_ep4_rank2", "source", "limit", "nan")


def convert(raw, dtype, fp32):
    """/** 只用标准库将原始分片转换为预期的设备精度。 */"""
    output = bytearray()
    for value, in struct.iter_unpack({"F16": "<e", "F32": "<f", "BF16": "<H"}[dtype], raw):
        if dtype == "BF16":
            value = struct.unpack("<f", struct.pack("<I", value << 16))[0]
        output += struct.pack("<f" if fp32 else "<e", value)
    return bytes(output)


def reference(model, world, rank):
    """/** 按原始专家编号推导二维目标，分离矩阵的 Gate 行排在 Up 行之前。 */"""
    info, payload = expected(model, world, rank, False)
    tensors = {}
    for item in info["tensors"]:
        name, shape = item["name"], item["shape"]
        fp32 = name.endswith(("norm.weight", ".conv1d.weight", ".A_log", ".dt_bias"))
        tensors[name] = (shape, fp32, convert(payload[name], item["dtype"], fp32))
    for key in list(tensors):
        if ".experts." not in key:
            continue
        prefix, kind = key.rsplit(".experts.", 1)
        expert, suffix = kind.split(".", 1)
        base = f"{prefix}.experts.{expert}."
        shape, fp32, data = tensors[key]
        if len(shape) == 3:
            tensors[key] = (shape[1:], fp32, data)
        elif suffix == "gate_proj.weight":
            up = tensors[base + "up_proj.weight"]
            tensors[base + "gate_up_proj"] = ([2 * shape[0], shape[1]], False, data + up[2])
            del tensors[key]
        elif suffix == "down_proj.weight":
            tensors[base + "down_proj"] = tensors.pop(key)
    for key in list(tensors):
        if ".experts." in key and key.endswith(".up_proj.weight"):
            del tensors[key]
    return info["tensor_bytes"], int("lm_head.weight" not in tensors), tensors


def audit(directory, world, rank, row):
    """/** 对照设备回读核对每个目标、对齐范围、绑定关系和模型实际计费字节。 */"""
    raw, tied, targets = reference(directory / "model", world, rank)
    out = directory / "out"
    lines = (out / "targets.txt").read_text().splitlines()
    source, total, alias = map(int, lines[0].split())
    if (raw, tied) != (source, alias) or len(targets) != len(lines) - 1:
        raise ValueError("wrong weight count, source size or output alias")
    spans = []
    for line in lines[1:]:
        key, *fields = line.split()
        start, size, precision, *shape = map(int, fields)
        if key not in targets:
            raise ValueError("unexpected weight " + key)
        dims, fp32, payload = targets.pop(key)
        if dims != shape or fp32 != precision or len(payload) != size or size != math.prod(shape) * (4 if fp32 else 2):
            raise ValueError("weight layout " + key)
        if (out / (key + ".bin")).read_bytes() != payload:
            raise ValueError("weight contents " + key)
        spans.append((start, size))
    cursor = 0
    for start, size in sorted(spans):
        if (cursor + 255) // 256 * 256 != start:
            raise ValueError("alignment or overlap")
        cursor = start + size
    if cursor != total or targets or len(list(out.iterdir())) != len(lines):
        raise ValueError("wrong device budget or incomplete output")
    row.update(source_bytes=raw, device_bytes=total, targets=len(spans), tied=bool(tied))


def fixture(directory, name, row):
    """/** 生成模拟回读，逐项注入错位、别名或内容损坏。 */"""
    world, rank = setup(directory, "split_ep4_rank0" if name in BAD else name)
    source, alias, targets = reference(directory / "model", world, rank)
    out = directory / "out"
    out.mkdir()
    lines, total = [], 0
    changed = False
    for key, (shape, fp32, data) in targets.items():
        start = (total + 255) // 256 * 256
        total = start + len(data)
        if not changed and key.endswith(".gate_up_proj"):
            changed = True
            if name == "swapped":
                mid = len(data) // 2
                data = data[mid:] + data[:mid]
            elif name == "corrupt":
                data = bytes(len(data))
            elif name == "precision":
                fp32 = True
            elif name == "shape":
                shape = shape[::-1]
            elif name == "overlap":
                start = 0
            elif name == "offset":
                start += 1
            elif name == "omitted":
                continue
        (out / (key + ".bin")).write_bytes(data)
        lines.append(" ".join(map(str, [key, start, len(data), int(fp32), *shape])))
    if name == "extra":
        lines.append(lines[-1])
    first = f"{source} {total + (name == 'charge')} {alias ^ (name == 'alias')}"
    (out / "targets.txt").write_text("\n".join([first, *lines]) + "\n")
    try:
        audit(directory, world, rank, row)
    except ValueError as error:
        if name not in BAD:
            raise
        row["detected"] = str(error)
        return
    if name in BAD:
        raise ValueError("accepted mutation " + name)


def probe(args, directory, row, *, peer=False):
    """/** 运行已有设备产物，错误路径在同一进程内重新加载合法权重。 */"""
    name = row["case"]
    world, rank = setup(directory, name)
    if name == "nan":
        broken = directory / "broken"
        shutil.copytree(directory / "model", broken)
        found = False
        for path in broken.glob("*.safetensors"):
            blob = bytearray(path.read_bytes())
            end = 8 + struct.unpack_from("<Q", blob)[0]
            for key, info in json.loads(blob[8:end]).items():
                if key.endswith(".experts.gate_up_proj"):
                    start = end + info["data_offsets"][0]
                    if info["dtype"] != "BF16":
                        raise ValueError("unexpected packed test dtype")
                    struct.pack_into("<H", blob, start, 0x7fc0)
                    found = True
            path.write_bytes(blob)
        if not found:
            raise ValueError("missing expert")
    command = [str(args.build.resolve() / "weaveinfer_qwen35_moe_device_check"), str(directory),
               str(world), str(rank), "1" if name == "single" else "2", name]
    native = row["native"] = run_case(name, command, directory, 90, parse_json=False)
    if native["status"] != "PASS":
        raise ValueError("device check failed")
    lines = (directory / f"{name}.stdout.log").read_text().splitlines()
    if not lines[-1].startswith("released ") or (name in ("source", "limit", "nan") and
                                                not lines[0].startswith("rejected ")):
        raise ValueError("missing release or rejection evidence")
    row["released_bytes"] = int(lines[-1].split()[1])
    return world, rank


def device(directory, world, rank, row):
    """/** 再次加载使用首次的精确显存上限，核对回读和两次分配的一致性。 */"""
    audit(directory, world, rank, row)
    if row["released_bytes"] != row["device_bytes"]:
        raise ValueError("different footprint on reload")


if __name__ == "__main__":
    raise SystemExit(run_suite("Qwen3.5 MoE 本卡权重传输", (*VALID, *BAD), (), DEVICE, fixture, device,
                               probe=probe, model_free=True, device_backend="C++/CUDA 单卡模拟 EP 归属", device_warmup=0))

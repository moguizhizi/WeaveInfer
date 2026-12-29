#!/usr/bin/env python3
"""独立核对 Qwen3.5 MoE 在 Attention TP=1 下的 EP 权重分配和主机读取范围。"""
import json
import math
import shlex
import struct

from run_qwen35_batch import run_suite
from run_qwen35_weights import fixture as checkpoint
from tp_process_utils import isolated_process, wait_case

PREFIX = "model.language_model."
POSITIVE = {**{f"{layout}_ep4_rank{rank}": (4, rank) for layout in ("packed", "split") for rank in range(4)},
            "single": (1, 0), "mixed": (2, 1), "flat": (2, 0), "empty_rank": (8, 7), "plan": (3, 1)}
ERRORS = {"wrong_model": "expected qwen3_5_moe", "dense": "invalid MoE text_config",
          "topk": "invalid MoE expert dimensions", "missing": "missing MoE tensor",
          "remote": "unexpected MoE shape", "transpose": "unexpected MoE shape", "duplicate": "unexpected MoE tensor",
          "router": "unexpected MoE shape", "shared": "missing MoE tensor", "orphan": "unexpected MoE tensor",
          "limit": "allocation limit exceeded", "invalid_rank": "invalid MoE rank/world",
          "missing_head": "missing MoE tensor", "alias": "missing or ambiguous MoE embedding",
          "conflict": "conflicting MoE parameter", "quant": "unsupported MoE quantization",
          "sparse": "invalid MoE dense layer", "length": "invalid MoE layer count",
          "odd_rotary": "invalid MoE rotary dimension", "rope_alias": "conflicting MoE parameter",
          "heads": "invalid MoE attention heads"}
MUTATIONS = ("wrong_rank", "missing_shared", "wrong_source", "wrong_row", "wrong_data", "duplicate_target",
             "overread", "wrong_head", "wrong_bytes")
FIXTURES = ("packed_ep4_rank0", "split_ep4_rank3", "single", "flat", "mixed", "empty_rank", "plan", *MUTATIONS)
HOST = (*POSITIVE, *ERRORS)


def adapt(name, root, shapes):
    """/** 在两层小模型上创建 7 个专家，EP4 各卡持有数量不同。错误用例只改变待检查项。 */"""
    root["model_type"] = "qwen3_5_moe" if name != "wrong_model" else "qwen3_5"
    text = root["text_config"]
    text.update(model_type="qwen3_5_moe_text" if name != "dense" else "qwen3_5_text",
                num_experts=7, num_experts_per_tok=8 if name == "topk" else 2,
                moe_intermediate_size=3, shared_expert_intermediate_size=0 if name == "single" else 5)
    if name in ("mixed", "missing_head"):
        text.update(mlp_only_layers=[1], tie_word_embeddings=False)
        if name == "mixed":
            shapes["lm_head.weight"] = [16, 8]
    if name == "sparse":
        text["mlp_only_layers"] = [0, 0]
    if name == "length":
        text["layer_types"].pop()
    if name == "conflict":
        root["num_experts"] = 9
    if name == "odd_rotary":
        text["partial_rotary_factor"] = 0.25
    if name == "rope_alias":
        text["rope_parameters"] = dict(partial_rotary_factor=1)
    if name == "heads":
        text["linear_num_key_heads"] = 3
    if name == "quant":
        root["quantization_config"] = {}
    if name == "alias":
        shapes["model.embed_tokens.weight"] = [16, 8]

    for layer in range(2):
        if layer == 1 and name in ("mixed", "missing_head"):
            continue
        mlp = PREFIX + f"layers.{layer}.mlp."
        for proj in ("gate", "up", "down"):
            del shapes[mlp + proj + "_proj.weight"]
        shapes[mlp + "gate.weight"] = [8, 7] if name == "router" else [7, 8]
        if name != "single":
            if name != "shared":
                shapes[mlp + "shared_expert_gate.weight"] = [1, 8]
            for proj in ("gate", "up", "down"):
                shapes[mlp + "shared_expert." + proj + "_proj.weight"] = [8, 5] if proj == "down" else [5, 8]
        experts = mlp + "experts."
        if name.startswith("split") or name == "remote" or (name == "single" and layer):
            for index in range(7):
                for proj in ("gate", "up", "down"):
                    shape = [8, 3] if proj == "down" else [3, 8]
                    if name == "remote" and index == 5 and proj == "up":
                        shape = [8, 3]
                    shapes[experts + f"{index}.{proj}_proj.weight"] = shape
        else:
            shapes[experts + "gate_up_proj"] = [7, 8, 6] if name == "transpose" else [7, 6, 8]
            if name != "missing":
                shapes[experts + "down_proj"] = [7, 8, 3]
            if name in ("duplicate", "orphan"):
                shapes[experts + ("0" if name == "duplicate" else "7") + ".down_proj.weight"] = [8, 3]

    if "mtp" in name:
        text["mtp_num_hidden_layers"] = 1
        shapes.update({"mtp.fc.weight": [8, 16], "mtp.norm.weight": [8],
                       "mtp.pre_fc_norm_embedding.weight": [8], "mtp.pre_fc_norm_hidden.weight": [8]})
        # 预测层有独立源数据，结构沿用第二个全注意力稀疏层。
        full = PREFIX + "layers.1."
        shapes.update({"mtp.layers.0." + k[len(full):]: v for k, v in shapes.items() if k.startswith(full)})
        if name == "mtp_bad_shape":
            shapes["mtp.fc.weight"] = [16, 8]
        elif name == "mtp_no_gate":
            del shapes["mtp.layers.0.mlp.gate.weight"]
        elif name == "mtp_conflict":
            root["mtp_num_hidden_layers"] = 2

    if name == "flat":
        del text["layer_types"]
        text["full_attention_interval"] = 2
        root.clear()
        root.update(text)
        for key in list(shapes):
            if key.startswith(PREFIX):
                shapes[key.replace(PREFIX, "model.")] = shapes.pop(key)


def expected(model, world, rank, plan_only):
    """/** 从文件原始区间生成独立参考值。按轮转表确定专家归属，保留非专家张量的全部原始字节。 */"""
    owners = list(range(rank, 7, world))
    rows, payload = [], {}
    for path in sorted(model.glob("*.safetensors")):
        blob = path.read_bytes()
        end = 8 + struct.unpack_from("<Q", blob)[0]
        for source, tensor in json.loads(blob[8:end]).items():
            if source.startswith("model.visual."):
                continue
            start, stop = tensor["data_offsets"]
            shape = tensor["shape"]
            data = blob[end + start:end + stop]
            ranges = [(source, 0, shape[0])]
            if ".experts." in source:
                prefix, suffix = source.split(".experts.")
                if len(shape) == 3:
                    ranges = [(f"{prefix}.experts.{i}.{suffix}", i, i + 1) for i in owners]
                elif int(suffix.split(".")[0]) not in owners:
                    continue
            stride = len(data) // shape[0]
            for key, first, last in ranges:
                piece = data[first * stride:last * stride]
                span = dict(source=source, row_begin=first, row_end=last, column_begin=0, column_end=math.prod(shape[1:]))
                item = dict(name=key, slices=[span], shape=[last - first, *shape[1:]], dtype=tensor["dtype"],
                            bytes=len(piece), zero_fill=False)
                if not plan_only:
                    item["bytes_read"] = len(piece)
                    payload[key] = piece
                rows.append(item)
    output = next((r["name"] for r in rows if r["name"] == "lm_head.weight"), None)
    output = output or next(r["name"] for r in rows if r["name"].endswith("embed_tokens.weight"))
    return dict(rank=rank, world_size=world, experts=owners, vocab_count=16, output_weight=output, plan_only=plan_only,
                status="PASS", backend="qwen35_moe_ep_safetensors", tensors=rows,
                tensor_bytes=sum(r["bytes"] for r in rows), payload_bytes_read=sum(map(len, payload.values())),
                max_tensor_buffer_bytes=max(map(len, payload.values()), default=0)), payload


def audit(report, reference, output):
    """/** 对每个本卡目标检查位置、尺寸、精度和文件内容，同时拒绝多读及缺失。 */"""
    wanted, payload = reference
    if {k: v for k, v in report.items() if k != "tensors"} != {k: v for k, v in wanted.items() if k != "tensors"}:
        raise ValueError("invalid rank, vocabulary, expert ownership or accounting")
    targets = {r["name"]: r for r in wanted["tensors"]}
    for index, entry in enumerate(report["tensors"]):
        item = dict(entry)
        key = item["name"]
        if payload:
            if item.pop("file") != f"{index}.bin" or (output / f"{index}.bin").read_bytes() != payload.get(key):
                raise ValueError("wrong payload " + key)
        if targets.pop(key, None) != item:
            raise ValueError("wrong slice " + key)
    if targets or (not payload and output.exists()) or (payload and len(list(output.iterdir())) != len(payload)):
        raise ValueError("incomplete or extra files")


def setup(directory, name):
    """/** 构造可复现的单文件或分片文件，利用不同元素值检查错行和错误副本。 */"""
    world, rank = POSITIVE.get(name, (4, 4 if name == "invalid_rank" else 0))
    checkpoint(directory / "model", name, world, adapt=lambda root, shapes: adapt(name, root, shapes))
    return world, rank


def fixture(directory, name, row):
    """/** 只验证 Python 审计器及错误证据识别能力。 */"""
    world, rank = setup(directory, name)
    reference = expected(directory / "model", world, rank, name == "plan")
    report = json.loads(json.dumps(reference[0]))
    output = directory / "out"
    if reference[1]:
        output.mkdir()
        for index, entry in enumerate(report["tensors"]):
            entry["file"] = f"{index}.bin"
            (output / entry["file"]).write_bytes(reference[1][entry["name"]])
    rows = report["tensors"]
    if name in MUTATIONS:
        target = next(r for r in rows if ".experts." in r["name"])
        if name == "wrong_rank":
            report["experts"] = [1, 5]
        elif name == "missing_shared":
            rows.remove(next(r for r in rows if "shared_expert_gate" in r["name"]))
        elif name == "wrong_source":
            target["slices"][0]["source"] = "lm_head.weight"
        elif name == "wrong_row":
            target["slices"][0]["row_begin"] += 1
        elif name == "wrong_data":
            (output / target["file"]).write_bytes(bytes(target["bytes"]))
        elif name == "duplicate_target":
            rows.append(dict(target))
        elif name == "overread":
            report["payload_bytes_read"] += 1
        elif name == "wrong_head":
            report["output_weight"] = "lm_head.weight"
        elif name == "wrong_bytes":
            target["bytes"] += 1
    row["report"] = report
    try:
        audit(report, reference, output)
    except ValueError as error:
        if name not in MUTATIONS:
            raise
        row["detected"] = str(error)
        return
    if name in MUTATIONS:
        raise ValueError("missed mutation " + name)


def probe(args, directory, row, *, peer=False):
    """/** 仅运行已构建的读取器。失败路径要求退出码及诊断同时符合预期。 */"""
    name = row["case"]
    world, rank = setup(directory, name)
    model, output = directory / "model", directory / "out"
    command = [str(args.build.resolve() / "weaveinfer_tp_shard_check"), "--model-type", "qwen3_5_moe",
               "--model", "model", "--world-size", str(world), "--rank", str(rank), "--change-cwd", ".."]
    if name != "plan":
        command += ["--output", "out"]
    if name == "limit":
        command += ["--max-bytes", "1"]
    row.update(command=shlex.join(command), cwd=str(directory))
    with (directory / "stdout.log").open("wb") as out, (directory / "stderr.log").open("wb") as err:
        with isolated_process(command, cwd=directory, stdout=out, stderr=err) as process:
            row["exit"] = wait_case(process, 30)
    report = row["report"] = json.loads((directory / "stdout.log").read_text())
    if name in ERRORS:
        if row["exit"] != 1 or report["status"] != "FAIL" or ERRORS[name] not in report["reason"]:
            raise ValueError("unexpected loader rejection")
        if report["tensors"] or (output.exists() and any(output.iterdir())):
            raise ValueError("read before validation")
        return
    if row["exit"] != 0:
        raise ValueError("loader failed")
    audit(report, expected(model, world, rank, name == "plan"), output)


if __name__ == "__main__":
    raise SystemExit(run_suite("Qwen3.5 MoE 专家分配及复制范围", FIXTURES, HOST, (), fixture, None, probe=probe))

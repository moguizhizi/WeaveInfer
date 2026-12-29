#!/usr/bin/env python3
"""Qwen3.5 MoE 单卡进程加载回执、分块生成和退出检查。模拟模式不加载设备。"""
import copy
import json
import math
import struct

from generation_alignment import compare_generation_all
from run_process_tp import run_case
from run_qwen35_batch import run_suite
from run_qwen35_moe_forward import forward, weights

VALID = ("packed", "single", "split", "mixed")
BAD = ("backend", "model", "mode", "rank", "capability", "missing", "leak", "shutdown", "nan", "wrong")
RELAXED = ("top5", "top5_near_tie")
HOST = (*VALID, "range", "column", "source", "duplicate", "missing", "vocabulary", "capacity", "prefill")
REQUEST = dict(token_ids=[2, 5, 7], max_new_tokens=4, temperature=0, top_k=0, top_p=1, seed=0, eos_token_ids=[])
BACKEND = "qwen35_moe_process_tp1_eager"
EMPTY = [dict(active=False, tokens=0, capacity=0, device_bytes=0)]
FEATURES = {"text", "greedy", "chunked_prefill", "preempt_release", "gpu_sampling"}


def intervals(directory):
    """/** 按文件而非 C++ 计划推导单卡区间，分离专家按完整首轴编号组验证。 */"""
    result, groups = [], {}
    for path in (directory / "model").glob("*.safetensors"):
        data = path.read_bytes()
        end = 8 + struct.unpack_from("<Q", data)[0]
        for key, spec in json.loads(data[8:end]).items():
            if key.startswith("model.visual."):
                continue
            shape = spec["shape"]
            if ".experts." in key and len(shape) == 2:
                base, remaining = key.split(".experts.")
                expert, suffix = remaining.split(".", 1)
                key = f"{base}.experts.[0,7).{suffix}"
                groups.setdefault(key, []).append((int(expert), shape))
                continue
            result.append(f"{key} 0 {shape[0]} 0 {math.prod(shape[1:])}")
    for key, values in groups.items():
        shape = values[0][1]
        if sorted(values) != [(i, shape) for i in range(7)]:
            raise ValueError(f"incomplete independent expert layout for {key}")
        result.append(f"{key} 0 {shape[0]} 0 {shape[1]}")
    return sorted(result)


def reference(directory, name):
    """/** 从原始权重逐步自由生成，词表为 16 项的测试模型用十进制 ID 字符串表示符号。 */"""
    model = weights(directory, name)
    state = ([], [])
    for token in REQUEST["token_ids"]:
        scores = forward(token, state, model)
    steps = []
    for i in range(REQUEST["max_new_tokens"]):
        token = max(range(len(scores)), key=scores.__getitem__)
        steps.append(dict(token_id=token, logits=scores))
        if i + 1 != REQUEST["max_new_tokens"]:
            scores = forward(token, state, model)
    expected = dict(status="PASS", request=REQUEST, finish_reason="length", steps=steps,
                    token_ids=[step["token_id"] for step in steps])
    (directory / "reference.json").write_text(json.dumps(expected))
    (directory / "request.json").write_text(json.dumps(REQUEST))
    return expected


def audit(directory, result, row):
    """/** 先检查执行路径、设备组、词表行、回收与关停，再按正式三级规则判读。 */"""
    expected = json.loads((directory / "reference.json").read_text())
    workers = result.get("workers", [])
    if (result.get("backend") != BACKEND or result.get("model_type") != "qwen3_5_moe" or
            result.get("execution") != "eager" or result.get("chunked_prefill_size") != 2 or
            len(workers) != 1 or workers[0]["rank"] != 0 or workers[0]["device"] != 0):
        raise ValueError("invalid MoE execution path")
    caps = result["model_features"]
    if (len(caps["ranks"]) != 1 or set(caps["common"]) != set(caps["ranks"][0]) or
            not FEATURES.issubset(caps["common"]) or result.get("shutdown_complete") is not True or
            result.get("cache_after_generate") != EMPTY or result.get("cache_after_unload") != EMPTY):
        raise ValueError("invalid MoE capability, cleanup or shutdown")
    for item in (result, expected):
        item["text"] = " ".join(map(str, item["token_ids"]))
    status = row["comparison"] = compare_generation_all(result, expected)
    if status["status"] != "PASS":
        raise ValueError("MoE generation failed all three comparisons")


def fixture(directory, case, row):
    """/** 构造合法或故障记录，只有预定的故障可以被接收为检查器拒绝。 */"""
    result = reference(directory, case if case in VALID else "packed")
    names = row["reference_ranges"] = intervals(directory)
    if not names or not any(".mlp.experts." in key for key in names):
        raise ValueError("empty source fixture")
    result.update(backend=BACKEND, model_type="qwen3_5_moe", execution="eager", chunked_prefill_size=2,
                  model_features=dict(common=sorted(FEATURES), ranks=[sorted(FEATURES)]),
                  workers=[dict(rank=0, device=0)], shutdown_complete=True,
                  cache_after_generate=copy.deepcopy(EMPTY), cache_after_unload=EMPTY)
    if case == "backend":
        result["backend"] = "qwen35_process_tp1_eager"
    elif case == "model":
        result["model_type"] = "qwen3_5"
    elif case == "mode":
        result["execution"] = "decode_cuda_graph"
    elif case == "rank":
        result["workers"][0]["rank"] = 1
    elif case == "capability":
        result["model_features"]["common"].remove("chunked_prefill")
    elif case == "missing":
        result["steps"].pop()
    elif case == "leak":
        result["cache_after_generate"][0]["tokens"] = 3
    elif case == "shutdown":
        result["shutdown_complete"] = False
    elif case == "nan":
        result["steps"][0]["logits"][0] = math.nan
    elif case in (*RELAXED, "wrong"):
        scores = result["steps"][0]["logits"]
        order = sorted(range(len(scores)), key=lambda i: -scores[i])
        token = order[1] if case == "top5" else order[-1]
        if case == "top5":
            scores[token] = max(scores) + 0.01
        elif case == "top5_near_tie":
            scores[:] = [-5.] * len(scores)
            scores[token] = 10.
        else:
            # 分散概率并选择参考 Top5 之外的最大项，本侧对数概率必须低于对侧放宽后的下限。
            scores[:] = [0.] * len(scores)
            scores[token] = 0.001
        result["token_ids"][0] = result["steps"][0]["token_id"] = token
    (directory / "simulated.json").write_text(json.dumps(result))
    try:
        audit(directory, result, row)
    except ValueError as error:
        if case not in BAD:
            raise
        row["detected"] = str(error)
        return
    if case in BAD or row["comparison"]["accepted_by"] != (case if case in RELAXED else "exact"):
        raise ValueError("incorrect MoE report verdict")


def probe(args, directory, row, *, peer=False):
    """/** 主机核对真实二进制加载回执，设备调用正式进程生成入口。 */"""
    name = row["case"]
    build = args.build.resolve()
    model = directory / "model"
    reference(directory, name if name in VALID else "packed")
    if not args.architecture:
        mode = "valid" if name in VALID else name
        command = [str(build / "weaveinfer_qwen35_moe_report_check"), str(model), mode]
        native = row["native"] = run_case(name, command, directory, 60, parse_json=False)
        actual = (directory / f"{name}.stdout.log").read_text().splitlines()
        expected = intervals(directory) if mode == "valid" else [f"REJECTED {name} 1"]
        if native["status"] != "PASS" or sorted(actual) != expected:
            raise ValueError(f"bad host receipt or rollback for {name}")
        return ()
    command = [str(build / "weaveinfer_tp_generate"), "--worker", str(build / "weaveinfer_tp_worker"),
               "--devices", "0", "--model-type", "qwen3_5_moe", "--model", str(model),
               "--request", str(directory / "request.json"), "--trace-logits", "1",
               "--max-batch", "1", "--chunked-prefill-size", "2"]
    native = row["native"] = run_case(name, command, directory, 180)
    if native["status"] != "PASS":
        raise ValueError(f"MoE process failed for {name}: {native.get('reason')}")
    return (native,)


if __name__ == "__main__":
    raise SystemExit(run_suite("Qwen3.5 MoE 单卡进程权重与生成", (*VALID, *RELAXED, *BAD), HOST, VALID,
                               fixture, audit, probe=probe, model_free=True, device_warmup=1,
                               device_backend="C++ 进程协调器 / CUDA C++ 单卡 MoE"))

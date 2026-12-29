#!/usr/bin/env python3
"""从正式 C++ 生成入口核对 Qwen3.5 MoE 的专家组选择、设备参与及生成结果。"""
import copy
import json

from generation_alignment import compare_generation_all
from run_process_tp import run_case
from run_qwen35_batch import run_suite
from run_qwen35_moe_generate import EMPTY, FEATURES, RELAXED, reference

DEVICE = {"packed": (2, "load"), "split": (4, "round_robin"), "mixed": (2, "round_robin"),
          "single": (4, "load")}
HOST = ("tp", "one", "missing_ep", "missing_dp", "mismatch", "extra", "routing", "dense", "graph")
BAD = ("backend", "model", "routing", "ep", "dp", "mode", "worker", "device", "capability", "rank",
       "leak", "unload", "shutdown", "nan", "missing", "wrong")


def audit(directory, result, row):
    """/** 区分 EP 与普通多卡、逐卡能力和退出证据，模型输出按同一请求逐级验收。 */"""
    expected = json.loads((directory / "reference.json").read_text())
    world, routing = DEVICE.get(row["case"], DEVICE["packed"])
    if (result.get("backend") != f"qwen35_moe_process_ep{world}_eager" or
            result.get("model_type") != "qwen3_5_moe" or result.get("execution") != "eager" or
            result.get("dp_routing") != routing or result.get("chunked_prefill_size") != 2 or
            result.get("ep") != world or result.get("attention_dp") != world):
        raise ValueError("incorrect expert execution path")
    if [(w["rank"], w["device"]) for w in result["workers"]] != [(r, r) for r in range(world)]:
        raise ValueError("incorrect expert group membership")
    caps = result["model_features"]
    if (len(caps["ranks"]) != world or not (FEATURES | {"expert_parallel"}).issubset(caps["common"]) or
            set(caps["common"]) != set.intersection(*(set(values) for values in caps["ranks"]))):
        raise ValueError("missing expert capability")
    if (result.get("shutdown_complete") is not True or result.get("cache_after_generate") != EMPTY * world or
            result.get("cache_after_unload") != EMPTY * world):
        raise ValueError("expert cleanup failed")

    for item in (result, expected):
        item["text"] = " ".join(map(str, item["token_ids"]))
    status = row["comparison"] = compare_generation_all(result, expected)
    if status["status"] != "PASS":
        raise ValueError("expert generation comparison failed")


def fixture(directory, case, row):
    """/** 独立生成期望记录后只改变待检副本，逐例检查检测结果及通过等级。 */"""
    result = reference(directory, case if case in DEVICE else "packed")
    world, policy = DEVICE.get(case, DEVICE["packed"])
    features = sorted(FEATURES | {"expert_parallel"})
    result.update(backend=f"qwen35_moe_process_ep{world}_eager", model_type="qwen3_5_moe", execution="eager",
                  ep=world, attention_dp=world, dp_routing=policy, chunked_prefill_size=2,
                  model_features=dict(common=features.copy(), ranks=[features.copy() for _ in range(world)]),
                  workers=[dict(rank=i, device=i) for i in range(world)], shutdown_complete=True,
                  cache_after_generate=[copy.deepcopy(EMPTY[0]) for _ in range(world)], cache_after_unload=EMPTY * world)
    if case in ("backend", "model", "routing", "mode", "ep", "dp"):
        key = dict(model="model_type", routing="dp_routing", mode="execution", dp="attention_dp").get(case, case)
        result[key] = 1 if case in ("ep", "dp") else "invalid"
    elif case == "worker":
        result["workers"].pop()
    elif case == "device":
        result["workers"][-1]["device"] = 0
    elif case == "capability":
        result["model_features"]["common"].remove("expert_parallel")
    elif case == "rank":
        result["model_features"]["ranks"][-1].remove("expert_parallel")
    elif case == "leak":
        result["cache_after_generate"][-1]["tokens"] = 5
    elif case == "unload":
        result["cache_after_unload"].pop()
    elif case == "shutdown":
        result["shutdown_complete"] = False
    elif case == "nan":
        result["steps"][0]["logits"][0] = float("nan")
    elif case == "missing":
        result["steps"].pop()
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
            scores[:] = [0.] * len(scores)
            scores[token] = 0.001
        result["token_ids"][0] = result["steps"][0]["token_id"] = token
    (directory / "simulated.json").write_text(json.dumps(result))
    try:
        audit(directory, result, row)
    except ValueError as exc:
        if case not in BAD or (case == "wrong" and "comparison failed" not in str(exc)):
            raise
        row["detected"] = str(exc)
        return
    if case in BAD or row["comparison"]["accepted_by"] != (case if case in RELAXED else "exact"):
        raise ValueError("incorrect expert generation verdict")


def probe(args, directory, row, *, peer=False):
    """/** 仅运行已有产物。非法拓扑使用不存在的 Worker 路径，必须在创建进程前被明确拒绝。 */"""
    name = row["case"]
    build = args.build.resolve()
    world, routing = DEVICE.get(name, DEVICE["packed"])
    reference(directory, name if name in DEVICE else "packed")
    worker = build / "weaveinfer_tp_worker" if args.architecture else directory / "no-worker"
    flags = {"--worker": str(worker), "--model": str(directory / "model"),
             "--model-type": "qwen3_5_moe", "--devices": ",".join(map(str, range(world))),
             "--request": str(directory / "request.json"), "--chunked-prefill-size": "2",
             "--trace-logits": "1", "--max-batch": "1", "--attention-dp": str(world), "--ep": str(world)}
    if routing != "load":
        flags["--dp-routing"] = routing
    if name in ("tp", "missing_ep"):
        del flags["--ep"]
    if name in ("tp", "missing_dp"):
        del flags["--attention-dp"]
    if name == "one":
        flags.update({"--devices": "0", "--attention-dp": "1", "--ep": "1"})
    elif name == "mismatch":
        flags["--ep"] = "4"
    elif name == "extra":
        flags["--devices"] = "0,1,2"
    elif name == "routing":
        flags["--dp-routing"] = "unknown"
    elif name == "dense":
        flags["--model-type"] = "qwen3_5"
    elif name == "graph":
        flags["--cuda-graph"] = "1"
    command = [str(build / "weaveinfer_tp_generate"), *(part for pair in flags.items() for part in pair)]
    result = row["native"] = run_case(name, command, directory, 180)
    if name in HOST:
        reason = "requires single GPU" if name in ("graph", "tp") else "attention-dp=ep=device count"
        if (result["status"] != "FAIL" or result.get("reason") != "exit 1" or
                reason not in result.get("error", "") or result.get("workers")):
            raise ValueError("missing fail-closed topology rejection")
        return ()
    if result["status"] != "PASS":
        raise ValueError(f"expert process failed for {name}")
    return (result,)


if __name__ == "__main__":
    raise SystemExit(run_suite("Qwen3.5 MoE 进程 EP 生成", (*DEVICE, *RELAXED, *BAD), HOST, tuple(DEVICE),
                               fixture, audit, probe=probe, model_free=True, device_warmup=1,
                               device_backend="C++ 公共生成入口 / CUDA C++ EP2、EP4"))

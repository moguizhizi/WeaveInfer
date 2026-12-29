#!/usr/bin/env python3
"""专家组协议主机检查及 Qwen3.5 MoE 按卡生成，模拟判读独立验收。"""
import json
import math

from generation_alignment import compare_generation_all
from run_process_tp import run_case
from run_qwen35_batch import run_suite
from run_qwen35_moe_forward import forward, weights
from run_qwen35_moe_generate import REQUEST

DEVICES = {"packed": 2, "mixed": 2, "split": 2, "ep4": 4}
HOST = ("mixed", "idle", "all_idle", "duplicate", "small", "wrong_rank", "wrong_width", "truncated",
        "idle_tail", "ordinary", "stale", "remote_reject",
        "budget_independent", "budget_growth", "budget_withdraw", "budget_tail", "budget_depleted",
        "budget_planned", "budget_missing", "budget_rank", "budget_capacity", "budget_ready", "budget_shrink",
        "budget_prefix", "budget_generation", "budget_misroute", "budget_owner", "budget_owner_full", "budget_owner_busy")
BAD = ("missing", "duplicate", "misroute", "position", "round", "shape", "token", "nan", "wrong",
       "leak", "missing_done", "double_done")


def reference(directory, name, *, ranks=None):
    """/** 按卡独立计算贪心结果，所有请求分别执行三级比对。 */"""
    model = weights(directory, name)
    expected = []
    for rank in range(DEVICES.get(name, 2) if ranks is None else ranks):
        request = dict(REQUEST, token_ids=[2 + rank, 5, 7][:3 - rank % 2], max_new_tokens=2)
        history = ([], [])
        for token in request["token_ids"]:
            scores = forward(token, history, model)
        steps = []
        for i in range(2):
            token = max(range(16), key=scores.__getitem__)
            steps.append(dict(token_id=token, logits=scores))
            if not i:
                scores = forward(token, history, model)
        expected.append(dict(status="PASS", finish_reason="length", steps=steps, request=request,
                             token_ids=[x["token_id"] for x in steps]))
    (directory / "expected.json").write_text(json.dumps(expected))
    return expected


def audit(directory, name, row, *, ranks=None):
    """/** 确认每个位置只有一个请求归属和结果，空闲卡不产出，缺失收尾记录也判故障。 */"""
    expected = json.loads((directory / "expected.json").read_text())
    world = DEVICES.get(name, 2) if ranks is None else ranks
    rounds = 2 if world == 1 else 3
    lines = (directory / f"{name}.stdout.log").read_text().splitlines()
    if [s for s in lines if s.startswith("EP_DONE")] != [f"EP_DONE {world} {rounds} 0 0"] or len(expected) != world:
        raise ValueError("missing group completion or release")
    samples = [[] for _ in expected]
    for line in lines:
        if not line.startswith("ROW "):
            continue
        fields = line.split()
        rank, turn, pos, token = map(int, fields[1:5])
        values = list(map(float, fields[5:]))
        if rank not in range(world) or turn not in (0, rank % 2 + 1) or len(samples[rank]) != int(turn > 0):
            raise ValueError("unexpected expert owner or round")
        if pos != 3 - rank % 2 + int(turn > 0) or len(values) != 16 or not all(map(math.isfinite, values)):
            raise ValueError("incorrect expert position or score shape")
        if token != max(range(16), key=values.__getitem__):
            raise ValueError("incorrect greedy result")
        samples[rank].append(dict(token_id=token, logits=values))

    row.update(world=world, comparisons=[])
    for rank, (target, actual) in enumerate(zip(expected, samples)):
        if len(actual) != 2:
            raise ValueError(f"missing rank {rank} output")
        result = dict(request=target["request"], status="PASS", steps=actual,
                      token_ids=[x["token_id"] for x in actual], finish_reason="length")
        # 夹具词表直接用十进制 ID 表示符号，各端独立还原输出串。
        for record in (target, result):
            record["text"] = " ".join(map(str, record["token_ids"]))
        row["comparisons"].append(compare_generation_all(result, target))
    if any(item["status"] != "PASS" for item in row["comparisons"]):
        raise ValueError("expert generation failed all three comparisons")


def fixture(directory, case, row):
    """/** 模拟逐卡交错轮，在非首卡注入位置、生成或退出错误。 */"""
    expected = reference(directory, case)
    lines = []
    if case == "wrong":
        # 固定参考的五个候选，其余位置远离截断线，模拟三级比对全部失败。
        step = expected[1]["steps"][-1]
        step["token_id"] = expected[1]["token_ids"][-1] = 0
        step["logits"] = [1.] * 5 + [-10.] * 11
        (directory / "expected.json").write_text(json.dumps(expected))
    for rank, target in enumerate(expected):
        for index, step in enumerate(target["steps"]):
            turn = index * (1 + rank % 2)
            values = step["logits"]
            fields = ["ROW", rank, turn, 3 - rank % 2 + index, step["token_id"], *values]
            if rank == 1 and index:
                if case == "missing":
                    continue
                if case == "duplicate":
                    lines.append(fields.copy())
                if case in ("misroute", "round", "position", "token"):
                    axis = ("", "misroute", "round", "position", "token").index(case)
                    fields[axis] += 1
                elif case in ("wrong", "near_tie"):
                    other = min(range(16), key=values.__getitem__)
                    low = 9.99 if case == "wrong" else -10.
                    fields[4:] = [other, *(10. if i == other else low for i in range(16))]
                elif case == "shape":
                    fields.pop()
                elif case == "nan":
                    fields[-1] = math.nan
            lines.append(fields)
    if case != "missing_done":
        lines.extend([["EP_DONE", len(expected), 3, int(case == "leak"), 0]] * (2 if case == "double_done" else 1))
    (directory / f"{case}.stdout.log").write_text("\n".join(" ".join(map(str, fields)) for fields in lines))
    try:
        audit(directory, case, row)
    except ValueError as exc:
        if case not in BAD or (case == "wrong" and "all three comparisons" not in str(exc)):
            raise
        row["detected"] = str(exc)
        return
    if case in BAD:
        raise ValueError("missed invalid expert record")
    if case == "near_tie" and row["comparisons"][1]["top5_near_tie_status"] != "PASS":
        raise ValueError("wrong acceptance level")


def probe(args, directory, row, *, peer=False):
    """/** 主机路径检查协议、按卡预算和调度，设备路径使用正式进程组和本地权重目录。 */"""
    name = row["case"]
    build = args.build.resolve()
    cmd = [str(build / "weaveinfer_expert_group_check")]
    if args.architecture:
        reference(directory, name)
        cmd.extend([str(build / "weaveinfer_tp_worker"), str(directory / "model"), str(DEVICES[name])])
    else:
        cmd.append(name)
    native = row["native"] = run_case(name, cmd, directory, 420 if args.architecture else 30, parse_json=False)
    if native["status"] != "PASS":
        raise ValueError(f"expert group {name} checker failed")
    if not args.architecture and (directory / f"{name}.stdout.log").read_text().splitlines() != [f"HOST {name} OK"]:
        raise ValueError("missing host protocol confirmation")
    return (name,)


if __name__ == "__main__":
    raise SystemExit(run_suite("专家组通信和按卡生成", (*DEVICES, *BAD, "near_tie"), HOST, tuple(DEVICES),
                               fixture, audit, probe=probe, model_free=True,
                               device_backend="process / Qwen3.5 MoE / Eager EP2、EP4"))

#!/usr/bin/env python3
"""MoE 本卡请求登记失败至新槽位复用。模拟判读、单卡和专家组设备检查分开。"""
import os

from run_expert_group import reference, audit as audit_generation
from run_process_tp import run_case
from run_qwen35_batch import run_suite

DEVICE = {f"world{world}_rank{rank}_{step}": (world, rank, step)
          for world, rank in ((1, 0), (2, 0), (2, 1), (4, 3)) for step in ("before", "after")}
BAD = ("wrong_owner", "missing_retained", "lost_page", "leak", "duplicate_pid", "position", "no_reuse",
       "wrong_slot", "lost_row", "early_reuse", "duplicate", "no_shutdown")


def audit(directory, name, row):
    """/** 核对登记失败和替代请求前后的各卡状态，逐请求检查首步和续算结果。 */"""
    world, owner, stage = DEVICE.get(name, (2, 1, "after"))
    row.update(world=world, owner=owner, stage=stage)
    lines = (directory / f"{name}.stdout.log").read_text().splitlines()
    if len(lines) != world * 3 + 2:
        raise ValueError("missing or duplicate evidence")
    for first, records in ((True, lines[:world]), (False, lines[2 * world + 1:-1])):
        if any(not line.startswith("ROW ") or len(line.split()) != 21 or
               (int(line.split()[2]) == 0) != first for line in records):
            raise ValueError("missing generation evidence or out-of-order rollback")
    pids = []
    for rank, line in enumerate(lines[world:2 * world]):
        status, claimed, pos, slots, pages, pid = line.split()
        if (status, int(claimed), int(pos), int(slots), int(pages)) != ("RETAINED", rank, 3 - rank % 2, 1, 1):
            raise ValueError("changed retained request")
        if int(pid) <= 0 or int(pid) in pids:
            raise ValueError("invalid worker PID")
        pids.append(int(pid))
    row.update(pids=pids)
    if lines[2 * world] != f"REUSED {owner} 2 1":
        raise ValueError("slot not reused by original owner")
    audit_generation(directory, name, row, ranks=world)


def fixture(directory, name, row):
    """/** 独立构造旧请求两次实际输出的参考证据，每个异常场景破坏一项约束。 */"""
    world, owner, _ = DEVICE.get(name, (2, 1, "after"))
    expected = reference(directory, "packed", ranks=world)
    lines = []
    for turn in range(2 if world == 1 else 3):
        for rank, request in enumerate(expected):
            if turn and turn != 1 + rank % 2:
                continue
            step = request["steps"][int(turn > 0)]
            record = ("ROW", rank, turn, 3 - rank % 2 + int(turn > 0), step["token_id"], *step["logits"])
            lines.append(" ".join(map(str, record)))
        if not turn:
            lines.extend(f"RETAINED {rank} {3 - rank % 2} 1 1 {900 + rank}" for rank in range(world))
            lines.append(f"REUSED {owner} 2 1")
    lines.append(f"EP_DONE {world} {2 if world == 1 else 3} 0 0")
    if name == "wrong_owner":
        lines[4] = "REUSED 0 2 1"
    elif name in ("lost_page", "leak", "duplicate_pid", "position"):
        fields = lines[3].split()
        index, value = dict(lost_page=(4, 0), leak=(3, 2), duplicate_pid=(5, 900), position=(2, 3))[name]
        fields[index] = str(value)
        lines[3] = " ".join(fields)
    elif name in ("missing_retained", "no_reuse", "lost_row", "no_shutdown"):
        del lines[dict(missing_retained=2, no_reuse=4, lost_row=5, no_shutdown=-1)[name]]
    elif name == "wrong_slot":
        lines[4] = "REUSED 1 1 1"
    elif name == "early_reuse":
        lines[1], lines[4] = lines[4], lines[1]
    elif name == "duplicate":
        lines.insert(3, lines[2])
    (directory / f"{name}.stdout.log").write_text("\n".join(lines) + "\n")
    try:
        audit(directory, name, row)
    except ValueError as error:
        if name not in BAD:
            raise
        row["detected"] = str(error)
        return
    if name in BAD:
        raise ValueError(f"missed {name}")


def probe(args, directory, row, *, peer=False):
    """/** 通过正式 C++ 进程组使用本地小模型，故障只在目标卡进入登记步骤时触发一次。 */"""
    name = row["case"]
    world, rank, stage = DEVICE[name]
    reference(directory, "packed", ranks=world)
    settings = dict(WEAVEINFER_GENERATION_PROGRESS_TRACE="1",
                    WEAVEINFER_QWEN35_MOE_TEST_REGISTER=f"{rank}:{stage}")
    row.update(settings=settings, backend="process/TP1" if world == 1 else f"process/EP{world}")
    build = args.build.resolve()
    command = [str(build / "weaveinfer_expert_group_check"), str(build / "weaveinfer_tp_worker"),
               str(directory.resolve() / "model"), str(world), str(rank)]
    native = row["native"] = run_case(name, command, directory, 480, parse_json=False,
                                      environment=dict(os.environ, **settings))
    if native["status"] != "PASS":
        raise ValueError(f"registration probe failed for {name}")
    return (name,)


if __name__ == "__main__":
    raise SystemExit(run_suite("MoE 归属卡登记失败后的槽位复用", (*DEVICE, *BAD), (), tuple(DEVICE),
                               fixture, audit, probe=probe, model_free=True,
                               device_backend="process / Qwen3.5 MoE / Eager TP1、EP2、EP4"))

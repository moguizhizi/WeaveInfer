#!/usr/bin/env python3
"""核对每代首次独占资源分配失败的零占用证据及邻接请求的续算。"""
import os

import run_begin_partial
from run_process_tp import run_case
from run_qwen35_batch import run_suite

ROLLBACK = ("rollxresume_0", "rollxresume_1")
CLEAN = {"single": 1, "owner": 1, "group": 4, "reentry": 4}
BAD = ("pages", "slots", "bytes", "absent", "native", "scope", "generation", "old_generation", "uuid", "retry", "late",
       "pending", "partial", "success", "different")
CASES = {**{name: f"CLEAN {ranks}" for name, ranks in CLEAN.items()}, **dict.fromkeys(BAD, "ISOLATE")}
HOST = {**CASES, **{f"drive_{mode}": "PRESERVED 1 3" for mode in ("direct", "round", "async", "cancel", "tie")}}
DEVICE = {"allocation_tp1": 1, "allocation_tp2": 2}


def fixture(directory, name, row):
    """/** 分别核对本卡同步拒绝条件、参与卡身份和本次申请的剩余占用。 */"""
    if name in ROLLBACK:
        return run_begin_partial.fixture(directory, name, row)
    participants = [3] if name == "owner" else list(range(CLEAN.get(name, 4)))
    generation = 2 if name in ("reentry", "old_generation") else 1
    replies = [dict(rank=i, key=[1, generation], usage=[0, 0, 0], code="exhausted", scope="request",
                    kind="rejected", initial=True, immediate=True, input_error=False) for i in participants]
    last = replies[-1]
    if name in ("pages", "slots", "bytes"):
        last["usage"][("pages", "slots", "bytes").index(name)] = 1
    elif name == "absent":
        del last["usage"]
    elif name == "partial":
        replies.pop()
    else:
        changes = {"native": {"native": 1}, "generation": {"key": [1, 2]}, "old_generation": {"key": [1, 1]},
                   "uuid": {"key": [2, 1]},
                   "scope": {"scope": "worker"}, "late": {"input_error": True}, "pending": {"immediate": False},
                   "retry": {"initial": False}, "success": {"kind": "success"}, "different": {"code": "busy"}}
        last.update(changes.get(name, {}))

    def clean(reply):
        """/** 占用字段缺失和任一资源尚未归还都不能作为零占用证明。 */"""
        return (reply["initial"] and reply["immediate"] and not reply["input_error"] and
                reply["kind"] == "rejected" and reply["scope"] == "request" and reply["code"] == "exhausted" and
                "native" not in reply and reply["key"] == [1, generation] and reply.get("usage") == [0, 0, 0])

    valid = [r["rank"] for r in replies] == participants and all(map(clean, replies))
    verdict = f"CLEAN {len(participants)}" if valid else "ISOLATE"
    row.update(participants=participants, replies=replies, verdict=verdict)
    if verdict != CASES[name]:
        raise ValueError(f"{name}: {verdict} expected {CASES[name]}")


def probe(args, directory, row, *, peer=False):
    """/** 使用已有 C++ 检查器，设备路径只在开启索引诊断时让第二次领取状态槽后出现分配失败。 */"""
    name = row["case"]
    if name in ROLLBACK:
        return run_begin_partial.probe(args, directory, row, peer=peer)
    build = args.build.resolve()
    device = name in DEVICE
    command = [str(build / "weaveinfer_begin_rejection_check"), "allocation" if device else "alloc_" + name]
    env = None
    if device:
        ranks = DEVICE[name]
        command.extend([str(build / "weaveinfer_tp_worker"), str(args.model.resolve()), str(ranks)])
        env = os.environ.copy()
        settings = dict(WEAVEINFER_QWEN35_INDEX_TRACE_DIR=str(directory.resolve()),
                        WEAVEINFER_QWEN35_TEST_DESCRIPTOR=",".join(["2"] * ranks),
                        WEAVEINFER_PREFIX_CACHE="0", WEAVEINFER_CUDA_GRAPH="0", WEAVEINFER_SKIP_WARMUP="0")
        env.update(settings)
        row.update(world=ranks, backend=f"process/TP{ranks}", settings=settings)
    native = row["native"] = run_case(name, command, directory, 600 if device else 30,
                                      parse_json=False, environment=env)
    output = (directory / f"{name}.stdout.log").read_text()
    if native["status"] != "PASS" or (not device and output.strip() != HOST[name]):
        raise ValueError(f"{name}: allocation rejection failed: {output!r}")
    return name, output


def verify_device(directory, name, output, row):
    """/** 旧请求仍运行时必须复用已撤回的槽位，并校验原进程后续采样证据。 */"""
    reuse, summary = output.splitlines()
    state, world, first, second, vocab = summary.split()
    row.update(tokens=[int(first), int(second)], vocab=int(vocab))
    if (reuse != f"REUSED {DEVICE[name]}" or state != "RESUMED" or int(world) != DEVICE[name] or
            not all(0 <= token < row["vocab"] for token in row["tokens"])):
        raise ValueError(f"{name}: incorrect slot reuse or generation: {output!r}")


if __name__ == "__main__":
    raise SystemExit(run_suite("初始化独占分配失败与零占用核验", tuple(CASES) + ROLLBACK, tuple(HOST) + ROLLBACK, tuple(DEVICE),
                               fixture, verify_device, probe=probe, device_backend="process/TP1-TP2"))

#!/usr/bin/env python3
"""独立物理页表的整批预检。代码检查器只使用主机管理器，设备索引上传另验。"""

from run_process_tp import run_case
from run_qwen35_batch import run_suite

# 输入顺序为两层各自的 K、V 池。每个池先占用两个页，最后一个池反转剩余的空闲栈。
PAIR = [2, 1, 1, 0, 2, 0, 2, 1, 1, 0, 3, 2, 0, 1]
EXPECTED = {
    "pair": PAIR, "external": PAIR, "one": [1, 1, 2, 1, 3, 1, 2, 1, 3, 0],
    "tail": [0, 1, 3, 2, 4, 2], "transfer": [2, 0, 3, 2, 4, 2],
    "short_v": [2, 0, 3, 2, 4, 1], "short_k": [2, 0, 3, 2, 1, 2],
}
INVALID = ("inventory", "width", "duplicate", "active", "prefix", "stale", "negative", "outside")
EXPECTED.update({name: [2, 2, 3, 2, 4, 2] for name in INVALID})
BAD = ("cross_pool", "shared_tail", "wrong_order", "other_transfer", "premature", "silent_error",
       "bad_code", "no_ids", "wrong_case", "bad_backend", "bad_status", "bool_id")


def audit(name, result):
    """/** 独立核对需求、处置、每个物理池的剩余容量及逐次取出的页号。 */"""
    evidence = result.get("pages")
    if (result.get("status") != "PASS" or result.get("backend") != "worker/host" or
            result.get("scenario") != "independent_" + name or not isinstance(evidence, list) or
            not all(type(n) is int for n in evidence) or evidence != EXPECTED[name]):
        raise ValueError(f"incorrect independent page evidence {result!r}")


def fixture(directory, name, row):
    """/** 模拟各池独立领页，逐项破坏主机报告，正常和损坏证据都保留。 */"""
    target = {"cross_pool": "short_v", "other_transfer": "external", "premature": "transfer",
              "silent_error": "prefix"}.get(name, name if name in EXPECTED else "pair")
    demand = sum(start % 128 == 0 for start in (127 if target == "tail" else 128,
                                                127 if target in ("tail", "one") else 128))
    stacks = [[0, 1, 2], [0, 1], [0] if target == "short_k" else [0, 1, 2, 3],
              [1] if target == "short_v" else [1, 0]]
    verdict = 2 if target in INVALID else int(target != "transfer" and min(map(len, stacks)) >= demand)
    ids = [stack.pop() for stack in stacks for _ in range(demand)] if verdict == 1 else []
    pages = [demand, verdict, *map(len, stacks), *ids]
    result = row["result"] = dict(scenario="independent_" + target, status="PASS", backend="worker/host", pages=pages)
    if name == "cross_pool":
        pages[1] = 1
    elif name == "shared_tail":
        pages[0] = 1
    elif name == "wrong_order":
        pages[-2:] = [1, 0]
    elif name == "other_transfer":
        pages[:] = [2, 0, 3, 2, 4, 2]
    elif name == "premature":
        pages[2] -= 1
    elif name == "silent_error":
        pages[1] = 0
    elif name == "bad_code":
        pages[1] = 3
    elif name == "no_ids":
        del pages[6:]
    elif name == "wrong_case":
        result["scenario"] = "independent_external"
    elif name == "bad_backend":
        result["backend"] = "device"
    elif name == "bad_status":
        result["status"] = "FAIL"
    elif name == "bool_id":
        pages[-1] = True
    try:
        audit(target, result)
    except ValueError as error:
        if name not in BAD:
            raise
        row["rejected"] = str(error)
        return
    if name in BAD:
        raise ValueError("accepted damaged evidence")


def probe(args, directory, row, *, peer=False):
    """/** 通过正式的独占页预检和主机领页路径产生回执。 */"""
    name = row["case"]
    command = [str(args.build.resolve() / "weaveinfer_kv_room_check"), "independent_" + name]
    row["result"] = run_case(name, command, directory, 20)
    audit(name, row["result"])


if __name__ == "__main__":
    raise SystemExit(run_suite("各层 K/V 独立领页前的全批检查", (*EXPECTED, *BAD), tuple(EXPECTED),
                               (), fixture, None, probe=probe))

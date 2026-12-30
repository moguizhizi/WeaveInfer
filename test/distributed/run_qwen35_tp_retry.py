#!/usr/bin/env python3
"""普通 TP 选定前缀后单卡失效，核对撤销、重新协商和实际续算。"""

import sys

from generation_alignment import compare_generation_top5
from run_qwen35_batch import run_suite
from run_qwen35_prefix import probe
from run_qwen35_tp_eviction import LABELS, capture, forward_pages, mask

# 输入长度、各卡注入故障的位置、按顺序撤销的位置、最终可用位置。用例不注入恢复结果。
SCENARIOS = {
    "root_lost": (769, (768, 0), (768,), 512),
    "peer_lost": (769, (0, 768), (768,), 512),
    "both_lost": (513, (512, 512), (512,), 256),
    "cold": (257, (256, 0), (256,), 0),
    "twice": (769, (512, 768), (768, 512), 256),
    "state_root": (769, (768, 0), (768,), 512),
    "state_peer": (513, (0, 512), (512,), 256),
    "state_both": (257, (256, 256), (256,), 0),
}
ERRORS = {
    "lost_evidence": "rollback evidence", "wrong_request": "rollback receipt",
    "wrong_progress": "rollback receipt", "old_forward": "unexpected forward",
    "stale_limit": "selection", "lost_vote": "selection evidence",
    "wrong_resume": "coordinator", "lost_first_chunk": "missing forward",
    "old_context": "forward identity", "wrong_page": "prefix page",
    "extra_vote": "selection evidence", "late_decode": "decode input",
    "state_missing": "state evidence", "state_pages": "state receipt", "state_slots": "state receipt",
}
HOST = tuple("retry_" + case for case in (
    "2048", "budget_zero", "chunk", "wrong_position", "wrong_key", "unaligned", "truncated",
    "implicit", "dirty", "transport", "extension", "bigger", "duplicate_prompt",
    "last", "normal", "short", "all", "twice", "single",
))


def audit(directory, layers, scenario, row):
    """/** 先核对每次失败的选区与真实持页进度，再检查所有前向都来自最终上下文。 */"""
    length, lost, failures, selected = SCENARIOS[scenario]
    if len({row[label]["uuid"] for label in LABELS}) != len(LABELS):
        raise ValueError("duplicate request")
    for label in LABELS:
        result = row[label]
        if (result["restored_tokens"] != (selected if label == "result" else 0) or
                len(result["token_ids"]) != (1 if label == "seed" else 8)):
            raise ValueError("invalid coordinator confirmation")

    trace = directory / "trace"
    if {p.name for p in trace.iterdir()} != {"rank_0", "rank_1"}:
        raise ValueError("wrong rank evidence")
    context = row["ready"]["context_limit"]
    row["rollbacks"] = []
    final = 2 + len(failures)
    for rank in (0, 1):
        folder = trace / f"rank_{rank}"
        if {p.name for p in folder.glob("rollback_*")} != {f"rollback_{i}.txt" for i in range(2, final)}:
            raise ValueError("missing or extra rollback evidence")
        if {p.name for p in folder.glob("prefix_*")} != {f"prefix_{i}.txt" for i in range(1, final + 2)}:
            raise ValueError("missing or extra selection evidence")

        expected_states = set()
        if scenario.startswith("state_") and lost[rank]:
            expected_states.add("restore_release_2.txt")
        if {p.name for p in folder.glob("restore_release_*")} != expected_states:
            raise ValueError("missing or extra state evidence")

        used = set()
        seed_pages = ()
        for ctx, end in enumerate((0, *failures, selected, 0), 1):
            label = "seed" if ctx == 1 else "reference" if ctx > final else "result"
            result = row[label]
            key = result["uuid"]
            maximum = failures[ctx - 3] - 128 if 2 < ctx <= final else length - 1
            flags = mask(range(256, maximum + 1, 256) if label == "result" else (), context)
            expected = [key, "1", str(maximum), flags, flags, str(end)]
            if (folder / f"prefix_{ctx}.txt").read_text().split() != expected:
                raise ValueError("invalid selection or limit")
            if 2 <= ctx < final:
                held = end if lost[rank] != end else 0
                evidence = (folder / f"rollback_{ctx}.txt").read_text().split()
                if evidence != [key, "1", str(ctx), str(end), str(held)]:
                    raise ValueError("invalid rollback receipt")
                if scenario.startswith("state_") and not held:
                    # 失败点在第一个递归矩阵分配前，应只撤销一份卷积历史。种子请求已经退出。
                    release = (folder / f"restore_release_{ctx}.txt").read_text().split()
                    if release != [key, "1", str(ctx), str(end), str(end // 128), "1", "0", "gpu", "0"]:
                        raise ValueError("invalid state receipt")
                    row.setdefault("state_releases", []).append(dict(rank=rank, uuid=key, context=ctx,
                                                                    pages=end // 128, parts=1))
                row["rollbacks"].append(dict(rank=rank, uuid=key, context=ctx, position=end, restored=held))
                continue
            pages = forward_pages(folder, layers, used, ctx, result, length, end, seed_pages)
            if ctx == 1:
                seed_pages = pages
        if used != {p.name for p in folder.glob("index_*")}:
            raise ValueError("unexpected forward from discarded attempt")


def device(directory, args, row):
    """/** 通过正式 TP2 常驻会话建立快照、触发领取前失效或状态分配缺额，清空后按相同输入对照生成。 */"""
    name = row["case"]
    length, lost, _, _ = SCENARIOS[name]
    fault = {"state_failure": lost} if name.startswith("state_") else {"expiry": lost}
    layers = capture(directory, args, row, length, length, (0, 0), **fault)
    audit(directory, layers, name, row)
    row["generation"] = compare_generation_top5(row["result"], row["reference"])
    if row["generation"]["status"] != "PASS":
        raise ValueError("TP2 retry generation mismatch")


def fixture(directory, name, row):
    """/** 生成两卡独立页号和撤销记录。每个负例只破坏一项证据，不执行模型或通信。 */"""
    scenario = name if name in SCENARIOS else ("state_peer" if name.startswith("state_") else "root_lost")
    length, lost, failures, selected = SCENARIOS[scenario]
    context = 4096
    row["ready"] = dict(context_limit=context)
    for i, label in enumerate(LABELS, 1):
        row[label] = dict(uuid=f"{i:032x}", restored_tokens=selected if i == 2 else 0,
                          token_ids=[3] * (1 if i == 1 else 8))
    for rank in (0, 1):
        folder = directory / "trace" / f"rank_{rank}"
        folder.mkdir(parents=True)
        maximum = length - 1
        contexts = (("seed", 0), *(("failed", value) for value in failures), ("result", selected), ("reference", 0))
        for ctx, (kind, end) in enumerate(contexts, 1):
            result = row["result" if kind == "failed" else kind]
            key = result["uuid"]
            flags = mask([i for i in (256, 512, 768) if i <= maximum] if kind in ("failed", "result") else (), context)
            (folder / f"prefix_{ctx}.txt").write_text(f"{key} 1 {maximum} {flags} {flags} {end}")
            if kind == "failed":
                held = 0 if lost[rank] == end else end
                if scenario.startswith("state_") and not held and name != "state_missing":
                    pages = 0 if name == "state_pages" else end // 128
                    parts = 2 if name == "state_slots" else 1
                    (folder / f"restore_release_{ctx}.txt").write_text(f"{key} 1 {ctx} {end} {pages} {parts} 0 gpu 0")
                (folder / f"rollback_{ctx}.txt").write_text(f"{key} 1 {ctx} {end} {held}")
                maximum = end - 128
                continue
            maximum = length - 1
            for start in [end, *range(length, length + len(result["token_ids"]) - 1)]:
                count = length - start if start < length else 1
                pages = [str(rank * 20 + i) for i in range((start + count + 127) // 128)]
                header = f"{key} 1 {ctx} 0 {start} {count} {0 if start < length else 3}"
                (folder / f"index_{ctx}_{start}.txt").write_text(header + "\n0 L 0 1\n1 F " + " ".join(pages * 2))

    folder = directory / "trace" / "rank_1"
    if name in ERRORS:
        rollback = folder / "rollback_2.txt"
        vote = folder / "prefix_3.txt"
        first = folder / "index_3_512.txt"
        if name == "lost_evidence":
            rollback.unlink()
        elif name == "wrong_request":
            rollback.write_text(f"{1:032x} 1 2 768 768")
        elif name == "wrong_progress":
            rollback.write_text(f"{2:032x} 1 2 768 0")
        elif name == "old_forward":
            (folder / "index_2_768.txt").touch()
        elif name == "stale_limit":
            vote.write_text(vote.read_text().replace(" 640 ", " 768 "))
        elif name == "lost_vote":
            vote.unlink()
        elif name == "wrong_resume":
            row["result"]["restored_tokens"] = 768
        elif name == "lost_first_chunk":
            first.unlink()
        elif name == "old_context":
            first.write_text(first.read_text().replace(" 3 0 ", " 2 0 "))
        elif name == "wrong_page":
            first.write_text(first.read_text().replace(" 20 ", " 50 "))
        elif name == "extra_vote":
            (folder / "prefix_8.txt").touch()
        elif name == "late_decode":
            path = folder / "index_3_769.txt"
            path.write_text(path.read_text().replace(" 3\n", " 4\n"))
    try:
        audit(directory, "LF", scenario, row)
    except ValueError as error:
        if name not in ERRORS or ERRORS[name] not in str(error):
            raise
        row["detected"] = str(error)
    else:
        if name in ERRORS:
            raise AssertionError("invalid retry evidence accepted")


if __name__ == "__main__":
    sys.exit(run_suite("TP2 领取失效及状态分配失败后的撤销与缩短重试", (*SCENARIOS, *ERRORS), HOST, SCENARIOS,
                       fixture, device, probe=probe, world=2))

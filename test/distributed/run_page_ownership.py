#!/usr/bin/env python3
"""按原归还清单复核各卡上下文、只读前缀和独占尾页的实际去向。"""

from run_qwen35_batch import run_suite
from run_qwen35_index import layer_pages

# 上下文、请求、输入位置、长度和批内偏移。B 在 A 之前执行，同一批次顺序与准入顺序不同。
STEPS = ((1, 3, 0, 128, 0), (3, 2, 128, 2, 0), (2, 1, 128, 1, 2),
         (4, 5, 0, 2, 0), (3, 2, 130, 1, 0), (4, 5, 2, 1, 0),
         (6, 6, 128, 2, 0), (6, 6, 130, 1, 0), (7, 7, 0, 2, 0), (7, 7, 2, 1, 0))
CASES = {"one": "", "two": "", "four": "", "lost_rank": "rank list", "stale": "release identity",
         "missing": "release list", "duplicate": "release list", "shared_twice": "release contents",
         "missing_tail": "release contents", "lost_peer": "release contents", "wrong_kind": "release contents",
         "late": "release contents", "new_page": "page reuse", "alias": "page reuse",
         "moved": "changed pages", "generation": "forward identity", "wrong_token": "forward identity",
         "misaligned_kv": "invalid KV mapping", "wrong_prefix": "prefix sharing", "extra": "forward list",
         "slot_missing": "slot list", "slot_extra": "slot list", "slot_stale": "slot owner",
         "slot_context": "slot owner", "slot_uuid": "slot owner", "slot_overlap": "slot reuse",
         "slot_peer": "slot reuse", "slot_negative": "slot capacity", "slot_outside": "slot capacity",
         "slot_capacity": "slot capacity", "slot_count": "slot progress", "slot_prefix": "slot progress",
         "slot_short": "slot progress", "slot_duplicate": "slot record"}


def identity(owner):
    """/** 与主机检查器的固定 16 字节请求标识一致。 */"""
    return f"{owner:02x}" + "00" * 15


def check_slots(folder, rank):
    """/** 对照正式执行顺序核实双槽归还、前缀恢复及旧回执重放。各卡独立编号。 */"""
    if {f"state_slot_{i}.txt" for i in range(1, 8)} != {p.name for p in folder.glob("state_slot_*.txt")}:
        raise ValueError(f"rank {rank} wrong slot list")

    slots = {}
    for ctx, owner, position, used in ((1, 3, 128, 0), (2, 1, 129, 1), (3, 2, 131, 1), (4, 5, 3, 0),
                                       (5, 4, 128, 0), (6, 6, 131, 0), (7, 7, 3, 0)):
        lines = (folder / f"state_slot_{ctx}.txt").read_text().splitlines()
        if len(lines) != 1 or len(lines[0].split()) != 7:
            raise ValueError(f"rank {rank} wrong slot record {ctx}")
        fields = lines[0].split()
        if fields[:3] != [identity(owner), "1", str(ctx)]:
            raise ValueError(f"rank {rank} wrong slot owner {ctx}")
        slot, confirmed, remaining, capacity = map(int, fields[3:])
        if capacity != 2 or not 0 <= slot < capacity:
            raise ValueError(f"rank {rank} wrong slot capacity {ctx}")
        if confirmed != position or remaining != used:
            raise ValueError(f"rank {rank} wrong slot progress {ctx}")
        slots[ctx] = slot

    # A 归还时 B 仍占一槽，C 只能用 A 归还的一槽。重发 A 的归还指令不得释放 C。
    if slots[2] == slots[3] or slots[4] != slots[2]:
        raise ValueError(f"rank {rank} wrong slot reuse")
    return slots


def audit(root, layers, world, generated, row):
    """/**
     * 先逐卡核对全部层的真实前向页表，再用该卡的物理页号核对首次归还记录。
     * @param root 当前用例的专属诊断目录。
     * @param layers 模型配置中的层顺序。
     * @param world 参与当前模型的卡数。
     * @param generated 由协调器按请求返回的生成结果，核对 Decode 的输入来源。
     * @param row 保存每卡检查证据，卡间物理编号无需相同。
     */"""
    if world > 1 and {p.name for p in root.iterdir()} != {f"rank_{i}" for i in range(world)}:
        raise ValueError("unexpected rank list")
    row["ownership"] = []
    for rank in range(world):
        folder = root if world == 1 else root / f"rank_{rank}"
        names = {f"index_{ctx}_{start}.txt" for ctx, _, start, _, _ in STEPS}
        if names != {p.name for p in folder.glob("index_*.txt")}:
            raise ValueError(f"rank {rank} wrong forward list")
        if {f"ownership_{i}.txt" for i in range(1, 8)} != {p.name for p in folder.glob("ownership_*.txt")}:
            raise ValueError(f"rank {rank} wrong release list")

        pages = {}
        for ctx, owner, start, count, offset in STEPS:
            path = folder / f"index_{ctx}_{start}.txt"
            lines = path.read_text().splitlines()
            token = generated[owner][0] if start in (2, 130) else 0
            if not lines or lines[0] != f"{identity(owner)} 1 {ctx} {offset} {start} {count} {token}":
                raise ValueError(f"rank {rank} wrong forward identity {path}")
            physical = layer_pages(lines, layers, start + count, path.name)
            if pages.setdefault(ctx, physical) != physical:
                raise ValueError(f"rank {rank} changed pages for {ctx}")
        shared, = pages[1]
        a, b = pages[2][1], pages[3][1]
        if any(pages[i][0] != shared for i in (2, 3, 6)):
            raise ValueError(f"rank {rank} wrong prefix sharing")
        if a == b or pages[4] != (a,):
            raise ValueError(f"rank {rank} missing exclusive page reuse")

        # 只读前缀即使已经没有请求引用，也可留在缓存。B 结束时不能再次扣除 A 的引用。
        expected = {1: (3, [], [(shared, 0)]), 2: (1, [a], [(shared, 1)]),
                    3: (2, [b], [(shared, 0)]), 4: (5, [a], []), 5: (4, [], [(shared, 0)]),
                    6: (6, [pages[6][1]], [(shared, 0)]), 7: (7, [pages[7][0]], [])}
        for ctx, (owner, returned, detached) in expected.items():
            lines = (folder / f"ownership_{ctx}.txt").read_text().splitlines()
            held = sum(n > 0 for _, n in detached)
            if not lines or lines[0] != f"{identity(owner)} 1 {ctx} {held}":
                raise ValueError(f"rank {rank} wrong release identity {ctx}")
            body = [f"R {p} 0" for p in returned] + [f"D {p} {n}" for p, n in detached]
            if lines[1:] != body:
                raise ValueError(f"rank {rank} wrong release contents {ctx}")
        row["ownership"].append(dict(rank=rank, prefix=shared, returned=a, peer=b, reused=pages[4][0],
                                     state_slots=check_slots(folder, rank)))


def fixture(directory, name, row):
    """/** 构造各卡页号不同的证据，反例只破坏最后一张卡的一处记录。 */"""
    world = 1 if name == "one" else 4 if name == "four" else 2
    generated = {i: [i + 1, i + 2] for i in (2, 5, 6, 7)}
    root = directory / "trace"
    root.mkdir()
    for rank in range(world):
        folder = root if world == 1 else root / f"rank_{rank}"
        if world > 1:
            folder.mkdir()
        shared, a, b = rank, rank + 4, rank + 8
        table = {1: [shared], 2: [shared, a], 3: [shared, b], 4: [a], 6: [shared, a], 7: [b]}
        for ctx, owner, start, count, offset in STEPS:
            token = generated[owner][0] if start in (2, 130) else 0
            kv = " ".join(map(str, table[ctx] * 2))
            (folder / f"index_{ctx}_{start}.txt").write_text(
                f"{identity(owner)} 1 {ctx} {offset} {start} {count} {token}\n0 L 0 1\n1 F {kv}\n")
        for ctx, owner, body in ((1, 3, f"D {shared} 0"), (2, 1, f"R {a} 0\nD {shared} 1"),
                                 (3, 2, f"R {b} 0\nD {shared} 0"), (4, 5, f"R {a} 0"),
                                 (5, 4, f"D {shared} 0"), (6, 6, f"R {a} 0\nD {shared} 0"), (7, 7, f"R {b} 0")):
            (folder / f"ownership_{ctx}.txt").write_text(f"{identity(owner)} 1 {ctx} {int(ctx == 2)}\n{body}\n")

        # 模拟卡间编号不同，A 与 C 在本卡复用，B 始终持有另一槽。
        for i, (owner, end) in enumerate(zip((3, 1, 2, 5, 4, 6, 7), (128, 129, 131, 3, 128, 131, 3)), 1):
            slot = (rank + (i == 3)) % 2
            (folder / f"state_slot_{i}.txt").write_text(
                f"{identity(owner)} 1 {i} {slot} {end} {int(i in (2, 3))} 2\n")

    record = folder / "ownership_2.txt"
    original = record.read_text()
    if name.startswith("slot_"):
        target = folder / "state_slot_2.txt"
        if name == "slot_missing":
            target.unlink()
        elif name == "slot_extra":
            (folder / "state_slot_8.txt").touch()
        elif name == "slot_duplicate":
            target.write_text(target.read_text() * 2)
        else:
            i, field, bad = {"slot_stale": (2, 1, 2), "slot_context": (4, 2, 2), "slot_uuid": (4, 0, identity(1)),
                             "slot_overlap": (3, 3, 1), "slot_peer": (4, 3, 0), "slot_negative": (2, 3, -1),
                             "slot_outside": (4, 3, 2), "slot_capacity": (4, 6, 3), "slot_count": (3, 5, 0),
                             "slot_prefix": (5, 4, 0), "slot_short": (4, 4, 2)}[name]
            target = folder / f"state_slot_{i}.txt"
            fields = target.read_text().split()
            fields[field] = str(bad)
            target.write_text(" ".join(fields) + "\n")
    elif name == "lost_rank":
        folder.rename(root / "foreign")
    elif name == "missing":
        record.unlink()
    elif name == "duplicate":
        (folder / "ownership_8.txt").write_text(original)
    elif name == "extra":
        (folder / "index_2_129.txt").touch()
    elif name in ("stale", "shared_twice", "missing_tail", "lost_peer", "wrong_kind", "late"):
        changed = {"stale": original.replace(" 1 2 1\n", " 2 2 1\n"), "shared_twice": original + "D 1 0\n",
                   "missing_tail": original.replace("R 5 0\n", ""), "lost_peer": original.replace("D 1 1", "D 1 0"),
                   "wrong_kind": original.replace("D 1 1", "R 1 1"), "late": original.replace("R 5 0", "R 5 1")}
        record.write_text(changed[name])
    elif name in ("wrong_token", "generation", "misaligned_kv", "moved"):
        target = folder / "index_3_130.txt"
        old, new = {"generation": (" 1 3 0 ", " 2 3 0 "), "wrong_token": ("130 1 3", "130 1 5"),
                    "misaligned_kv": ("1 9 1 9", "1 9 1 8"), "moved": ("1 9 1 9", "1 7 1 7")}[name]
        target.write_text(target.read_text().replace(old, new))
    elif name in ("new_page", "alias", "wrong_prefix"):
        for target in folder.glob("index_4_*.txt" if name != "wrong_prefix" else "index_3_*.txt"):
            old, new = (("1 9 1 9", "2 9 2 9") if name == "wrong_prefix" else
                        ("F 5 5", "F 9 9" if name == "alias" else "F 7 7"))
            target.write_text(target.read_text().replace(old, new))
    try:
        audit(root, "LF", world, generated, row)
    except ValueError as error:
        if not CASES[name] or CASES[name] not in str(error):
            raise
        row["detected"] = str(error)
        return
    if CASES[name]:
        raise AssertionError(f"missed {name}")


if __name__ == "__main__":
    raise SystemExit(run_suite("独占页再分配及共享引用归还证据", CASES, (), (), fixture, None))

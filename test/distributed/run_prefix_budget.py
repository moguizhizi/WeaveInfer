#!/usr/bin/env python3
"""逐阶段核对恢复前缀、实际计算位置与副本的单轮预算。"""

from run_process_tp import run_case
from run_qwen35_batch import run_suite

OFF_INTERVAL = ("interval_direct", "interval_batch")
HOST = ("mixed", "cold", "partial", "longest", "cancel", "tp1", "tp2", "tp4", "first_page", *OFF_INTERVAL)
DEVICE = ("device1", "device2", "device4")
FIXTURES = ("hit", "miss", "partial_hit", "cancelled", "mixed_ok", "wrong_mixed", "device_ok",
            "double_prefix", "per_rank", "guessed_hit", "free_pages", "missing_plan", "duplicate_plan",
            "wrong_commit", "lost_slot", "cancel_charge", "cancel_release", "wrong_rank", "wrong_start",
            "wrong_id", "duplicate_output", "missing_done", "no_shutdown", "device_bad_sample", "device_bad_seed")


def config(name):
    """/** 组大小、正式恢复位置和撤回标志。恢复上限统一为 1024。 */"""
    world = int(name[-1]) if name[-1].isdigit() else 4
    if name in OFF_INTERVAL:
        return world, 896, False
    return world, {"cold": 0, "partial": 512, "longest": 1024}.get(name, 128), name == "cancel"


def audit(name, text, row):
    """/** 独立核对每个额度变化、下发区间与交付记录，拒绝重复、缺失及多余行。 */"""
    lines = text.splitlines()
    if name == "mixed":
        if lines != ["ROOM 0 2 4064 96 2", "RESTORED 4064 88", "ROOM 2 1 2016 72 1", "ROOM 4 0 0 56 0"]:
            raise ValueError("mixed calculation")
        row.update(decode=32, prefill=[2048, 2016], restored=1024, charged=4096)
        return
    world, restored, cancel = config(name)
    if name in OFF_INTERVAL:
        if lines != ["ISOLATED restored prefix outside snapshot interval", f"CHECKED {name} {world}"]:
            raise ValueError("错误快照未隔离或继续下发了计算")
        row.update(world=world, reported=restored, interval=1024, isolated=True)
        return
    count = 1152 - restored
    device = name in DEVICE

    def take():
        if not lines:
            raise ValueError("missing evidence")
        return lines.pop(0)

    def expect(value):
        actual = take()
        if actual != value:
            raise ValueError(f"expected {value}, got {actual}")

    def sample(seq):
        label, owner, token, vocab = take().split()
        if label != "OUTPUT" or int(owner) != seq or not 0 <= int(token) < int(vocab):
            raise ValueError("incorrect sample or owner")
        row[f"token_{seq}"] = int(token)

    pages = 16
    if device:
        label, capacity = take().split()
        pages = int(capacity)
        if label != "POOL" or pages < 9:
            raise ValueError("insufficient reported capacity")
        row["pages"] = pages
        sample(1)
        expect("DONE 1 0 length")
    expect(f"ROOM 0 2 2048 {pages} 2")
    for point in (1, 2):
        expect(f"ROOM {point} 1 {2048 - count} {pages - 9} 1")
    if cancel:
        for point in (3, 4):
            expect(f"ROOM {point} 1 2048 {pages - restored // 128} 1")
    else:
        expect(f"ROOM 4 1 {2048 - count} {pages - 9} 1")
        if device:
            sample(2)
        else:
            expect(f"PLAN {world} {restored} {count}")
            expect("OUTPUT 2 7 0")
    expect(f"DONE 2 {restored} " + ("cancelled" if cancel else "length"))
    expect(f"CHECKED {name} {world}")
    if lines:
        raise ValueError("unexpected extra evidence")
    row.update(world=world, restored=restored, charged=0 if cancel else count)


def fixture(directory, name, row):
    """/** 以手算的副本预算和逐项破坏的证据核对判定器，不模拟执行器验收。 */"""
    target = "tp4"
    lines = ["ROOM 0 2 2048 16 2", "ROOM 1 1 1024 7 1", "ROOM 2 1 1024 7 1", "ROOM 4 1 1024 7 1",
             "PLAN 4 128 1024", "OUTPUT 2 7 0", "DONE 2 128 length", "CHECKED tp4 4"]
    if name in ("mixed_ok", "wrong_mixed"):
        target = "mixed"
        lines = ["ROOM 0 2 4064 96 2", "RESTORED 4064 88", "ROOM 2 1 2016 72 1", "ROOM 4 0 0 56 0"]
        if name == "wrong_mixed":
            lines[2] = "ROOM 2 1 992 72 1"
    elif name in ("miss", "partial_hit"):
        target, start, count, left = ("cold", 0, 1152, 896) if name == "miss" else ("partial", 512, 640, 1408)
        lines[1:5] = [f"ROOM {p} 1 {left} 7 1" for p in (1, 2, 4)] + [f"PLAN 4 {start} {count}"]
        lines[-2:] = [f"DONE 2 {start} length", f"CHECKED {target} 4"]
    elif name.startswith("cancel"):
        target = "cancel"
        lines[3:] = ["ROOM 3 1 2048 15 1", "ROOM 4 1 2048 15 1", "DONE 2 128 cancelled", "CHECKED cancel 4"]
        if name == "cancel_charge":
            lines[4] = "ROOM 4 1 1024 15 1"
        if name == "cancel_release":
            lines[3] = "ROOM 3 2 2048 16 2"
    elif name.startswith("device"):
        target = "device4"
        lines[4:6] = ["OUTPUT 2 7 32" if name != "device_bad_sample" else "OUTPUT 2 32 32"]
        lines[-1] = "CHECKED device4 4"
        lines[0] = "ROOM 0 2 2048 80 2"
        lines[1:4] = [f"ROOM {p} 1 1024 71 1" for p in (1, 2, 4)]
        lines[:0] = ["POOL 80", "OUTPUT 1 6 32", "DONE 1 0 length" if name != "device_bad_seed" else "DONE 1 128 length"]
    elif name == "missing_plan":
        del lines[4]
    elif name == "duplicate_plan":
        lines.insert(4, lines[4])
    elif name == "duplicate_output":
        lines.insert(5, lines[5])
    elif name == "missing_done":
        del lines[-2]
    elif name == "no_shutdown":
        lines.pop()
    elif name != "hit":
        i, value = {"double_prefix": (1, "ROOM 1 1 896 7 1"), "per_rank": (1, "ROOM 1 1 -2048 7 1"),
                    "guessed_hit": (2, "ROOM 2 1 1920 7 1"), "free_pages": (2, "ROOM 2 1 1024 8 1"),
                    "wrong_commit": (3, "ROOM 4 1 0 7 1"), "lost_slot": (1, "ROOM 1 1 1024 7 2"),
                    "wrong_rank": (4, "PLAN 1 128 1024"), "wrong_start": (4, "PLAN 4 0 1024"),
                    "wrong_id": (5, "OUTPUT 1 7 0")}[name]
        lines[i] = value

    text = "\n".join(lines) + "\n"
    (directory / "evidence.txt").write_text(text)
    valid = name in ("hit", "miss", "partial_hit", "cancelled", "mixed_ok", "device_ok")
    try:
        audit(target, text, row)
    except ValueError as exc:
        if valid:
            raise
        row["rejected"] = str(exc)
        return
    if not valid:
        raise ValueError("accepted corrupted evidence")


def probe(args, directory, row, *, peer=False):
    """/** 主机只用已有检查器，设备模式附加正式 Worker 和模型目录。 */"""
    name = row["case"]
    build = args.build.resolve()
    command = [str(build / "weaveinfer_prefix_budget_check"), name]
    if name != "mixed":
        world, restored, cancel = config(name)
        command += [str(world), str(restored), str(int(cancel))]
    if name in DEVICE:
        command += [str(build / "weaveinfer_tp_worker"), str(args.model.resolve())]
    result = row["native"] = run_case(name, command, directory, 900 if name in DEVICE else 30, parse_json=False)
    if result["status"] != "PASS":
        raise ValueError("native check failed")
    output = (directory / f"{name}.stdout.log").read_text()
    if name in DEVICE:
        return name, output
    audit(name, output, row)


def device(directory, name, output, row):
    """/** 检查预热发布和真实命中后的完整交付证据。 */"""
    audit(name, output, row)


if __name__ == "__main__":
    raise SystemExit(run_suite("前缀命中与副本单轮预算", FIXTURES, HOST, DEVICE, fixture, device,
                               probe=probe, device_backend="process/TP1-TP4"))

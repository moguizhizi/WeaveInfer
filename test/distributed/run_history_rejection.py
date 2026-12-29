#!/usr/bin/env python3
"""稠密单卡独占历史缺失。核对同批其他请求续算、原进度保留及各自的状态槽归还。"""
import os

from run_decode_rejection import audit as audit_decode
from run_input_rejection import probe as host_probe, verify_device as audit_prefill
from run_process_tp import run_case
from run_qwen35_batch import run_suite

HOST = ("decode_history", "history_prefill", "history_unproven", "history_native", "history_wrong_usage",
        "history_capacity", "history_draft", "history_window", "history_graph", "wire_history_empty",
        "round_history")
DEVICE = ("dense_history_prefill", "dense_history_decode")
FIXTURES = ("prefill", "decode", "wrong_handle", "advanced", "early_free", "stale", "lost", "shared_slot")


def check_release(directory, decode, row):
    """/** 按第二、第一、第三条请求的实际收尾顺序核对槽、已确认位置和剩余占用。 */"""
    slots = set()
    root = directory / "index"
    if len(list(root.glob("state_slot_*.txt"))) != 3:
        raise ValueError("missing or duplicate release")
    for remaining, owner in zip((2, 1, 0), (2, 1, 3)):
        uuid, *fields = (root / f"state_slot_{owner}.txt").read_text().split()
        generation, handle, slot, position, used, capacity = map(int, fields)
        expected = (2 if decode else 1) if owner == 2 else (4 if decode else 3)
        if (uuid != (bytes([owner]) + bytes(15)).hex() or generation != 1 or handle != owner or
                slot in slots or not 0 <= slot < 3 or position != expected or used != remaining or capacity != 3):
            raise ValueError(f"invalid release for request {owner}")
        slots.add(slot)
    row.update(released=len(slots), rejected_position=2 if decode else 1)


def fixture(directory, name, row):
    """/** 合成槽位归还记录，仅检查归属、进度和释放数量的判读。 */"""
    root = directory / "index"
    root.mkdir()
    decode = name == "decode"
    for owner, remaining in ((2, 2), (1, 1), (3, 0)):
        if name == "lost" and owner == 2:
            continue
        epoch = 2 if name == "stale" and owner == 2 else 1
        handle = 3 if name == "wrong_handle" and owner == 2 else owner
        slot = 0 if name == "shared_slot" else owner - 1
        position = (1 if owner == 2 else 3) + int(decode)
        if owner == 2 and name == "advanced":
            position += 1
        if owner == 2 and name == "early_free":
            remaining -= 1
        uuid = (bytes([owner]) + bytes(15)).hex()
        (root / f"state_slot_{owner}.txt").write_text(f"{uuid} {epoch} {handle} {slot} {position} {remaining} 3")
    try:
        check_release(directory, decode, row)
    except ValueError as error:
        if name in ("prefill", "decode"):
            raise
        row["detected"] = str(error)
        return
    if name not in ("prefill", "decode"):
        raise ValueError(f"accepted {name}")


def probe(args, directory, row, *, peer=False):
    """/** 在第二个上下文已确认首段后清除一层递归状态。正式执行器负责检测和隔离。 */"""
    name = row["case"]
    if name in HOST:
        return host_probe(args, directory, row, peer=peer)
    build = args.build.resolve()
    command = [str(build / "weaveinfer_input_rejection_check"), name,
               str(build / "weaveinfer_tp_worker"), str(args.model.resolve())]
    for child in ("index", "samples"):
        (directory / child).mkdir()
    env = dict(os.environ, WEAVEINFER_QWEN35_TEST_CLEAR_HISTORY="2",
               WEAVEINFER_QWEN35_INDEX_TRACE_DIR=str(directory / "index"),
               WEAVEINFER_EXECUTOR_SAMPLE_TRACE_DIR=str(directory / "samples"))
    result = row["native"] = run_case(name, command, directory, 900, parse_json=False, environment=env)
    if result["status"] != "PASS":
        raise ValueError(f"history rejection failed {name}")
    return name, (directory / f"{name}.stdout.log").read_text()


def verify_device(directory, name, output, row):
    """/** 复用正式回执及采样对照，确认拒绝请求保留原位置，其他请求各续算一步。 */"""
    decode = name == "dense_history_decode"
    if decode:
        audit_decode(directory, name, output.splitlines(), row)
    else:
        audit_prefill(directory, name, output, row)
        expected = {f"sample_{owner}_1_{step}.bin" for owner in (1, 3) for step in (1, 2)}
        if {path.name for path in (directory / "samples").glob("sample_*.bin")} != expected:
            raise ValueError("unexpected sampling after history loss")
    check_release(directory, decode, row)


if __name__ == "__main__":
    raise SystemExit(run_suite("单卡请求独占历史缺失的隔离与续算", FIXTURES, HOST, DEVICE, fixture,
                               verify_device, probe=probe, device_warmup=0))

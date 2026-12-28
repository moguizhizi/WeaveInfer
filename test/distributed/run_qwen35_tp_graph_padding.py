#!/usr/bin/env python3
"""核对 TP2/TP4 的真实行顺序、三行回退、四行图补齐、逐卡设备输入和根卡采样。"""

import re
import shutil
import struct
import sys

from generation_alignment import compare_generation_all, compare_generation_sampled_top5
from run_qwen35_batch import run_suite
from run_qwen35_batch_graph import run_checks
from run_qwen35_graph import require
from run_qwen35_graph_padding import BATCHES, OWNERS, build_fixture, check_rows, read_samples

DEVICE = {f"tp{world}_{mode}": (world, mode == "random_four") for world in (2, 4)
          for mode in ("four", "random_four")}
FIXTURES = {**dict.fromkeys(DEVICE, ""), "own_pages": "", "missing_peer": "directories",
            "extra_peer": "directories", "peer_sampling": "peer sample", "lost_ready": "lifecycle",
            "double_release": "lifecycle", "local_capacity": "reservation", "wrong_page": "reservation",
            "wrong_count": "replays", "no_order": "order files", "extra_order": "order files",
            "reordered": "order rows", "stale": "order rows", "second_rank": "order mode", "eager": "order mode",
            "exact_replayed": "order mode", "wrong_spec": "order mode", "bad_token": "input",
            "stale_position": "input", "bad_alias": "pages", "bad_tail": "padding metadata",
            "no_tail": "padding metadata", "extra_tail": "graph files", "graph_missing": "graph files",
            "extra_mapping": "slot files", "bad_completion": "completion", "root_missing_draw": "missing draw"}


def lifecycle(path, world, padded, side):
    """/** 允许各卡异步报告。每卡先就绪再卸载，启用补齐时独占本卡最后一页。 */"""
    logs = side["events"] = [line for line in (path / "stderr.log").read_text().splitlines()
                             if "QWEN35_FOUR_GRAPH " in line]
    ready, done = {}, set()
    for line in logs:
        match = re.fullmatch(r"QWEN35_FOUR_GRAPH ready gpu=(\d+) pages=(\d+) padding_page=(-?\d+)", line)
        if match:
            rank, pages, reserved = map(int, match.groups())
            require(rank < world and rank not in ready, "lifecycle ready")
            require(pages >= 16 and reserved == (pages if padded else -1), "reservation")
            ready[rank] = (pages, reserved)
            continue
        match = re.fullmatch(r"QWEN35_FOUR_GRAPH unloaded gpu=(\d+) exact=(\d+) padded=(\d+)", line)
        require(match, "lifecycle marker")
        rank, exact, count = map(int, match.groups())
        require(rank in ready and rank not in done, "lifecycle unload")
        require(exact == 2 and count == int(padded), "replays")
        done.add(rank)
    require(len(done) == world, "lifecycle ranks")
    require(len(set(ready.values())) == 1, "reservation mismatch")
    return ready


def order_files(rank, padded):
    """/** 按固定输入独立还原每个多请求批次。零行图表示该批使用普通前向。 */"""
    for batch in BATCHES:
        if len(batch) < 2:
            continue
        ctx, start, count = batch[0]
        phase = "decode" if start else "prefill"
        graph = 4 if start and (len(batch) == 4 or padded) else 0
        rows = [f"{rank} {graph} {len(batch)}"]
        for owner, offset, size in batch:
            rows.append(f"{owner:02x}{'00' * 15} {owner} 1 {offset} {size}")
        yield f"order_{ctx}_1_{start}_{count}_{phase}.bin.txt", rows


def inspect(path, world, random, vocab, decode, side):
    """/** 以各卡的前向提交记录、设备输入与进程组成功回执共同判断执行路径。 */"""
    padded = path.name == "padded"
    require(side["exit_code"] == 0 and
            f"QWEN35_FOUR_PASS {path.name}" in (path / "stdout.log").read_text().splitlines(), "completion")
    ready = lifecycle(path, world, padded, side)
    require(set(path.glob("rank_*")) == {path / f"rank_{rank}" for rank in range(world)}, "directories")
    outputs = read_samples(path, vocab, decode, side, random)
    side["ranks"] = []
    for rank in range(world):
        peer = path / f"rank_{rank}"
        require(peer.is_dir(), "directories")
        for prefix in ("sample", "draw", "sampling", "reference", "mapping"):
            require(not any(peer.glob(f"{prefix}_*")), "peer sample")
        expected = dict(order_files(rank, padded))
        require({p.name for p in peer.glob("order_*")} == set(expected), "order files")
        record = dict(rank=rank, modes=[])
        side["ranks"].append(record)
        for name, rows in expected.items():
            actual = (peer / name).read_text().splitlines()
            require(actual and actual[0] == rows[0], "order mode")
            require(actual[1:] == rows[1:], "order rows")
            record["modes"].append(actual[0])
        check_rows(peer, path, *ready[rank], padded, outputs, record)
    return outputs


def audit(directory, world, random, vocab, decode, row):
    """/** 对照同一组输入的精确匹配模式和允许补齐模式，按请求保留逐级结果。 */"""
    row.update(world=world, random=random)
    exact, padded = (inspect(directory / label, world, random, vocab, decode, row[label])
                     for label in ("exact", "padded"))
    compare = compare_generation_sampled_top5 if random else compare_generation_all
    row["alignment"] = {ctx: compare(padded[ctx], exact[ctx]) for ctx in OWNERS}
    require(all(item["status"] == "PASS" for item in row["alignment"].values()), "alignment")


def probe(args, directory, row, *, peer=False):
    """/** 使用正式 Worker 和进程组。仅测试驱动指定四行、三行和替换后四行的请求组合。 */"""
    world, random = DEVICE[row["case"]]
    config, decode = run_checks(args, directory, row, four=True, world=world)
    return world, random, config["vocab_size"], decode


def inject(path, peer, fault):
    """/** 仅改动一张非根卡的记录，检查批次、页表和采样证据均无法由其他卡代替。 */"""
    order = peer / "order_3_1_127_1_decode.bin.txt"
    rows = order.read_text().splitlines()
    if fault == "reordered":
        rows[1], rows[2] = rows[2], rows[1]
    if fault == "stale":
        rows[1] = rows[1].replace(" 3 1 ", " 3 2 ")
    if fault in ("second_rank", "eager", "wrong_spec", "exact_replayed"):
        rows[0] = dict(second_rank="1 4 3", eager="3 0 3", wrong_spec="3 3 3", exact_replayed="3 4 3")[fault]
    order.write_text("\n".join(rows))
    if fault == "no_order":
        order.unlink()
    if fault in ("extra_order", "peer_sampling", "extra_tail"):
        (peer / dict(extra_order="order_x", peer_sampling="draw_x", extra_tail="graph_x.padding")[fault]).touch()
    if fault == "extra_mapping":
        (path / "mapping_extra").touch()
    if fault == "root_missing_draw":
        (path / "draw_1_1_2.bin").unlink()
    if fault == "bad_completion":
        (path / "stdout.log").write_text("")
    if fault == "extra_peer":
        (path / "rank_4").mkdir()
    if fault == "missing_peer":
        peer.rename(path / "absent")
    if fault in ("bad_tail", "no_tail"):
        tail = peer / "graph_3_1_127_1_decode.bin.padding"
        tail.unlink()
        if fault == "bad_tail":
            tail.write_bytes(struct.pack("=ffiii", 0, 0, 3, 0, 3))
    if fault in ("bad_token", "stale_position", "bad_alias", "graph_missing"):
        trace = peer / "graph_1_1_128_1_decode.bin"
        token, position, page, offset, first, last = struct.unpack("=ffiiii", trace.read_bytes())
        trace.unlink()
        if fault != "graph_missing":
            if fault == "bad_alias":
                page = last = 3
            trace.write_bytes(struct.pack("=ffiiii", token + (fault == "bad_token"),
                                          position - (fault == "stale_position"), page, offset, first, last))
    if fault == "own_pages":
        for trace in peer.glob("graph_*.bin"):
            raw = bytearray(trace.read_bytes())
            for offset in [8, *range(16, len(raw), 4)]:
                struct.pack_into("=i", raw, offset, (struct.unpack_from("=i", raw, offset)[0] + 1) % 16)
            trace.write_bytes(raw)


def fixture(directory, name, row):
    """/** 从同一条采样轨迹派生各卡记录，模拟设备日志乱序和单卡错误。 */"""
    world, random = DEVICE.get(name, (4, name == "root_missing_draw"))
    build_fixture(directory, "random_valid" if random else "valid", row)
    for label in ("exact", "padded"):
        path = directory / label
        padded = label == "padded"
        target = "exact" if name == "exact_replayed" else "padded"
        fault = name if label == target else ""
        events = (path / "stderr.log").read_text().splitlines()
        ready, done = [], []
        for rank in range(world):
            peer = path / f"rank_{rank}"
            peer.mkdir()
            ready.append(events[0].replace("gpu=0", f"gpu={rank}"))
            done.append(events[1].replace("gpu=0", f"gpu={rank}"))
            for trace in path.glob("graph_*"):
                shutil.copyfile(trace, peer / trace.name)
            for file, rows in order_files(rank, padded):
                (peer / file).write_text("\n".join(rows))
        for trace in path.glob("graph_*"):
            trace.unlink()
        if fault == "lost_ready":
            ready.pop()
        if fault == "double_release":
            done.append(done[-1])
        if fault == "wrong_count":
            done[-1] = done[-1].replace("exact=2", "exact=1")
        if fault in ("wrong_page", "local_capacity"):
            ready[-1] = ready[-1].replace("page=16", "page=17")
            if fault == "local_capacity":
                ready[-1] = ready[-1].replace("pages=16", "pages=17")
        (path / "stderr.log").write_text("\n".join([*reversed(ready), *done]))
        if fault:
            inject(path, peer, fault)
    try:
        audit(directory, world, random, 4096, str, row)
    except (AssertionError, ValueError) as exc:
        if not FIXTURES[name] or FIXTURES[name] not in str(exc):
            raise
        row["rejected"] = str(exc)
    else:
        require(not FIXTURES[name], "unexpected acceptance")


if __name__ == "__main__":
    sys.exit(run_suite("Qwen3.5 多卡动态图的扩缩批与结果归属", FIXTURES, (), DEVICE, fixture, audit,
                       probe=probe, device_backend="process/TP2,TP4"))

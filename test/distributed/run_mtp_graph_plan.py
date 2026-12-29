#!/usr/bin/env python3
"""在主机上核对 MTP 精确规格和验证帧。模拟模式只执行 Python 正式启动报告检查。"""
import json

from run_process_tp import run_case
from run_qwen35_batch import run_suite
from weaveinfer.qwen3_process_chat import check_model_features, check_mtp_report

VALID = ("tp1", "tp2", "tp4", "heterogeneous", "without_common", "exact_only")
INVALID = ("missing_rank", "invented", "missing_mtp", "disabled", "over_slots", "zero", "one",
           "prefix_zero", "width_zero", "width_limit", "missing_width", "extra", "requested", "local",
           "duplicate")
EXPECTED = dict(mtp_width5=5, mtp_width3=3, mtp_no_padding=5, mtp_three=0, mtp_ragged=0,
                mtp_missing=0, mtp_mixed=0, mtp_prefill=0)
EXPECTED.update(dict.fromkeys(("mtp_empty", "mtp_zero", "mtp_alias", "mtp_orphan", "mtp_slots", "mtp_off",
                               "mtp_long", "mtp_ordinary", "mtp_suffix", "mtp_leading", "mtp_repeat", "mtp_short",
                               "mtp_force", "mtp_swap", "mtp_extra", "mtp_truncated", "mtp_dgr", "mtp_without_drafts",
                               "mtp_stale"), -1))


def fixture(directory, name, row):
    """/** 从每卡不同的候选上限及规格构造加载报告，检查未进入交集的非法声明也会被拒绝。 */"""
    world = {"tp1": 1, "tp2": 2}.get(name, 4)
    requested = 2 if name == "requested" else 4
    base = ["text", "greedy", "gpu_sampling", "chunked_prefill", "mtp", "mtp_max_4", "decode_graph_1"]
    ranks = [base + ["mtp_graph_4_3", "mtp_graph_4_5"] for _ in range(world)]
    last = ranks[-1]
    if name in ("heterogeneous", "local"):
        last[last.index("mtp_max_4")] = "mtp_max_2"
        if name == "heterogeneous":
            last.remove("mtp_graph_4_5")
    if name in ("without_common", "invented"):
        del last[-2:]
    if name == "missing_mtp":
        last.remove("mtp")
    if name == "disabled":
        for features in ranks:
            features.remove("decode_graph_1")
    if name == "missing_rank":
        ranks.pop()
    shapes = dict(over_slots="5_2", zero="0_2", one="4_1", prefix_zero="04_3", width_zero="4_03",
                  width_limit="4_2049", missing_width="4_", extra="4_2_1", duplicate="4_3")
    if name in shapes:
        last.append("mtp_graph_" + shapes[name])
    common = [cap for cap in ranks[0] if all(cap in rank for rank in ranks)]
    if name == "invented":
        common.append("mtp_graph_4_3")
    features = dict(common=common, ranks=ranks)
    row["report"] = report = dict(mtp=requested, mtp_limit=2 if name in ("heterogeneous", "local") else requested,
                                  model_features=features)
    (directory / "startup.json").write_text(json.dumps(report))
    try:
        check_model_features(features, world, graph=name != "disabled", padding=name != "exact_only", slots=4)
        check_mtp_report(report, requested)
    except RuntimeError as error:
        if name not in INVALID:
            raise
        row["detected"] = str(error)
        return
    if name not in VALID:
        raise ValueError(f"accepted invalid verification features: {name}")


def probe(args, directory, row, *, peer=False):
    """/** 通过 C++ 原生入口读取计划回执，零代表保留原始 Eager 批次。 */"""
    name = row["case"]
    command = [str(args.build.resolve() / "weaveinfer_decode_graph_plan_check"), name]
    result = row["native"] = run_case(name, command, directory, 30, parse_json=False)
    output = (directory / f"{name}.stdout.log").read_text()
    row.update(trace=output, expected=EXPECTED[name])
    if result["status"] != "PASS" or output != f"DECODE {name} {EXPECTED[name]}\n":
        raise AssertionError(f"unexpected mtp graph plan {name}: {output!r}")


if __name__ == "__main__":
    raise SystemExit(run_suite("MTP 主模型验证图规格与计划", (*VALID, *INVALID), tuple(EXPECTED),
                               (), fixture, None, probe=probe))

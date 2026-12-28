#!/usr/bin/env python3
"""核对协调器共同图报告，原生模式逐项检查下发规格及畸形帧。"""
from types import SimpleNamespace

from run_process_tp import run_case
from run_qwen35_batch import run_suite
from weaveinfer.qwen3_process_session import Qwen3ProcessSession

FIXTURES = ("tp1", "tp2", "tp4", "missing_rank", "root_only", "unsafe_padding", "changed")
EXPECTED = dict(single=4, exact=2, exact_only=2, missing_exact=0, skip_unsafe=8, large=0,
                mixed=0, trace=0, silent=0, multiple=0, no_graph=0, nearest=4)
EXPECTED.update(dict.fromkeys(("empty", "zero", "alias", "suffix", "overflow", "slots", "duplicate", "orphan",
                               "bad_phase", "bad_ahead", "bad_short", "bad_large", "bad_small", "bad_zero",
                               "bad_extra", "stale", "lost_padding"), -1))
HOST = tuple(EXPECTED)


def fixture(directory, name, row):
    """/** 仅核对 Python 正式会话的能力交集及卸载一致性，不模拟 GPU 图。 */"""
    world = 1 if name == "tp1" else 2 if name == "tp2" else 4
    model = SimpleNamespace(devices=range(world), _prefix_options=None, _host_prefix=False, _disk_prefix=False,
                            cuda_graph=True, cuda_graph_padding=True, _model_features=None)
    common = ["text", "greedy", "gpu_sampling", "chunked_prefill", "decode_graph_1", "decode_graph_4"]
    padded = "decode_graph_pad_4"
    ranks = [common + [padded, "decode_graph_2"]] + [list(reversed(common)) for _ in range(world - 1)]
    report = {"model_features": dict(common=list(ranks[0] if world == 1 else common), ranks=ranks)}
    check = Qwen3ProcessSession._check_features
    check(model, report, reset=False)
    wrong = {"missing_rank": "invalid model feature report", "root_only": "inconsistent common model features",
             "unsafe_padding": "inconsistent common model features", "changed": "model features changed during session"}
    if name == "missing_rank":
        ranks.pop()
    if name in ("root_only", "unsafe_padding"):
        report["model_features"]["common"].append(padded if name == "unsafe_padding" else "decode_graph_2")
    if name == "changed":
        ranks[0].pop()

    row.update(loaded=model._model_features, received=report)
    try:
        check(model, report, reset=True)
    except RuntimeError as error:
        row.update(detected=str(error))
        if str(error) != wrong.get(name):
            raise
    else:
        if name in wrong:
            raise AssertionError("accepted inconsistent graph report")


def probe(args, directory, row, *, peer=False):
    """/** 对照预期的实际图行数，-1 仅用于已验证拒绝原因的错误路径。 */"""
    name = row["case"]
    command = [str(args.build.resolve() / "weaveinfer_decode_graph_plan_check"), name]
    result = row["native"] = run_case(name, command, directory, 30, parse_json=False)
    output = (directory / f"{name}.stdout.log").read_text()
    row.update(trace=output, expected=EXPECTED[name])
    if result["status"] != "PASS" or output != f"DECODE {name} {EXPECTED[name]}\n":
        raise AssertionError(f"unexpected plan {name}: {output!r}")


if __name__ == "__main__":
    raise SystemExit(run_suite("公共 Decode 规格与执行计划", FIXTURES, HOST, (), fixture, None, probe=probe))

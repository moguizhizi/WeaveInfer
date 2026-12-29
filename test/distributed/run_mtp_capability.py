#!/usr/bin/env python3
"""进程 MTP 加载开关、模型能力与逐卡上限。主机协议单独运行。"""

from run_process_tp import run_case
from run_qwen35_batch import run_suite
from weaveinfer.qwen3_process_chat import (BACKEND, QWEN35_BACKEND, check_model_features, check_mtp_report,
                                           mtp_arguments)

EXPECTED = dict(off=0, small=2, mixed=5, prefix=5, max=5)
EXPECTED.update(dict.fromkeys(("negative", "overflow", "empty", "zero_tag", "duplicate_tag", "after_prefix",
                               "late_chunk", "late_memory", "short", "query", "plan", "missing", "no_limit",
                               "orphan", "unexpected", "two_limits", "leading_zero", "broken", "large", "lost_peer"), -1))

FIXTURES = {**dict.fromkeys(("off", "small", "mixed", "max", "legacy_off"), ""),
            **dict.fromkeys(("legacy", "negative", "overflow", "boolean", "float"), "--mtp"),
            **dict.fromkeys(("zero", "leading_zero", "broken", "large", "two_limits", "missing", "orphan",
                             "no_limit", "unsolicited"), "invalid mtp capability"),
            "lost_peer": "invalid model feature report", "changed": "changed mtp configuration",
            "false_limit": "inconsistent mtp limit", "overstated": "inconsistent mtp limit",
            "understated": "inconsistent mtp limit", "unsolicited_config": "unexpected mtp configuration"}


def fixture(directory, name, row):
    """/** 使用正式参数校验和加载报告校验，覆盖两卡能力上限不同及旧版关闭场景。 */"""
    family = BACKEND if name.startswith("legacy") else QWEN35_BACKEND
    limit = {"negative": -1, "overflow": 1 << 32, "boolean": True, "float": 2.0, "small": 2, "off": 0,
             "max": 0xffffffff, "legacy_off": 0, "unsolicited": 0, "unsolicited_config": 0}.get(name, 8)
    try:
        flags = row["flags"] = mtp_arguments(family, limit)
        if flags != (["--mtp", str(limit)] if limit else []):
            raise AssertionError("unexpected mtp command")

        base = ["text", "greedy", "gpu_sampling", "chunked_prefill"]
        ranks = [list(base), list(base)]
        report = row["report"] = {}
        if limit or name == "unsolicited_config":
            report.update(mtp=7 if name == "changed" else limit,
                          mtp_limit={"overstated": 8, "understated": 2, "false_limit": True}.get(name, min(limit, 5)))
        if limit or name == "unsolicited":
            ranks[0].extend(["mtp", "mtp_max_12"])
            if name not in ("orphan", "missing"):
                ranks[1].append("mtp")
            if name not in ("no_limit", "missing"):
                suffix = {"zero": "0", "leading_zero": "05", "broken": "5x", "large": "4294967296"}.get(name, "5")
                ranks[1].append("mtp_max_" + suffix)
            if name == "two_limits":
                ranks[1].append("mtp_max_3")
        if name == "lost_peer":
            ranks.pop()
        report["model_features"] = dict(ranks=ranks, common=[n for n in ranks[0] if n in ranks[-1]])
        check_model_features(report["model_features"], 2)
        check_mtp_report(report, limit)
    except (RuntimeError, ValueError) as error:
        if not FIXTURES[name] or FIXTURES[name] not in str(error):
            raise
        row["rejected"] = str(error)
    else:
        if FIXTURES[name]:
            raise AssertionError(f"accepted invalid case {name}")


def probe(args, directory, row, *, peer=False):
    """/** 主机检查使用正式 C++ 加载编解码和逐卡能力校验，不创建 CUDA 上下文。 */"""
    name = row["case"]
    command = [str(args.build.resolve() / "weaveinfer_mtp_capability_check"), name]
    result = row["native"] = run_case(name, command, directory, 30, parse_json=False)
    output = (directory / f"{name}.stdout.log").read_text()
    row.update(trace=output, expected=EXPECTED[name])
    if result["status"] != "PASS" or output != f"MTP {name} {EXPECTED[name]}\n":
        raise AssertionError(f"unexpected capability {name}: {output!r}")


if __name__ == "__main__":
    raise SystemExit(run_suite("进程 MTP 加载与能力", FIXTURES, tuple(EXPECTED), (), fixture, None, probe=probe))

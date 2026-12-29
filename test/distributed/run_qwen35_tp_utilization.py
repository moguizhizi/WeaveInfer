#!/usr/bin/env python3
"""验证稠密模型多卡入口传递的显存比例和每张设备的字节上限。"""

from contextlib import redirect_stderr, redirect_stdout
import re
from types import SimpleNamespace

from run_process_tp import run_case
from run_qwen35_batch import run_suite
from run_qwen35_entry import RATIOS, run_entry, worker_budgets

ENTRIES = {"tp2_default": ("run", 2), "tp2_explicit": ("ratio_default", 2),
           "tp2_custom": ("ratio_custom", 2), "tp4_alias": ("ratio_alias", 4),
           "tp4_single": ("single_custom", 4)}
RECORDS = {
    "floor": "", "default": "", "full": "", "custom": "", "reverse": "",
    "same_total": "budget", "other_limit": "budget", "double_margin": "budget",
    "one_high": "budget", "one_low": "budget", "wrong_gpu": "record", "missing": "record",
    "double": "record", "duplicate_field": "field", "malformed": "field", "no_total": "field",
}
HOST = ("util_floor", "util_tiny", "util_under_one", "util_asymmetric")


def entry(args, directory, row):
    """/** 使用正式命令行、监听前服务或单次生成入口。仅合成模式替换模型与原生子进程。 */"""
    key, world = ENTRIES[row["case"]]
    ratio = RATIOS.get(key, (None, None, 0.90))[2]
    row.update(entry=key, world=world, ratio=ratio)
    with (directory / "stdout.log").open("w") as out, (directory / "stderr.log").open("w") as err:
        with redirect_stdout(out), redirect_stderr(err):
            try:
                report = row["report"] = run_entry(args, directory, key, world=world)
            except SystemExit as error:
                raise RuntimeError(f"{key} exited during TP{world} startup") from error
    if len(report["workers"]) != world or float(report["gpu_memory_utilization"]) != ratio:
        raise ValueError("incorrect memory utilization or group")
    return world, report


def fixture(directory, name, row):
    """/** 入口模式核对启动参数和应答，字节判读模式使用不同总显存的两张模拟卡。 */"""
    if name in ENTRIES:
        # 常驻模拟进程按模型目录名选择完整的多路复用和 KV 容量应答。
        if ENTRIES[name][0] != "single_custom":
            directory = directory / ("resident_" + name)
            directory.mkdir()
        entry(SimpleNamespace(fixtures_only=True), directory, row)
        return

    ratio = {"default": 0.9, "full": 1.0, "custom": 0.875}.get(name, 0.8749995231701176)
    totals = {2: 68720525312, 0: 257}
    numerator, denominator = (9, 10) if ratio == 0.9 else ratio.as_integer_ratio()
    limits = [size * numerator // denominator for size in totals.values()]
    if name == "floor" and limits[0] != 60130426879:
        raise ValueError("incorrect boundary fixture")
    lines = [f"WORKER_MEMORY gpu={gpu} total={total} engine={limit}"
             for (gpu, total), limit in zip(totals.items(), limits)]
    if name == "same_total":
        lines[1] = lines[1].replace("total=257", "total=68720525312")
    elif name in ("other_limit", "double_margin", "one_high", "one_low"):
        bad = {"other_limit": limits[1], "double_margin": limits[0] * 9 // 10,
               "one_high": limits[0] + 1, "one_low": limits[0] - 1}[name]
        lines[0] = re.sub("engine=[0-9]+", f"engine={bad}", lines[0])
    elif name == "wrong_gpu":
        lines[0] = lines[0].replace("gpu=2", "gpu=1")
    elif name == "missing":
        lines.pop()
    elif name == "double":
        lines[1] = lines[0]
    elif name == "duplicate_field":
        lines[0] += " gpu=2"
    elif name == "malformed":
        lines[1] += " after=-1"
    elif name == "no_total":
        lines[1] = lines[1].replace(" total=257", "")
    elif name == "reverse":
        lines.reverse()
    row.update(log=lines, ratio=ratio, totals=totals)
    try:
        row["observed"] = worker_budgets(lines, totals, ratio)
    except ValueError as error:
        if not RECORDS[name] or RECORDS[name] not in str(error):
            raise
        row["rejected"] = str(error)
    else:
        if RECORDS[name]:
            raise ValueError("accepted corrupted per-card budget")


def probe(args, directory, row, *, peer=False):
    """/** 仅调用现有检查器或由正式入口启动的协调进程。 */"""
    name = row["case"]
    if name in HOST:
        command = [str(args.build.resolve() / "weaveinfer_executor_check"), name]
        report = row["native"] = run_case(name, command, directory, 30)
        if report["status"] != "PASS" or report.get("backend") != "process/contract":
            raise ValueError(f"{name}: missing utilization check")
        return
    return entry(args, directory, row)


def device(directory, world, report, row):
    """/** 每个 Worker 的实际日志已经过入口核对，额外核对覆盖卡数与启动入口。 */"""
    if len(report["worker_memory"]) != world or not (report.get("health") or report.get("token_ids")):
        raise ValueError("missing per-card or generation evidence")


if __name__ == "__main__":
    raise SystemExit(run_suite("多卡显存比例与逐卡字节上限", (*ENTRIES, *RECORDS), HOST, tuple(ENTRIES),
                               fixture, device, probe=probe, device_backend="process/TP2-TP4"))

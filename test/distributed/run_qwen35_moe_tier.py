#!/usr/bin/env python3
"""单卡 Qwen3.5 MoE 分层前缀。模拟核对会话约定，设备模式逐项核对回载来源和生成结果。"""
import json
from pathlib import Path
import re
from unittest.mock import patch

from run_qwen35_batch import run_suite
from run_qwen35_moe_entry import config, prefix_entry, probe
from run_qwen35_prefix import request
from weaveinfer.hicache import available_host_bytes

DEVICE = ("tier_host", "tier_selective", "tier_disk", "tier_graph")
BAD = {"tier_missing_host": "invalid model features at rank",
       "tier_disk_missing_disk": "invalid model features at rank",
       "tier_write_back": "requires a write-through HiCache policy",
       "tier_disabled": "requires prefix caching",
       "tier_metrics": "does not support HiCache metrics"}
FIXTURES = (*DEVICE, "tier_graph_mtp", *BAD)


def flags(name, model):
    """/** 只通过服务入口传递层级、写入策略和组合选项，磁盘文件归属本用例。 */"""
    args = ["--enable-hierarchical-cache"]
    if "_disk" in name:
        args.extend(["--hicache-disk-dir", str(model.resolve()), "--hicache-disk-bytes", "1048576"])
    if "_graph" in name:
        args.append("--cuda-graph")
    if name.endswith("_mtp"):
        args.extend(["--mtp", "7"])
    if name in ("tier_selective", "tier_write_back"):
        args.extend(["--hicache-write-policy", "write_back" if name in BAD else "write_through_selective"])
    if name == "tier_disabled":
        args.extend(["--prefix-cache", "false"])
    if name == "tier_metrics":
        args.append("--enable-metrics")
    return args


def fixture(directory, name, row):
    """/** 复用正式参数解析、会话启动、逐卡能力核对及清空链路，仅原生计算进程使用替身。 */"""
    model = directory / ("resident_moe_prefix_" + name)
    model.mkdir()
    (model / "config.json").write_text(json.dumps(config(name)))
    binary = Path(__file__).with_name("qwen35_entry_fixture.py").resolve()
    with patch("weaveinfer.hicache.available_host_bytes", return_value=64 << 30):
        try:
            prefix_entry(directory, name, row, model, binary, binary, True, extra_flags=flags(name, model))
        except (ValueError, RuntimeError) as error:
            if name not in BAD or BAD[name] not in str(error):
                raise
            row["rejected"] = str(error)
            return
    if name in BAD:
        raise ValueError("invalid MoE HiCache request or capability accepted")


def audit(directory, model, build, row):
    """/** 先挤出首个前缀，再验证缺页和快照的实际来源，并对照显式清空后的同请求结果。 */"""
    name = row["case"]
    disk = name == "tier_disk"
    room = available_host_bytes() - (10 << 30)
    if room < (1 << 20):
        raise ValueError("insufficient HiCache host budget")
    args = flags(name, model)
    args.extend(["--hicache-host-memory-fraction", str((8192 if disk else 1 << 20) / room)])

    def pressure(instance, base):
        """/** 相同页第二个请求触发选择性写穿。其他页互不重复，超过两槽共 32 页的上限。 */"""
        if name == "tier_selective":
            row["second"] = instance.generate(request(base + [1]))
            if row["second"]["restored_tokens"] != 128:
                raise ValueError("missing second use for selective cache")
        row["pressure"] = []
        for i in range(36):
            data = instance.generate(request([i // 16, i % 16] + [5] * 126))
            row["pressure"].append(data)
            if data["restored_tokens"] or len(data["token_ids"]) != 1:
                raise ValueError("unexpected prefix pressure result")

    prefix_entry(directory, name, row, model, build / "weaveinfer_tp_generate", build / "weaveinfer_tp_worker",
                 False, extra_flags=args, pressure=pressure)
    log = next(directory.glob("logs/*/session/native.stderr.log")).read_text()
    pattern = r"^WEAVEINFER_MOE_RELOAD (\d+) (\d+) (\d+) (\d+)$"
    loads = row["reloads"] = [list(map(int, match)) for match in re.findall(pattern, log, re.M)]
    if loads != [[1, 1, int(disk), int(disk)]]:
        raise ValueError(f"unexpected MoE reload source or count: {loads}")


if __name__ == "__main__":
    raise SystemExit(run_suite("Qwen3.5 MoE 单卡分层前缀", FIXTURES, (), DEVICE, fixture, audit, probe=probe,
                               model_free=True, device_backend="Python / C++ 协调器及分层缓存 / CUDA C++ 单卡 MoE"))

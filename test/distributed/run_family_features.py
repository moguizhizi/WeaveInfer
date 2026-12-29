#!/usr/bin/env python3
"""Qwen3.5 稠密加载时逐卡核对模型类型、多请求释放能力及缺卡时的缓存配置。"""
from run_model_features import probe
from run_qwen35_batch import run_suite
from run_qwen35_prefix import fixture as entry

INVALID = {"caps_expert": "inconsistent Qwen3.5 expert capabilities at rank 1",
           "caps_release": "invalid model features at rank 1"}
HOST = ("caps_expert", "caps_host_shortage", "caps_disk_shortage")


def fixture(directory, name, row):
    """/** 非顺序设备下令最后一张卡误报能力，交集始终自洽，必须按逻辑 Rank 定位。 */"""
    entry(directory, name, row, devices=(1, 0), invalid=INVALID)
    if INVALID[name.removeprefix("resident_prefix_")] not in row.get("detected", ""):
        raise AssertionError("missing model capability diagnostic")


if __name__ == "__main__":
    raise SystemExit(run_suite("稠密模型逐卡能力与容量冲突", tuple("resident_prefix_" + n for n in INVALID),
                               HOST, (), fixture, None, probe=probe))

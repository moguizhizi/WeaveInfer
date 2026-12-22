#!/usr/bin/env python3
"""运行已构建的缓存目录、回载决策与优先级检查程序。"""

from functools import partial
import subprocess
import sys

from run_hicache_config import main


def store_cases(binary):
    """每个 case 启动独立原生进程，记录实际提交计数或传输结论。"""
    def run(name):
        result = subprocess.run([binary, name], text=True, capture_output=True, timeout=30)
        print(name, result.stdout, result.stderr, flush=True)
        if result.returncode or result.stdout.splitlines()[-1:] != ["PASS"]:
            raise AssertionError(f"{result.args}: {result.returncode} {result.stdout} {result.stderr}")

    for name in ("WS01", "WS02", "WF01", "WF02", "WF03", "DD01", "DD02", "OQ01", "SY01",
                 "EV01", "EV02", "EV03", "EX01", "EX03", "EX04", "EX08", "OB01", "RQ01",
                 "OQ02", "EX05", "EX06", "RQ_batch", "RD01", "RD02", "RD03", "RD05", "RD06",
                 "RD01_8192", "RD02_8192", "RD03_keep", "RD03_load", "RD04_pages",
                 "RD_group", "RD_failed", "RD_quiet"):
        yield name, partial(run, name)
    for number, variants in (("05", "ABCD"), ("06", "ABC"), ("07", "ABCDEF")):
        for variant in variants:
            name = f"OQ{number}{variant}"
            yield name, partial(run, name)


if __name__ == "__main__":
    sys.exit(main(store_cases, "HiCache 正式 C++ 目录和调度决策检查"))

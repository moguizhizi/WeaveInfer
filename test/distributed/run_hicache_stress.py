#!/usr/bin/env python3
"""在单个正式 GPU 页池中反复超过 L1 和 L2 容量，检查传输进展与回收。"""

import sys
from hicache_bench import run


def sustained():
    """每轮先让热点离开两页 GPU 池，再从 CPU 回载，后续冷数据挤出旧热点。"""
    for name, cpu, cycles in (("ST01", 6, 256), ("ST02", 32, 512), ("ST03", 12, 1024)):
        rows = [[8 * i + x] for i in range(cycles) for x in (1, 2, 3, 4, 1, 2, 5, 6)]
        for policy in ("lru", "arc"):
            yield name, policy, ["write_through", policy, 2, cpu, 2], rows


if __name__ == "__main__":
    sys.exit(run(sustained(), "HiCache 容量和反复传输压力检查"))

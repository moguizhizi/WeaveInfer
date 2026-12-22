#!/usr/bin/env python3
"""第十七批。Qwen3-1.7B 单层 K 或 V 页 256 KiB，固定 16 区段，双端同类布局。"""

import sys

from hicache_bench import page_transfers, run


if __name__ == "__main__":
    shapes = ((pages, 16, layout) for pages in (1,2,4,8,16,32) for layout in (0,1))
    sys.exit(run(page_transfers(shapes), "KV 第十七批 每段连续页数"))

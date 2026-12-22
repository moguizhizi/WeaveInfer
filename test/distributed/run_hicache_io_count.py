#!/usr/bin/env python3
"""第十八批。固定单页区段，补充不同批量和单端离散布局。"""

import sys

from hicache_bench import page_transfers, run


if __name__ == "__main__":
    shapes = [(1,1,0), (1,16,2), (1,16,3)]
    shapes.extend((1, count, layout) for count in (4,64,256) for layout in range(4))
    sys.exit(run(page_transfers(shapes), "KV 第十八批 每批区段数"))

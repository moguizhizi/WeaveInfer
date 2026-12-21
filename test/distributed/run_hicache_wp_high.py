#!/usr/bin/env python3
"""HiCache 高负载写入策略。只执行服务器已有产物。"""

import sys

from hicache_bench import run, writes


if __name__ == "__main__":
    sys.exit(run(writes("high"), "HiCache 高负载写入策略"))

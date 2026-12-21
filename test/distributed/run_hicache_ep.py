#!/usr/bin/env python3
"""HiCache CPU 淘汰策略。只执行服务器已有产物。"""

import sys

from hicache_bench import run, evictions


if __name__ == "__main__":
    sys.exit(run(evictions(), "HiCache CPU 淘汰策略"))

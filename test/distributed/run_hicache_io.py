#!/usr/bin/env python3
"""HiCache 双向 CUDA 传输。只执行服务器已有产物。"""

import sys

from hicache_bench import run, transfers


if __name__ == "__main__":
    sys.exit(run(transfers(), "HiCache 双向 CUDA 传输"))

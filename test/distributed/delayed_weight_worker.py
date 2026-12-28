#!/usr/bin/env python3
"""TP4 专项启动器，仅在专用目录中延迟 Rank 2，随后原位执行真实 Worker。"""

import os
from pathlib import Path
import re
import sys
import time


def wait_for_local_reads(log, deadline):
    """/**
     * 从本次协调器的独占日志等待其他三卡的预读凭据。若建组先于放行则立即失败。
     * @param log 本次会话重定向的标准错误文件。
     * @param deadline 早于协调器启动超时的单调时钟截止时间。
     */"""
    with log.open(errors="replace") as f:
        partial = ""
        seen = set()
        while time.monotonic() < deadline:
            lines = (partial + f.read()).split("\n")
            partial = lines.pop()
            for line in lines:
                if not line.startswith("[weight-startup]"):
                    continue
                event = re.fullmatch(r"\[weight-startup\] rank=([013]) event=prepared parts=[1-9]\d*", line)
                if not event or event[1] in seen:
                    raise RuntimeError(f"unexpected progress before rank 2: {line}")
                seen.add(event[1])
            if len(seen) == 3:
                if (log.parent / "ready.json").exists():
                    raise RuntimeError("service admitted work before rank 2")
                return
            time.sleep(0.05)
    raise TimeoutError(f"missing local reads on ranks {sorted(set('013') - seen)}")


if __name__ == "__main__":
    args = dict(zip(sys.argv[1::2], sys.argv[2::2]))
    target = Path(__file__).with_name("native-worker").resolve(strict=True)
    if args["--world-size"] != "4" or args["--control-only"] != "0":
        raise RuntimeError("requires dedicated TP4 session")
    if args["--rank"] == "2":
        log = Path(os.readlink("/proc/self/fd/2"))
        if log.name != "native.stderr.log" or not log.is_file():
            raise RuntimeError("requires private native session log")
        wait_for_local_reads(log, time.monotonic() + 40)
        os.write(2, b"[weight-gate] release rank=2\n")
        if Path(__file__).name == "fail-bind-worker":
            # 只影响本次测试的新进程，执行原生 Worker 的正常设备绑定失败路径。
            os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    os.execv(target, [str(target), *sys.argv[1:]])

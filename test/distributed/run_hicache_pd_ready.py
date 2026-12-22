#!/usr/bin/env python3
"""第二十二批。服务器构建正式 PD 模块，核对实际加载路径、ABI 及四卡双向可达性。"""

import argparse
import os
from pathlib import Path
import shlex
import subprocess
import sys
import traceback

from run_process_tp import capture, save_report
from weaveinfer.pd import _core


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("output", "build"):
        parser.add_argument("--"+field, type=Path, required=True)
    args = parser.parse_args()
    out, build = args.output.resolve(), args.build.resolve()
    if not out.is_dir() or (out/"summary.json").exists():
        sys.exit("需要独立输出目录")
    cmd = ["cmake","--build",str(build),"-j4","--target","weaveinfer_pd_core"]
    rows = [dict(case=k, status="SKIP", backend="PD CUDA IPC") for k in ("build", "load", "topology")]
    meta = dict(report_title="KV 第二十二批 PD 环境", expected_case_count=len(rows),
                command=shlex.join([sys.executable,*sys.argv]), git=capture(["git","rev-parse","HEAD"]),
                gpu=capture(["nvidia-smi","--query-gpu=name,uuid,driver_version","--format=csv,noheader"]),
                cuda=capture([os.environ["CUDA_HOME"]+"/bin/nvcc","--version"]), architecture="sm_70",
                warmup=0, iterations=1, repeats=1, build_commands=[shlex.join(cmd)],
                report_description="核对模块编译、加载与 CUDA P2P 拓扑。传输和生成另测。")
    save_report(out, rows, meta)
    for i,row in enumerate(rows):
        try:
            if i == 0:
                env = os.environ.copy()
                env.pop("LD_PRELOAD",None)
                subprocess.run(cmd, env=env, check=True, timeout=720)
            elif i == 1:
                os.environ["WEAVEINFER_PD_CORE_LIBRARY"] = str(build/"_pd_core.so")
                native = _core.load()
                row.update(path=native.__file__, version=native.abi_version)
                if native.abi_version != 1 or not (build/"_pd_core.so").samefile(native.__file__):
                    raise ValueError("模块版本或路径错误")
            else:
                backend = native.CudaIPC()
                try:
                    topo = row["topology"] = backend.topology()
                    devices = topo["devices"]
                    if len(set(devices)) != 4 or len(devices) != 4 or any(
                            [a,b] not in topo["access"] for a in devices for b in devices if a!=b):
                        raise ValueError("四卡拓扑不完整")
                finally:
                    backend.close()
            row.update(status="PASS")
        except Exception:
            traceback.print_exc()
            row.update(status="FAIL",reason=traceback.format_exc())
        print(row["case"],row["status"], flush=True)
        save_report(out, rows, meta)
        if row["status"] != "PASS":
            break
    return int(save_report(out, rows, meta) != "PASS")


if __name__ == "__main__":
    sys.exit(main())

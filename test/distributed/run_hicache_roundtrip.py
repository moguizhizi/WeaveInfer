#!/usr/bin/env python3
"""在真实 GPU 页池上交叉验证三种写入策略与三种搬运方式。"""

import argparse
import json
from pathlib import Path
import shlex
import subprocess
import sys
import traceback

from run_process_tp import capture, save_report


def main():
    """先确认发生物理页覆盖和实际回载，再检查所有层的 K/V 字节与资源回收。"""
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", required=True, type=Path)
    parser.add_argument("--architecture", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if (out / "summary.json").exists():
        parser.error("fresh output required")

    cases = [(policy, backend) for policy in ("write_through", "write_through_selective", "write_back")
             for backend in ("direct", "kernel", "auto")]
    meta = dict(report_title="HiCache GPU 物理页覆盖与回载", git=capture(["git", "rev-parse", "HEAD"]),
                gpu="unknown", cuda="unknown", architecture=args.architecture, expected_case_count=len(cases),
                command=shlex.join(sys.argv), warmup=0, iterations=1, repeats=1)
    rows = []
    for policy, backend in cases:
        name = f"IO_roundtrip_{policy}_{backend}"
        cmd = [str(args.binary.resolve()), "roundtrip", policy, backend]
        row = dict(case=name, backend=backend, status="FAIL", command=shlex.join(cmd),
                   shape=[2, 2, 128, 1, 128], dtype="FP16")
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
            (out / f"{name}.stdout").write_text(proc.stdout)
            (out / f"{name}.stderr").write_text(proc.stderr)
            row["exit_code"] = proc.returncode
            if proc.stdout.strip():
                evidence = json.loads(proc.stdout.splitlines()[-1])
                meta.update(gpu=evidence["gpu"], cuda=evidence["cuda"])
                for key in ("max_abs_error", "mean_abs_error", "failed_elements", "verified_bytes"):
                    row[key] = evidence[key]
            proc.check_returncode()
            if row["verified_bytes"] != 2 * 2 * 128 * 128 * 2 or row["failed_elements"]:
                raise ValueError("missing or corrupted payload")
            row["status"] = "PASS"
        except Exception:
            row["reason"] = traceback.format_exc()
            print(name, row["reason"], file=sys.stderr)
        rows.append(row)
        save_report(out, rows, {**meta, "execution_complete": False})
    return int(save_report(out, rows, meta) != "PASS")


if __name__ == "__main__":
    sys.exit(main())

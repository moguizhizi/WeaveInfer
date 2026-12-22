#!/usr/bin/env python3
"""在真实 GPU 页池上验证写入、搬运及动态决策后的实际恢复边界。"""

import argparse
from pathlib import Path
import shlex
import subprocess
import sys
import traceback

from run_process_tp import capture, parse_report, save_report


def main():
    """先确认发生物理页覆盖和实际回载，再检查所有层的 K/V 字节与资源回收。"""
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", required=True, type=Path)
    parser.add_argument("--architecture", required=True)
    parser.add_argument("--decisions", action="store_true", help="只运行动态回载的三个物理页用例")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if (out / "summary.json").exists():
        parser.error("fresh output required")

    if args.decisions:
        cases = [(mode, "direct") for mode in ("full", "partial", "recompute")]
        title = "HiCache GPU 动态回载边界（构造计算成本）"
    else:
        cases = [(policy, backend) for policy in ("write_through", "write_through_selective", "write_back")
                 for backend in ("direct", "kernel", "auto")]
        title = "HiCache GPU 物理页覆盖与回载"
    meta = dict(report_title=title, git=capture(["git", "rev-parse", "HEAD"]),
                gpu="unknown", cuda="unknown", architecture=args.architecture, expected_case_count=len(cases),
                command=shlex.join(sys.argv), warmup=0, iterations=1, repeats=1,
                calibration_transfers=5 if args.decisions else 0)
    rows = []
    for policy, backend in cases:
        name = f"RD_gpu_{policy}" if args.decisions else f"IO_roundtrip_{policy}_{backend}"
        mode = ["decision", policy] if args.decisions else ["roundtrip", policy, backend]
        cmd = [str(args.binary.resolve()), *mode]
        pages = 4 if args.decisions else 1
        row = dict(case=name, backend=backend, status="FAIL", command=shlex.join(cmd),
                   shape=[2, 2, pages, 128, 1, 128] if args.decisions else [2, 2, 128, 1, 128], dtype="FP16")
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
            (out / f"{name}.stdout").write_text(proc.stdout)
            (out / f"{name}.stderr").write_text(proc.stderr)
            row["exit_code"] = proc.returncode
            if proc.stdout.strip():
                evidence = parse_report(proc.stdout)
                meta.update(gpu=evidence["gpu"], cuda=evidence["cuda"])
                keys = ("max_abs_error", "mean_abs_error", "failed_elements", "verified_bytes")
                if args.decisions:
                    keys += ("decision", "matched_tokens", "reused_tokens", "restored_tokens",
                             "reload_bytes", "concurrent_tokens", "calibrated_choices", "fallback_choices")
                for key in keys:
                    row[key] = evidence[key]
            proc.check_returncode()
            if row["verified_bytes"] != pages * 2 * 2 * 128 * 128 * 2 or row["failed_elements"]:
                raise ValueError("missing or corrupted payload")
            if args.decisions:
                reused = {"full": 384, "partial": 256, "recompute": 0}[policy]
                if (row["decision"] != policy or row["matched_tokens"] != 384 or
                        row["calibrated_choices"] != 1 or row["fallback_choices"] != 0 or
                        row["concurrent_tokens"] != (1152 if policy == "partial" else 0) or
                        row["reused_tokens"] != reused or row["restored_tokens"] != 128 + reused or
                        row["reload_bytes"] != reused * 1024):
                    raise ValueError(f"unexpected decision evidence: {evidence}")
                print(name, "GPU 128 CPU匹配 384 CPU复用", reused, "恢复至", 128 + reused, "PASS", flush=True)
            row["status"] = "PASS"
        except Exception:
            row["reason"] = traceback.format_exc()
            print(name, row["reason"], file=sys.stderr)
        rows.append(row)
        save_report(out, rows, {**meta, "execution_complete": False})
    return int(save_report(out, rows, meta) != "PASS")


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""运行已有的FT页管理器检查程序并输出四种报告；不触发编译。"""
import argparse
from datetime import datetime, timezone
import math
from pathlib import Path
import shlex
import subprocess
import sys
import uuid

from run_process_tp import capture, parse_report, save_report


def check_mirror_results(rows):
    """/** 核对原生分页的路径、完整输出和四种拒绝记录，数值告警保留在报告中。 */"""
    names = {f"ft_paged_mirror_{kind}" for kind in ("current", "device", "queries", "sizes", "pages", "tail")}
    records = [row for row in rows if row["case"].startswith("ft_paged_mirror_")]
    if len(records) != len(names) or {row["case"] for row in records} != names:
        raise ValueError("incomplete paged mirror coverage")
    for row in records:
        positive = row["case"] in {"ft_paged_mirror_current", "ft_paged_mirror_device"}
        count = 64 if positive else 0
        if (row["backend"] != "FT/public/strict-native_paged" or row["compared_elements"] != count or
                len(row["values"]) != count or any(not math.isfinite(value) for value in row["values"]) or
                row["numeric_status"] not in (
                    {"PASS", "WARNING"} if positive else {"SKIP"})):
            raise ValueError(f"invalid paged mirror evidence: {row['case']}")


def check_graph_results(rows, flash):
    """/** 按三次回放的物理页序复算因果均值，拒绝重复、缺失或路径错误的记录。 */"""
    backends = ["native_paged"] + (["flashinfer_paged"] if flash else [])
    results = [r for r in rows if r["case"].startswith("ft_verification_graph_")]
    if len(results) != len(backends):
        raise ValueError("unexpected verification graph records")
    for backend in backends:
        row = next(r for r in results if r["case"] == "ft_verification_graph_" + backend)
        values = row["values"]
        if (row["backend"] != "FT/public/strict-" + backend or len(values) != 1536 or
                row["compared_elements"] != len(values) or row["status"] != "PASS" or
                row["atol"] != 0.008 or row["rtol"] != 0.008):
            raise ValueError(f"incomplete verification graph evidence: {backend}")
        errors = []
        failures = 0
        for index, value in enumerate(values):
            run, token = divmod(index // 128, 4)
            history = ([0] * 128 + [32] * 128, [32] * 128, [32] * 128 + [0] * 8)[run]
            prefix = history[:len(history) - 3 + token]
            expected = sum(prefix) / len(prefix)
            if not math.isfinite(value):
                raise ValueError("nonfinite verification graph output")
            errors.append(abs(value - expected))
            failures += errors[-1] > 0.008 + 0.008 * expected
        if (row["numeric_status"] != ("WARNING" if failures else "PASS") or
                row["failed_elements"] != failures or not math.isclose(row["max_abs_error"], max(errors)) or
                not math.isclose(row["mean_abs_error"], sum(errors) / len(errors))):
            raise ValueError(f"inconsistent verification graph errors: {backend}")


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--cuda', action='store_true', help='同时运行原FT公开分页追加和Attention数值回归')
    parser.add_argument('--flashinfer', action='store_true', help='在支持的 GPU 上额外核对 FlashInfer 验证图')
    parser.add_argument('--check', type=Path, required=True)
    parser.add_argument('--build-cache', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=Path(__file__).resolve().parent / 'results')
    args = parser.parse_args()
    if args.flashinfer and not args.cuda:
        parser.error("--flashinfer requires --cuda")
    output = args.output.resolve() / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '_ft_pages_' + uuid.uuid4().hex[:8])
    output.mkdir(parents=True)
    command = [str(args.check.resolve())] + (['--cuda'] if args.cuda else [])
    if args.flashinfer:
        command.append('--flashinfer')
    metadata = dict(command=shlex.join([sys.executable, *sys.argv]), native_command=shlex.join(command),
                    git=capture(['git', 'rev-parse', 'HEAD']), seed=0, warmup=0, iterations=1, repeats=1,
                    gpu=capture(['nvidia-smi', '--query-gpu=name,driver_version', '--format=csv,noheader']),
                    cuda=capture(['nvcc', '--version']), build_cache=None, compile_architecture=None,
                    expected_case_count=17 + int(args.flashinfer) if args.cuda else 8, report_title='FT shared paged cache manager correctness')
    rows = []
    try:
        cache = args.build_cache.read_text()
        metadata['build_cache'] = cache
        metadata['compile_architecture'] = [line for line in cache.splitlines() if line.startswith(('CUDA_ARCH:', 'CMAKE_CUDA_ARCHITECTURES:'))]
        result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=120)
        (output/'native.stdout.log').write_text(result.stdout)
        (output/'native.stderr.log').write_text(result.stderr)
        native = parse_report(result.stdout)
        rows = native['results']
        if result.returncode or native['status'] != 'PASS':
            raise RuntimeError(f'native page checks failed: exit={result.returncode}')
        if args.cuda:
            check_mirror_results(rows)
            check_graph_results(rows, args.flashinfer)
    except Exception as error:
        rows.append(dict(case='native_execution', backend='FT/PagedCacheManager', status='FAIL', reason=str(error)))
    save_report(output, rows, metadata)
    passed = len(rows) == metadata['expected_case_count'] and all(row['status'] == 'PASS' for row in rows)
    print(('PASS' if passed else 'FAIL') + ': ' + str(output))
    return 0 if passed else 1


if __name__ == '__main__':
    raise SystemExit(main())

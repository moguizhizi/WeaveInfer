#!/usr/bin/env python3
"""验证正式 CLI 和启动快照。传入已构建的检查程序时另验 C++ 预算与内存池，脚本不编译。"""

import argparse
from contextlib import redirect_stderr
from functools import partial
import io
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import traceback
from unittest import mock
from types import SimpleNamespace

from run_process_tp import ROOT, capture, save_report
from weaveinfer import cli, hicache, parallel_config, process_tp, util


GIB = 1 << 30
DEFAULTS = dict(enable_hierarchical_cache=False, enable_metrics=False, hicache_host_memory_fraction=0.8,
                hicache_host_memory_mode="cache", hicache_mem_layout="layer_first", hicache_write_scope="prompt",
                hicache_write_policy="write_through", hicache_eviction_policy="lru", hicache_io_backend="auto")


def check_equal(actual, expected):
    """输出期望与实际值，避免依赖可被优化关闭的断言。"""
    if actual != expected:
        raise AssertionError(f"expected {expected!r}, got {actual!r}")


def reject(action, reason):
    """仅接受指定原因的拒绝，未知选项或导入错误不会误判为通过。"""
    log = io.StringIO()
    try:
        with redirect_stderr(log):
            action()
    except (ValueError, SystemExit) as error:
        if reason not in str(error) + log.getvalue():
            raise AssertionError(f"unexpected error {error}: {log.getvalue()}") from error
        return
    raise AssertionError(f"expected rejection: {reason}")


def memory_case(version, limits, expected):
    """构造层级 cgroup 文件快照，不依赖执行机的剩余容量。"""
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        (root / "proc/self").mkdir(parents=True)
        (root / "proc/meminfo").write_text(f"MemTotal: 200 kB\nMemAvailable: {100 * GIB // 1024} kB\n")
        v2 = version == 2
        (root / "proc/self/cgroup").write_text("0::/a/b\n" if v2 else "3:cpu,memory:/a/b\n")
        mount = root / ("sys/fs/cgroup" if v2 else "sys/fs/cgroup/memory")
        (mount / "a/b").mkdir(parents=True)
        for path, (limit, used) in zip((mount, mount / "a", mount / "a/b"), limits):
            (path / ("memory.max" if v2 else "memory.limit_in_bytes")).write_text(
                "max" if limit is None else str(limit * GIB))
            if used is not None:
                (path / ("memory.current" if v2 else "memory.usage_in_bytes")).write_text(str(used * GIB))
        if expected is None:
            try:
                hicache.available_host_bytes(root)
            except FileNotFoundError:
                return
            raise AssertionError("missing memory usage ignored")
        check_equal(hicache.available_host_bytes(root), expected * GIB)


def dp_case(enabled):
    """走正式模型工厂和 DP 副本创建，仅替换 GPU 枚举、分词器和会话进程。"""
    inventory = dict(driver_cuda_version=12060, devices=[
        dict(logical_id=i, uuid=str(i), name="fixture") for i in range(4)])
    environments = []

    def session(binary, worker, path, devices, output, **kwargs):
        environments.append(kwargs["environment"])
        ready = dict(cancellation="request_id_datagram", token_events=True,
                     workers=[dict(pid=100 + int(i)) for i in devices.split(",")])
        return mock.Mock(devices=devices, ready=ready, state="closed")

    environment = {"CUDA_VISIBLE_DEVICES": "0,1,2,3", hicache.WORKER_CONFIG: "stale",
                   "WEAVEINFER_PREFIX_CACHE": "0"}
    with tempfile.TemporaryDirectory() as directory, mock.patch.dict(os.environ, environment), \
            mock.patch.dict(sys.modules, {"transformers": mock.Mock()}), \
            mock.patch.object(parallel_config, "cuda_inventory", return_value=inventory), \
            mock.patch.object(process_tp, "native_binary", return_value="stub"), \
            mock.patch.object(process_tp, "Qwen3ProcessSession", side_effect=session), \
            mock.patch.object(hicache, "available_host_bytes", return_value=100 * GIB) as sample:
        (Path(directory) / "config.json").write_text('{"model_type": "qwen3"}')
        flags = ["--enable-hicache", "--hicache-write-scope", "all"] if enabled else []
        args = cli.args_parser().parse_args(["serve", directory, "--tp-backend", "process", "--dp", "2",
                                            "--tp", "2", "--dp-routing", "round_robin", "--tp-output", directory,
                                            *flags])
        with util.make_normal_llm_model(args) as model:
            check_equal(model.devices, ["0,1", "2,3"])
            check_equal(len(environments), 2)
            check_equal(sample.call_count, int(enabled))
            check_equal(os.environ[hicache.WORKER_CONFIG], "stale")
            for env in environments:
                if enabled:
                    cfg = json.loads(env[hicache.WORKER_CONFIG])
                    check_equal((cfg["local_processes"], cfg["available_bytes"], cfg["hicache_write_scope"]),
                                (4, str(100 * GIB), "all"))
                else:
                    check_equal(hicache.WORKER_CONFIG in env, False)


def rank_metrics(independent):
    """构造两份不同 Rank 文件，通过正式模型聚合入口复核物理量和逻辑量的统计范围。"""
    with tempfile.TemporaryDirectory() as root:
        folder = Path(root) / "session"
        folder.mkdir()
        for rank in (0, 1):
            (folder / f"hicache-{rank}.txt").write_text(
                "reload_bytes 40\nreused_tokens 8\ndecisions_full 1\nreload_samples 1\ncancelled_reloads 1\n"
                f"calibrated_choices {1-rank}\nfallback_choices {rank}\n")
        obj = SimpleNamespace(output=Path(root), session=SimpleNamespace(_transport=True) if independent else object())
        count = 2 if independent else 1
        expected = dict(reload_bytes=80, reused_tokens=count * 8, decisions_full=count, reload_samples=2,
                        calibrated_choices=1, fallback_choices=int(independent), cancelled_reloads=count)
        check_equal(process_tp.ProcessTPModel.hierarchical_cache_stats(obj), expected)
        if not independent:
            from run_hicache_e2e import counters
            check_equal(counters(folder), expected)


def python_cases():
    """按独立输入生成稳定场景名，覆盖正式入口和跨 Rank 的统计边界。"""
    parser = cli.args_parser()

    def parse(*flags):
        return parser.parse_args(["serve", "fixture", *flags])

    yield "CF_disabled_prefix", lambda: reject(
        lambda: hicache.configuration(parse("--enable-hicache", "--prefix-cache", "false")), "requires prefix")
    yield "OB_ratios", lambda: check_equal(
        hicache.metrics_text({"lookup_tokens": 4, "matched_tokens": 3}),
        "weaveinfer_hicache_hit_ratio 0.75\nweaveinfer_hicache_lookup_tokens 4\nweaveinfer_hicache_matched_tokens 3\n")
    yield "OB_empty", lambda: check_equal(hicache.metrics_text({}), "")

    yield "OB_tp", partial(rank_metrics, False)
    yield "OB_attention_dp", partial(rank_metrics, True)
    yield "OB_unused_zero", lambda: check_equal("ratio" in hicache.metrics_text({"evicted_bytes": 0}), False)
    yield "OB_throughput", lambda: check_equal("weaveinfer_hicache_output_tokens_per_second 2.5\n" in
        hicache.metrics_text(dict(ttft_count=1, itl_count=4, uptime_seconds=2)), True)
    yield "OB_capacity", lambda: check_equal("weaveinfer_hicache_capacity_utilization 0.25\n" in
        hicache.metrics_text(dict(used_bytes=4, capacity_bytes=16)), True)

    def check_args(flags, expected):
        args = parse(*flags)
        check_equal(hicache.configuration(args), dict(DEFAULTS, **expected))
        with mock.patch.object(hicache, "available_host_bytes", return_value=100 * GIB) as sample:
            startup = hicache.startup_config(args, 4)
        enabled = expected.get("enable_hierarchical_cache", False)
        check_equal(sample.call_count, int(enabled))
        if enabled:
            check_equal(startup["available_bytes"], str(100 * GIB))
            check_equal(startup["local_processes"], 4)
        elif not expected.get("enable_metrics") and "prefix_cache_snapshot_interval_tokens" not in expected:
            check_equal(startup, None)
        elif "available_bytes" in startup:
            raise AssertionError("disabled handler sampled host memory")
        parent = {hicache.WORKER_CONFIG: "stale", "other": "keep"}
        worker = hicache.worker_environment(parent, startup)
        check_equal(parent[hicache.WORKER_CONFIG], "stale")
        check_equal(worker["other"], "keep")
        check_equal(json.loads(worker.get(hicache.WORKER_CONFIG, "null")), startup)

    for name, flags, expected in (
        ("CF_default", [], {}),
        ("CF_enable", ["--enable-hierarchical-cache"], dict(enable_hierarchical_cache=True)),
        ("CF_alias", ["--enable-hicache"], dict(enable_hierarchical_cache=True)),
        ("OB_only", ["--enable-metrics"], dict(enable_metrics=True)),
        ("OB_both", ["--enable-metrics", "--enable-hicache"], dict(enable_hierarchical_cache=True, enable_metrics=True)),
        ("CF_suboptions", ["--hicache-write-scope", "all", "--hicache-write-policy", "write_back",
                           "--hicache-io-backend", "direct"], dict(hicache_write_scope="all",
                           hicache_write_policy="write_back", hicache_io_backend="direct")),
        ("CF_choices", ["--enable-hicache", "--hicache-write-policy", "write_through_selective",
                        "--hicache-io-backend", "kernel", "--hicache-eviction-policy", "arc",
                        "--hicache-host-memory-fraction", "1"], dict(enable_hierarchical_cache=True,
                        hicache_write_policy="write_through_selective", hicache_io_backend="kernel",
                        hicache_eviction_policy="arc", hicache_host_memory_fraction=1.0)),
        ("CF_snapshot", ["--prefix-cache-snapshot-interval-tokens", "256"],
         dict(prefix_cache_snapshot_interval_tokens=256)),
    ):
        yield name, partial(check_args, flags, expected)

    for key, value in (("host-memory-mode", "buffer_only"), ("mem-layout", "page_first"),
                       ("write-scope", "decode"), ("write-policy", "through"), ("io-backend", "copy"),
                       ("eviction-policy", "fifo")):
        yield f"CF_reject_{key}", partial(reject, partial(parse, "--hicache-" + key, value), "invalid choice")
    for value in ("0", "-0.1", "1.01", "nan", "inf"):
        yield "CF_fraction_" + value, partial(reject, partial(parse, "--hicache-host-memory-fraction", value),
                                              "finite fraction")
    for value in ("0", "-2", "2147483648"):
        yield "CF_tokens_" + value, partial(reject, partial(parse, "--prefix-cache-snapshot-interval-tokens", value),
                                            "positive int32")
    yield "CF_mutex", lambda: reject(lambda: parse("--prefix_cache_snapshot_interval_pages", "2",
                                                   "--prefix-cache-snapshot-interval-tokens", "256"), "not allowed")

    def model_options(values):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "options.json"
            path.write_text(json.dumps(values))
            args = parser.parse_args(["serve", str(path)])
            util.load_model_args(args)
            return hicache.configuration(args)

    yield "CF_json_alias", lambda: check_equal(model_options({"enable-hicache": True, "hicache-write-scope": "all"}),
                                              dict(DEFAULTS, enable_hierarchical_cache=True, hicache_write_scope="all"))
    yield "CF_json_conflict", lambda: reject(lambda: model_options({"enable-hicache": True,
                                                                  "enable-hierarchical-cache": False}), "both")
    yield "CF_json_type", lambda: reject(lambda: model_options({"enable_metrics": "false"}), "boolean")
    yield "CF_json_fraction", lambda: reject(lambda: model_options({"hicache_host_memory_fraction": True}), "fraction")
    yield "CF_json_mutex", lambda: reject(lambda: model_options({"prefix-cache-snapshot-interval-pages": 1,
                                                               "prefix-cache-snapshot-interval-tokens": 64}), "exclusive")

    def preview():
        args = parse("--tp-backend", "process", "--tp", "2", "--parallel-plan", "--enable-hicache")
        inventory = dict(driver_cuda_version=12060, devices=[
            dict(logical_id=i, uuid=str(i), name="fixture") for i in range(2)])
        with mock.patch.object(parallel_config, "cuda_inventory", return_value=inventory), \
                mock.patch.object(hicache, "available_host_bytes", side_effect=AssertionError("unexpected probe")), \
                mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "0,1"}):
            plan = parallel_config.prepare_parallel_entry(args, allow_preview=True)
        check_equal(plan["hicache"], dict(DEFAULTS, enable_hierarchical_cache=True))

    yield "CF_parallel_preview", preview

    def process():
        args = parse("--tp-backend", "process", "--tp", "2", "--enable-hicache", "--hicache-write-policy", "write_back")
        with mock.patch.dict(os.environ, {"WEAVEINFER_PREFIX_CACHE": "0"}):
            process_tp.validate_options(args)

    yield "CF_process", process
    yield "MM_DP_shared_sample", partial(dp_case, True)
    yield "MM_DP_disabled", partial(dp_case, False)
    yield "MM_host", lambda: memory_case(2, [(None, None)] * 3, 100)
    yield "MM_v2_parent", lambda: memory_case(2, [(None, None), (65, 15), (90, 20)], 50)
    yield "MM_v1_leaf", lambda: memory_case(1, [(200, 5), (100, 30), (25, 15)], 10)
    yield "MM_v2_exhausted", lambda: memory_case(2, [(None, None), (12, 13), (50, 1)], 0)
    yield "MM_missing_usage", lambda: memory_case(2, [(None, None), (10, None), (None, None)], None)


def native_cases(binary):
    """仅调用已有检查程序，不负责构建。每个场景独立执行并检查输出。"""
    def run(*args):
        result = subprocess.run([binary, *args], text=True, capture_output=True, timeout=20)
        if result.returncode:
            raise AssertionError(f"{result.args}: {result.returncode} {result.stderr}")
        return result.stdout.strip()

    def verify(available, fraction, processes, total, local):
        config = dict(DEFAULTS, enable_hierarchical_cache=True, available_bytes=str(available * GIB),
                      local_processes=processes, hicache_host_memory_fraction=fraction)
        check_equal(run("config", json.dumps(config), "2"),
                    f"1 0 {total} {local} 0 cache layer_first prompt write_through lru auto")

    yield "MM_native_disabled", lambda: check_equal(run("config", json.dumps(DEFAULTS), "1"),
                                                    "0 0 0 0 0 cache layer_first prompt write_through lru auto")
    for available, fraction, processes, total in ((100, 0.8, 4, 72), (50, 0.8, 4, 32), (10, 0.8, 4, 0),
                                                  (9, 1, 2, 0), (100, 0.5, 4, 45), (100, 1, 8, 90)):
        yield f"MM_native_{available}_{fraction}_{processes}", partial(verify,
            available, fraction, processes, total * GIB, total * GIB // processes)
    for name in ("MM_layout", "MM_shared", "MM_overflow", "MM_lifetime", "EX08_rollback", "SS_chunks"):
        yield name, partial(run, name)


def main(suite=None, title="HiCache 启动配置与内存检查"):
    """按用例持续写报告，失败时保留已执行结果并返回非零状态。"""
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--native-check", type=Path, help="只运行已构建的 C++ 检查程序")
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if (output / "summary.json").exists():
        parser.error("use a new output directory")
    backend = "C++ CPU" if args.native_check else "Python CLI / startup"
    if suite and not args.native_check:
        parser.error("this suite requires --native-check")
    cases = list((suite or native_cases)(args.native_check.resolve()) if args.native_check else python_cases())
    if not 1 <= len(cases) <= 50 or len({name for name, _ in cases}) != len(cases):
        raise RuntimeError("invalid case count or duplicate case")
    rows = []
    metadata = dict(report_title=title, git=capture(["git", "rev-parse", "HEAD"]),
                    gpu="N/A", cuda="N/A", architecture="CPU", command=shlex.join([sys.executable, *sys.argv]),
                    expected_case_count=len(cases), git_status=capture(["git", "status", "--short"]),
                    warmup=0, iterations=1, repeats=1, backend=backend)
    for name, action in cases:
        row = dict(case=name, status="PASS", reason="", backend=backend)
        try:
            action()
        except Exception:
            row.update(status="FAIL", reason=traceback.format_exc())
            print(name, row["reason"], file=sys.stderr)
        rows.append(row)
        save_report(output, rows, {**metadata, "execution_complete": False})
    status = save_report(output, rows, metadata)
    print(backend, status, len(rows))
    return int(status != "PASS")


if __name__ == "__main__":
    sys.exit(main())

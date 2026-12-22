#!/usr/bin/env python3
"""第二批配置、页搬运、重新准入与 ARC 边界。仅在服务器复用同版本 CMake 对象，输出放在独立目录。"""

import argparse
from collections import Counter
from contextlib import redirect_stderr
import hashlib
import io
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import traceback

from run_hicache_dp import make_normal_parser, require
from run_process_tp import ROOT, capture, parse_report, save_report
from weaveinfer import hicache

DEFAULT = dict(mode="cache", layout="layer_first", backend="auto", policy="lru", scope="prompt")
FLAGS = dict(mode="host-memory-mode", layout="mem-layout", backend="io-backend",
             policy="eviction-policy", scope="write-scope")
GROUPS = {
    "io": "kernel_contiguous kernel_tile65 kernel_refuse_host auto7 auto_limit auto_large auto_unaligned",
    "pages": "preempt_gpu evict_while_deferred reclaim_writeback cancel_with_prefix failure_suffix "
             "prefetch_ready prefetch_pending delay_v3 last_reader",
    "arc": "arc_upper arc_lower arc_fraction arc_reverse arc_shared arc_end arc_reset arc_pending arc_failure",
}


def plans():
    """/** 构造与 CLI 默认值独立的预期配置，显式参数、非法参数与关闭开关分别计数。 */"""
    for backend in ("auto", "direct", "kernel"):
        for explicit in (False, True):
            cfg = dict(DEFAULT, backend=backend) if explicit else ({} if backend == "auto" else {"backend": backend})
            yield "config", backend + ("_explicit" if explicit else "_defaults"), (True, cfg, None)
    yield "config", "arc_selected", (True, {"policy": "arc"}, None)
    for field, value in dict(DEFAULT, backend="direct", scope="all", policy="arc").items():
        yield "config", field + "_alone", (False, {field: value}, None)
    for field, value in (("layout","page_first"), ("layout","page_first_direct"), ("layout","other"),
                         ("mode","buffer_only"), ("mode","invalid"), ("backend","dma"), ("policy","fifo")):
        yield "config", f"reject_{field}_{value}", (True, {field: value}, field)
    yield "config", "program_buffer_only", (True, {"mode":"buffer_only"}, "program")
    for field, value in (("mode","buffer_only"), ("mode","invalid"), ("layout","page_first"),
                         ("layout","page_first_direct"), ("layout","other")):
        yield "config", f"native_{field}_{value}", (True, {field:value}, "native")
    for group, names in GROUPS.items():
        for name in names.split():
            yield group, name, None


def config_case(args, row, spec):
    enabled, config, invalid = spec
    opts = [str(args.model), "--tp-backend", "process", "--tp", "2", "--enable-metrics"]
    if enabled:
        opts.append("--enable-hicache")
    for field, value in config.items():
        opts += ["--hicache-"+FLAGS[field], value]
    row["options"] = opts
    parser = make_normal_parser("KV 边界")
    if invalid in ("native", "program"):
        parsed = parser.parse_args(opts[:-2])
        field, value = next(iter(config.items()))
        key = "hicache_" + FLAGS[field].replace("-", "_")
        if invalid == "native":
            snapshot = hicache.startup_config(parsed, local_processes=2)
            snapshot[key] = value
            row.update(options=opts[:-2], startup=snapshot, rejected_key=key, expected_choice=DEFAULT[field],
                       backend="C++ 配置拒绝")
            return
        row.update(options=opts[:-2], override={key: value})
        setattr(parsed, key, value)
        try:
            hicache.configuration(parsed)
        except ValueError as exc:
            row["observed_error"] = str(exc)
            require(all(k in str(exc) for k in ("--hicache-host-memory-mode", value, "cache", "L3")),
                    "程序化入口未提示 L3 依赖")
            return
        raise ValueError("程序化入口未拒绝非法模式")
    if invalid:
        err = io.StringIO()
        try:
            with redirect_stderr(err):
                parser.parse_args(opts)
        except SystemExit as exc:
            line = row["observed_error"] = err.getvalue().strip().splitlines()[-1]
            require(exc.code == 2 and "--hicache-"+FLAGS[invalid] in line and config[invalid] in line
                    and DEFAULT[invalid] in line, f"拒绝原因或合法选项提示不匹配 {line}")
            if config[invalid] == "buffer_only":
                require("L3" in line, "缺少 L3 依赖提示")
            return
        raise ValueError("未拒绝非法参数")

    parsed = parser.parse_args(opts)
    snapshot = row["startup"] = hicache.startup_config(parsed, local_processes=2)
    require(snapshot["enable_hierarchical_cache"] == enabled, "子参数改变了总开关")
    if not enabled:
        parsed.enable_metrics = False
        require(hicache.startup_config(parsed, local_processes=2) is None, "子参数创建了服务实例")
    capacity = max(0, int(snapshot.get("available_bytes", 0))-(10 << 30))*4//5//2
    require((capacity > 0) == enabled, "主机预算异常")
    row["expected"] = dict({**DEFAULT, **config}, enabled=enabled, capacity=capacity)


def build(args, meta, use_arc, source_name="hicache_edges.cpp", *, trace_transfer=False):
    """/** 从已有页测试目标读取编译、链接参数。仅 ARC 专用程序替换带观测计数的目录对象。 */"""
    out = args.output
    flags = args.build/"CMakeFiles/weaveinfer_hicache_pages_check.dir"
    link = shlex.split((flags/"link.txt").read_text())
    values = dict(line.split(" = ", 1) for line in (flags/"flags.make").read_text().splitlines() if " = " in line)
    require("sm_70" in values["CUDA_FLAGS"], "非 V100 构建")
    opts = sum((shlex.split(values["CXX_"+k]) for k in ("DEFINES", "INCLUDES", "FLAGS")), [])
    env = os.environ.copy()
    env.pop("LD_PRELOAD", None)

    def run(cmd):
        meta["build_commands"].append(shlex.join(cmd))
        subprocess.run(cmd, cwd=args.build, check=True, timeout=240, env=env)

    def swap(tail, source):
        obj = out/(source.name+".o")
        matches = [i for i, x in enumerate(link) if x.endswith(tail)]
        require(len(matches) == 1, f"链接目标不唯一 {tail}")
        run([link[0], *opts, "-c", str(source), "-o", str(obj)])
        link[matches[0]] = str(obj)

    if trace_transfer:
        obj = args.build/"CMakeFiles/weaveinfer.dir/src/hicache_store.cpp.o"
        refs = subprocess.check_output(["nm", "-u", obj], text=True)
        names = {line.split()[-1] for line in refs.splitlines() if "hicache8TransferE" in line}
        require(len(names) == 1, "搬运观测点不唯一")
        symbol = names.pop()
        opts.append(f'-DTRANSFER_SYMBOL="{symbol}"')
        link.insert(1, "-Wl,--wrap="+symbol)

    if source_name == "hicache_stream.cpp":
        obj = args.build/"CMakeFiles/weaveinfer.dir/src/models/basellm.cpp.o"
        refs = subprocess.check_output(["nm", "-u", obj], text=True)
        names = {line.split()[-1] for line in refs.splitlines() if "hicache6Reload4PlanE" in line}
        require(len(names) == 1, "预取观测点不唯一")
        symbol = names.pop()
        opts.append(f'-DPLAN_SYMBOL="{symbol}"')
        link.insert(1, "-Wl,--wrap="+symbol)

    print("编译独立页检查程序", flush=True)
    swap("/test/distributed/hicache_pages_check.cpp.o", Path(__file__).with_name(source_name).resolve())
    swap("/src/hicache.cpp.o", ROOT/"src/hicache.cpp")
    link[link.index("-o")+1] = str(out/"edges")
    run(link)
    if use_arc:
        print("编译 ARC 只读观测副本", flush=True)
        source = (ROOT/"src/hicache_store.cpp").read_text()
        mark = '    result["arc_b2"] = state->b2.size();'
        require(source.count(mark) == 1, "ARC 观测位置变化")
        probe = out/"arc_probe.cpp"
        probe.write_text(source.replace(mark, mark+"""
    uint64_t bits = 0;
    static_assert(sizeof(bits) == sizeof(state->target));
    std::memcpy(&bits, &state->target, sizeof(bits));
    result["probe_target"] = bits;
    for (const auto &item : state->entries) {
        ++result[item.second.frequent ? "probe_t2" : "probe_t1"];
        result["probe_readers"] += item.second.readers.size();
    }"""))
        swap("/src/hicache_store.cpp.o", probe)
        link[link.index("-o")+1] = str(out/"edges_arc")
        run(link)


def execute(args, row, spec):
    group, name = row["group"], row["case"]
    if group == "config":
        config_case(args, row, spec)
        if "observed_error" in row:
            row["backend"] = "Python 程序配置" if spec[2] == "program" else "Python CLI"
            return
    cmd = [str(args.output/("edges_arc" if group == "arc" else "edges")), group, name]
    row["command"] = shlex.join(cmd)
    stdout, stderr = (args.output/f"{name}.{ext}" for ext in ("stdout", "stderr"))
    with stdout.open("x") as out, stderr.open("x") as err:
        proc = subprocess.run(cmd, input=json.dumps(row.get("startup", {})), text=True,
                              stdout=out, stderr=err, timeout=60)
    row["exit_code"] = proc.returncode
    if stdout.stat().st_size:
        data = parse_report(stdout.read_text())
        require(data.pop("case") == name, "返回用例不符")
        row.update(data)
    if "rejected_key" in row:
        key = row["rejected_key"]
        error = row.get("error", "")
        require(proc.returncode == 1 and key in error and row["expected_choice"] in error,
                f"原生拒绝原因不符 {error}")
        if row["startup"][key] == "buffer_only":
            require("L3" in error, "原生入口未提示 L3 依赖")
        row["observed_error"] = error
        return
    require(not proc.returncode, f"{name} 退出码 {proc.returncode} {stderr.read_text()[-600:]}")
    if group == "config":
        require(row["config"] == row["expected"], f"配置快照不符 {row['config']}")
    else:
        require(row["verified_bytes"] > 0 and row["failed_elements"] == 0, "缺少内容或页不一致")
        row["numeric_status"] = "PASS"
        if group in ("pages", "io", "writes") and row["paths"]:
            row["backend"] = " ".join(dict.fromkeys(row["paths"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("build", "model", "output"):
        parser.add_argument("--"+key, type=Path, required=True)
    select = parser.add_mutually_exclusive_group()
    select.add_argument("--only", nargs="+")
    select.add_argument("--group", choices=["config", *GROUPS])
    args = parser.parse_args()
    args.output = args.output.resolve()
    cases = list(plans())
    require(len(cases) == len({x[1] for x in cases}) <= 50, "用例数或名称不符")
    if args.group:
        cases = [x for x in cases if x[0] == args.group]
    if args.only:
        require(set(args.only) <= {x[1] for x in cases}, "未知补测项")
        cases = [x for x in cases if x[1] in args.only]
    require(not (args.output/"summary.json").exists(), "结果目录已使用")
    meta = dict(report_title="第二批 KV 配置、搬运、准入和 ARC 边界", architecture="sm_70",
                warmup=0, iterations=1, repeats=1, seed=0, expected_case_count=len(cases),
                command=shlex.join([sys.executable, *sys.argv]), git=capture(["git","rev-parse","HEAD"]),
                gpu=capture(["nvidia-smi", "--query-gpu=name,uuid,driver_version", "--format=csv,noheader"]),
                cuda=capture([os.environ["CUDA_HOME"]+"/bin/nvcc","--version"]), build_commands=[])
    meta["source_sha256"] = {str(source): hashlib.sha256(source.read_bytes()).hexdigest()
                             for source in (Path(hicache.__file__), ROOT/"src/hicache.cpp",
                                            Path(__file__), Path(__file__).with_name("hicache_edges.cpp"))}
    rows = []
    save_report(args.output, rows, meta)
    try:
        build(args, meta, any(group == "arc" for group, _, _ in cases))
    except Exception:
        meta["build_error"] = traceback.format_exc()
        print(meta["build_error"], file=sys.stderr)
    for group, name, spec in cases:
        row = dict(case=name, group=group, status="FAIL", backend={"config":"CLI + C++", "io":"CUDA",
                   "pages":"CUDA + 线程准入", "arc":"ARC 主机目录观测"}[group])
        rows.append(row)
        if not (args.output/("edges_arc" if group=="arc" else "edges")).is_file() and not (spec and spec[2] and spec[2] != "native"):
            row.update(status="SKIP", reason="构建失败")
        else:
            try:
                execute(args, row, spec)
                row["status"] = "PASS"
            except Exception:
                row["reason"] = traceback.format_exc()
                print(name, row["reason"], file=sys.stderr)
        (args.output/(name+".json")).write_text(json.dumps(row, ensure_ascii=False, indent=2))
        print(f"[{len(rows)}/{len(cases)}] {group} {name} {row['status']}", flush=True)
        meta["execution_complete"] = "build_error" not in meta
        status = save_report(args.output, rows, meta)
    print(Counter((r["group"],r["status"]) for r in rows))
    return int(status != "PASS")


if __name__ == "__main__":
    sys.exit(main())

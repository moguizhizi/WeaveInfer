#!/usr/bin/env python3
"""第 23 组补测。在独立 TP Worker 中标记初始化边界，由 Nsight Systems 核对实际设备工作。"""
import argparse
from contextlib import closing
import json
import os
from pathlib import Path
import shlex
import sqlite3
import subprocess
import sys

from run_continuation_timeline import record
from run_hicache_cancel import ninja_probe_options
from run_http_admission import require
from run_model_contract import probe as contract
from run_process_tp import ROOT
from run_qwen35_batch import run_suite
from run_qwen35_prefix import device as prefix
from weaveinfer.qwen3_process_chat import model_output_spec


def build_worker(build, directory):
    """/**
     * 用原 Ninja 参数仅替换测试进程的 Worker 对象，在提交与实际完成之间标记恢复区间。
     * @param build 已完成正式构建的目录，只读。
     * @param directory 当前用例的独立目录。编译、链接和时间线均在这里留证。
     */"""
    native = ROOT / "src/distributed/executor_worker.cpp"
    source = "#include <nvtx3/nvToolsExt.h>\n" + native.read_text()
    begin = "    auto begin = executor->BeginRequest(std::move(params));"
    ready = "        prefixVote.Confirm();"
    end = "        return protocol::EncodeReply(cmd, response);"
    batch = "    auto submission = Require(executor->ExecuteBatch(submitted));"
    for token in (begin, ready, end, batch):
        require(source.count(token) == 1, "missing or ambiguous Worker marker " + token)
    source = source.replace(begin, '    nvtxMarkA("init.submit");\n' + begin)
    source = source.replace(ready, '        const auto restored = info.restoredTokens;\n' + ready)
    source = source.replace(end, '        nvtxMarkA(("init.ready." + std::to_string(restored)).c_str());\n' + end)
    source = source.replace(batch, '    nvtxMarkA("init.forward");\n' + batch)
    probe, obj = directory / native.name, directory / "init.o"
    probe.write_text(source)

    options, link = ninja_probe_options(build, "/src/distributed/executor_worker.cpp")
    require(link.count("-o") == 1, "ambiguous Worker link")
    compile_args = [link[0], *options, "-iquote", str(native.parent), "-c", str(probe), "-o", str(obj)]
    link[link.index("-o") + 1] = str(directory / "weaveinfer_tp_worker")
    link.insert(1, str(obj))
    (directory / "build.txt").write_text("cd " + shlex.quote(str(build)) + "\n" +
                                         shlex.join(compile_args) + "\n" + shlex.join(link) + "\n")
    for command in (compile_args, link):
        subprocess.run(command, cwd=build, check=True)
    for name in ("weaveinfer_tp_generate", "weaveinfer_qwen35_group_check"):
        (directory / name).symlink_to(build / name)


def capture(directory, model, name):
    """/**
     * 在独立采集进程中复用正式模型契约和完整前缀对照，不更改请求与采样策略。
     * @param directory 只包含本用例的程序和报告。
     * @param model 本次 TP1 的本地模型路径。
     * @param name 模型契约或同一会话中的部分命中、清理、冷重算。
     */"""
    args = argparse.Namespace(build=directory, model=model)
    row = dict(case=name)
    if name == "shorter":
        prefix(directory, args, row)
    elif name == "shorter_match":
        from run_qwen35_moe_entry import prefix_entry
        prefix_entry(directory, name, row, model, directory / "weaveinfer_tp_generate",
                     directory / "weaveinfer_tp_worker", False)
    else:
        contract(args, directory, row)
    (directory / "native.json").write_text(json.dumps(row))


def analyze(db, expected, row):
    """/**
     * 核对每次初始化的设备活动及对应 CUDA 启动调用，避免把异步执行错归为后续批次。
     * @param db 本次采集的只读数据库。缺少内核活动或缺少运行时记录时不能判为零。
     * @param expected 由正式回执和用例约束确定的逐次恢复进度。
     * @param row 保存每次起止时间及命中位置，核对有实际前向的正对照。
     */"""
    marks = list(db.execute("""
        SELECT e.start, e.globalTid, coalesce(e.text, s.value) AS label
        FROM NVTX_EVENTS e LEFT JOIN StringIds s ON s.id = e.textId
        WHERE coalesce(e.text, s.value) GLOB 'init.*' ORDER BY e.start
    """))
    native = row["native"]
    if "lifetime" in native:
        pids = {int(rank): int(pid) for rank, pid, op, _ in native["lifetime"] if op == "create"}
    else:
        pids = {0: native["ready"]["workers"][0]["pid"]}
    require(len(pids) == len(set(pids.values())) == row["world"], "incomplete worker identities")
    threads = {tid for _, tid, _ in marks}
    require(len(threads) == len(pids), "missing or ambiguous Worker trace")
    by_pid = {(tid >> 24) & 0xffffff: tid for tid in threads}
    require(set(by_pid) == set(pids.values()), "NVTX trace belongs to another worker")
    traces = row["workers"] = []
    for rank in range(row["world"]):
        pid = pids[rank]
        part = dict(rank=rank, pid=pid)
        traces.append(part)
        analyze_worker(db, [m for m in marks if m[1] == by_pid[pid]], expected, part)


def analyze_worker(db, marks, expected, row):
    """/**
     * 只对当前 Worker 的时间线计数，不用其他卡的前向掩盖缺失的设备证据。
     * @param db 原始只读数据库。
     * @param marks 当前线程按时间排序的标记。
     * @param expected 该卡的恢复位置列表。
     * @param row 当前卡的独立结果。
     */"""
    pid = marks[0][1] & ~0xffffff
    ranges = row["init_intervals"] = []
    start = forward = None
    for time, _, label in marks:
        if label == "init.submit":
            require(start is None, "overlapping begins")
            start = time
        elif label.startswith("init.ready."):
            require(start is not None and time > start, "unexpected completion")
            ranges.append(dict(start_ns=start, end_ns=time, restored=int(label.split(".")[-1])))
            start = None
        else:
            require(start is None and label == "init.forward" and ranges, "batch during initialization")
            forward = time
    require(start is None and [r["restored"] for r in ranges] == expected and forward and
            forward > ranges[-1]["end_ns"], "missing initialization, restore or forward")

    # 除了 GPU 实际执行区间，再查 CPU 侧异步提交。拷贝、清零和分配本身允许发生。
    for kind, query in (
        ("kernels", """SELECT k.start, k.end, s.value FROM CUPTI_ACTIVITY_KIND_KERNEL k
                       JOIN StringIds s ON k.shortName=s.id WHERE k.globalPid=?"""),
        ("launches", """SELECT a.start, a.end, s.value FROM CUPTI_ACTIVITY_KIND_RUNTIME a
                        JOIN StringIds s ON a.nameId=s.id WHERE (a.globalTid & ~16777215)=?
                        AND s.value LIKE '%Launch%'""")):
        events = list(db.execute(query, (pid,)))
        row[kind + "_after_last_batch"] = sum(a >= forward for a, _, _ in events)
        require(row[kind + "_after_last_batch"] > 0, "no positive control for " + kind)
        for item in ranges:
            item[kind] = [name for a, b, name in events if a < item["end_ns"] and b > item["start_ns"]]
            require(not item[kind], "unexpected " + kind + " during initialization: " + str(item[kind][:3]))


def profile(args, directory, row, *, peer=False):
    """/**
     * 构建独立观测程序并采集一项真实模型测试，保留同一 PID 的 CPU 和 GPU 两类证据。
     * @param args 已构建的服务器程序与模型位置。
     * @param directory 单次用例目录。
     * @param row 写入原始输出和设备证据。
     * @param peer 此处不使用模拟对端。
     * @return 当前用例不需要额外比对参数。
     */"""
    directory = directory.resolve()
    model = args.model.resolve()
    _, kind, vocab = model_output_spec(model)
    row.update(model_type=kind, world=2 if row["case"] == "worker_tp2" else 1,
               synthetic=kind.startswith("qwen3_5_moe") and vocab == 16)
    build_worker(args.build.resolve(), directory)
    nsys = os.environ.get("NSYS", "nsys")
    record(directory, "profile", [nsys, "profile", "--trace=cuda,nvtx", "--sample=none", "--cpuctxsw=none",
                                  "--output=" + str(directory / "init"), sys.executable, str(Path(__file__).resolve()),
                                  "--capture", str(directory), str(model), row["case"]])
    row["native"] = json.loads((directory / "native.json").read_text())
    sql = directory / "init.sqlite"
    record(directory, "export", [nsys, "export", "--type=sqlite", "--output=" + str(sql),
                                 str(directory / "init.nsys-rep")])
    expected = [0] * (4 if kind == "qwen3_5" else 2) if row["case"].startswith("worker_") else [0, 128, 0]
    with closing(sqlite3.connect(sql.as_uri() + "?mode=ro", uri=True)) as db:
        analyze(db, expected, row)
    return ()


if __name__ == "__main__":
    if sys.argv[1:2] == ["--capture"]:
        capture(Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4])
    else:
        cases = {"worker_tp1": 1, "worker_tp2": 2}
        parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
        parser.add_argument("--model", type=Path)
        configured, _ = parser.parse_known_args()
        if configured.model:
            kind = model_output_spec(configured.model)[1]
            if kind == "qwen3_5":
                cases["shorter"] = 1
            elif kind in ("qwen3_5_moe", "qwen3_5_moe_text"):
                cases["shorter_match"] = 1
        sys.exit(run_suite("请求初始化与首次前向的设备边界", (), (), tuple(cases), None, lambda *_: None,
                           probe=profile, device_warmup=0, device_worlds=cases))

#!/usr/bin/env python3
"""KV-20H5A。TP2 真实取消通道、分量提交边界、整组排空和后续生成。"""

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import traceback
from types import SimpleNamespace

from run_hicache_dp import request, require, validate_allreduce
from run_hicache_e2e import capture, compare_generation_top5, generate, hicache, save_report
from weaveinfer.qwen3_process_session import EMPTY, GenerationCancelled, Qwen3ProcessSession
from weaveinfer.v100_nccl import NCCL_SHA256, verify_process

# 正数为本 Rank 提交后暂停的批次数，负数为等待下一个分量前已逐层确认的数量。
CASES = {"reference": (), "normal": (), "first": (1, 1), "skew": (1, 5), "late": (-4, -4)}
PARTS, PART_BYTES = 56, 131072
COUNTERS = ("matched_tokens", "reused_tokens", "reload_bytes", "reload_batches",
            "reload_retries", "reload_failures", "cancelled_reloads")

# 只在独立副本中增加两个观测点。等待真实控制帧可读，不消费帧，不设置取消结果。
PROBE = r"""
    /** 核对目标页和主机槽位引用，暂停到本次 Begin 的控制连接可读。 */
    void Probe(int point) {
        const std::string path = std::string(std::getenv("WEAVEINFER_HICACHE_METRICS_DIR")) +
            "/probe-" + std::to_string(getpid());
        int target = 0;
        if (!(std::ifstream(path) >> target) || target != point) return;
        if (std::rename(path.c_str(), (path + ".armed").c_str()))
            throw std::runtime_error("cannot disarm probe");

        auto sample = [&]() {
            int pending = 0, referenced = 0;
            for (size_t i = 0; i < done.size(); ++i) {
                pending += bool(done[i]);
                auto *manager = layers.at(i);
                std::lock_guard<std::mutex> guard(manager->pageIndexLocker);
                referenced += manager->pageRefCount.at(held.at(i).at(0)) > 0;
            }
            std::ofstream log(path + ".log", std::ios::app);
            log << point << " " << pending << " " << referenced << " " << hits.at(0).slot.use_count() << "\n";
            log.close();
            if (!log) throw std::runtime_error("cannot record probe");
        };

        sample();
        std::ofstream(path + ".ready") << point;
        pollfd item{weaveinfer::distributed::protocol::kWorkerFd, POLLIN, 0};
        int ready;
        do { ready = poll(&item, 1, 10000); } while (ready < 0 && errno == EINTR);
        if (ready != 1 || item.revents != POLLIN)
            throw std::runtime_error("no cancellation frame at reload gate");
        sample();
    }

"""


def probe_source(source):
    """/** 仅插入观测点，源码不匹配时拒绝运行。 */"""
    hooks = {
        "    ~State() {": PROBE.strip("\n") + "\n\n    ~State() {",
        "        if (!s.done[i]) {": "        if (s.done[i]) s.Probe(int(i + 1));\n        if (!s.done[i]) {",
        "    if (component >= s.done.size() || !s.done[component]) return;":
            "    if (component >= s.done.size() || !s.done[component]) return;\n    s.Probe(-int(component));",
    }
    for line, replacement in hooks.items():
        require(source.count(line) == 1, f"观测点不匹配 {line}")
        source = source.replace(line, replacement)
    return ('#include <cerrno>\n#include <cstdio>\n#include <cstdlib>\n#include <fstream>\n'
            '#include <poll.h>\n#include <unistd.h>\n#include "distributed/process_protocol.h"\n' + source)


def ninja_probe_options(build, source="/src/hicache_paged.cpp"):
    """/**
     * 从 CMake 生成的 Ninja 记录取回原编译参数及 Worker 链接参数，不重建正式目标。
     * @param build 本轮正式 Worker 的已完成构建目录。
     * @param source 要单独编译的源文件路径后缀，默认取分页对象。
     * @return 对象的编译选项和 Worker 链接命令。无法唯一识别时停止，禁止写回原对象或依赖。
     */"""
    records = subprocess.check_output(["ninja", "-t", "commands", "weaveinfer_tp_worker"],
                                      cwd=build, text=True).splitlines()
    candidates = [shlex.split(line) for line in records if line.endswith(source)]
    require(len(candidates) == 1 and candidates[0].count("-MD") == 1, "无法识别编译命令 " + source)
    compile_args = candidates[0]
    options = compile_args[1:compile_args.index("-MD")]
    require(not set(options).intersection({"-MT", "-MF", "-o", "-c"}), "观测对象不得覆盖正式产物")
    link = shlex.split(records[-1])
    require(link[:2] == [":", "&&"] and link[-2:] == ["&&", ":"] and link[2] == compile_args[0]
            and "&&" not in link[2:-2] and "-o" in link and link[link.index("-o") + 1] == "weaveinfer_tp_worker",
            "无法识别 Ninja Worker 链接命令")
    return options, link[2:-2]


def build_probe(build, output):
    """/** 复用当前 Makefiles 或 Ninja 构建参数，仅替换分页回载对象，保留正式启动器和原 worker。 */"""
    src = output / "paged.cpp"
    src.write_text(probe_source(Path("src/hicache_paged.cpp").read_text()))
    base = build / "CMakeFiles"
    if (build / "build.ninja").is_file():
        options, link = ninja_probe_options(build)
    else:
        flags = (base / "weaveinfer.dir/flags.make").read_text()
        link = shlex.split((base / "weaveinfer_tp_worker.dir/link.txt").read_text())
        options = []
        for key in ("CXX_DEFINES", "CXX_INCLUDES", "CXX_FLAGS"):
            options += shlex.split(re.search("^" + key + " = *(.*)$", flags, re.M)[1])
    obj = str(output / "paged.o")
    command = [link[0], *options, "-std=c++17", "-I" + str(Path("src").resolve()),
               "-I" + os.environ["CUDA_HOME"] + "/include", "-c", str(src), "-o", obj]
    require(link.count("-o") == 1, "无法解析 worker 链接命令")
    link[link.index("-o") + 1] = str(output / "probe-worker")
    link = [x for x in link if not x.endswith("/hicache_paged.cpp.o")]
    link.insert(1, obj)

    (output / "build.txt").write_text("cd " + shlex.quote(str(build)) + "\n" +
                                      shlex.join(command) + "\n" + shlex.join(link) + "\n")
    for argv in (command, link):
        subprocess.run(argv, cwd=build, check=True)


def stats(path):
    """/** 分别读取各进程结束请求后发布的计数，保留原始累计值用于复算。 */"""
    totals = []
    for rank in range(2):
        lines = (path / f"hicache-{rank}.txt").read_text().splitlines()
        totals.append(Counter({k: int(v) for k, v in map(str.split, lines)}))
    return totals


def cancelled_request(session, prompt, path, row, points):
    """/** 两个 Rank 到达指定位置后由正式会话发取消，检查零输出、引用及会话状态。 */"""
    probes = [path / f"probe-{w['pid']}" for w in row["workers"]]
    for probe, point in zip(probes, points):
        probe.write_text(str(point))
    signal = SimpleNamespace(is_set=lambda: all(p.with_suffix(".ready").exists() for p in probes))
    tokens = row["observed_tokens"] = []
    try:
        session.generate(prompt, cancel_event=signal, on_token=tokens.append)
    except GenerationCancelled as exc:
        result = row["cancel"] = exc.report
    else:
        raise RuntimeError("目标请求未被取消")

    require(signal.is_set() and session.state == "ready" and result["status"] == "FAIL"
            and result["reusable"] and result["cancelled"] and result["steps"] == []
            and not tokens and not result.get("token_ids") and result["cache_after_error"] == [EMPTY] * 2,
            "取消响应、Token 回调或清理异常")
    row["probes"] = []
    for rank, (probe, point) in enumerate(zip(probes, points)):
        values = [list(map(int, line.split())) for line in probe.with_suffix(".log").read_text().splitlines()]
        row["probes"].append(values)
        pending = point if point > 0 else PARTS + point
        require(len(values) == 2 and all(len(v) == 4 and v[:3] == [point, pending, PARTS] and v[3] >= 2
                                         for v in values), f"Rank {rank} 取消前后引用异常 {values}")
    return result


def verify_transfer(before, after, expected, cancelled):
    """/** 检查实际成功搬运量及两卡共同放弃的决定。未发布的分量不得计入逻辑复用。 */"""
    for i, batches in enumerate(expected):
        delta = after[i].copy()
        delta.subtract(before[i])
        got = [delta[k] for k in COUNTERS]
        want = [128, 0 if cancelled else 128, batches * PART_BYTES, batches, 0, 0, int(cancelled)]
        require(got == want, f"Rank {i} {COUNTERS} 期望 {want} 实际 {got}")


def clear(session, path):
    """/** 由正式入口清空 GPU 前缀并核对 CPU 槽位和对象数。 */"""
    session.clear_prefix_cache()
    require(all(v.get("used_bytes") == v.get("objects") == 0 for v in stats(path)), "清理残留")


def run_case(args, row, case, refs, tokenizer):
    """/** 先挤出 A，再取消回载。重访必须完整回载，随后热读和清空后冷读均与基准对照。 */"""
    path = args.output / row["case"]
    points = CASES[case]
    enabled = case != "reference"
    early = bool(points and points[0] > 0)
    config = hicache.startup_config(SimpleNamespace(enable_hierarchical_cache=enabled, enable_metrics=True), 2)
    env = hicache.worker_environment(os.environ, config)
    env.update(LD_PRELOAD=str(args.nccl), WEAVEINFER_V100_NCCL_CHECK="1")
    worker = args.output / "probe-worker" if points else args.build / "weaveinfer_tp_worker"
    row["worker"] = str(worker)
    prompts = {key: request(key) for key in "ABC"}
    prompts["A"]["token_ids"] = [8] * 128 + [3]
    prompts["B"]["token_ids"] = [9] * 640 + [3]
    sequence = "ABCAAAA" if enabled else "ABC"

    with Qwen3ProcessSession(args.build / "weaveinfer_tp_generate", worker, args.model, "0,1", path,
                             environment=env, prefix_cache=enabled, cuda_graph=row["cuda_graph"],
                             page_size=128, cache_tokens=768, timeout=120) as session:
        workers = row["workers"] = session.ready["workers"]
        require(len(workers) == 2, "缺少 TP2 worker")
        row["libs"] = [verify_process(w["pid"], w["nccl_version"]) for w in workers]
        calls = 0
        for index, key in enumerate(sequence):
            row["current"] = f"{index + 1} {key} prompt={len(prompts[key]['token_ids'])}"
            if index == 6:
                clear(session, path)
            if index == 3:
                row["before"] = stats(path)
                require(all(x["offload_bytes"] >= PARTS * PART_BYTES and x["reload_batches"] == 0
                            for x in row["before"]), "未建立 CPU 对照")
            if index == 3 and points:
                result = cancelled_request(session, prompts[key], path, row, points)
            else:
                result = generate(session, prompts[key], tokenizer)[0]
                a = compare_generation_top5(result, refs[key] if enabled else result)
                row["steps"].append(dict(key=key, result=result, comparison=a if enabled else None))
                require(a["status"] == "PASS", str(a))
                if enabled:
                    row["accepted_by"][a["accepted_by"]] += 1
                else:
                    refs[key] = result

            row["requests"] += 1
            graph = result["graph"]
            nc = validate_allreduce(graph, 2, False)[0]["nccl_calls"]
            aborted = index == 3 and early
            require(result["execution"] == row["backend"] and (nc == calls if aborted else nc > calls),
                    f"执行路径或模型规约计数异常 {calls} -> {nc}")
            calls = nc
            for i, state in enumerate(graph):
                p = state["prefix_cache"]
                require(p["enabled"] == enabled and (not enabled or p["active_pages"] == 0), f"Rank {i} {p}")
                if index >= 3 and not aborted:
                    want = (0, 129) if index == 6 else (128, 1)
                    require((p["last_reused_tokens"], p["last_computed_tokens"]) == want, f"Rank {i} {p}")

            if index == 3:
                last = row["after_target"] = stats(path)
                verify_transfer(row["before"], last, points if early else (PARTS, PARTS), early)
                batches = [x["reload_batches"] - y["reload_batches"] for x, y in zip(last, row["before"])]
                row["reload_bytes"] = sum(batches) * PART_BYTES
                print("各卡完成批次", batches, "每卡实际复用", 0 if early else 128,
                      "取消后新增批次" if early else "触发点", [b - p for b, p in zip(batches, points)] if early else points)
            if index in (4, 5):
                current = stats(path)
                if index == 4 and early:
                    verify_transfer(last, current, (PARTS, PARTS), False)
                    print("取消后重访，两卡重新回载 56 批")
                else:
                    require(all(a["reload_bytes"] == b["reload_bytes"] for a, b in zip(current, last)),
                            "热读未命中 GPU")
                last = row["after_revisit" if index == 4 else "after_hot"] = current
        if enabled:
            clear(session, path)

    require(session.process_group_reaped and all(not Path(f"/proc/{w['pid']}").exists() for w in workers),
            "worker 未回收")
    row["workers_reaped"] = True


def main():
    """/** 运行两个执行模式，按配置逐项保存证据。失败保留已完成部分并返回非零。 */"""
    parser = argparse.ArgumentParser()
    for name in ("build", "model", "output", "nccl"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    rows = []
    meta = dict(report_title="KV-20H5A 双卡回载提前取消", expected_case_count=2 * len(CASES),
                command=shlex.join([sys.executable, *sys.argv]), git=capture(["git", "rev-parse", "HEAD"]),
                gpu=capture(["nvidia-smi", "-i", "0,1", "--query-gpu=name,uuid,driver_version", "--format=csv,noheader"]),
                cuda=capture([os.environ["CUDA_HOME"] + "/bin/nvcc", "--version"]), architecture="sm_70",
                warmup=0, iterations=1, repeats=1, page_tokens=128, pool_tokens=768, seed=0,
                nccl=str(args.nccl), nccl_sha256=NCCL_SHA256)

    try:
        from transformers import AutoTokenizer
        with args.nccl.open("rb") as handle:
            digest = hashlib.sha256()
            for block in iter(lambda: handle.read(8 << 20), b""):
                digest.update(block)
        require(digest.hexdigest() == NCCL_SHA256, "NCCL 校验失败")
        tokenizer = AutoTokenizer.from_pretrained(str(args.model), local_files_only=True)
        print("编译独立观测 worker")
        build_probe(args.build, args.output)
    except Exception:
        save_report(args.output, rows, dict(meta, startup_error=traceback.format_exc()))
        raise

    for graph in (False, True):
        refs = {}
        mode = "decode_cuda_graph" if graph else "eager"
        for case in CASES:
            row = dict(case=f"{mode}_{case}", model=str(args.model), backend=mode, cuda_graph=graph,
                       requests=0, steps=[], accepted_by=Counter(), status="FAIL")
            rows.append(row)
            print(f"[{len(rows)}/{meta['expected_case_count']}]", row["case"])
            try:
                run_case(args, row, case, refs, tokenizer)
                row["status"] = "PASS"
            except Exception:
                row["reason"] = f"{row.get('current', '启动')} {traceback.format_exc()}"
                print(row["reason"], file=sys.stderr)
            status = save_report(args.output, rows, meta)
            print(row["case"], row["status"], dict(row["accepted_by"]))
            if row["status"] != "PASS":
                return 1
    print("KV-20H5A", len(rows), "/", meta["expected_case_count"], status)
    return int(status != "PASS")


if __name__ == "__main__":
    sys.exit(main())

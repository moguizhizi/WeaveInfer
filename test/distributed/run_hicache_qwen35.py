#!/usr/bin/env python3
"""Qwen3.5-4B 整模验收。默认运行第十一批，--states 运行第十二批真实快照逐层回读，--mtp 运行第二十批。"""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
from queue import Queue
import shlex
import subprocess
import sys
import traceback

from generation_alignment import compare_generation_top5, compare_token_ids
from run_hicache_edges import build, capture, require, save_report

CASES = ("reference", "prompt", "all")
STATES = {f"{policy}_{scope}_{backend}": (scope, policy, backend)
          for policy in ("write_through", "write_through_selective", "write_back")
          for scope in ("prompt", "all") for backend in ("direct", "kernel", "auto")}


def check_states(row, path, scope, policy, backend):
    evidence = row["states"] = json.loads((path/"states.json").read_text())
    expected = [256,512] if scope == "prompt" else [256,512,768]
    first = row["steps"]["first"]
    require(first["host_positions"] == (expected if policy == "write_through" else []), "首次写入范围错误")
    require(evidence["after_reuse"] == ([] if policy == "write_back" else expected), "复用写入范围错误")
    require(evidence["after_eviction"] == expected, "淘汰写入范围错误")

    sizes = {}
    for end in expected:
        parts = [x for x in evidence["components"] if x["position"] == end]
        require(len(parts) == 48 and len({(x["layer"], x["part"]) for x in parts}) == 48
                and all(x["bytes"] > 0 and x["dims"] and not x["mismatches"] for x in parts),
                f"位置 {end} 分量缺失或内容改变")
        sizes[end] = [sum(x["bytes"] for x in parts[:32]), sum(x["bytes"] for x in parts[32:])]
    trace = evidence["transfers"]
    # 立即写入时 B 也会备份三份状态，选择性写入和淘汰写回在 B 退役前均不应写 B。
    expected_writes = len(expected) + (3 if policy == "write_through" else 0)
    writes = [x for x in trace if not x["read"]]
    require(len(writes) == expected_writes and all(x["parts"] == 48 and x["bytes"] == sum(sizes[256])
            for x in writes), "写入次数或大小异常")
    reads = [x for x in trace if x["read"]]
    require(len(reads) == 2 * len(expected), "回载批次数错误")
    for end in expected:
        batches = [(x["parts"], x["bytes"]) for x in reads if x["position"] == end]
        require(batches == list(zip((32, 16), sizes[end])), f"位置 {end} 回载分批不符 {batches}")
    selected = "direct" if backend == "auto" else backend
    require(all(x["choice"] == backend and x["path"] == selected for x in trace), "实际后端不符")
    row["backend"] = f"Qwen3.5 FP16 {backend} D2H/{selected} H2D/{selected}"
    for key in ("verified_bytes", "max_abs_error", "mean_abs_error", "failed_elements"):
        row[key] = evidence[key]
    row["verified_bytes"] = int(row["verified_bytes"])
    row["failed_elements"] = int(row["failed_elements"])
    require(row["verified_bytes"] == sum(map(sum, sizes.values())) and row["failed_elements"] == 0,
            "字节校验失败")
    row["numeric_status"] = "PASS"


def run_case(args, row, tokenizer, references, gpu):
    case = row["case"]
    mode, policy, backend = STATES.get(case, (case, "write_through", "direct"))
    path = args.output/case
    path.mkdir()
    command = [str(args.output/"edges"), mode, str(args.model), str(path)]
    if args.mtp:
        command.append("mtp_repeat" if args.repeat_mtp else "mtp")
        row["backend"] = "Qwen3.5 MTP 单草稿 FP16"
    if args.states:
        command.extend((policy, backend))
    row["gpu"] = gpu
    row["command"] = f"CUDA_VISIBLE_DEVICES={gpu} " + shlex.join(command)
    with (path/"stdout.log").open("x") as out, (path/"stderr.log").open("x") as err:
        proc = subprocess.run(command, stdout=out, stderr=err, timeout=360,
                              env=dict(os.environ, CUDA_VISIBLE_DEVICES=gpu))
    row["exit_code"] = proc.returncode
    require(proc.returncode == 0, f"{mode} 推理退出码 {proc.returncode}，详见独立进程日志")

    requests = [("first", 1010, 600, 201), ("evict", 2010, 897, 2)]
    if not args.states:
        requests.append(("return", 1010, 600, 8))
    if args.repeat_mtp:
        for i in range(1, 6):
            requests += [(f"evict{i}", 2010+1000*i, 897, 2), (f"return{i}", 1010, 600, 8)]
    for name, start, size, length in requests:
        data = json.loads((path/f"{name}.json").read_text())
        ids = list(range(start, start+size))
        require(data.pop("input") == ids and data["page_len"] == 128, f"{name} 输入或页长错误")
        data["request"] = dict(token_ids=ids, max_new_tokens=length, top_k=0, top_p=1.0,
                               temperature=0.0, eos_token_ids=[], seed=0)
        data["text"] = tokenizer.decode(data["token_ids"], skip_special_tokens=False)
        row["steps"][name] = data
        if args.mtp:
            require(data["cached"]+data["missed"] == size, "输入统计不全")
            require(length == 2 or data["validations"] > 0, f"{name} 没有实际验证 MTP 草稿")
        if mode == "reference":
            result = (compare_token_ids(data["token_ids"], data["token_ids"], length) if args.mtp
                      else compare_generation_top5(data, data))
            require(result["status"] == "PASS", "基准输出不完整")
            require(not data["positions"] and not data["host_positions"], "基准意外生成快照")
            references[name] = data
        else:
            check = data["comparison"] = (compare_token_ids(data["token_ids"], references[name]["token_ids"],
                                                           length) if args.mtp
                                          else compare_generation_top5(data, references[name]))
            row["warning_count"] += len(check["warnings"]) if args.mtp else check["warning_count"]
            require(check["status"] == "PASS", f"{name} 生成不一致")
            row["accepted_by"][check["accepted_by"]] += 1
        row["requests"] += 1

    if mode != "reference":
        first, evict = (row["steps"][name] for name in ("first", "evict"))
        require(first["positions"] == [256,512,768], f"GPU 快照位置 {first['positions']}")
        require(evict["positions"] == [256,512,768], f"替换输入快照位置 {evict['positions']}")
        if args.states:
            require(not any(evict["counters"].get(k, 0) for k in
                            ("reload_failures", "offload_failures", "reload_aborted", "offload_aborted")),
                    "发生缓存故障")
            check_states(row, path, mode, policy, backend)
            return
        expected = [256,512] if mode == "prompt" else [256,512,768]
        require(first["host_positions"] == expected, f"CPU 快照位置 {first['host_positions']}")
        revisit = row["steps"]["return"]
        delta = row["delta"] = {k: revisit["counters"].get(k, 0) - evict["counters"].get(k, 0)
                                for k in evict["counters"].keys() | revisit["counters"].keys()}
        if args.mtp:
            require(revisit["cached"] == 512 and delta.get("reused_tokens") == 512, "未恢复到 512")
        require(delta.get("reused_tokens", 0) > 0 and delta.get("reload_bytes", 0) > 0,
                f"第三次请求未实际回载 {delta}")
        require(not any(revisit["counters"].get(k, 0) for k in
                        ("reload_failures", "offload_failures", "reload_aborted", "offload_aborted")),
                "发生缓存故障")

        if args.repeat_mtp:
            history = row["decisions"] = []
            for suffix in ("", "1", "2", "3", "4", "5"):
                before = row["steps"]["evict"+suffix]["counters"]
                hit = row["steps"]["return"+suffix]
                after = hit["counters"]
                d = {k: after.get(k, 0)-before.get(k, 0) for k in
                     ("matched_tokens","reused_tokens","reload_bytes","decisions_full","decisions_partial",
                      "decisions_recompute","calibrated_choices","fallback_choices")}
                history.append(dict(d, cached=hit["cached"], prefill=before.get("prefill_samples",0),
                                    reads=before.get("reload_samples",0)))
                require(d["matched_tokens"] == 512 and hit["cached"] == d["reused_tokens"] == 512 and
                        d["reload_bytes"] == delta["reload_bytes"] and d["decisions_full"] == 1,
                        f"重访 {suffix} 非完整恢复 {d}")
                calibrated = int(before.get("prefill_samples",0) >= 5 and before.get("reload_samples",0) >= 5)
                require(d["calibrated_choices"] == calibrated and d["fallback_choices"] == 1-calibrated,
                        f"标定门槛异常 {d}")
                require(not any(after.get(k, 0) for k in ("reload_failures","offload_failures",
                                                          "reload_aborted","offload_aborted")), "重访发生缓存错误")
            require(history[-1]["calibrated_choices"] == 1, f"末次仍未标定 {history[-1]}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--states", action="store_true")
    modes.add_argument("--mtp", action="store_true")
    modes.add_argument("--repeat-mtp", action="store_true")
    parser.add_argument("--only", nargs="+", choices=tuple(STATES))
    for name in ("build", "output", "model"):
        parser.add_argument("--"+name, required=True, type=Path)
    args = parser.parse_args()
    args.mtp = args.mtp or args.repeat_mtp
    args.build, args.output, args.model = args.build.resolve(), args.output.resolve(), args.model.resolve()
    require(args.output.is_dir() and not any((args.output/x).exists() for x in ("summary.json", "edges")),
            "需要独立结果目录")
    require(not args.only or args.states, "--only 仅用于逐层回读")
    cases = ["reference", *dict.fromkeys(args.only or STATES)] if args.states else CASES
    rows = [dict(case=x, status="SKIP", steps={}, backend="Qwen3.5 thread FP16", requests=0,
                 accepted_by=Counter(), warning_count=0) for x in cases]
    gpus = os.environ.get("CUDA_VISIBLE_DEVICES","0").split(",")
    require(all(x.isdecimal() for x in gpus) and len(set(gpus)) == len(gpus), "GPU 编号无效或重复")
    if not args.states:
        gpus = gpus[:1]
    src = Path(__file__).resolve()
    meta = dict(report_title="KV 第十一批 Qwen3.5-4B 整模", expected_case_count=len(rows),
                command=shlex.join([sys.executable,*sys.argv]), git=capture(["git","rev-parse","HEAD"]),
                gpu=capture(["nvidia-smi","--query-gpu=name,uuid,driver_version","--format=csv,noheader"]),
                cuda=capture([os.environ["CUDA_HOME"]+"/bin/nvcc","--version"]), model=str(args.model),
                seed=0, warmup=1, iterations=1, repeats=1, architecture="sm_70", build_commands=[],
                source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                               for p in (src, src.with_name("hicache_qwen35.cpp"), args.model/"config.json")},
                report_description="FP16，单卡，Prompt 600，生成 201 Token，换前缀后重访。禁用 MTP。")
    if args.states:
        meta.update(report_title="KV 第十二批 Qwen3.5-4B 真实快照",
                    report_description="逐个比较淘汰前与 CPU 回载后的字节，记录每个线性层的卷积历史和递归状态。")
    if args.mtp:
        meta.update(report_title="KV 第二十批 Qwen3.5-4B MTP 快照",
                    report_description="单草稿，正式输出 Token ID。无法输出候选，分歧按证据不足记录。")
    if args.repeat_mtp:
        meta.update(report_title="KV 第二十一批 MTP 混合快照连续重访",
                    report_description="单草稿，每次更换挤出请求。六次重访检查实际前缀、生成与标定。")
    save_report(args.output, rows, meta)
    try:
        from tokenizers import Tokenizer
        tokenizer = Tokenizer.from_file(str(args.model/"tokenizer.json"))
        build(args, meta, False, "hicache_qwen35.cpp", trace_transfer=args.states)
    except Exception:
        traceback.print_exc()
        save_report(args.output, rows, dict(meta, startup_error=traceback.format_exc(), execution_complete=False))
        return 1

    refs = {}
    devices = Queue()
    for gpu in gpus:
        devices.put(gpu)

    def measure(i):
        # 只在主线程发布完成的行，避免写阶段报告时读到一半的字典。
        row = dict(rows[i], steps={}, accepted_by=Counter())
        gpu = devices.get()
        print(f"GPU {gpu} {row['case']}", flush=True)
        try:
            if i and rows[0]["status"] != "PASS":
                row["reason"] = "无缓存基准未完成"
            else:
                run_case(args, row, tokenizer, refs, gpu)
                row["status"] = "PASS"
        except Exception:
            row.update(status="FAIL", reason=traceback.format_exc())
            traceback.print_exc()
        finally:
            devices.put(gpu)
        return i, row

    def publish(i, row, count):
        rows[i] = row
        print(f"[{count}/{len(rows)}]", row["case"], row["status"], dict(row["accepted_by"]), flush=True)
        (args.output/(row["case"]+".json")).write_text(json.dumps(row, ensure_ascii=False, indent=2))
        return save_report(args.output, rows, meta)

    status = publish(*measure(0), 1)
    with ThreadPoolExecutor(max_workers=len(gpus)) as pool:
        pending = [pool.submit(measure, i) for i in range(1, len(rows))]
        for count, task in enumerate(as_completed(pending), 2):
            status = publish(*task.result(), count)
    print(meta["report_title"], sum(row["status"] == "PASS" for row in rows), "/", len(rows), status)
    return int(status != "PASS")


if __name__ == "__main__":
    sys.exit(main())

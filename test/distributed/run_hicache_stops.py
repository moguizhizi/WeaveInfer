#!/usr/bin/env python3
"""第十三批。用 Qwen3.5-4B 独立停算的状态核对长请求、快照临界值和前缀续算。"""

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

STOPS = (255, 256, 257, 512, 768, 800)
SHAPES = [(end, 256) for end in STOPS] + [(800, 128), (800, 512)]


def read_tensor(folder, position, mtp):
    file = folder / f"state_{position}"
    parts = json.loads(file.with_suffix(".json").read_text())
    data = file.with_suffix(".bin").read_bytes()
    count = 50 if mtp else 48
    require(len(parts) == count and len({(p["layer"], p["part"]) for p in parts}) == count
            and all(p["dims"] and p["bytes"] > 0 for p in parts)
            and sum(p["bytes"] for p in parts) == len(data), "分量或张量尺寸异常")
    if mtp:
        require([(p["part"],p["dims"][1]) for p in parts if p["layer"] == -1] == [(0,position),(1,position)],
                "缺少 MTP K/V 或长度不符")
    return parts, data


def compare_states(root, row, positions):
    size = total = errors = maximum = 0
    row["state_checks"] = []
    for end in positions:
        parts, actual = read_tensor(root / row["case"], end, row["mtp"])
        # MTP 末行的输入右移了一位。提示内部用包含同一后继的独立请求做对照。
        successor = int(row["mtp"] and end < min(600,row["stop"]))
        baseline = f"stop_{end+successor}_256"
        item = dict(position=end, layout=parts, sha256=hashlib.sha256(actual).hexdigest(),
                    baseline=baseline, bytes=len(actual))
        row["state_checks"].append(item)
        if row["case"] == baseline or row["chunk"] != 256:
            # 各分块大小的计算路径可能有浮点差异，只有同分块才要求原始状态完全一致。
            item["comparison"] = "SKIP"
            continue
        if row["mtp"]:
            base = json.loads((root / baseline / "first.json").read_text())
            current = json.loads((root / row["case"] / "first.json").read_text())
            require((base["input"]+base["token_ids"])[:end+1] ==
                    (current["input"]+current["token_ids"])[:end+1], "MTP 实际输入不一致")
        reference, expected = read_tensor(root / baseline, end, row["mtp"])
        require(parts == reference and len(actual) == len(expected), f"位置 {end} 布局不一致")
        size += len(actual)
        item["comparison"] = "PASS" if actual == expected else "FAIL"
        if actual != expected:
            for i, (a, b) in enumerate(zip(actual, expected)):
                if a != b:
                    item.setdefault("first_byte", i)
                    diff = abs(a-b)
                    maximum = max(maximum, diff)
                    total += diff
                    errors += 1

    if size:
        row.update(verified_bytes=size, max_abs_error=float(maximum), mean_abs_error=total/size,
                   failed_elements=errors, numeric_status="WARNING" if errors else "PASS")
        require(not errors, f"快照内容有 {errors} 个字节不同")


def validate_generation(path, name, end, tokenizer, row, reference):
    prompt = min(600, end)
    length = end - prompt + 1
    data = json.loads((path / f"{name}.json").read_text())
    ids = list(range(1010, 1010+prompt))
    require(data.pop("input") == ids and data["page_len"] == 128, "输入或页长不符")
    data["text"] = tokenizer.decode(data["token_ids"], skip_special_tokens=False)
    data["request"] = dict(token_ids=ids, max_new_tokens=length, top_k=0, top_p=1.0,
                           temperature=0.0, eos_token_ids=[], seed=0)
    row["steps"][name] = data
    expected_output = data if reference is None else reference
    if row["mtp"]:
        require(length < 3 or data["validations"]>0, "未实际验证草稿")
        check = compare_token_ids(data["token_ids"],expected_output["token_ids"],length)
    else:
        check = compare_generation_top5(data, expected_output)
    if reference is not None:
        data["comparison"] = check
        row["warning_count"] += len(check["warnings"]) if row["mtp"] else check["warning_count"]
    require(check["status"] == "PASS", f"{name} 输出错误")
    if reference is not None:
        row["accepted_by"][check["accepted_by"]] += 1

    cached = 256 if name == "first" and row["kind"] == "resume" else 0
    require((data["cached"], data["missed"]) == (cached, prompt-cached),
            f"{name} 前缀统计不符 {data['cached']} / {data['missed']}")
    expected = [] if row["kind"] == "reference" else list(range(256, end+1, 256))
    require(data["positions"] == data["host_positions"] == expected,
            f"{name} 快照位置错误 {data['positions']} / {data['host_positions']}")
    require(not any(data["counters"].get(k, 0) for k in
                    ("reload_failures","offload_failures","reload_aborted","offload_aborted")), "缓存故障")
    return data


def run_case(args, row, devices, tokenizer, previous):
    end, chunk, kind = row["stop"], row["chunk"], row["kind"]
    path = args.output / row["case"]
    mode = "reference" if kind == "reference" else "all"
    prepare = [("seed", 257)] if kind == "resume" else []
    refs = {}
    for name, length in prepare + [("first", end)]:
        base = previous.get(f"reference_{length}_{chunk}")
        if mode != "reference" and (not base or base["status"] != "PASS"):
            row["reason"] = "缺少对应基准"
            return row
        refs[name] = base["steps"]["first"] if base else None
    if mode != "reference" and chunk == 256:
        for pos in range(256, end+1, 256):
            successor = int(args.mtp and pos < min(600,end))
            needed = f"stop_{pos+successor}_256"
            if needed != row["case"] and previous.get(needed, {}).get("status") != "PASS":
                row["reason"] = f"依赖未通过 {needed}"
                return row

    gpu = devices.get()
    try:
        path.mkdir()
        cmd = [str(args.output / "edges"), mode, str(args.model), str(path),
               "mtp_boundary" if args.mtp else "boundary", str(end), str(chunk), kind]
        row.update(gpu=gpu, command=f"CUDA_VISIBLE_DEVICES={gpu} " + shlex.join(cmd))
        with (path/"stdout.log").open("x") as out, (path/"stderr.log").open("x") as err:
            proc = subprocess.run(cmd, stdout=out, stderr=err, timeout=360,
                                  env=dict(os.environ, CUDA_VISIBLE_DEVICES=gpu))
        row["exit_code"] = proc.returncode
        require(not proc.returncode, f"推理退出码 {proc.returncode}，详见 {path}/stderr.log")
        for name, length in prepare + [("first", end)]:
            validate_generation(path, name, length, tokenizer, row, refs[name])
        if mode != "reference":
            compare_states(args.output, row, row["steps"]["first"]["positions"])
        row["status"] = "PASS"
    except Exception:
        row.update(status="FAIL", reason=traceback.format_exc())
        traceback.print_exc()
    finally:
        devices.put(gpu)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("model", "output", "build"):
        parser.add_argument("--"+k, required=True, type=lambda p: Path(p).resolve())
    parser.add_argument("--mtp", action="store_true")
    args = parser.parse_args()
    require(args.output.is_dir() and not any((args.output/x).exists() for x in ("summary.json","edges")),
            "需要独立结果目录")
    gpus = os.environ.get("CUDA_VISIBLE_DEVICES","0").split(",")
    require(all(x.isdecimal() for x in gpus) and len(set(gpus)) == len(gpus), "GPU 编号异常")
    devices = Queue()
    for gpu in gpus:
        devices.put(gpu)

    shapes = SHAPES + ([(513,256)] if args.mtp else [])
    plan = [("reference", *shape) for shape in shapes]
    plan.extend(("stop", *shape) for shape in shapes)
    plan.append(("resume", 800, 256))
    rows = [dict(case=f"{kind}_{end}_{chunk}", kind=kind, stop=end, chunk=chunk, status="SKIP",
                 backend="Qwen3.5 thread FP16"+(" MTP" if args.mtp else ""), mtp=args.mtp,
                 warning_count=0) for kind,end,chunk in plan]
    here = Path(__file__).resolve()
    meta = dict(report_title="KV 第十三批 独立停算与续算", expected_case_count=len(rows),
                command=shlex.join([sys.executable,*sys.argv]), git=capture(["git","rev-parse","HEAD"]),
                gpu=capture(["nvidia-smi","--query-gpu=name,uuid,driver_version","--format=csv,noheader"]),
                cuda=capture([os.environ["CUDA_HOME"]+"/bin/nvcc","--version"]), model=str(args.model),
                seed=0, warmup=1, iterations=1, repeats=1, architecture="sm_70", build_commands=[],
                source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                               for p in (here, here.with_name("hicache_qwen35.cpp"), args.model/"config.json")},
                report_description="固定输入及贪心生成，禁用 MTP，位置以实算 Token 数计。同分块检查原始字节。")
    if args.mtp:
        meta.update(report_title="KV 第二十六批 MTP 停算与续算",
                    report_description="单草稿，逐位置导出 48 个线性状态分量和 MTP K/V，核对同分块原始字节。")
    save_report(args.output, rows, meta)
    try:
        from tokenizers import Tokenizer
        tokenizer = Tokenizer.from_file(str(args.model/"tokenizer.json"))
        build(args, meta, False, "hicache_qwen35.cpp")
    except Exception:
        traceback.print_exc()
        save_report(args.output, rows, dict(meta, startup_error=traceback.format_exc(), execution_complete=False))
        return 1

    # 阶段间只传已校验的完整证据。同阶段的请求各自使用新进程和独立页池。
    groups = ([list(range(9)), [9,10,11,15,16], [12,17], [13], [14,18]] if args.mtp else
              [list(range(8)), [8,9,14,15], [10,11], [12], [13,16]])
    require(sorted(sum(groups, [])) == list(range(len(rows))), "执行计划有遗漏或重复")
    completed = 0
    with ThreadPoolExecutor(max_workers=len(gpus)) as pool:
        for group in groups:
            previous = {r["case"]:r for r in rows if r["status"] == "PASS"}
            jobs = {pool.submit(run_case, args, dict(rows[i],steps={},accepted_by=Counter()),
                                devices, tokenizer, previous):i for i in group}
            for task in as_completed(jobs):
                row = rows[jobs[task]] = task.result()
                completed += 1
                print(f"[{completed}/{len(rows)}]", row["case"], row["status"], dict(row["accepted_by"]), flush=True)
                (args.output/(row["case"]+".json")).write_text(json.dumps(row, ensure_ascii=False, indent=2))
                status = save_report(args.output, rows, meta)
    print(meta["report_title"], sum(x["status"] == "PASS" for x in rows), "/", len(rows), status)
    return int(status != "PASS")


if __name__ == "__main__":
    sys.exit(main())

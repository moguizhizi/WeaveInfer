#!/usr/bin/env python3
"""第二十七批。线程调度器跨批次预取及写入策略对照。"""

import argparse
from array import array
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import shlex
import statistics
import subprocess
import sys
import traceback

from generation_alignment import compare_generation_all
from hicache_bench import stats
from run_hicache_edges import build, capture, require, save_report


MODES = ("reference","recompute","longest","dynamic","selective_recompute","write_through_selective","back_recompute","back_longest","write_back")
RECOVERY = ("reference","recompute","longest","dynamic","retry","exhaust")
SEGMENT = 128*2048


def check_recovery(path,row,tokenizer,refs,pressure,calibrated):
    name = row["case"]
    data = row["recovery"] = json.loads((path/"stream.json").read_text())
    prompts = [[410]*256] + ([[411]*128,[412]*128] if pressure else [[411]*256]) + [[710]*640,[410]*257]
    if calibrated:
        prompts = [[810+i//3*2+int(i%3==1)]*(640 if i%3==1 else 257) for i in range(18)] + prompts
    require(len(data["requests"]) == len(prompts) and not data["unexpected"],"输出数量或路径异常")
    for i,rec in enumerate(data["requests"]):
        ids = rec["token_ids"]
        logits = array("f",(path/f"{i}.fp32").read_bytes())
        n = 1 if (calibrated and i<18) or i==len(prompts)-2 else 8
        require(len(ids)==n and len(logits)%n==0, f"第 {i} 请求长度不符")
        width = len(logits)//n
        q = dict(token_ids=prompts[i],max_new_tokens=n,temperature=0.0,top_p=1.0,top_k=0,seed=0,eos_token_ids=[])
        out = dict(request=q,status="PASS",finish_reason="length",token_ids=ids,
                   text=tokenizer.decode(ids,skip_special_tokens=False),
                   steps=[dict(token_id=t,logits=logits[k*width:(k+1)*width]) for k,t in enumerate(ids)])
        check = rec["comparison"] = compare_generation_all(out,out if name=="reference" else refs[i])
        row["warning_count"] += check["warning_count"]
        require(check["status"]=="PASS",f"请求 {i} 输出不一致")
        if name=="reference":
            refs.append(out)
        else:
            row["accepted_by"][check["accepted_by"]] += 1
    row.update(requests=len(prompts),generated_tokens=sum(len(r["token_ids"]) for r in data["requests"]))
    if name=="reference":
        return
    stats = Counter(data["stats"])
    require(stats["preemptions"]>0, "未触发抢占")
    # 首批冷启动尚无分页管理器，记录本组中携带首个生成 Token 的重新规划。
    plans = data["plans"][:data["first_group_plans"]]
    resumed = [e for e in plans if e["head"] in (410,411) and e["tokens"]==257 and e["preemptions"]]
    require(resumed and len({e["request"] for e in resumed}) == 1, "抢占后未重新规划同一请求")
    # 两请求时原来的两页仍在 GPU，强制重算只针对 CPU，不能扣除 GPU 前缀。
    committed = [e for e in resumed if not e["concurrent"]]
    require(committed and committed[-1]["selected"] == (128 if pressure and name=="recompute" else 256),
            "抢占后正式选择异常")
    if pressure:
        require(stats["matched_tokens"]>=384 and stats["reused_tokens"]==(0 if name=="recompute" else 384),
                "抢占后缺页未按 CPU 选择路径恢复")
    if calibrated:
        require(min(data["warmup_reads"],data["warmup_prefills"])>=5 and not stats["fallback_choices"],
                "标定样本不足或回退")
        require(committed[-1]["calibrated"]>data["warmup_choices"] and stats["calibrated_choices"]>0,
                "抢占后未使用估时决策")
    require(not data["remaining_injections"] and not stats["offload_failures"], "故障点或卸载异常")
    require(stats["reload_retries"]==int(name in ("retry","exhaust")), "重试数不符")
    require(stats["reload_failures"]==stats["reload_aborted"]==int(name=="exhaust"), "失败处理不符")
    cached = data["requests"][-1]["cached"]
    require(cached == (0 if name in ("recompute","exhaust") else 256), f"末次复用 {cached}")


def check_sample(path, rec, idx, row, tokenizer, refs):
    name = row["case"]
    require(len(rec["requests"]) == 7, "一轮应有七个请求")
    for i, req in enumerate(rec["requests"]):
        base = 1000+idx*10
        head,tail = base+(i if i%3 else 0),base+i
        size = (513,2048,768)[i%3]
        require((req["size"],req["head"],req["tail"],req["file"]) == (size,head,tail,f"{idx}_{i}.fp32"),
                "到达顺序或输入不符")
        logits = array("f",(path/req["file"]).read_bytes())
        token = req["token"]
        q = dict(token_ids=[head]*(size-1)+[tail], max_new_tokens=1, top_k=0, top_p=1.0,
                 temperature=0.0,seed=0,eos_token_ids=[])
        out = dict(request=q, status="PASS", finish_reason="length", token_ids=[token],
                   text=tokenizer.decode([token],skip_special_tokens=False), steps=[dict(token_id=token,logits=logits)])
        if name == "reference":
            require(compare_generation_all(out,out)["status"]=="PASS", "无效基准")
            refs.append(out)
        else:
            check = req["comparison"] = compare_generation_all(out,refs[idx*7+i])
            row["warning_count"] += check["warning_count"]
            require(check["status"]=="PASS",f"第 {idx} 轮请求 {i} 错误")
            row["accepted_by"][check["accepted_by"]] += 1

    delta = Counter(rec["delta"])
    require(not any(delta[k] for k in ("reload_aborted","offload_aborted","reload_failures","offload_failures",
                                       "prefetch_aborted","reload_deferred","prefetch_cancelled")), "异常路径")
    require(rec["reads"]*SEGMENT == delta["reload_bytes"] == delta["reused_tokens"]*56*2048 and
            rec["writes"]*SEGMENT == delta["offload_bytes"], "实传量和复用量不符")
    if name=="reference":
        require(not rec["reads"] and not rec["writes"] and not rec["ahead"], "基准有活动")
        return
    require(rec["ahead"]==2 and rec["concurrent"]==1536, f"未实际提前规划 {rec['ahead']}/{rec['concurrent']}")
    require(rec["writes"]>0, "未实际卸载")
    # 每次重访先预取，未补齐的页在正式准入时会再次匹配。GPU 页不计入 CPU 复用。
    available = 512 if name in ("selective_recompute","write_through_selective") else 1024
    reused = delta["reused_tokens"]
    require(rec["planned"] == reused and 0<=reused<=available and reused%128==0,
            f"重访计划/实际 {rec['planned']}/{reused}")
    require(delta["matched_tokens"]==2*available-reused, "初次匹配与重新准入未补齐的长度不符")
    hits = available//512
    if name in ("recompute","back_recompute","selective_recompute"):
        require(not reused and delta["decisions_recompute"]==2*hits, "强制重算意外复用")
    elif name in ("longest","back_longest"):
        require(reused==available and delta["decisions_full"]==hits, "最长回载未复用全部前缀")
    else:
        choices = delta["decisions_full"]+delta["decisions_partial"]+delta["decisions_recompute"]
        require(choices==delta["calibrated_choices"]+delta["fallback_choices"] and hits<=choices<=2*hits,
                "决策数与估时证据不符")
        require(512*delta["decisions_full"]+128*delta["decisions_partial"]<=reused<=
                512*delta["decisions_full"]+384*delta["decisions_partial"], "部分页回载计数与复用量不符")


def execute(args, row, tokenizer, refs):
    name = row["case"]
    path = args.output/name
    path.mkdir()
    cmd = [str(args.output/"edges"), name, str(args.model), str(path)]
    if args.recovery:
        cmd.append("calibrated" if args.calibrated else "pressure" if args.pressure else "recovery")
    row["command"] = shlex.join(cmd)
    with (path/"stdout.log").open("x") as out, (path/"stderr.log").open("x") as err:
        proc = subprocess.run(cmd, stdout=out, stderr=err, timeout=360)
    row["exit_code"] = proc.returncode
    require(not proc.returncode, f"{name} 退出码 {proc.returncode}，{(path/'stderr.log').read_text()[-300:]}")

    if args.recovery:
        check_recovery(path,row,tokenizer,refs,args.pressure,args.calibrated)
        return
    records = row["records"] = json.loads((path/"stream.json").read_text())
    require(len(records)==6,"轮数不符")
    for idx,rec in enumerate(records):
        check_sample(path,rec,idx,row,tokenizer,refs)
    times = [r["ms"] for r in records[1:]]
    row.update(stats(times,statistics.median(times)))
    row.pop("speedup")
    row.update(requests=42,tokens_per_second=7000/row["median_ms"],
               reused_tokens=sum(x["delta"].get("reused_tokens",0) for x in records[1:]),
               consumed_h2d_bytes=sum(x["delta"].get("reload_bytes",0) for x in records[1:]),
               offload_bytes=sum(x["delta"].get("offload_bytes",0) for x in records[1:]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("build","model","output"):
        parser.add_argument("--"+k, type=lambda p: Path(p).resolve(), required=True)
    parser.add_argument("--recovery", action="store_true")
    parser.add_argument("--only", nargs="+", choices=sorted(set(MODES[1:]+RECOVERY[1:])))
    parser.add_argument("--pressure", action="store_true")
    parser.add_argument("--calibrated", action="store_true")
    args = parser.parse_args()
    if args.calibrated:
        args.pressure = True
    if args.pressure:
        args.recovery = True
    require(args.output.is_dir() and not (args.output/"summary.json").exists(), "需要独立目录")
    modes = ("reference","dynamic") if args.calibrated else RECOVERY[:4] if args.pressure else RECOVERY if args.recovery else MODES
    require(set(args.only or ())<=set(modes[1:]),"模式与批次不匹配")
    rows = [dict(case=k, status="SKIP", backend="Qwen3 FP16 线程"+(" Direct" if k != "reference" else ""),
                 accepted_by=Counter(), warning_count=0, concurrency=2 if args.recovery and not args.pressure else 3,
                 repeats=1 if args.recovery else 5)
            for k in ("reference",*dict.fromkeys(args.only or modes[1:]))]
    here = Path(__file__).resolve()
    meta = dict(report_title="KV 第二十七批 线程预取与写入策略", expected_case_count=len(rows),
                command=shlex.join([sys.executable,*sys.argv]), git=capture(["git","rev-parse","HEAD"]),
                gpu=capture(["nvidia-smi","--query-gpu=name,uuid,driver_version","--format=csv,noheader"]),
                cuda=capture([os.environ["CUDA_HOME"]+"/bin/nvcc","--version"]), model=str(args.model),
                seed=0, warmup=1, iterations=1, repeats=5, architecture="sm_70", build_commands=[],
                source_sha256={x.name:hashlib.sha256(x.read_bytes()).hexdigest()
                               for x in (here, here.with_name("hicache_stream.cpp"), args.model/"config.json")},
                report_description="独立进程。每轮一次冷访和两组三请求，计首次提交到全部输出含 logits。计算相对同样调度下强制重算的加速比。")
    if args.recovery:
        meta.update(report_title="KV 第二十八批 正式调度抢占与恢复", warmup=0,repeats=1,
                    report_description="双请求五页池，记录重新规划和生成。后续独立访问触发首层重试与耗尽。")
    if args.pressure:
        meta.update(report_title="KV 第二十八批 三请求抢占与缺页恢复",
                    report_description="五页池同时容纳 256、128、128 三个输入，核对被抢占者的 GPU 和 CPU 页。")
    if args.calibrated:
        meta.update(report_title="KV 第二十八批 抢占后已标定选择", warmup=6,
                    report_description="预热六次，每次依次冷访、挤出、重访。三请求抢占后核对估时计数和实际回载。")
    save_report(args.output, rows, meta)
    try:
        from tokenizers import Tokenizer
        tokenizer = Tokenizer.from_file(str(args.model/"tokenizer.json"))
        build(args, meta, False, "hicache_stream.cpp", trace_transfer=True)
    except Exception:
        traceback.print_exc()
        save_report(args.output, rows, dict(meta, build_error=traceback.format_exc(), execution_complete=False))
        return 1

    refs = []
    for i, row in enumerate(rows):
        print(f"[{i+1}/{len(rows)}]", row["case"], flush=True)
        try:
            if i and rows[0]["status"] != "PASS":
                row["reason"] = "缺少无缓存基准"
            else:
                execute(args, row, tokenizer, refs)
                if i and not args.recovery:
                    baseline = "back_recompute" if row["case"] in ("back_recompute","back_longest","write_back") else "recompute"
                    if row["case"] in ("selective_recompute","write_through_selective"):
                        baseline = "selective_recompute"
                    base = next((r for r in rows if r["case"]==baseline and "median_ms" in r), None)
                    if base:
                        row.update(speedup=base["median_ms"]/row["median_ms"], relative_to=baseline)
                row["status"] = "PASS"
        except Exception:
            traceback.print_exc()
            row.update(status="FAIL", reason=traceback.format_exc())
        print(row["case"], row["status"], dict(row["accepted_by"]), row.get("median_ms"), flush=True)
        (args.output/(row["case"]+".json")).write_text(json.dumps(row, ensure_ascii=False, indent=2))
        status = save_report(args.output, rows, meta)
    print(meta["report_title"], sum(x["status"] == "PASS" for x in rows), "/", len(rows), status)
    return int(status != "PASS")


if __name__ == "__main__":
    sys.exit(main())

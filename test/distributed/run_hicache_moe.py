#!/usr/bin/env python3
"""第二十四批。Qwen1.5 MoE 独立 Attention 历史，在专家并行中重访纯 Decode 页。"""

import argparse
from collections import Counter
import heapq
import json
import math
import os
from pathlib import Path
import shlex
import sys
import traceback
from types import SimpleNamespace

from generation_alignment import compare_generation_top5
from run_hicache_dp import require, verify_process
from run_process_tp import capture, save_report
from weaveinfer import hicache
from weaveinfer.qwen_moe_process_session import QwenMoeProcessSession

PAGE = 32
TOKEN_BYTES = 24*2*16*128*2


def sample(ids, length):
    return dict(token_ids=ids, max_new_tokens=length, eos_token_ids=[], top_k=0, top_p=1.0,
                temperature=0.0, seed=20261222)


def metrics(path, n):
    result = []
    for i in range(n):
        raw = path/f"hicache-{i}.txt"
        result.append(Counter({k:int(v) for k,v in (line.split() for line in raw.read_text().splitlines())})
                      if raw.exists() else Counter())
    return result


def compact(report, tokenizer):
    # 从实际生成的整词表输出选出 5 个候选，保留稳定排序和全词表归一化因子。
    for step in report["steps"]:
        values = step.pop("logits")
        maximum = max(values)
        ids = heapq.nlargest(5,range(len(values)),key=lambda i:(values[i],-i))
        step["top5"] = dict(format="native_top5_v1", vocab_size=len(values), logits_max=maximum,
                            log_sum_exp=math.log(math.fsum(math.exp(x-maximum) for x in values)),
                            candidates=[dict(token_id=i, logit=values[i]) for i in ids])
    report["text"] = tokenizer.decode(report["token_ids"],skip_special_tokens=False)


def run(args, row, tokenizer, refs):
    graph, scope, n = row["cuda_graph"], row["scope"], row["world"]
    enabled = scope != "ref"
    cfg = hicache.startup_config(SimpleNamespace(enable_hierarchical_cache=enabled, enable_metrics=True,
                                 hicache_write_scope=scope if enabled else "prompt"), n)
    path = args.output/row["case"]
    env = hicache.worker_environment(os.environ, cfg)
    history = {}
    with QwenMoeProcessSession(args.build/"weaveinfer_moe_generate", args.build/"weaveinfer_tp_worker",
            args.model, ",".join(map(str,range(n))), path, trace=True, request_log=False, routing="round_robin",
            environment=env, cuda_graph=graph, prefix_cache=enabled, page_size=PAGE, cache_tokens=3*PAGE,
            timeout=240) as model:
        row["libraries"] = [verify_process(w["pid"], w["nccl_version"]) for w in model.ready["workers"]]
        row["config"] = cfg
        require(len(row["libraries"]) == n, "运行库数不符")
        stages = ["seed","evict","cross","cpu"]
        for stage in stages:
            for rank in range(n):
                key = f"{stage}_{rank}"
                if stage=="seed":
                    req = sample([101+rank]*PAGE,PAGE+1)
                elif stage=="evict":
                    req = sample([301+rank]*(3*PAGE-4),4)
                else:
                    target = (rank+1)%n if stage=="cross" else rank
                    req = sample(history[target]+[5],4)
                if enabled:
                    require(req == refs[key]["request"], f"{key} 与无缓存输入不同")
                before = metrics(path,n)
                out = model.generate(req)
                compact(out,tokenizer)
                stats = metrics(path,n)
                record = dict(name=key, output=out, physical=stats)
                row["observations"].append(record)
                require(out["dp_rank"]==rank and len(out["states"])==n, f"{key} 副本不符")
                for i,step in enumerate(out["steps"]):
                    require(step["execution"]==("decode_cuda_graph" if graph and i else "eager") and
                            step["attention_backend"] in ("native_paged","flashinfer_paged"), f"{key} 计算路径异常")
                if not enabled:
                    require(compare_generation_top5(out,out)["status"]=="PASS","基准无效")
                    refs[key]=out
                else:
                    check = record["comparison"] = compare_generation_top5(out,refs[key])
                    row["warning_count"] += check["warning_count"]
                    require(check["status"]=="PASS",f"{key} 生成对照失败")
                    row["accepted_by"][check["accepted_by"]] += 1
                if stage=="seed":
                    history[rank]=req["token_ids"]+out["token_ids"][:-1]
                    require(len(history[rank])==2*PAGE,"纯 Decode 页未形成")
                for i,state in enumerate(out["states"]):
                    c=state["prefix_cache"]
                    require(not state["request_active"] and not state["request_kv_bytes"] and not c["active_pages"]
                            and state["free_pages"]==3 and c["enabled"]==enabled, f"{key} 引用泄漏或开关错误")
                    if not enabled:
                        continue
                    hit = (PAGE if scope=="prompt" else 2*PAGE) if stage=="cpu" and i==rank else 0
                    delta = stats[i].copy()
                    delta.subtract(before[i])
                    require(stats[i]["capacity_bytes"]>0 and not stats[i]["offload_failures"] and
                            not stats[i]["reload_failures"], f"{key} 主机目录或传输错误")
                    require(delta["reused_tokens"]==delta["matched_tokens"]==hit and
                            delta["reload_bytes"]==hit*TOKEN_BYTES,
                            f"{key} 卡 {i} 应复用 {hit} 实际匹配/复用/字节 "
                            f"{delta['matched_tokens']}/{delta['reused_tokens']}/{delta['reload_bytes']}")
                    if i==rank:
                        require(c["last_reused_tokens"]==hit and
                                c["last_computed_tokens"]==len(req["token_ids"])-hit, f"{key} 恢复位置不符")
                    if stage=="seed":
                        expected = (PAGE if scope=="prompt" else 2*PAGE) if i==rank else 0
                        require(delta["offload_bytes"]==expected*TOKEN_BYTES,f"{key} 卡 {i} 卸载量错误 {delta}")
            print(row["case"],stage,n,"请求通过",flush=True)
        if enabled:
            model.clear_prefix_cache()
            row["cleared"] = metrics(path,n)
            require(all(not x["used_bytes"] and not x["objects"] for x in row["cleared"]), "未清空主机缓存")
    require(model._transport.process_group_reaped, "进程未回收")
    row["workers_reaped"]=True


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ("model","output","build"):
        parser.add_argument("--"+k,type=Path,required=True)
    parser.add_argument("--world",nargs="+",type=int,choices=(2,4),default=[2,4])
    parser.add_argument("--mode",nargs="+",choices=("eager","graph"),default=["eager","graph"])
    args=parser.parse_args()
    args.model,args.output,args.build=args.model.resolve(),args.output.resolve(),args.build.resolve()
    require(args.output.is_dir() and not (args.output/"summary.json").exists(),"需要独立目录")
    rows=[dict(case=f"ep{world}_{mode}_{scope}",world=world,cuda_graph=mode=="graph",scope=scope,
               status="SKIP",backend="Attention DP/EP "+mode,accepted_by=Counter(),warning_count=0,observations=[])
          for world in dict.fromkeys(args.world) for mode in dict.fromkeys(args.mode) for scope in ("ref","prompt","all")]
    meta=dict(report_title="KV 第二十四批 Attention DP/EP",expected_case_count=len(rows),model=str(args.model),
              command=shlex.join([sys.executable,*sys.argv]),git=capture(["git","rev-parse","HEAD"]),
              gpu=capture(["nvidia-smi","--query-gpu=name,uuid,driver_version","--format=csv,noheader"]),
              cuda=capture([os.environ["CUDA_HOME"]+"/bin/nvcc","--version"]),architecture="sm_70",
              warmup=0,iterations=1,repeats=1,seed=20261222,
              report_description="一页输入，一页已计算 Decode。挤出本地前缀后先跨副本访问，再回访本地。")
    save_report(args.output,rows,meta)
    try:
        from tokenizers import Tokenizer
        tokenizer=Tokenizer.from_file(str(args.model/"tokenizer.json"))
        cfg=json.loads((args.model/"config.json").read_text())
        require((cfg["num_hidden_layers"],cfg["num_key_value_heads"],cfg["hidden_size"]//cfg["num_attention_heads"])
                ==(24,16,128), "权重布局不符")
    except Exception:
        traceback.print_exc()
        save_report(args.output,rows,dict(meta,execution_complete=False,startup_error=traceback.format_exc()))
        return 1
    for i,row in enumerate(rows,1):
        print(f"[{i}/{len(rows)}]",row["case"],flush=True)
        if row["scope"]=="ref":
            ref,refs=row,{}
        try:
            if row is ref or ref["status"]=="PASS":
                run(args,row,tokenizer,refs)
                row["status"]="PASS"
            else:
                row["reason"]="对应基准失败"
        except Exception:
            row.update(status="FAIL",reason=traceback.format_exc())
            traceback.print_exc()
        row["requests"]=len(row["observations"])
        print(row["case"],row["status"],dict(row["accepted_by"]),flush=True)
        (args.output/(row["case"]+".json")).write_text(json.dumps(row,ensure_ascii=False,indent=2))
        status=save_report(args.output,rows,meta)
    return int(status!="PASS")


if __name__=="__main__":
    sys.exit(main())

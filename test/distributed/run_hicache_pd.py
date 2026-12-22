#!/usr/bin/env python3
"""第二十三批。单机 P 与 D 各用一张卡，双端独立配置，按真实服务的 CUDA IPC 完成字节核对后缀。"""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, ExitStack
from dataclasses import asdict
from http.server import ThreadingHTTPServer
import json
import os
from pathlib import Path
from queue import Queue
import secrets
import shlex
import sys
import threading
import time
import traceback
from types import SimpleNamespace
from unittest.mock import patch

from generation_alignment import compare_token_ids
from run_hicache_dp import require
from run_hicache_e2e import counters
from run_process_tp import capture, save_report
from weaveinfer import hicache
from weaveinfer.pd import service
from weaveinfer.pd.native import NativeReplica
from weaveinfer.pd.protocol import Peer, Identity, Manifest, new_id
from weaveinfer.qwen3_process_session import Qwen3ProcessSession

CASES = {f"{mode}_p{p}_d{d}": (mode,p,d) for mode in ("pull","push") for p in (0,1) for d in (0,1)}
TOKEN_BYTES = 28*2*8*128*2


def request(key):
    return dict(token_ids=[10+key]*512+[3], max_new_tokens=8, top_k=0, top_p=1.0,
                temperature=0.0, seed=0, eos_token_ids=[])


def session(args, row, device, enabled, suffix):
    config = hicache.startup_config(SimpleNamespace(enable_hierarchical_cache=bool(enabled), enable_metrics=True), 1)
    env = hicache.worker_environment(os.environ, config)
    return Qwen3ProcessSession(args.build/"weaveinfer_tp_generate", args.build/"weaveinfer_tp_worker",
                               args.model, str(device), args.output/row["case"]/suffix, timeout=120,
                               prefix_cache=bool(enabled), cuda_graph=False, page_size=128, cache_tokens=1280,
                               environment=env, request_log=False)


@contextmanager
def endpoint(side):
    # 只截取随机绑定的本地端口以便退出，HTTP 处理器、RPC、任务和 CUDA 均用正式实现。
    bound = Queue()
    errors = []

    def bind(address, handler):
        server = ThreadingHTTPServer(address, handler)
        bound.put(server)
        return server

    def listen():
        try:
            service.serve(side, "127.0.0.1", 0)
        except Exception:
            errors.append(traceback.format_exc())

    listener = threading.Thread(target=listen, daemon=True)
    with patch.object(service, "ThreadingHTTPServer", bind):
        listener.start()
        server = bound.get(timeout=10)
    try:
        yield f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        listener.join(65)
        require(not listener.is_alive() and not errors, f"控制服务未关闭 {errors}")


def execute(row, stage, mode, p, d, source, target, peers, refs):
    key = 0 if stage in ("cold","gpu","cpu") else int(stage[-1])
    q = request(key)
    id_ = Identity(new_id(), new_id(), *peers, "p_to_d", mode)
    base = dict(identity=asdict(id_), request=q, expires_at=time.time()+60)
    pb = dict(base, peer_url=target, source_url=source)
    db = dict(base, peer_url=source)
    side = d if mode == "pull" else p
    before = side.transfers.statistics()
    local = d.replicas[0].session.output
    old = counters(local)
    event = dict(stage=stage, request=q, before=before, counters_before=old)
    row["steps"].append(event)
    pair = p.pair(pb)["pair"]
    pb["pair"] = db["pair"] = pair
    if mode == "pull":
        meta = p.create(pb)
        d.create(db)
        d.pull(Manifest.from_json(json.dumps(meta["manifest"]).encode()))
    else:
        with ThreadPoolExecutor(2) as pool:
            tasks = [pool.submit(obj.create, body) for obj,body in ((p,pb),(d,db))]
            for task in tasks:
                task.result(timeout=65)
    events = event["events"] = list(d.generate(id_))
    require(events and events[-1]["event"] == "finished" and not events[-1].get("history"), "生成或历史回传异常")
    ids = [v for x in events for v in x.get("token_ids",[])]
    check = event["comparison"] = compare_token_ids(ids, refs[key], 8)
    require(check["status"]=="PASS", f"{stage} 生成对照未通过")
    row["accepted_by"][check["accepted_by"]] += 1
    pr,dr = (s.records[id_.transfer] for s in (p,d))
    deadline = time.monotonic()+6
    while time.monotonic()<deadline and not (pr.released and dr.released):
        time.sleep(.05)
    after = side.transfers.statistics()
    delta = Counter(counters(local))
    delta.subtract(old)
    copied = after["copied_bytes"]-before["copied_bytes"]
    event.update(counters_delta=dict(delta), after=after, copied=copied, local_reused=dr.local_reused,
                 p_released=pr.released, d_released=dr.released, remote_reused=pr.remote_reused,
                 error=[pr.error, dr.error], target_begin=dr.manifest.token_begin)
    print(stage,"D 本地/CPU/IPC字节", dr.local_reused, delta["reused_tokens"], copied, flush=True)
    require(not pr.error and not dr.error and pr.released and dr.released and not pr.remote_reused
            and not p.replicas[0].exports and not d.replicas[0].exports, f"{stage} 租约未清理或意外历史回传")
    expected = 512 if row["d_enabled"] and stage in ("gpu","cpu") else 0
    cpu = expected if stage=="cpu" else 0
    require(dr.local_reused == dr.manifest.token_begin == expected, f"{stage} 本地复用长度异常")
    require(copied == (513-expected)*TOKEN_BYTES, f"{stage} 后缀搬运量异常 {copied}")
    require(delta["reused_tokens"] == cpu and delta["reload_bytes"] == cpu*TOKEN_BYTES, f"{stage} CPU 回载量不符")


def run(args,row,refs):
    if row["case"] == "reference":
        with session(args,row,0,False,"ref") as ref:
            for k in range(4):
                out = ref.generate(request(k))
                require(compare_token_ids(out["token_ids"],out["token_ids"],8)["status"] == "PASS", "无效基准")
                refs[k] = out["token_ids"]
                row["steps"].append(dict(request=request(k), token_ids=refs[k]))
        require(ref.process_group_reaped, "基准未回收")
        return
    mode,pe,de = CASES[row["case"]]
    row.update(p_enabled=pe, d_enabled=de)
    cfg = json.loads((args.model/"config.json").read_text())
    require((cfg["num_hidden_layers"],cfg["num_key_value_heads"],cfg["head_dim"]) == (28,8,128), "模型布局不符")
    peers = [Peer(r, secrets.token_hex(16), "same-host") for r in ("p","d")]
    token = secrets.token_hex(24)
    with ExitStack() as stack:
        sides,urls,workers = [],[],[]
        for i, enabled in enumerate((pe,de)):
            role = ("p","d")[i]
            worker = stack.enter_context(session(args,row,i,enabled,role))
            workers.append(worker)
            replica = NativeReplica(worker,peers[i],cfg,"qwen3-1.7b")
            replica.hierarchical_cache = bool(enabled)
            side = service.Service(role,peers[i],[replica],token=token,timeout=60,long_threshold=1024,
                                   return_kv=False, routing="load")
            sides.append(side)
            urls.append(stack.enter_context(endpoint(side)))
        for stage in ("cold","gpu","evict1","evict2","evict3","cpu"):
            execute(row,stage,mode,*sides,*urls,peers,refs)
        for side, enabled, worker in zip(("p","d"), (pe,de), workers):
            physical = row[side+"_final"] = counters(worker.output)
            expected = 512 if enabled else 0
            require(physical.get("reused_tokens",0) == expected and
                    physical.get("reload_bytes",0) == expected*TOKEN_BYTES and
                    physical.get("offload_bytes",0) == 4*expected*TOKEN_BYTES and
                    not any(physical.get(k,0) for k in ("offload_failures","reload_failures")),
                    f"{side} 侧开关与实际搬运不一致 {physical}")
    row["workers_reaped"] = all(w.process_group_reaped for w in workers)
    require(row["workers_reaped"], "原生进程未回收")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("model","build","output"):
        parser.add_argument("--"+k, type=Path, required=True)
    parser.add_argument("--only",nargs="+",choices=tuple(CASES))
    args = parser.parse_args()
    args.model,args.build,args.output = args.model.resolve(),args.build.resolve(),args.output.resolve()
    require(args.output.is_dir() and not (args.output/"summary.json").exists(),"需要独立目录")
    rows = [dict(case=k, status="SKIP", steps=[], accepted_by=Counter(), backend="Qwen3 TP1 Eager"+
                 (" CUDA IPC" if k!="reference" else "")) for k in ("reference",*dict.fromkeys(args.only or CASES))]
    meta = dict(report_title="KV 第二十三批 PD 双端与后缀", expected_case_count=len(rows),model=str(args.model),
                command=shlex.join([sys.executable,*sys.argv]), git=capture(["git","rev-parse","HEAD"]),
                gpu=capture(["nvidia-smi","--query-gpu=name,uuid,driver_version","--format=csv,noheader"]),
                cuda=capture([os.environ["CUDA_HOME"]+"/bin/nvcc","--version"]), architecture="sm_70",
                warmup=0, iterations=1, repeats=1,seed=0, report_description="固定输入 513，生成 8，按实际 IPC 和回载字节校验。")
    save_report(args.output,rows,meta)
    refs = {}
    for i,row in enumerate(rows,1):
        print(f"[{i}/{len(rows)}]",row["case"],flush=True)
        try:
            if i==1 or rows[0]["status"]=="PASS":
                run(args,row,refs)
                row["status"]="PASS"
            else:
                row["reason"]="基准失败"
        except Exception:
            traceback.print_exc()
            row.update(status="FAIL",reason=traceback.format_exc())
        row["requests"]=len(row["steps"])
        print(row["case"],row["status"],dict(row["accepted_by"]),flush=True)
        (args.output/(row["case"]+".json")).write_text(json.dumps(row,ensure_ascii=False,indent=2))
        status=save_report(args.output,rows,meta)
    return int(status!="PASS")


if __name__=="__main__":
    sys.exit(main())

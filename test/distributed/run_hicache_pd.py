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
LEASES = {f"{mode}_{action}": (mode,1,1) for mode in ("pull","push") for action in ("cancel","fail")}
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


def protect(event, action, p, d, id_, start):
    # 拷贝按正式路径提交。仅延迟完成事件的可见性，以便在管理器尚持有句柄时发取消。
    owner = d if id_.mode == "pull" else p
    backend = owner.transfers.backend
    opened, polling = threading.Event(), threading.Event()
    log = event["guard"] = dict(submitted=0, retired=0, injected=False)

    def submit(copies):
        if log["submitted"] == 1 and action == "fail":
            log["injected"] = True
            raise RuntimeError("injected IPC batch failure")
        handle = backend.submit(copies)
        log["submitted"] += 1
        return handle

    def query(handle):
        polling.set()
        return opened.is_set() and backend.query(handle)

    def retire(handle):
        backend.retire(handle)
        log["retired"] += 1

    def protected():
        for obj in (p,d):
            require(not obj.records[id_.transfer].released and id_.transfer in obj.replicas[0].exports,
                    f"{obj.role} 导出提前释放")
        require(not dr.ready.is_set() and not dr.generating and not dr.generation_done and
                not dr.complete and not log["retired"], "提前就绪或读取")

    gate = SimpleNamespace(submit=submit, query=query, retire=retire, close=backend.close)
    with patch.object(owner.transfers, "backend", gate):
        try:
            start()
            pr,dr = (o.records[id_.transfer] for o in (p,d))
            require(polling.wait(10) and log["submitted"] > 0, "没有待确认的原生句柄")
            require(dr.local_reused == dr.manifest.token_begin == 512, "未发生本地恢复")
            if id_.mode == "pull":
                require(pr.readers == 1, "缺少拉取租约")
            protected()
            if action == "cancel":
                log["cancel"] = d.cancel(id_)
            else:
                require(log["injected"] and log["submitted"] == 1, "未触发部分提交失败")
            protected()
            log["protected"] = True
        finally:
            opened.set()
        require(dr.ready.wait(10) and dr.error and not dr.generation_done, "缺少异常结束或意外生成")
        log["error"] = dr.error
        log["state"] = owner.transfers.status(id_).value
        require(log["state"] == ("cancelled" if action == "cancel" else "failed"), "传输终态不符")
        if action == "fail":
            require("injected IPC batch failure" in dr.error, "异常来源不符")
        again = log["repeat_cancel"] = d.cancel(id_)
        deadline = time.monotonic()+5
        while not (pr.released and dr.released) and time.monotonic()<deadline:
            time.sleep(.02)
        require(pr.released and dr.released and not pr.readers and log["retired"] == log["submitted"]
                and not p.replicas[0].exports and not d.replicas[0].exports, f"传输未清理 {log}")
        log["released"] = True
        if action == "cancel":
            require(not log["cancel"]["drained"] and again["drained"], "取消排空状态不符")
    print("异常交接",action,log["state"],"提交和回收",log["submitted"],log["retired"],flush=True)


def execute(row, stage, mode, p, d, source, target, peers, refs):
    key = int(stage[-1]) if stage.startswith("evict") else 0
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
    def start():
        if mode == "pull":
            meta = p.create(pb)
            d.create(db)
            d.pull(Manifest.from_json(json.dumps(meta["manifest"]).encode()))
        else:
            with ThreadPoolExecutor(2) as pool:
                tasks = [pool.submit(obj.create, body) for obj,body in ((p,pb),(d,db))]
                for task in tasks:
                    task.result(timeout=65)

    if stage in ("cancel","fail"):
        protect(event,stage,p,d,id_,start)
        event["after"] = side.transfers.statistics()
        now = counters(local)
        require(now["reused_tokens"]-old.get("reused_tokens",0)==512 and
                now["reload_bytes"]-old.get("reload_bytes",0)==512*TOKEN_BYTES, "非真实 CPU 重访")
        event["counters_after"] = now
        return
    start()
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
    if stage=="recover":
        expected = dr.local_reused
        require(expected in (512,0), "异常后发生非预期前缀匹配")
    cpu = expected if stage=="cpu" else 0
    require(dr.local_reused == dr.manifest.token_begin == expected, f"{stage} 本地复用长度异常")
    require(copied == (513-expected)*TOKEN_BYTES, f"{stage} 后缀搬运量异常 {copied}")
    if stage=="recover":
        cpu = delta["reused_tokens"]
        require(cpu in (0,expected), "恢复请求回载范围异常")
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
    mode,pe,de = (LEASES if args.leases else CASES)[row["case"]]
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
        last = [row["case"].split("_")[-1],"recover"] if args.leases else ["cpu"]
        for stage in ["cold","gpu","evict1","evict2","evict3",*last]:
            execute(row,stage,mode,*sides,*urls,peers,refs)
        for side, enabled, worker in zip(("p","d"), (pe,de), workers):
            physical = row[side+"_final"] = counters(worker.output)
            if args.leases:
                require(physical["reused_tokens"]>=512 and not physical.get("reload_failures",0),
                        "本地重访计数不符")
                continue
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
    parser.add_argument("--leases",action="store_true")
    parser.add_argument("--only",nargs="+",choices=(*CASES,*LEASES))
    args = parser.parse_args()
    args.model,args.build,args.output = args.model.resolve(),args.build.resolve(),args.output.resolve()
    require(args.output.is_dir() and not (args.output/"summary.json").exists(),"需要独立目录")
    selected = LEASES if args.leases else CASES
    require(set(args.only or ()) <= selected.keys(), "用例与批次不符")
    rows = [dict(case=k, status="SKIP", steps=[], accepted_by=Counter(), backend="Qwen3 TP1 Eager"+
                 (" CUDA IPC" if k!="reference" else "")) for k in ("reference",*dict.fromkeys(args.only or selected))]
    meta = dict(report_title="KV 第二十三批 PD 双端与后缀", expected_case_count=len(rows),model=str(args.model),
                command=shlex.join([sys.executable,*sys.argv]), git=capture(["git","rev-parse","HEAD"]),
                gpu=capture(["nvidia-smi","--query-gpu=name,uuid,driver_version","--format=csv,noheader"]),
                cuda=capture([os.environ["CUDA_HOME"]+"/bin/nvcc","--version"]), architecture="sm_70",
                warmup=0, iterations=1, repeats=1,seed=0, report_description="固定输入 513，生成 8，按实际 IPC 和回载字节校验。")
    if args.leases:
        meta.update(report_title="KV 第二十五批 PD 交接占用保护",
                    report_description="延迟完成查询，检查取消、第二批提交失败及随后正常生成。")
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

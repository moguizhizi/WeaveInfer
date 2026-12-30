#!/usr/bin/env python3
"""M3 正式 HTTP 服务持续负载，在相同的排空点对照进程资源和逐请求归还证据。"""

import json
import os
import shutil
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

from run_qwen3_http import call, stream_call, verify_stream_error
from run_qwen35_batch import run_suite
from run_qwen35_graph import require
from weaveinfer.qwen3_process_server import ChatHTTPServer, ChatService
from weaveinfer.qwen3_process_session import Qwen3ProcessSession


@contextmanager
def endpoint(args, directory, world, row, *, request_log, snapshot_tokens=None, max_context_length=-1,
             environment=None, worker_recovery=False):
    """/** 建立独占的正式常驻会话和本地 HTTP 端口，在模型卸载后逐卡检查退出情况。 */"""
    from transformers import AutoTokenizer

    model = args.model.resolve()
    build = args.build.resolve()
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True, trust_remote_code=False)
    devices = ",".join(map(str, range(world)))
    options = row["options"] = dict(online=True, prefix_cache=True, max_batch=4, max_batched_tokens=512,
                                    chunked_prefill_size=256, request_log=request_log, timeout=180,
                                    snapshot_tokens=snapshot_tokens, max_context_length=max_context_length)
    if worker_recovery:
        options.update(worker_restart_limit=1, worker_restart_interval_ms=1000)
    with Qwen3ProcessSession(build / "weaveinfer_tp_generate", build / "weaveinfer_tp_worker",
                             model, devices, directory / "session", environment=environment, **options) as session:
        row["ready"] = session.ready
        require(session.ready["backend"] == f"qwen35_process_tp{world}_eager" and
                [w["device"] for w in session.ready["workers"]] == list(range(world)), "unexpected backend")
        service = ChatService(session, tokenizer, model, "qwen35", directory, max_inflight_requests=4,
                              request_log=request_log)
        try:
            with ChatHTTPServer(("127.0.0.1", 0), service) as server:
                thread = threading.Thread(target=server.serve_forever, kwargs=dict(poll_interval=0.01))
                thread.start()
                try:
                    yield server.server_address, service, session
                finally:
                    server.shutdown()
                    thread.join(5)
                    require(not thread.is_alive(), "HTTP thread did not stop")
        finally:
            service.close()
    require(session.process_group_reaped, "native process group not reaped")
    row["shutdown"] = session.shutdown


def payload(long_prompt, index, count, *, repetitions=None):
    """/** 各行共用固定前缀并保留独立的尾部标识，不改变服务的分词或停止规则。 */"""
    prompt = "Keep this line for context. " * (repetitions or (96 if long_prompt else 24))
    prompt += f"Start at {index + 1} and list consecutive integers up to 1000, separated by spaces."
    return dict(model="qwen35", messages=[dict(role="user", content=prompt)], temperature=0, seed=0,
                max_tokens=count, stream=True, stream_options=dict(include_usage=True))


def drain(service):
    """/** 全部客户端已收到终态，再从正式健康接口确认没有在途请求。 */"""
    state = service.health()
    require(state["status"] == "ready" and state["model_load_count"] == 1 and state["direct_submission"]
            and not state["active_request_ids"] and not state["queued_request_ids"]
            and state["inflight_requests"] == 0, f"incomplete drain {state}")


def resources(session, directory):
    """/** 只读采集服务、协调器和工作进程的 RSS、文件描述符、设备占用以及同挂载点可用空间。 */"""
    pids = [os.getpid(), session.ready["coordinator_pid"], *[w["pid"] for w in session.ready["workers"]]]
    processes = {}
    for pid in pids:
        root = Path(f"/proc/{pid}")
        rss = next(int(s.split()[1]) for s in (root / "status").read_text().splitlines() if s.startswith("VmRSS:"))
        processes[pid] = dict(rss_kib=rss, fds=len(list((root / "fd").iterdir())))
    # 容器内的进程号与驱动报告的宿主机 PID 不同。用启动时显式绑定的设备 UUID 对齐。
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
    require(len(visible) == len(session.devices) and all(uid.startswith("GPU-") for uid in visible),
            "set CUDA_VISIBLE_DEVICES to dedicated full GPU UUIDs")
    query = subprocess.check_output(["nvidia-smi", "--query-gpu=uuid,memory.used",
                                     "--format=csv,noheader,nounits"], text=True, timeout=10)
    gpu = {uid: int(mib) for uid, mib in (line.split(", ") for line in query.splitlines()) if uid in visible}
    require(len(gpu) == len(session.devices), "missing GPU telemetry")
    return dict(processes=processes, gpu_mib=gpu, disk_bytes_free=shutil.disk_usage(directory).free)


def generate(address, directory, name, prompt, cancel):
    """/** 在首个可见增量后取消指定流，其他流须收到完整且唯一的成功终态。 */"""
    def stop():
        status, body = call(address, "DELETE", "/v1/requests/" + name)
        require(status == 202 and body["id"] == name and body["cancellation_requested"], "cancel not accepted")

    status, events = stream_call(address, prompt, name, directory, stop if cancel else None)
    require(status == 200 and events, f"{name}: HTTP {status}")
    if cancel:
        verify_stream_error((status, events), 499)
        return
    require(events[-1] == "[DONE]" and all(e["id"] == "chatcmpl-" + name for e in events[:-1]),
            f"{name}: missing terminal or mixed streams")
    require(events[-2]["usage"]["completion_tokens"] == prompt["max_tokens"] and
            events[-3]["choices"][0]["finish_reason"] == "length" and
            all(e["choices"][0]["finish_reason"] is None for e in events[:-3]), f"{name}: incorrect stream length")


def probe(args, directory, row, *, peer=False, seconds=1800):
    """/** 以并发 1、2、4 周期执行，排空后检查独占引用，不把可复用的前缀和常驻缓冲区当作泄漏。 */"""
    world = int(row["case"][-1])
    duration = row["target_seconds"] = seconds
    snapshots = row["snapshots"] = []
    plans = {}
    samples = []
    with endpoint(args, directory, world, row, request_log=True) as (address, service, session), \
            ThreadPoolExecutor(max_workers=4) as pool:
        session.load_observer = samples.append
        start = time.monotonic()
        cycle = 0
        next_sample = 0
        while time.monotonic() - start < duration:
            for width in (1, 2, 4):
                samples.clear()
                tasks = []
                for index in range(width):
                    name = f"cycle{cycle}_batch{width}_row{index}"
                    cancel = width == 4 and index == cycle % 4
                    long_prompt = (cycle + index) % 2
                    prompt = payload(long_prompt, index, 128 if cancel else 16)
                    # 服务与负载驱动在同一进程，只保留重建参数，避免重复保存长输入推高 RSS。
                    plans[name] = (long_prompt, index, cancel)
                    tasks.append(pool.submit(generate, address, directory, name, prompt, cancel))
                for task in tasks:
                    task.result()
                drain(service)
                require(samples and max(samples, key=lambda s: s["sampled_at"])["kv_cache_usage"] == 0,
                        f"active KV after drain: {samples[-1:]}")
            cycle += 1
            elapsed = time.monotonic() - start
            if elapsed >= next_sample or elapsed >= duration:
                sample = resources(session, directory)
                sample.update(cycle=cycle, requests=len(plans), elapsed_s=elapsed)
                snapshots.append(sample)
                with (directory / "resources.jsonl").open("a") as out:
                    print(json.dumps(sample), file=out)
                print(json.dumps(sample), flush=True)
                next_sample = elapsed + 30
        row.update(requests=len(plans), elapsed_s=time.monotonic() - start, cancellations=cycle)
    return (plans,)


def audit(directory, plans, row):
    """/** 按提交标识核对每次交付、缓存命中和终止记录，趋势数据由本轮验收时复核。 */"""
    seen = set()
    hits = tokens = 0
    for path in directory.glob("http-*.json"):
        event = json.loads(path.read_text())
        name = event["id"]
        require(name in plans and event["uuid"] not in seen, f"unknown or duplicate submission {name}")
        long_prompt, index, cancelled = plans.pop(name)
        prompt = payload(long_prompt, index, 128 if cancelled else 16)
        seen.add(event["uuid"])
        native = json.loads((directory / "session" / f"request-{event['native_id']:06d}.response.json").read_text())
        require(native["uuid"] == event["uuid"] and event["request"] == prompt and
                event["status"] == (499 if cancelled else 200), f"wrong request {name}")
        if cancelled:
            require(native.get("cancelled") is True and "error" in event["response"], f"wrong cancellation {name}")
            continue
        frames = json.loads((directory / (name + ".sse.json")).read_text())["events"]
        text = "".join(f["choices"][0]["delta"].get("content", "") for f in frames[:-2])
        result = event["response"]
        require(text and text == result["choices"][0]["message"]["content"] and
                result["usage"] == frames[-2]["usage"] and len(native["token_ids"]) == prompt["max_tokens"],
                f"delivery mismatch {name}")
        hits += int(native["restored_tokens"] > 0)
        tokens += len(native["token_ids"])
    row.update(prefix_hits=hits, generated_tokens=tokens)
    require(not plans and hits and row["elapsed_s"] >= row["target_seconds"] and len(row["snapshots"]) >= 2,
            "missing request, repeated prefix or duration")


if __name__ == "__main__":
    worlds = {f"soak_tp{world}": world for world in (1, 2, 4)}
    raise SystemExit(run_suite("常驻服务交替负载及排空", (), (), tuple(worlds), None, audit,
                               device_worlds=worlds, device_backend="Qwen3.5 HTTP/Eager", probe=probe))

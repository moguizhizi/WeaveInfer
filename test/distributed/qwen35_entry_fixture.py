#!/usr/bin/env python3
"""只为进程入口测试模拟原生应答，协调器和工作进程使用独立的真实 PID。"""

import json
import os
from pathlib import Path
import socket
import struct
import subprocess
import sys


def send(channel, message):
    """/** 将本次模拟的 JSON 应答按常驻会话格式封装。 */"""
    data = json.dumps(message).encode()
    channel.sendall(struct.pack("!I", len(data)) + data)


def serve(args, report):
    """/** 按原始请求标识返回单个固定 Token，或等待 Python 入口完成收尾。 */"""
    cache = [dict(active=False, tokens=0, capacity=0, device_bytes=0)]
    with socket.socket(fileno=int(args["--session-fd"])) as channel:
        send(channel, dict(report, event="ready", protocol=1, model_load_count=1, cache=cache,
                           token_events=True, cancellation="request_id_datagram"))
        with channel.makefile("rb") as reader:
            while header := reader.read(4):
                data = json.loads(reader.read(struct.unpack("!I", header)[0]))
                if data["op"] == "shutdown":
                    if Path(args["--model"]).name == "switched_worker":
                        report["workers"][0]["pid"] += 10000000
                    send(channel, dict(report, event="shutdown", id=data["id"], cache_after_unload=cache,
                                       shutdown_complete=True))
                    return
                if data["op"] != "generate" or data["request"]["max_new_tokens"] != 1:
                    raise ValueError("unexpected test operation")
                case = Path(args["--model"]).name
                if case.startswith("cleanup_"):
                    info = dict(uuid=data["uuid"], generation="1", finish_reason="cancelled", error="release rejected")
                    result = dict(report, event="result", id=data["id"], uuid=data["uuid"], status="FAIL",
                                  cancelled=True, error="generation cancelled", request_cleanup=info, reusable=False)
                    if case == "cleanup_after_eos":
                        info["finish_reason"] = "eos"
                        result.update(cancelled=False, error=info["error"])
                    elif case == "cleanup_after_error":
                        info["finish_reason"] = "error"
                        result.update(cancelled=False, error="observer stopped")
                    elif case == "cleanup_wrong_uuid":
                        info["uuid"] = "11112233445546778899aabbccddeeff"
                    elif case == "cleanup_zero":
                        info["generation"] = "0"
                    elif case == "cleanup_overflow":
                        info["generation"] = str(1 << 64)
                    elif case == "cleanup_missing_error":
                        del info["error"]
                    elif case == "cleanup_reason":
                        info["finish_reason"] = "none"
                    elif case == "cleanup_reusable":
                        result["reusable"] = True
                    elif case == "cleanup_conflict":
                        result["cancelled"] = False
                    send(channel, result)
                    return
                send(channel, dict(report, event="result", id=data["id"], uuid=data["uuid"], request=data["request"],
                                   token_ids=[3], finish_reason="length", reusable=True, cache_after_generate=cache))


def main():
    """/** 核对入口下发的真实参数，使用继承进程组的子进程模拟 Worker。 */"""
    args = dict(zip(sys.argv[1::2], sys.argv[2::2]))
    if args.get("--model-type") != "qwen3_5" or args["--devices"] != "0":
        raise ValueError("unexpected executor or devices")
    model = Path(args["--model"])
    with subprocess.Popen([sys.executable, "-c", "import sys; sys.stdin.buffer.read()"], stdin=subprocess.PIPE) as child:
        report = dict(status="PASS", backend="qwen35_process_tp1_eager", execution="eager", model_type="qwen3_5",
                      gpu_memory_utilization=args.get("--gpu-memory-utilization", "0.90"),
                      coordinator_pid=os.getpid(), workers=[dict(rank=0, device=0, pid=child.pid, gpu="fixture")])
        mode = args.get("--schedule-mode", "offline")
        tokens = int(args.get("--max-batched-tokens", 2048 if mode == "online" else 8192))
        batch = int(args.get("--max-batch", min(256, tokens)))
        report["startup_candidate"] = dict(mode=mode, device_total_bytes=str(24 << 30), max_batch=batch,
                                           max_batched_tokens=tokens)
        if model.name == "adjust_session":
            report["chunked_prefill_size"] = 2048
            report["startup_attempts"] = [
                dict(max_batch=1, max_batched_tokens=tokens, prefill_limit=2048, worker_pid=child.pid + 1,
                     status="capacity", reason="simulated warmup capacity"),
                dict(max_batch=1, max_batched_tokens=1024, prefill_limit=1024, worker_pid=child.pid, status="ready")]
        (model / "started.json").write_text(json.dumps(report))
        if model.name == "ratio_missing":
            report.pop("gpu_memory_utilization")
        if model.name == "same_pid":
            report["workers"][0]["pid"] = os.getpid()
        if model.name in ("wrong_coordinator", "single_wrong_coordinator"):
            report["coordinator_pid"] = child.pid
        if "--session-fd" in args:
            serve(args, report)
        else:
            request = json.loads(Path(args["--request"]).read_text())
            print(json.dumps(dict(report, request=request, token_ids=[3], finish_reason="length",
                                  shutdown_complete=True)))


if __name__ == "__main__":
    main()

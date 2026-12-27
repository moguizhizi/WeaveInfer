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


def concurrent(channel, model, report, cache):
    """/** 收齐两个生成命令才回包，故意打乱应答顺序。未正确关联的取消直接使夹具失败。 */"""
    case = model.name
    ready = dict(report, event="ready", protocol=1, model_load_count=1, cache=cache,
                 token_events=True, cancellation="request_id_datagram",
                 session_multiplex=True if case == "mux_bad_capability" else 1)
    if case.startswith("mux_round_") and case != "mux_round_no_kv":
        ready["kv_capacity"] = dict(page_tokens=128, max_available_pages=16)
    if case == "mux_round_no_mux":
        ready["session_multiplex"] = 0
    send(channel, ready)
    with channel.makefile("rb") as reader:
        def receive():
            size = struct.unpack("!I", reader.read(4))[0]
            return json.loads(reader.read(size))

        a = receive()
        (model / "first").touch()
        b = receive()
        if (a["op"], a["id"], b["op"], b["id"]) != ("generate", 1, "generate", 2) or a["uuid"] == b["uuid"]:
            raise ValueError("expected two distinct requests")
        if case == "mux_disconnect":
            return
        if case.startswith("mux_round_policy"):
            if any("priority" in data["request"] for data in (a, b)):
                raise ValueError("priority must stay outside model inputs")
            values = {data["request"]["token_ids"][0]: data.get("priority") for data in (a, b)}
            (model / "priorities.json").write_text(json.dumps(values))

        def token(data):
            return dict(id=data["id"], uuid=data["uuid"], event="token", index=0,
                        token_id=data["request"]["token_ids"][0] + 1)

        def success(data):
            return dict(report, event="result", id=data["id"], uuid=data["uuid"], request=data["request"],
                        token_ids=[token(data)["token_id"]], finish_reason="length",
                        reusable=True, cache_after_generate=cache)

        if case in ("mux_wrong_id", "mux_wrong_uuid", "mux_bad_index", "mux_bad_result"):
            bad = dict(mux_wrong_id=dict(id=3), mux_wrong_uuid=dict(uuid=a["uuid"]),
                       mux_bad_index=dict(index=1), mux_bad_result=dict(event="result", uuid=a["uuid"]))
            send(channel, dict(token(b), **bad[case]))
            reader.read(1)
            return
        if a.get("stream_tokens"):
            send(channel, token(a))
        if b.get("stream_tokens") and case not in ("mux_cancel", "mux_reject"):
            send(channel, token(b))
        if case in ("mux_cancel", "mux_observer", "mux_reject"):
            cancel = case != "mux_reject"
            if cancel and receive() != dict(id=2, op="cancel", uuid=b["uuid"]):
                raise ValueError("cancel must only target B")
            steps = [dict(token_id=token(b)["token_id"])] if case == "mux_observer" else []
            send(channel, dict(report, event="result", id=2, uuid=b["uuid"], status="FAIL", reusable=True,
                               steps=steps, error=case, cancelled=cancel, cache_after_error=cache))
        else:
            send(channel, success(b))
        send(channel, success(a))
        if receive() != dict(op="shutdown", id=3):
            raise ValueError("shutdown sequence or unexpected cancel")
        if case == "mux_round_changed":
            report.pop("continuous_batching")
        if case == "mux_round_policy_changed":
            report["admission_policy"]["lookahead"] += 1
        send(channel, dict(report, event="shutdown", id=3, cache_after_unload=cache, shutdown_complete=True))


def serve(args, report):
    """/** 按原始请求标识返回单个固定 Token，或等待 Python 入口完成收尾。 */"""
    cache = [dict(active=False, tokens=0, capacity=0, device_bytes=0)]
    with socket.socket(fileno=int(args["--session-fd"])) as channel:
        if Path(args["--model"]).name.startswith("mux_"):
            return concurrent(channel, Path(args["--model"]), report, cache)
        case = Path(args["--model"]).name
        capability = {}
        if case.startswith("kv_http_") and case != "kv_http_legacy":
            pages = 16.0 if case == "kv_http_bad_limit" else (48 if case == "kv_http_large" else 16)
            capability = dict(session_multiplex=1, kv_capacity=dict(page_tokens=128, max_available_pages=pages))
        send(channel, dict(report, event="ready", protocol=1, model_load_count=1, cache=cache,
                           token_events=True, cancellation="request_id_datagram", **capability))
        with channel.makefile("rb") as reader:
            while header := reader.read(4):
                data = json.loads(reader.read(struct.unpack("!I", header)[0]))
                if data["op"] == "shutdown":
                    if Path(args["--model"]).name == "switched_worker":
                        report["workers"][0]["pid"] += 10000000
                    send(channel, dict(report, event="shutdown", id=data["id"], cache_after_unload=cache,
                                       shutdown_complete=True))
                    return
                if case.startswith("kv_http_") and data["id"] == 1 and case not in ("kv_http_equal", "kv_http_legacy"):
                    result = dict(report, event="result", id=data["id"], uuid=data["uuid"], status="FAIL",
                                  reusable=True, steps=[], cancelled=False, admitted=False, cache_after_error=cache,
                                  error="kv_cache_capacity_exceeded")
                    evidence = dict(input_tokens=2049, required_pages=17, max_available_pages=16,
                                    max_supported_input_tokens=2048)
                    if case == "kv_http_context":
                        result["error"] = "invalid request length"
                    elif case != "kv_http_missing":
                        if case == "kv_http_large":
                            evidence.update(input_tokens=8192, required_pages=64, max_available_pages=48,
                                            max_supported_input_tokens=6144)
                        if case == "kv_http_wrong_pages":
                            evidence["max_available_pages"] = 15
                        if case == "kv_http_wrong_demand":
                            evidence["required_pages"] = 16
                        if case == "kv_http_wrong_length":
                            evidence["input_tokens"] = 2050
                        if case == "kv_http_non_integer":
                            evidence["required_pages"] = 17.0
                        if case == "kv_http_spurious":
                            evidence.update(input_tokens=2048, required_pages=16)
                        result["kv_rejection"] = evidence
                    send(channel, result)
                    continue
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
        if model.name.startswith("mux_round_"):
            report["continuous_batching"] = 1
            report["chunked_prefill_size"] = 2048
            report["startup_attempts"] = [
                dict(max_batch=min(16, batch), max_batched_tokens=tokens, prefill_limit=min(2048, tokens),
                     worker_pid=child.pid, status="ready")]
        if model.name.startswith("mux_round_policy"):
            if "WEAVEINFER_PRIORITY_API_KEY" in os.environ:
                raise ValueError("unexpected service credential in child")
            if model.name != "mux_round_policy_missing":
                report["admission_policy"] = dict(policy=args["--scheduling-policy"],
                    lookahead=int(args["--admission-lookahead"]), protection_ms=int(args["--waiting-protection-ms"]))
                if model.name == "mux_round_policy_bool":
                    report["admission_policy"]["lookahead"] = False
                if model.name == "mux_round_policy_fcfs":
                    report["admission_policy"]["policy"] = "fcfs"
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

#!/usr/bin/env python3
"""M3 固定输入的正式 HTTP 服务冷暖对照，保留客户端原始 SSE 时间和实际命中位置。"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import http.client
import json
from pathlib import Path
import shlex
import statistics
import sys
import threading
import time

from run_process_tp import capture, save_report
from run_qwen3_http import read_event
from run_qwen35_graph import require
from run_service_soak import drain, endpoint, payload

REPEATS = 5
OUTPUT = 16
SNAPSHOT_TOKENS = 256


def send(address, name, data, gate):
    """/** 计时从客户端发出请求到收到 DONE，保存片段到达时间，校验和文件写入留在窗口外。 */"""
    conn = http.client.HTTPConnection(*address, timeout=120)
    headers = {"Content-Type": "application/json", "X-Request-ID": name}
    frames = []
    try:
        gate.wait()
        start = time.monotonic_ns()
        conn.request("POST", "/v1/chat/completions", data, headers)
        response = conn.getresponse()
        if response.status != 200:
            raise RuntimeError(f"{name}: HTTP {response.status} {response.read()[:512]}")
        while True:
            event = read_event(response)
            stamp = time.monotonic_ns()
            if event is None:
                break
            frames.append((stamp, event))
        return dict(id=name, uuid=response.getheader("X-Submission-ID"), start=start, frames=frames)
    finally:
        conn.close()


def validate(result, native, cache):
    """/** 核对终态、实际缓存命中与分词数，按真实输出数量计算首个非空片段到最后一个的平均间隔。 */"""
    name = result["id"]
    frames = result["frames"]
    require(frames and frames[-1][1] == "[DONE]" and
            all(e.get("id") == "chatcmpl-" + name for _, e in frames[:-1]), "SSE delivery")
    content = [(t, e["choices"][0]) for t, e in frames[:-2]]
    require(content[-1][1]["finish_reason"] == "length" and
            all(e["finish_reason"] is None for _, e in content[:-1]), "wrong finish")
    times = [t for t, e in content if e["delta"].get("content")]
    require(len(times) >= 2, "insufficient timing evidence")
    usage = frames[-2][1]["usage"]
    require(usage["completion_tokens"] == OUTPUT and len(native["token_ids"]) == OUTPUT and
            native["uuid"] == result["uuid"] and native["status"] == "PASS", "wrong generation")
    restored = native["restored_tokens"]
    result.update(end=frames[-1][0], restored_tokens=restored, tokens=native["token_ids"],
                  prompt=native["request"]["token_ids"], ttft_ms=(times[0] - result["start"]) / 1e6,
                  tpot_ms=(times[-1] - times[0]) / (OUTPUT - 1) / 1e6)
    require(len(result["prompt"]) == usage["prompt_tokens"], "input length")
    expected = (len(result["prompt"]) - 1) // SNAPSHOT_TOKENS * SNAPSHOT_TOKENS if cache == "warm" else 0
    require(restored == expected and (cache == "cold" or expected > 0),
            f"{name}: expected {expected} restored tokens, got {restored}")


def measure(address, service, session, pool, row, inputs, replies, iteration):
    """/** 冷测前清理，再对相同输入立即暖测。只读已完成的回执，不改变请求、调度或结果。 */"""
    cache = row["cache_state"]
    if cache == "cold":
        session.clear_prefix_cache()
    replies.clear()
    gate = threading.Barrier(len(inputs), timeout=10)
    jobs = [pool.submit(send, address, f"{row['case']}_{iteration}_{i}", data, gate)
            for i, data in enumerate(inputs)]
    samples = [job.result() for job in jobs]
    drain(service)
    run = dict(requests=samples, iteration=iteration)
    row["samples"].append(run)
    require(len(replies) == len(samples), "submission count")
    errors = []
    for result in samples:
        try:
            validate(result, replies[result["uuid"]], cache)
        except (ValueError, KeyError, IndexError) as exc:
            errors.append(f"{result['id']}: {exc}")
    require(not errors, " / ".join(errors))
    run["elapsed_ms"] = (max(r["end"] for r in samples) - min(r["start"] for r in samples)) / 1e6
    if len(samples) > 1:
        require(max(r["start"] for r in samples) < min(r["end"] for r in samples), "requests did not overlap")
    return [(r["prompt"], r["tokens"]) for r in samples]


def summarize(row):
    """/** 预热不进入统计。延迟按一批请求的共同时间窗口，吞吐量按五轮总量与总时长计算。 */"""
    records = row["samples"][1:]
    require(len(records) == REPEATS, "incomplete measurement")
    durations = [r["elapsed_ms"] for r in records]
    requests = [req for run in records for req in run["requests"]]
    lengths = {len(s["prompt"]) for s in requests}
    require(len(lengths) == 1, f"inconsistent input lengths {lengths}")
    seconds = sum(durations) / 1000
    row.update(requests=len(requests), failed_requests=0, elapsed_s=seconds, prompt_length=lengths.pop(),
               output_tokens=OUTPUT, generated_tokens=len(requests) * OUTPUT,
               goodput_requests_s=len(requests) / seconds, tokens_per_second=len(requests) * OUTPUT / seconds,
               prefix_hits=sum(s["restored_tokens"] > 0 for s in requests), repeats=REPEATS,
               median_ms=statistics.median(durations), p95_ms=statistics.quantiles(durations, n=100, method="inclusive")[94],
               cv=statistics.pstdev(durations) / statistics.mean(durations))
    for label, values in [("ttft", [s["ttft_ms"] for s in requests]), ("tpot", [s["tpot_ms"] for s in requests])]:
        row[label + "_median_ms"] = statistics.median(values)
        row[label + "_p95_ms"] = statistics.quantiles(values, n=100, method="inclusive")[94]
        row[label + "_cv"] = statistics.pstdev(values) / statistics.mean(values)
    row["status"] = "PASS"


def compare(args, output, rows, meta):
    """/** 一个常驻会话内配对相同前缀。按回执保存实际命中，避免将不同缓存状态计为相对加速。 */"""
    # 剩余预算会缩小首块。固定快照边界，避免同一并发量下的暖测混入未命中请求。
    with endpoint(args, output, args.world, meta, request_log=False,
                  snapshot_tokens=SNAPSHOT_TOKENS) as (address, service, session), \
            ThreadPoolExecutor(max_workers=4) as pool:
        original = session.generate
        replies = {}

        def observed(*positional, **options):
            result = original(*positional, **options)
            replies[result["uuid"]] = result
            return result

        # 仅保留返回对象引用，客户端收到终态后再取原始 Token 和命中位置。
        session.generate = observed
        for size, repetitions in (("short", 48), ("long", 96)):
            for width in (1, 4):
                bodies = []
                for i in range(width):
                    request = payload(True, i, OUTPUT, repetitions=repetitions)
                    message = request["messages"][0]
                    # 头部区分各行，避免同批其他请求先写入相同前缀。
                    message["content"] = f"Row {i}. " + message["content"]
                    bodies.append(json.dumps(request).encode())
                pair = [dict(case=f"tp{args.world}_{size}_output{OUTPUT}_{cache}_c{width}",
                             status="FAIL", backend=session.ready["backend"], concurrency=width,
                             cuda_graph=False, cache_state=cache, samples=[]) for cache in ("cold", "warm")]
                rows.extend(pair)
                reference = None
                try:
                    for i in range(REPEATS + 1):
                        for row in pair:
                            observed_sequence = measure(address, service, session, pool, row, bodies, replies, i)
                            if reference is None:
                                reference = observed_sequence
                            require(reference == observed_sequence, f"changed inputs or outputs: {row['case']} repeat {i}")
                    for row in pair:
                        summarize(row)
                        print(row["case"], row["prompt_length"], row["median_ms"], row["tokens_per_second"], flush=True)
                except Exception as exc:
                    row.update(status="FAIL", reason=str(exc))
                    raise
                save_report(output, rows, meta)
        require(not any(output.glob("http-*.json")) and not any((output / "session").glob("request-*")),
                "per-request logging enabled during measurement")


def main():
    """/** 使用已有设备产物运行独立的八种配置，任何测量或进程退出异常均保存部分证据并失败。 */"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--architecture", required=True)
    parser.add_argument("--world", type=int, required=True, choices=(1, 2, 4))
    args = parser.parse_args()
    out = args.output.resolve()
    if not out.is_dir() or (out / "summary.json").exists():
        parser.error("需要独立输出目录")
    meta = dict(report_title="M3 常驻 HTTP 端到端测量", expected_case_count=8,
                report_description="冷暖各自报告绝对耗时。窗口为首个请求发出到最后一个 DONE。TPOT 使用实际生成数。",
                git=capture(["git", "rev-parse", "HEAD"]), command=shlex.join([sys.executable, *sys.argv]),
                architecture=args.architecture, warmup=1, iterations=1, repeats=REPEATS, seed=0,
                gpu=capture(["nvidia-smi", "--query-gpu=name,uuid", "--format=csv,noheader"]),
                cuda=capture(["nvcc", "--version"]))
    rows = []
    try:
        compare(args, out, rows, meta)
    except Exception:
        import traceback
        traceback.print_exc()
        pending = [row for row in rows if row["status"] != "PASS"]
        if not pending:
            pending = [dict(case="service", backend="Qwen3.5 HTTP", status="FAIL")]
            rows.extend(pending)
        failed = next((row for row in pending if "reason" in row), pending[0])
        failed["reason"] = traceback.format_exc()
        for row in pending:
            if row is not failed:
                row.update(status="SKIP", reason="paired measurement incomplete")
    return int(save_report(out, rows, meta) != "PASS")


if __name__ == "__main__":
    raise SystemExit(main())

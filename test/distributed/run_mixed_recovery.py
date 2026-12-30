#!/usr/bin/env python3
"""第 21 组。对同一常驻进程组内进度不同的流式、非流式生成注入一次 Worker 退出。"""

from concurrent.futures import ThreadPoolExecutor
import http.client
import json
import os
import threading

from run_http_admission import require
from run_inflight_recovery import TAG, check_trace
from run_qwen35_batch import run_suite
from run_service_soak import endpoint, payload
from run_worker_recovery import stop_test_worker, verify_stops, wait
from weaveinfer.worker_recovery import INTERRUPTED


def chat(address, name, index, visible=None):
    """/** 通过正式 HTTP 入口读取完整响应。首段非空文本到达后才允许发起第二个请求。 */"""
    body = payload(False, index, 128 if name in ("stream", "json") else 12, repetitions=1)
    if visible is None:
        body.pop("stream_options")
        body["stream"] = False
    conn = http.client.HTTPConnection(*address, timeout=120)
    try:
        conn.request("POST", "/v1/chat/completions", json.dumps(body),
                     {"Content-Type": "application/json", "X-Request-ID": name})
        response = conn.getresponse()
        if visible is None:
            return response.status, json.loads(response.read())

        require(response.status == 200 and response.getheader("Content-Type", "").startswith("text/event-stream"),
                "stream never started")
        frames = []
        for line in response:
            if not line.startswith(b"data: "):
                continue
            require(line.strip() != b"data: [DONE]", "successful stream terminal after failure")
            frame = json.loads(line[6:])
            frames.append(frame)
            if "error" not in frame and frame["choices"][0]["delta"].get("content"):
                visible.set()
        return frames
    finally:
        conn.close()


def progress(output):
    """/** 按 UUID 保留调度器记录。在线观察时忽略尚未写完的最后一行。 */"""
    rows = {}
    with (output / "native.stderr.log").open(errors="replace") as log:
        for line in log:
            if line.startswith(TAG + " ") and line.endswith("\n"):
                _, uuid, gen, event, phase, start, count, _, _, end, _, token = line.split()
                rows.setdefault(uuid, []).append((int(gen), event, phase, int(start), int(count), int(end), int(token)))
    return rows


def interrupt(address, session, row):
    """/** 两个请求均在 Decode 且已确认步数不同后，定向终止本次专用组的末卡进程。 */"""
    output = session.output
    visible = threading.Event()
    earlier = set(progress(output))

    def both_decoding():
        traces = progress(output)
        counts = {key: sum(e[1:3] == ("sample", "decode") for e in events)
                  for key, events in traces.items() if key not in earlier}
        row["decode_at_injection"] = counts
        return len(counts) == 2 and min(counts.values()) > 0 and len(set(counts.values())) == 2

    with ThreadPoolExecutor(max_workers=2) as pool:
        stream = pool.submit(chat, address, "stream", 0, visible)
        wait(lambda: visible.is_set() or stream.done(), "first visible stream content", 30)
        require(visible.is_set() and not stream.done(), "stream ended before overlap")
        ordinary = pool.submit(chat, address, "json", 5)
        wait(lambda: both_decoding() or ordinary.done() or stream.done(), "overlapping Decode", 30)
        require(not ordinary.done() and not stream.done() and not session.worker_recovering
                and not session.coordinator_fault(), "not two healthy in-flight requests")
        row["victim"] = stop_test_worker(session)
        row["frames"] = stream.result()
        row["http_status"], row["error"] = ordinary.result()


def probe(args, directory, row, *, peer=False):
    """/** 使用实际分词、组批、故障重建和退出路径，检查重建后的独立提交。 */"""
    tp = int(row["case"][-1])
    env = dict(os.environ, WEAVEINFER_GENERATION_PROGRESS_TRACE="1")
    with endpoint(args, directory, tp, row, request_log=True, environment=env,
                  worker_recovery=True) as (address, service, session):
        require(service._direct and service._metrics is None, "expected multiplexed HTTP without token metrics")
        status, reference = chat(address, "reference", 9)
        require(status == 200 and reference["usage"]["completion_tokens"] > 0, "no baseline")
        interrupt(address, session, row)
        row["after"] = session.ready
        status, resumed = chat(address, "resumed", 9)
        require(status == 200 and resumed["choices"] == reference["choices"] and
                resumed["usage"] == reference["usage"] and not service._inflight, "failed to resume")

    return session.output, service.tokenizer


def audit(directory, output, tokenizer, row):
    """/** 按内部 UUID 关联两类失败，确认各自仅提交一次，流式文本与原生已提交前缀完全相符。 */"""
    before, after = row["ready"], row["after"]
    require(after["coordinator_pid"] == before["coordinator_pid"] and after["worker_epoch"] == 1 and
            after["initial_workers"] == before["workers"] and
            {w["pid"] for w in before["workers"]}.isdisjoint(w["pid"] for w in after["workers"]) and
            row["shutdown"]["shutdown_complete"] and row["shutdown"]["workers"] == after["workers"], "wrong group")
    row["forced_stops"] = verify_stops(output, before["workers"], row["victim"])
    http = [json.loads(p.read_text()) for p in directory.glob("http-*.json")]
    native = [json.loads(p.read_text()) for p in output.glob("request-*.response.json")]
    row["http"] = http
    ids = {r["id"]: r["uuid"] for r in http}
    replies = {r["uuid"]: r for r in native}
    traces = progress(output)
    require(len(native) == len(http) == len(replies) == 4 and set(ids) == {"stream", "json", "reference", "resumed"}
            and set(ids.values()) == set(replies) == set(traces) and
            all(replies[r["uuid"]]["id"] == r["native_id"] for r in http), "missing or duplicate submission")
    reference, resumed = replies[ids["reference"]], replies[ids["resumed"]]
    require(reference["workers"] == before["workers"] and resumed["workers"] == after["workers"],
            "wrong control generation")
    require(reference["request"] == resumed["request"] and reference["status"] == resumed["status"] == "PASS"
            and len(reference["token_ids"]) == reference["request"]["max_new_tokens"] == 12
            and reference["token_ids"] == resumed["token_ids"], "control request changed across recovery")

    events = [json.loads(line) for line in (output / "worker-events.jsonl").read_text().splitlines()]
    targets = {ids["stream"], ids["json"]}
    require([e["event"] for e in events] == ["worker_group_unavailable", "worker_group_ready",
            "request_recovery", "request_recovery"] and {e["uuid"] for e in events[2:]} ==
            targets == set(row["decode_at_injection"]), "wrong interruption identities")
    lengths = row["interrupted_steps"] = {}
    for name in ("stream", "json"):
        uuid = ids[name]
        result = replies[uuid]
        tokens = [s["token_id"] for s in result["steps"]]
        lengths[name] = len(tokens)
        require(result["status"] == "FAIL" and result["error"] == INTERRUPTED and "token_ids" not in result and
                result["finish_reason"] == "error" and result["workers"] == after["workers"] and
                result["worker_recovery"] == dict(kind="interrupted", generation="1", worker_epoch=1) and
                row["decode_at_injection"][uuid] < len(tokens) < 128, "bad interruption report")
        check_trace(traces[uuid], True, tokens, len(result["request"]["token_ids"]))
        require(sum(e[1:4] == ("submit", "prefill", 0) for e in traces[uuid]) == 1, "duplicate submission")
    require(lengths["stream"] > lengths["json"], "requests were not at different steps")

    frames = row["frames"]
    require(len(frames) >= 3 and frames[-1]["error"]["code"] == 503 and
            frames[-1]["error"]["message"] == INTERRUPTED and
            all(f["id"] == "chatcmpl-stream" and not f["choices"][0]["finish_reason"] for f in frames[:-1]),
            "missing or extra stream terminal")
    actual = "".join(f["choices"][0]["delta"].get("content", "") for f in frames[:-1])
    expected = tokenizer.decode([s["token_id"] for s in replies[ids["stream"]]["steps"]],
                                skip_special_tokens=True, clean_up_tokenization_spaces=False).rstrip("\ufffd")
    require(actual and actual == expected, "lost, duplicate or crossed stream output")
    require(row["http_status"] == 503 and set(row["error"]) == {"error"} and
            row["error"]["error"]["message"] == INTERRUPTED, "non-stream response returned partial output")


if __name__ == "__main__":
    raise SystemExit(run_suite("流式与非流式同组故障中断", (), (), ("mixed_tp1", "mixed_tp2"), None, audit,
                               probe=probe, device_backend="process/TP1、TP2/eager"))

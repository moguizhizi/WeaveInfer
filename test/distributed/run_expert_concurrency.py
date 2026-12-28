#!/usr/bin/env python3
"""单协调器的文本及 HTTP 并发，进程使用固定应答和独立的逐卡页数记录。"""
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import json
import sys

from run_dp_isolation import wait_for
from run_http_admission import call, payload, require, serving
from run_qwen35_batch import run_suite
from run_qwen35_dp import environment
from run_resident_load import factory
from weaveinfer.util import make_normal_llm_model

TEXT = ("sync", "stream", "mixed", "reverse")
HTTP = ("json", "sse", "limit", "cancel")
CASES = tuple("resident_load_moe_ep_pair_" + world + "_" + mode for world in ("two", "four")
              for mode in (*TEXT, *HTTP)) + tuple("resident_load_text_pair_" + mode for mode in TEXT)


def check_load(model, row, active, world):
    """/** 按接收顺序检查会话快照，后提交请求结束时，先提交的请求仍单独持页。 */"""
    expected = [int(i < active) for i in range(world)] if world > 1 else [active]

    def observed():
        workers = model.session.load_state["workers"]
        return [w["total_pages"] - w["free_pages"] for w in workers] == expected

    wait_for(observed, f"expected active pages {expected}")
    row.setdefault("snapshots", []).append(model.session.load_state)


def pair(directory, model, server, row, mode, world):
    """/** 通过正式公开接口分两次提交和逆序放行。必须先收到第二个结果，再允许第一个结果到达。 */"""
    def invoke(index):
        text = "AB"[index]
        stream = mode in ("stream", "sse") or mode == ("mixed" if index else "reverse")
        if server:
            status, value = call(server, f"job-{index}", payload(text, stream=stream))
            if status != 200 or stream:
                return status, value
            return status, value["choices"][0]["message"]["content"]
        if stream:
            return 200, "".join(model.stream_response(text, max_length=1))
        return 200, model.response(text, max_length=1)

    jobs = []
    frames = row["frames"] = []
    model.session.load_observer = lambda snapshot: None
    with ThreadPoolExecutor(max_workers=2) as executor:
        try:
            for index in range(2):
                future = executor.submit(invoke, index)
                jobs.append(future)
                path = directory / f"dev0-frame-{index + 1}.json"
                wait_for(lambda: path.exists() or future.done(), "one request blocked the other")
                if future.done():
                    raise ValueError(f"unexpected early result {future.result()}")
                frame = json.loads(path.read_text())
                frames.append(frame)
                require(frame["id"] == index + 1 and frame["stream_load"] and
                        ("deadline_ns" in frame) == bool(server), "wrong request envelope")
            require(len({f["uuid"] for f in frames}) == 2, "reused request identity")
            check_load(model, row, 2, world)
            if server:
                status, health = call(server, "health", method="GET")
                row["health"] = health
                require(status == 200 and health["direct_submission"] and health["inflight_requests"] == 2 and
                        not health["queued_request_ids"] and health["ep_size"] == world, "queued or missing HTTP job")
            if mode == "limit":
                status, error = call(server, "extra", payload())
                row["denied"] = error
                require(status == 503 and "limit" in str(error), "missing service limit")
            if mode == "cancel":
                status, result = call(server, "job-1", method="DELETE")
                require(status == 202 and result["cancellation_requested"], "cancellation rejected")
            (directory / "release-2").touch()
            second = row["second"] = jobs[1].result(timeout=4)
            require(not jobs[0].done(), "first job should still be active")
            if mode == "cancel":
                require(second[0] == 499, "cancelled job returned output")
            else:
                require(second == (200, "5"), f"wrong second response {second}")
            check_load(model, row, 1, world)
        finally:
            (directory / "release-2").touch()
            (directory / "release-1").touch()
        first = row["first"] = jobs[0].result(timeout=4)
        require(first == (200, "2"), f"wrong first response {first}")
    check_load(model, row, 0, world)
    require(not model._pending_cancels and model.state == "ready", "session not reusable")


def fixture(directory, name, row):
    """/** 仅替换 GPU 枚举、分词器与计算进程，使用正式工厂和本机 HTTP 监听。 */"""
    mode = name.rsplit("_", 1)[-1]
    world = 4 if "_four_" in name else 2 if "_two_" in name else 1
    flags = ["--attention-dp", str(world), "--ep", str(world)] if world > 1 else []
    if world == 4:
        flags.extend(["--dp-routing", "round_robin"])
    args = factory(directory, 1, *flags, moe=world > 1)
    with environment(), make_normal_llm_model(args) as model:
        model.hf_tokenizer.apply_chat_template = lambda messages, **kw: [1 if messages[0]["content"] == "A" else 3]
        model.hf_tokenizer.decode = lambda ids, **kw: ",".join(map(str, ids))
        context = serving(directory, model, 2) if mode in HTTP else nullcontext((None, None))
        with context as (_, server):
            pair(directory, model, server, row, mode, world)


if __name__ == "__main__":
    if "--fixtures-only" not in sys.argv:
        sys.exit("仅使用模拟进程")
    sys.exit(run_suite("专家组和单卡文本并发、HTTP 乱序回执", CASES, (), (), fixture, None))

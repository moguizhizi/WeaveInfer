#!/usr/bin/env python3
"""通过普通 DP 工厂启动多个独立的模拟进程组，核验设备、路由和实际返回结果。"""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import json
import os
from pathlib import Path
import sys
from threading import Event
from unittest.mock import patch

from run_dp_isolation import terminate, wait_for
from run_dp_recovery import wait_replacement
from run_http_admission import payload, require
from run_qwen35_batch import run_suite
from run_resident_load import factory, tokenizer_module
from test_parallel_config import inventory
from weaveinfer import parallel_config
from weaveinfer.process_admission import PRIORITY_KEY
from weaveinfer.qwen3_process_server import ChatService
from weaveinfer.util import make_normal_llm_model

ERRORS = {
    "legacy": "requires native load_stats=2",
    "missing": "continuous batching requires multiplex and KV capacity",
    "device": "invalid Qwen3.5 worker identity",
    "prefix": "requires a native prefix directory",
    "short": "not enough visible CUDA devices",
}
CASES = tuple("resident_load_dp_" + kind for kind in (
    "tp1", "tp2", "four", "tp1_rr", "tp2_rr", "isolated_rr", "isolated_load",
    "text", "stream", "vocab", "cache", "restart", "single_restart", "moe_single_restart",
    "shared_text", "shared_stream", "shared_http", "shared_restart", "separate_text", *ERRORS))



def environment():
    """/** 只替换硬件枚举与分词器，保留正式参数校验、进程组、会话和负载协议。 */"""
    with ExitStack() as stack:
        stack.enter_context(patch.dict(os.environ, CUDA_VISIBLE_DEVICES="3,2,1,0"))
        stack.enter_context(patch.object(parallel_config, "cuda_inventory", return_value=inventory((3, 2, 1, 0))))
        stack.enter_context(patch.dict(sys.modules, transformers=tokenizer_module()))
        return stack.pop_all()


def request():
    """/** 采用跨两页的固定输入，EOS 取自模拟模型的嵌套文本词表。 */"""
    return dict(token_ids=[1] * 129, max_new_tokens=1, top_k=0, top_p=1, temperature=0, seed=0, eos_token_ids=[15])


def check_pool(model, dp, tp, policy, row, *, moe=False):
    """/** 核实每个副本独立建组、组内 Rank 从零编号、模型与逻辑卡映射一致。 */"""
    report = row["ready"] = model.ready
    backend = "qwen35_moe_process_tp1_eager" if moe else f"qwen35_process_tp{tp}_eager"
    # 首次启动存档必须保留，重建后的实时身份由内存快照提供，另查每次恢复的记录。
    initial = row.setdefault("initial_ready", report)
    require(json.loads((model.output / "replicas.ready.json").read_text()) == initial, "wrong startup evidence")
    require(model.backend == report["backend"] == backend and report["model_load_count"] == dp and
            report["dp_routing"] == policy and len(report["replicas"]) == dp, "wrong pool identity")
    groups = set()
    for rank, entry in enumerate(report["replicas"]):
        ready = entry["ready"]
        groups.add(ready["coordinator_pid"])
        if moe:
            require(tp == 1 and ready["model_type"] == "qwen3_5_moe" and ready["execution"] == "eager",
                    "wrong MoE replica model")
        require(entry["dp_rank"] == rank and ready["model_load_count"] == 1 and ready["backend"] == backend,
                "wrong replica identity")
        require(Path(entry["output"]).is_relative_to(model.output / f"replica-{rank}"), "shared output")
        require([(w["rank"], w["device"]) for w in ready["workers"]] ==
                [(i, rank * tp + i) for i in range(tp)], "wrong device binding")
        require(all(os.getpgid(w["pid"]) == ready["coordinator_pid"] for w in ready["workers"]), "foreign worker")
    require(len(groups) == dp and len({w["pid"] for w in report["workers"]}) == dp * tp, "shared process")


def shared_text(directory, model, kind, row):
    """/**
     * 暂停第一个请求的增量解码，核对共享同一分词器的另一个入口不会同时进入模板或解码。
     * @param directory 本次模拟的模型和服务记录目录。
     * @param model 已就绪的普通 DP 模型，独立分词器对照组须能并行运行。
     * @param kind 第一个流尚未完成时提交同步、流式或 HTTP 请求。重建场景先替换首个副本。
     * @param row 保存实际输出与有无重叠访问。
     */"""
    entered, release, started, overlap = Event(), Event(), Event(), Event()
    separate = kind == "separate_text"
    if separate or kind == "shared_stream":
        # 让流在第二个副本上解码，输入分词仍使用第一个副本。
        require(model.generate(request())["dp_rank"] == 0, "unexpected first replica")
    tokenizer = model.replicas[1].hf_tokenizer if separate else model.hf_tokenizer
    template, decode = tokenizer.apply_chat_template, tokenizer.decode

    def encode(*args, **kwargs):
        if entered.is_set() and not release.is_set():
            overlap.set()
        return template(*args, **kwargs)

    def delayed(ids, **kwargs):
        if not entered.is_set():
            entered.set()
            require(release.wait(5), "decoder was not released")
        elif not release.is_set():
            overlap.set()
        return decode(ids, **kwargs)

    def second():
        if service is not None:
            job = service.submit(payload("B"))
            started.set()
            require(job.done.wait(5) and job.status == 200, "HTTP generation failed")
            return job.response["choices"][0]["message"]["content"]
        started.set()
        if kind == "shared_stream":
            return "".join(model.stream_response("B", max_length=1))
        return model.response("B", max_length=1)

    tokenizer.apply_chat_template, tokenizer.decode = encode, delayed
    # 重建后 HTTP 仍使用启动时的分词器，首个流则由替换后的副本解码。
    service = None
    if kind in ("shared_http", "shared_restart"):
        service = ChatService(model, tokenizer, directory, "fixture", directory)
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            first = pool.submit(lambda: "".join(model.stream_response("A", max_length=1)))
            try:
                require(entered.wait(5), "first stream did not reach decode")
                other = pool.submit(second)
                require(started.wait(5), "second request not submitted")
                if separate:
                    require(other.result(timeout=3) == "答", "independent tokenizer blocked by first stream")
                    row["independent_progress"] = True
                row["overlap"] = overlap.is_set() if separate else overlap.wait(0.25)
            finally:
                release.set()
            row["texts"] = [first.result(timeout=5), other.result(timeout=5)]
            require(not row["overlap"] and row["texts"] == ["答", "答"], "unsafe shared tokenizer access")
    finally:
        if service is not None:
            service.close()


def exercise(directory, model, kind, dp, tp, policy, row, *, moe=False):
    """/** 核对嵌套词表、生成回调、跨副本身份以及本地缓存清理，错误输入不得提交。 */"""
    if kind == "vocab":
        try:
            model.generate(dict(request(), token_ids=[16]))
        except ValueError as error:
            row["error"] = str(error)
            require("outside model vocabulary" in str(error) and not list(directory.glob("dev*frame-*")),
                    "bad vocabulary rejection")
        else:
            raise RuntimeError("invalid Token reached a replica")
    if kind == "text":
        row["response"] = model.response("测试", max_length=1)
        require(row["response"] == "答", "wrong decoded response")
        return

    if kind in ("restart", "shared_restart"):
        old, peers = model.replicas[0], model.replicas[1:]
        terminate(model)
        wait_replacement(model, old)
        row["recovery_file"] = str(model.output / "recovery-0-1.json")
        require(model.replicas[1:] == peers and model.replicas[0].session.devices == old.session.devices,
                "recovery moved a TP group")
        check_pool(model, dp, tp, policy, row, moe=moe)

    if kind.startswith("shared_") or kind == "separate_text":
        return shared_text(directory, model, kind, row)

    available = list(range(dp))
    if kind.startswith("isolated_"):
        # 排除中间编号，检查跨过缺口及绕回首个副本时都不会重复分发。
        terminate(model, 1)
        wait_for(lambda: model.replicas[1].session.process_group_reaped, "failed group not reaped")
        available.remove(1)

    outputs = row["outputs"] = []
    for i in range(len(available) * 2):
        tokens = []
        key = f"00000000000040008000{i:012x}"
        result = model.generate(request(), _uuid=key, on_token=tokens.append if kind == "stream" else None)
        outputs.append(result)
        rank = available[i % len(available)]
        if kind.startswith("isolated_"):
            require(result["dp_routing"]["isolated_ranks"] == [1], "wrong isolation scope")
        require(result["dp_rank"] == rank and result["token_ids"] == [3] and
                result["uuid"] == key and result["request"] == request(), "wrong request result")
        require(tokens == ([3] if kind == "stream" else []), "wrong stream")
        frame = json.loads((directory / f'dev{rank * tp}-frame-{result["id"]}.json').read_text())
        require(frame["uuid"] == key and bool(frame.get("stream_load")) == (policy == "load"),
                "wrong routing or telemetry subscription")
        if policy == "load":
            require([s["kv_cache_usage"] for s in result["load_samples"]] == [0.125, 0.0], "stale load")
    if kind == "cache":
        require([r["restored_tokens"] for r in outputs] == [0] * dp + [128] * dp, "mixed cache histories")
        row["clear"] = model.clear_prefix_cache()
        require(len(row["clear"]) == dp and all(x["status"] == "PASS" for x in row["clear"]), "cache clear failed")


def fixture(directory, name, row):
    """/** 验证正式工厂能正确接入或明确拒绝每种配置，并检查关闭时无残留进程。 */"""
    kind = name.removeprefix("resident_load_dp_")
    moe = kind.startswith("moe_")
    if moe:
        kind = kind.removeprefix("moe_")
    errors = ERRORS if not moe else dict(ERRORS, tp2="single GPU",
                                         missing="incomplete Qwen3.5 MoE resident capabilities")
    dp = 1 if kind == "single_restart" else 4 if kind == "four" or kind.startswith("isolated_") else 2
    if dp == 1:
        kind = "restart"
    tp = 3 if kind == "short" else 1 if kind.startswith("tp1") or dp == 4 else 2
    if moe and kind != "tp2":
        tp = 1
    policy = "round_robin" if dp == 1 or kind.endswith("_rr") else "prefix" if kind == "prefix" else "load"
    flags = [] if policy == "load" else ["--dp-routing", policy]
    if kind in ("cache", "prefix"):
        flags += ["--prefix-cache", "true"]
    restart = kind in ("restart", "shared_restart")
    if restart:
        flags += ["--dp-restart-limit", "1", "--dp-restart-interval-ms", "0"]
    args = factory(directory, tp, "--dp", str(dp), *flags, moe=moe)
    with environment(), patch.dict(os.environ, {PRIORITY_KEY: "fixture-only"} if restart else {}):
        if kind == "separate_text":
            sys.modules["transformers"].AutoTokenizer.from_pretrained = (
                lambda *a, **kw: tokenizer_module().AutoTokenizer.from_pretrained(*a, **kw))
        try:
            with make_normal_llm_model(args) as model:
                require(kind not in errors, "invalid group accepted")
                check_pool(model, dp, tp, policy, row, moe=moe)
                exercise(directory, model, kind, dp, tp, policy, row, moe=moe)
                if restart:
                    require(os.getenv(PRIORITY_KEY) == "fixture-only", "service lost priority authorization")
                    row["priority_key_isolated"] = True
        except (ValueError, RuntimeError) as error:
            row["error"] = str(error)
            if kind not in errors or errors[kind] not in str(error):
                raise

    if restart:
        evidence = row["recovery"] = json.loads(Path(row["recovery_file"]).read_text())
        require(evidence["installed"] and evidence["old_group_reaped"] and
                evidence["old_pid"] == row["initial_ready"]["replicas"][0]["ready"]["coordinator_pid"] and
                evidence["pid"] == row["ready"]["replicas"][0]["ready"]["coordinator_pid"] and
                evidence["pid"] != evidence["old_pid"], "wrong replacement evidence")
    started = row["processes"] = [json.loads(p.read_text()) for p in sorted(directory.glob("startup-*.json"))]
    expected = 0 if kind in ("prefix", "short") or (moe and kind == "tp2") else dp + int(restart)
    require(len(started) == expected and all(len(pids) == tp + 1 for pids in started), "wrong startup count")
    require(all(not Path(f"/proc/{pid}").exists() for group in started for pid in group), "unreaped group")


if __name__ == "__main__":
    if "--fixtures-only" not in sys.argv:
        sys.exit("仅使用本地模拟协调器")
    sys.exit(run_suite("Qwen3.5 普通 DP 启动和分发", CASES, (), (), fixture, None))

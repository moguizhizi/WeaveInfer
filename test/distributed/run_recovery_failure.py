#!/usr/bin/env python3
"""检查重建最终失败的逐请求反馈，仅使用服务入口与模拟协调器。"""

from concurrent.futures import ThreadPoolExecutor
import json
import uuid

from run_http_admission import require
from run_qwen35_batch import run_suite
from run_qwen35_dp import environment, request
from run_resident_load import factory
from weaveinfer.util import make_normal_llm_model
from weaveinfer.worker_recovery import RequestRecoveryFailed

BROKEN = dict(duplicate="invalid worker failure identity", bad_uuid="invalid worker failure identity",
              wrong_id="invalid worker failure identity", bad_count="invalid worker failure progress",
              bad_reason="invalid worker failure progress", bad_generation="invalid interrupted resource generation",
              bad_list="invalid worker failure list", bad_attempt="invalid worker failure transition")
CASES = ("mixed", "dp", "reap", "unconfirmed", *BROKEN)


def submit(model, name, index):
    """/** 为并发调用预设独立 UUID，检查每一项的原始输出和故障凭据，禁止静默重试。 */"""
    identity = str(index) + "0112233445546778899aabbccddeeff"
    assert uuid.UUID(identity).version == 4
    tokens = []
    try:
        model.generate(dict(request(), max_new_tokens=2), on_token=tokens.append, _uuid=identity)
    except RequestRecoveryFailed as error:
        detail = error.report
        require(name not in BROKEN and detail["uuid"] == identity and detail["status"] == "FAIL" and
                detail["reusable"] is False and detail["worker_epoch"] == 0 and
                detail["worker_attempts"] == (0 if name == "reap" else 2) and
                detail["streamed_token_ids"] == tokens and "token_ids" not in detail and
                "cache_after_error" not in detail, "bad terminal identity or fabricated release")
        require(tokens == {"interrupted": [3], "cleanup": [3, 4]}.get(detail["kind"], []), "lost or repeated output")
        require(detail["finish_reason"] == ("length" if detail["kind"] == "cleanup" else "error"),
                "overwrote original reason")
        if name == "unconfirmed":
            require(detail["kind"] == "unconfirmed" and "admitted" not in detail, "inferred admission")
        else:
            require(detail["step_count"] == len(tokens) and detail["generation"] == "1" and
                    detail["admitted"] == (detail["kind"] != "waiting"), "wrong retained status")
        return detail
    except RuntimeError as error:
        if name not in BROKEN or BROKEN[name] not in str(error):
            raise
        return dict(rejected=str(error), uuid=identity, tokens=tokens)
    raise AssertionError("worker failure returned success")


def fixture(directory, name, row):
    """/** 使用正式模型工厂与会话读者，验证每个等待者被唤醒、错误整帧拒绝及其他副本仍可服务。 */"""
    root = directory / ("resident_load_dp_final_" + name)
    root.mkdir()
    dp = 2 if name == "dp" else 1
    count = 4 if name in ("mixed", "duplicate") else 1
    with environment():
        config = factory(root, 1, "--dp", str(dp), "--worker-restart-limit", "2", "--worker-restart-interval-ms", "0")
        with make_normal_llm_model(config) as model:
            target = model.session if dp == 1 else model.replicas[0].session
            with ThreadPoolExecutor(max_workers=count) as pool:
                tasks = [pool.submit(submit, model, name, index + 1) for index in range(count)]
                results = row["results"] = [task.result(timeout=15) for task in tasks]
            require(len({entry["uuid"] for entry in results}) == count, "duplicate terminal delivery")
            if name == "mixed":
                require({r["id"]: r["kind"] for r in results} ==
                        {1: "waiting", 2: "prefill", 3: "interrupted", 4: "cleanup"}, "wrong progress mapping")
            if name == "dp":
                require(results[0]["dp_rank"] == 0, "wrong failed replica")
                next_result = row["healthy"] = model.generate(request())
                require(next_result["dp_rank"] == 1 and next_result["token_ids"] == [3], "healthy route lost")
            if dp == 1:
                require(model.state == "failed", "terminal connection reused")
            events = row["events"] = [json.loads(line) for line in
                                      (target.output / "worker-events.jsonl").read_text().splitlines()]
            require([e["event"] for e in events] == ["worker_group_unavailable", "worker_group_failed"],
                    "unexpected terminal event order")
        require(target.process_group_reaped, "test coordinator not reaped")


if __name__ == "__main__":
    raise SystemExit(run_suite("重建终止时逐请求交付错误", CASES, (), (), fixture, None))

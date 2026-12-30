#!/usr/bin/env python3
"""普通 DP 故障后的分组重建。只运行正式 Python 工厂和本机模拟协调器。"""

from contextlib import contextmanager
import http.client
import json
from pathlib import Path
import sys
from unittest.mock import patch

from run_dp_identity import POLICIES, records
from run_dp_isolation import terminate, wait_for
from run_http_admission import call, payload, require, serving
from run_qwen35_batch import run_suite
from test_process_dp import ProcessDPTests
from weaveinfer.parallel_config import validate_parallel_options
from weaveinfer.util import make_normal_llm_model

INVALID = {
    "missing_limit": (None, 0), "missing_interval": (1, None), "zero_limit": (0, 0),
    "negative_limit": (-1, 0), "negative_interval": (1, -1), "bool_limit": (True, 0),
    "bool_interval": (1, False), "large_interval": (1, 2**31), "single": (1, 0),
    "thread": (1, 0), "attention": (1, 0),
}
CASES = tuple(INVALID) + tuple(f"{kind}_{policy}" for policy in POLICIES
                               for kind in ("replace", "waiting", "cancel")) + (
    "http_waiting", "http_booking", "booking_round_robin", "http_cancel", "http_timeout", "http_both_exhausted",
    "http_busy", "http_completed",
    "http_partial", "http_standalone", "http_bad_device", "http_probe_timeout", "http_probe_close",
    "replace_tp2", "startup_failure", "startup_retry", "changed_model", "limit", "both_exhausted",
    "lost_cleanup", "stop_handshake", "stop_interval", "creation_error", "bad_capability", "timeout", "completed", "independent", "busy", "empty_pool")


@contextmanager
def hold_startup(folder):
    """/** 仅阻止新模拟组发回 ready，退出测试时释放所有闸门。 */"""
    (folder / "hold-restart").touch()
    try:
        yield
    finally:
        for device in range(4):
            (folder / f"release-{device}").touch()


def check_options(template, name, row):
    args = template.args()
    args.dp_restart_limit, args.dp_restart_interval_ms = INVALID[name]
    if name == "single":
        args.dp = 1
    elif name == "thread":
        args.tp_backend = "thread"
    elif name == "attention":
        args.dp, args.ep, args.attention_dp = 1, 2, 2
    try:
        validate_parallel_options(args)
    except ValueError as error:
        row["error"] = str(error)
        require("restart" in str(error), "rejected for unrelated option")
        return
    raise AssertionError("invalid recovery policy accepted")


def wait_replacement(model, old, rank=0):
    wait_for(lambda: model.replicas[rank] is not old, "replacement did not become available")
    require(old.session.process_group_reaped and model.replicas[rank].state == "ready", "replaced before cleanup")
    require(all(not Path(f"/proc/{w['pid']}").exists() for w in old.ready["workers"]), "old workers survived")
    require(model.ready["replicas"][rank]["ready"] == model.replicas[rank].ready, "stale ready snapshot")


def replace_case(model, template, row):
    """/** 在候选组只完成进程创建时验证隔离，再核对正式生成、设备与旧代观察者。 */"""
    old, peer = model.replicas
    with hold_startup(template.model):
        terminate(model)
        gate = template.model / "launch-0.json"
        wait_for(gate.exists, "replacement not started")
        workers = json.loads(gate.read_text())
        row["gated_workers"] = workers
        require(old.session.process_group_reaped and model.replicas[0] is old, "published unready group")
        require(model.replica_faults()[0]["recovering"], "missing recovery")
        result = model.generate(template.request)
        require((result["dp_rank"], result["token_ids"]) == (1, [1]), "healthy group blocked")
        require(model.replicas[1] is peer, "replaced healthy peer")
    wait_replacement(model, old)
    fresh = model.replicas[0]
    require(fresh.session.devices == old.session.devices and fresh.ready["workers"] == workers and
            fresh.output != old.output and fresh.session._socket is not old.session._socket, "wrong generation")
    if model.routing == "load":
        before = model.load_snapshot()
        old.session.load_observer(dict(kv_cache_usage=1, sampled_at=1))
        require(model.load_snapshot() == before, "late load changed replacement")
    # 旧请求仍可命中健康组的前缀，改用不同的首 Token 验证新组已经参与选卡。
    results = [model.generate(dict(template.request, token_ids=[token, 2])) for token in (3, 4)]
    row["routes"] = [item["dp_rank"] for item in results]
    require(0 in row["routes"] and [r["token_ids"] for r in results] == [[3], [4]], "replacement did not run")
    require(not model.replica_faults(), "isolation survived rejoin")


def wait_case(model, template, kind, row):
    """/** 在 HTTP 接收后、分词或副本预约时模拟所有副本进入重建，核对原身份与时限。 */"""
    folder = template.model
    with serving(folder, model, 4, timeout=1 if kind == "timeout" else 8) as (service, server), hold_startup(folder):
        if kind == "booking":
            reserve = model._reserve

            def disconnect(*args, **kwargs):
                # 已经分词，即将领取预约时所有组失联。只让第一次选卡碰到故障。
                for rank in range(model.dp_size):
                    terminate(model, rank)
                wait_for(lambda: all(r.session.coordinator_fault() for r in model.replicas), "group not lost")
                return reserve(*args, **kwargs)

            with patch.object(model, "_reserve", disconnect):
                job = service.submit(payload(), "queued")
                original = job.internal_uuid, job.deadline
                wait_for(lambda: all((folder / f"launch-{d}.json").exists() for d in range(model.dp_size)),
                         "rebuild not started at reservation")
            kind = "waiting"
        else:
            with service._tokenizer_lock:
                job = service.submit(payload(), "queued")
                original = job.internal_uuid, job.deadline
                for rank in range(model.dp_size):
                    terminate(model, rank)
                wait_for(lambda: all((folder / f"launch-{d}.json").exists() for d in range(model.dp_size)),
                         "rebuild not started")
        require(model.state == "recovering" and not job.done.is_set(), "entry prematurely ended")
        require(call(server, "health", method="GET")[0] == 503, "unready pool healthy")
        require(call(server, "new", payload())[0] == 503, "admission during full outage")
        if kind == "cancel":
            require(service.cancel_submission(job.id, job.internal_uuid)[0] == 202, "cancel failed")
        elif kind == "waiting":
            (folder / f"release-{model.dp_size - 1}").touch()
        elif kind == "both_exhausted":
            for d in (0, 1):
                (folder / f"fail-{d}").touch()
                (folder / f"release-{d}").touch()
        require(job.done.wait(4), "request stuck")
        row["http"] = job.response
        row["native"] = records(folder, "uuid-*.json")
        require(original == (job.internal_uuid, job.deadline), "deadline or identity reset")
        if kind == "waiting":
            require(job.status == 200 and job.dp_rank == model.dp_size - 1 and job.response["choices"][0]["message"]["content"] == "1",
                    "not sent when first healthy replica returned")
            require([m["uuid"] for m in row["native"]] == [job.internal_uuid], "wrong dispatch count or identity")
        else:
            expected = {"cancel": 499, "timeout": 504, "both_exhausted": 503}[kind]
            require(job.status == expected and not row["native"], "wrong terminal status or unexpected submission")
        if kind != "both_exhausted":
            (folder / "release-0").touch()
            (folder / "release-1").touch()
            wait_for(lambda: not model.replica_faults(), "pool did not recover")
            require(call(server, "after", payload())[0] == 200, "admission did not resume")


def failure_case(model, template, name, row):
    """/** 逐次核对启动失败后的整组回收，第二次尝试前必须已经回收上一次。 */"""
    old = model.replicas[0]
    attempts = []
    factory = model._create_replica

    def make(rank):
        if attempts and not attempts[-1].session.process_group_reaped:
            raise AssertionError("overlap with failed group")
        replica = factory(rank)
        attempts.append(replica)
        if name == "startup_retry" and len(attempts) == 2:
            (template.model / "fail-0").unlink()
        return replica

    with hold_startup(template.model), patch.object(model, "_create_replica", side_effect=make):
        (template.model / "fail-0").touch()
        (template.model / "release-0").touch()
        terminate(model)
        wait_for(lambda: model._attempts[0] == 2 and not model._recovering, "retry loop did not finish")
        require(len(attempts) == 2 and attempts[0].session.process_group_reaped, "missing failed attempt cleanup")
        row["coordinators"] = [a.session._process.pid for a in attempts]
        if name == "startup_retry":
            wait_replacement(model, old)
            require(model.replicas[0] is attempts[1], "wrong instance")
        else:
            require(attempts[-1].session.process_group_reaped and model.replica_faults()[0]["restart_failed"],
                    "final attempt not cleaned")
            require(model.generate(template.request)["dp_rank"] == 1, "retry failure spread")


def extra_case(model, template, name, row):
    old = model.replicas[0]
    if name == "lost_cleanup":
        clean = old.session.discard_failed_group

        def uncertain():
            clean()
            raise RuntimeError("unconfirmed group exit")

        with patch.object(old.session, "discard_failed_group", side_effect=uncertain):
            terminate(model)
            wait_for(lambda: 0 in model._cleanup_errors, "no cleanup error")
        require(model._attempts[0] == 0 and model.generate(template.request)["dp_rank"] == 1,
                "unsafe replacement or outage")
        try:
            model.close()
        except RuntimeError as error:
            row["error"] = str(error)
            require("unconfirmed group exit" in str(error), "lost cleanup evidence")
        else:
            raise AssertionError("silent cleanup failure")
    elif name == "stop_handshake":
        with hold_startup(template.model):
            terminate(model)
            marker = template.model / "launch-0.json"
            wait_for(lambda: marker.exists() and 0 in model._starting, "replacement did not start")
            children = json.loads(marker.read_text())
            model.close()
            require(not model._starting and model.replicas[0] is old, "replacement installed during close")
            require(all(not Path(f"/proc/{w['pid']}").exists() for w in children), "candidate survived shutdown")
    elif name == "creation_error":
        with patch.object(model, "_create_replica", side_effect=OSError("cannot start")) as launch:
            terminate(model)
            wait_for(lambda: 0 in model._recovery_errors and not model._recovering, "failure not reported")
            require(launch.call_count == 1 and model.replicas[0] is old, "attempt not counted")
    elif name == "bad_capability":
        factory = model._create_replica
        candidates = []

        def change_capability(rank):
            candidate = factory(rank)
            candidates.append(candidate)
            ready = candidate.session.wait_ready

            def incompatible_ready():
                ready()
                candidate.ready["token_events"] = False

            candidate.session.wait_ready = incompatible_ready
            return candidate

        with patch.object(model, "_create_replica", side_effect=change_capability):
            terminate(model)
            wait_for(lambda: 0 in model._recovery_errors and not model._recovering, "capability mismatch ignored")
        require(candidates[0].session.process_group_reaped and model.replicas[0] is old, "bad candidate published")
    elif name == "stop_interval":
        terminate(model)
        wait_for(lambda: old.session.process_group_reaped, "not reaped")
        model.close()
        require(not any(model._attempts), "shutdown launched replacement")
    elif name == "limit":
        terminate(model)
        wait_replacement(model, old)
        second = model.replicas[0]
        terminate(model)
        wait_for(lambda: second.session.process_group_reaped, "not reaped after reaching limit")
        require(model._attempts == [1, 0] and not model._recovering, "attempt limit reset")
        require(model.generate(template.request)["dp_rank"] == 1, "exhaustion spread")
    elif name == "changed_model":
        config = dict(model.config, vocab_size=model.config["vocab_size"] + 1)
        (template.model / "config.json").write_text(json.dumps(config))
        terminate(model)
        wait_for(lambda: 0 in model._recovery_errors, "configuration drift accepted")
        require(model.replicas[0] is old and model.generate(template.request)["dp_rank"] == 1, "wrong model loaded")
    elif name == "independent":
        peer = model.replicas[1]
        with hold_startup(template.model):
            terminate(model)
            wait_for(lambda: (template.model / "launch-0.json").exists(), "no group zero")
            terminate(model, 1)
            (template.model / "release-1").touch()
            wait_replacement(model, peer, 1)
            require(model.replicas[0] is old and model.generate(template.request)["dp_rank"] == 1, "unrelated wait")
        wait_replacement(model, old)
    elif name == "empty_pool":
        terminate(model)
        terminate(model, 1)
        wait_for(lambda: model._attempts == [1, 1] and not model._recovering, "no pair of replacements")
        require(model.generate(template.request)["token_ids"] == [1], "new pool unavailable")
    else:
        with serving(template.model, model, 4) as (service, server):
            if name == "busy":
                job = service.submit(dict(payload(), max_tokens=128), "active")
                wait_for(lambda: list(template.model.glob("uuid-*.json")), "never submitted")
                terminate(model)
                require(job.done.wait(4) and job.status == 503, "interruption not reported")
            else:
                require(name == "completed", "unexpected fixture")
                status, answer = call(server, "completed", payload())
                require(status == 200 and answer["choices"][0]["message"]["content"] == "1", "lost completed job")
                terminate(model)
            wait_replacement(model, old)
            row["native"] = records(template.model, "uuid-*.json")
            row["http"] = records(template.model, "http-*.json")
            require(len(row["http"]) == len(row["native"]) == 1, "duplicate result or replay")
            require(row["http"][0]["status"] == (503 if name == "busy" else 200), "terminal status changed")


def interrupted_stream(model, template, row):
    """/** 确认已交付首段文本后故障只产生一次流式错误，新会话不得重发原请求。 */"""
    old = model.replicas[0]
    with serving(template.model, model, 4) as (_, server):
        conn = http.client.HTTPConnection(*server.server_address, timeout=6)
        try:
            conn.request("POST", "/v1/chat/completions", json.dumps(dict(payload(stream=True), max_tokens=128)),
                         {"Content-Type": "application/json", "X-Request-ID": "partial"})
            response = conn.getresponse()
            beginning = row["initial"] = b"".join(response.readline() for _ in range(4)).decode()
            frames = [json.loads(line[6:]) for line in beginning.splitlines() if line.startswith("data: ")]
            require(response.status == 200 and [f["choices"][0]["delta"]["content"] for f in frames] == ["", "1"],
                    "first Token missing")
            terminate(model)
            tail = row["tail"] = response.read().decode()
            errors = [json.loads(line[6:]) for line in tail.splitlines() if line.startswith("data: ")]
            require(len(errors) == 1 and errors[0]["error"]["code"] == 503 and "[DONE]" not in tail,
                    "partial output repeated or silently closed")
        finally:
            conn.close()
        wait_replacement(model, old)
        require(len(records(template.model, "uuid-*.json")) == 1, "original request replayed")
        require(call(server, "after", payload())[0] == 200, "new request failed")


def standalone(template, directory):
    """/** 复用独立 HTTP 启动适配，显式指定逻辑卡 1，确保不会按使用一张卡解析成卡 0。 */"""
    from types import SimpleNamespace
    from weaveinfer.qwen3_process_server import _supervised_model
    from weaveinfer.qwen3_process_chat import DEFAULT_GPU_MEMORY_UTILIZATION
    args = SimpleNamespace(model=template.model, binary=template.fixture.fixture.binary,
                           worker=template.fixture.fixture.binary, devices="1", request_timeout=2,
                           queue_size=4, session_timeout=5, gpu_memory_utilization=DEFAULT_GPU_MEMORY_UTILIZATION,
                           dp_restart_limit=1, dp_restart_interval_ms=0, cuda_graph=False, cuda_graph_padding=True,
                           mtp=0, max_batch=-1, max_batched_tokens=-1, max_context_length=-1)
    return _supervised_model(args, directory)


def fixture(directory, name, row):
    template = ProcessDPTests()
    try:
        template.setUp()
        if name in INVALID:
            check_options(template, name, row)
            return
        template.rename_model("dp_routing_uuid")
        single = name.startswith("http_")
        name = name.removeprefix("http_")
        kind, _, policy = name.partition("_")
        if policy not in POLICIES:
            kind, policy = name, "load"
        if single:
            policy = "round_robin"
        flags = ["--dp-routing", policy, "--tp-output", str(directory / "output"),
                 "--dp-restart-limit", "2" if name.startswith("startup") else "1",
                 "--dp-restart-interval-ms", "60000" if name == "stop_interval" else "0"]
        if policy == "prefix":
            flags.extend(["--prefix-cache", "true"])
        if name in ("replace_tp2", "startup_retry", "startup_failure"):
            flags.extend(["--tp", "2"])
        args = template.args(*flags)
        if single:
            args.dp, args.command = 1, "serve"
        model = standalone(template, directory) if name == "standalone" else make_normal_llm_model(args)
        row["old_workers"] = model.ready["workers"]
        args.tp_binary = "must-not-be-read-again"
        try:
            if name in ("probe_timeout", "probe_close"):
                marker = template.root / "probe.pid"
                slow = template.root / "slow-probe"
                slow.write_text(f"#!{sys.executable}\nimport os,time,pathlib\n"
                                f"pathlib.Path({str(marker)!r}).write_text(str(os.getpid()))\ntime.sleep(60)\n")
                slow.chmod(0o700)
                model.replicas[0].session.worker = slow
                model.timeout = 1 if name == "probe_timeout" else 30
                terminate(model)
                wait_for(lambda: marker.exists() and marker.read_text(), "device check not started")
                if name == "probe_close":
                    model.close()
                else:
                    wait_for(lambda: 0 in model._recovery_errors and not model._recovering, "timeout ignored")
                    require("timed out" in model._recovery_errors[0], "wrong isolation reason")
                row["probe_pid"] = int(marker.read_text())
                require(not Path(f"/proc/{row['probe_pid']}").exists() and not model._attempts[0],
                        "probe survived or replacement was started")
            elif name == "bad_device":
                old = model.replicas[0]
                model.plan["replicas"][0]["devices"][0]["uuid"] = "00000000-0000-0000-0000-000000000099"
                terminate(model)
                wait_for(lambda: 0 in model._recovery_errors and not model._recovering, "unsafe rebuild")
                require("device check failed" in model._recovery_errors[0] and model.state == "failed" and
                        old.session.process_group_reaped and model.replicas[0] is old and not model._attempts[0],
                        "device identity mismatch did not isolate the replica")
            elif name == "partial":
                interrupted_stream(model, template, row)
            elif name == "standalone":
                old = model.replicas[0]
                terminate(model)
                wait_replacement(model, old)
                require(old.session.devices == model.replicas[0].session.devices == [1], "changed device")
                require(model.generate(template.request)["token_ids"] == [1], "lost coordinator")
            elif kind in ("replace", "replace_tp2"):
                replace_case(model, template, row)
            elif kind in ("waiting", "booking", "cancel", "timeout", "both_exhausted"):
                wait_case(model, template, kind, row)
            elif name.startswith("startup"):
                failure_case(model, template, name, row)
            else:
                extra_case(model, template, name, row)
        finally:
            row.update(attempts=model._attempts, faults=model.replica_faults(),
                       recovery_errors=model._recovery_errors, new_workers=model.ready["workers"])
            if name != "lost_cleanup" or "error" not in row:
                model.close()
        row["attempt_log"] = records(model.output, "recovery-*.json")
        require(len(row["attempt_log"]) == sum(model._attempts), "missing attempt evidence")
        for entry in row["attempt_log"]:
            require(entry["old_group_reaped"] and entry["devices_checked"] and
                    (entry["installed"] or "pid" not in entry or entry.get("candidate_group_reaped")),
                    "missing device check or failed group cleanup")
        require(not model._monitor.is_alive() and not model._reservations and not model._busy, "pool still active")
        require(all(not Path(f"/proc/{w['pid']}").exists() for w in row["old_workers"] + row["new_workers"]),
                "process survived shutdown")
    finally:
        template.doCleanups()


if __name__ == "__main__":
    if "--fixtures-only" not in sys.argv:
        sys.exit("仅使用本机 Python 模拟进程")
    sys.exit(run_suite("普通 DP 协调器有限重建", CASES, (), (), fixture, None))

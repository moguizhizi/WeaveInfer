#!/usr/bin/env python3
"""Qwen3.5-4B 单卡进程入口对照。仅运行已有产物，要求外层后台启动并传入独立结果目录。"""

import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import threading
import traceback
import uuid

from generation_alignment import compare_generation_top5
from qwen35_layer_trace import check_layer_trace
from qwen35_release import check_initial, check_releases
from run_process_tp import capture, save_report
from weaveinfer.qwen3_limits import MAX_CONTEXT_TOKENS
from weaveinfer.qwen3_process_chat import QWEN35_BACKEND, prepare_request
from weaveinfer.qwen3_process_session import GenerationCancelled
from weaveinfer.util import make_normal_llm_model, make_normal_parser


def require(condition, message):
    """拒绝缺失或不一致的正式路径证据。"""
    if not condition:
        raise RuntimeError(message)


def start_worker(model, build, out, chunk_size):
    """/**
     * 通过正式模型工厂启动一个 Qwen3.5 稠密 TP1 进程会话。
     * @param model 模型目录。
     * @param build 已有的协调进程和 Worker 产物目录。
     * @param out 本次独立运行目录。
     * @param chunk_size 本次请求的 Prefill 分块上限，单位为 Token。
     * @return 由调用者关闭的常驻模型实例。
     */"""
    config = make_normal_parser("process_tp1").parse_args([
        str(model), "--tp-backend", "process", "--tp", "1", "--tp-timeout", "600", "--chunked_prefill_size", str(chunk_size),
        "--tp-binary", str(build / "weaveinfer_tp_generate"), "--tp-worker", str(build / "weaveinfer_tp_worker"),
        "--tp-output", str(out / "session"), "--dtype", "float16", "--kv_cache_dtype", "float16"])
    return make_normal_llm_model(config)


def main():
    """先采集独立对照，再在同一常驻 Worker 上执行三个请求及取消、拒绝和卸载检查。"""
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "build", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--architecture", required=True, help="实际构建的 CUDA 架构")
    args = parser.parse_args()
    out, build, model = (item.resolve() for item in (args.output, args.build, args.model))
    require(out.is_dir() and not (out / "summary.json").exists(), "需要新的独立结果目录")
    names = ("short_a", "long_b", "short_a_again")
    requests_to_run = (*names, "layer_order", "cancel", "stream_cancel", "reuse_after_cancel", "eos", "invalid_token")
    cases = ("reference", "startup", *requests_to_run, "unload", "release", "initial_state")
    rows = {name: dict(case=name, status="SKIP", backend=QWEN35_BACKEND) for name in cases}
    rows["reference"]["backend"] = "Qwen3.5 thread FP16"
    meta = dict(report_title="Qwen3.5-4B 单卡进程接口", expected_case_count=len(rows),
                report_description="TP1 FP16 Eager，前缀、分层缓存和 MTP 关闭，固定 16 步贪心对照。",
                model=str(model), git=capture(["git", "rev-parse", "HEAD"]),
                gpu=capture(["nvidia-smi", "--query-gpu=name,uuid,driver_version", "--format=csv,noheader"]),
                cuda=capture([os.path.join(os.getenv("CUDA_HOME", "/usr/local/cuda"), "bin/nvcc"), "--version"]),
                architecture=args.architecture, command=shlex.join([sys.executable, *sys.argv]),
                warmup=1, iterations=1, repeats=1, seed=0, visible=os.getenv("CUDA_VISIBLE_DEVICES"))
    row = rows["reference"]
    runner = None
    try:
        from transformers import AutoTokenizer
        for name in ("WEAVEINFER_TP", "WEAVEINFER_QWEN35_THREAD_TP", "WEAVEINFER_QWEN35_TEST_FAIL_AFTER_CONV",
                     "WEAVEINFER_QWEN35_RELEASE_TRACE_DIR", "WEAVEINFER_QWEN35_PROGRESS_TRACE_DIR",
                     "WEAVEINFER_QWEN35_INDEX_TRACE_DIR", "WEAVEINFER_QWEN35_KV_TRACE_DIR",
                     "WEAVEINFER_QWEN35_CONV_TRACE_DIR", "WEAVEINFER_QWEN35_RECURRENT_TRACE_DIR"):
            os.environ.pop(name, None)
        os.environ.update(WEAVEINFER_PREFIX_CACHE="0", WEAVEINFER_CUDA_GRAPH="0",
                          WEAVEINFER_QWEN35_ENABLE_MTP="0", WEAVEINFER_SKIP_WARMUP="0")
        tokenizer = AutoTokenizer.from_pretrained(str(model), trust_remote_code=False, local_files_only=True)
        ref = out / "reference"
        ref.mkdir()
        requests = {}
        for name in names:
            prompt = ("比较连续批处理与静态批处理的区别。" if name != "long_b" else
                      "阅读以下记录并总结。" + "每个工作进程独立管理本卡状态。" * 64)
            request = prepare_request(model, tokenizer, prompt, ignore_eos=True, max_new_tokens=16)
            request["trace_top5"] = True
            requests[name] = request
            (ref / f"{name}.ids").write_text(" ".join(map(str, request["token_ids"])))
        require(requests[names[0]] == requests[names[2]] and
                len(requests[names[1]]["token_ids"]) > len(requests[names[0]]["token_ids"]) + 128,
                "A/B/A 输入或模板不符合约定")
        (out / "requests.json").write_text(json.dumps(requests, indent=2))
        command = [str(build / "weaveinfer_qwen35_reference"), "reference", str(model), str(ref), "process_tp1"]
        row["command"] = shlex.join(command)
        with (ref / "stdout.log").open("x") as stdout, (ref / "stderr.log").open("x") as stderr:
            row["exit_code"] = subprocess.run(command, stdout=stdout, stderr=stderr, timeout=600).returncode
        require(row["exit_code"] == 0, "对照生成失败")
        baseline = {}
        for name in names:
            data = json.loads((ref / f"{name}.json").read_text())
            require(data["input"] == requests[name]["token_ids"] and data["page_len"] == 128 and
                    not data["positions"] and not data["host_positions"], "对照输入或缓存不一致")
            data.update(request=requests[name], text=tokenizer.decode(data["token_ids"], skip_special_tokens=False))
            require(len(data["token_ids"]) == len(data["steps"]) == 16, "对照输出长度错误")
            baseline[name] = data
        row["status"] = "PASS"

        row = rows["startup"]
        config = json.loads((model / "config.json").read_text())
        release = out / "release"
        release.mkdir()
        os.environ["WEAVEINFER_QWEN35_RELEASE_TRACE_DIR"] = str(release)
        os.environ["WEAVEINFER_QWEN35_LAYER_TRACE"] = "1"
        runner = start_worker(model, build, out, 128)
        log = runner.session.output / "native.stderr.log"
        ready = runner.ready
        row["ready"] = ready
        require(ready["backend"] == runner.backend == QWEN35_BACKEND and ready["execution"] == "eager" and
                ready["chunked_prefill_size"] == 128 and len(ready["workers"]) == 1 and ready["model_load_count"] == 1, "实际后端不符")
        row["status"] = "PASS"
        seen = set()
        for name in requests_to_run:
            row = rows[name]
            source = name if name in requests else names[0]
            request = requests[source]
            if name == "layer_order":
                lengths = [(len(requests[n]["token_ids"]), len(rows[n]["result"]["token_ids"])) for n in names]
                row.update(log=str(log), lengths=lengths)
                row.update(check_layer_trace(config, log.read_text(errors="replace"), lengths, ready["chunked_prefill_size"]))
            elif name == "cancel":
                cancel = threading.Event()
                cancel.set()
                try:
                    runner.generate(request, cancel_event=cancel)
                except GenerationCancelled as error:
                    row["result"] = error.report
                    require(error.report["reusable"] and error.report["cancelled"], "取消未确认")
                else:
                    raise RuntimeError("未响应提交前取消")
            elif name == "stream_cancel":
                cancel = threading.Event()
                partial = []
                limit = min(256, MAX_CONTEXT_TOKENS - len(requests["long_b"]["token_ids"]) + 1)

                def stop(token):
                    partial.append(token)
                    cancel.set()

                try:
                    runner.generate(dict(requests["long_b"], max_new_tokens=limit, trace_top5=False),
                                    cancel_event=cancel, on_token=stop)
                except GenerationCancelled as error:
                    row.update(result=error.report, tokens_received=partial)
                    require(error.report["reusable"] and error.report["cancelled"] and 0 < len(partial) < limit,
                            "运行中取消未中止计算或未确认归还")
                else:
                    raise RuntimeError("未响应生成期间的取消")
            elif name == "eos":
                first = rows[names[0]]["result"]["token_ids"][0]
                result = runner.generate(dict(request, max_new_tokens=1, eos_token_ids=[first], trace_top5=False))
                row["result"] = result
                require(result["token_ids"] == [first] and result["finish_reason"] == "eos",
                        "EOS 与长度同时命中时未返回 EOS")
            elif name == "invalid_token":
                try:
                    runner.generate(dict(request, token_ids=[-1]))
                except ValueError as error:
                    row["observed_error"] = str(error)
                    require("outside model vocabulary" in str(error), "拒绝原因错误")
                else:
                    raise RuntimeError("非法 ID 未被拒绝")
            else:
                result = runner.generate(request)
                row["result"] = result
                require(result["workers"] == ready["workers"] and result["execution"] == "eager" and
                        result["backend"] == QWEN35_BACKEND, "Worker 或执行路径发生变化")
                key = uuid.UUID(hex=result["uuid"])
                require(key.version == 4 and key not in seen, "内部 UUID 无效或重复")
                seen.add(key)
                result["text"] = tokenizer.decode(result["token_ids"], skip_special_tokens=False)
                check = compare_generation_top5(result, baseline[source])
                row.update(check)
                require(check["status"] == "PASS", "完整序列和候选比对均未达到接受标准")
            row["status"] = "PASS"
            save_report(out, list(rows.values()), meta)

        row = rows["unload"]
        runner.close()
        row["shutdown"] = runner.session.shutdown
        require(row["shutdown"]["shutdown_complete"] and runner.state == "closed", "常驻进程未正常退出")
        row["status"] = "PASS"

        row = rows["release"]
        row.update(check_releases(config, rows, log.read_text(errors="replace")))
        row["status"] = "PASS"
        row = rows["initial_state"]
        row.update(check_initial(release, config, rows, rows["release"]["layer_order"]))
        row["status"] = "PASS"
    except Exception:
        row.update(status="FAIL", reason=traceback.format_exc())
        traceback.print_exc()
    finally:
        if runner is not None and runner.state != "closed":
            try:
                runner.close()
            except Exception:
                rows["unload"].update(status="FAIL", reason=traceback.format_exc())
        status = save_report(out, list(rows.values()), meta)
    return int(status != "PASS")


if __name__ == "__main__":
    sys.exit(main())

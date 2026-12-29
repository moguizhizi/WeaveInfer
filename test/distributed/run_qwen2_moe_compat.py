#!/usr/bin/env python3
"""TP-04B19，使用同一份 Qwen2 MoE 小模型对照迁移前后的正式进程入口和专用专家操作。"""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shlex
import sys
import traceback

import run_qwen_moe_layer as layer
from generation_alignment import compare_generation_all
from qwen_moe_reference import fixture
from run_process_tp import capture, save_report
from run_qwen_moe_layer import require
from weaveinfer.qwen3_process_chat import BACKEND as TP_BACKEND
from weaveinfer.qwen3_process_session import Qwen3ProcessSession
from weaveinfer.qwen_moe_process_session import BACKEND as EP_BACKEND, QwenMoeProcessSession

WORKER = "weaveinfer_tp_worker"
TP = "weaveinfer_tp_generate"
EP = "weaveinfer_moe_generate"
LAYER = "weaveinfer_moe_layer_check"
PAGE_SIZE = 16
CACHE_TOKENS = 2048
# 模式、进程数、Decode 图回放、前缀复用。每组按 A/B/A 顺序使用同一常驻会话。
MODES = (("tp1_eager", TP, 1, False, False),
         ("tp2_eager", TP, 2, False, False),
         ("tp2_graph_prefix", TP, 2, True, True),
         ("ep2_eager", EP, 2, False, False),
         ("ep2_graph_prefix", EP, 2, True, True))
PROMPTS = ("a", "b", "a_again")
OPERATIONS = ("full_mixed", "moe", "decode_all", "reject_dense_api")


def fingerprint(build):
    """/** 记录实际可执行文件与编译架构，拒绝缺失产物，不在测试中触发构建。 */"""
    cache = (build / "CMakeCache.txt").read_text()
    arch = {line.split(":")[0]: line.split("=", 1)[1] for line in cache.splitlines()
            if line.startswith(("CUDA_ARCH:", "CMAKE_CUDA_ARCHITECTURES:")) and line.partition("=")[2]}
    require(arch, f"{build}: 缺少 CUDA 编译架构")
    hashes = {}
    for name in (WORKER, TP, EP, LAYER):
        path = build / name
        require(path.is_file() and os.access(path, os.X_OK), f"缺少可执行文件 {path}")
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        hashes[name] = digest.hexdigest()
    return dict(build=str(build), compile_architecture=arch, sha256=hashes)


def requests(vocab):
    """/** A 与 B 首个 Token 即不同，第二次 A 在同一张卡上应复用两页前缀。 */"""
    def prompt(start, size):
        return dict(token_ids=[(start + i * 3) % vocab for i in range(size)],
                    max_new_tokens=4, temperature=0.0, top_k=0, top_p=1.0,
                    eos_token_ids=[], seed=20261114)

    return [prompt(1, 2 * PAGE_SIZE + 1), prompt(2, PAGE_SIZE + 1), prompt(1, 2 * PAGE_SIZE + 1)]


def machine(workers, devices):
    """/** 校验真实设备映射，保留两版可对照的 GPU、CUDA 和 NCCL 信息，排除临时 PID。 */"""
    require(len(workers) == len(devices), "Worker 数量不符")
    evidence = []
    for rank, (worker, device) in enumerate(zip(workers, devices)):
        require(worker["rank"] == rank and worker["device"] == device and worker["gpu"] and
                worker["cuda_runtime_version"] > 0 and worker["nccl_version"] > 0,
                f"rank={rank} 设备或运行库证据缺失")
        evidence.append({k: worker[k] for k in ("rank", "device", "gpu", "cuda_runtime_version", "nccl_version")})
    return evidence


def check_generation(report, request, backend, world, graph, prefix, index, vocab):
    """/** 对照正式会话的执行路径、缓存归属和收尾证据，返回本次复用的 Token 数。 */"""
    require(report.get("status") == "PASS", f"请求执行失败，{report.get('error', '缺少成功回执')}")
    require(report["backend"] == backend and report["reusable"] is True and report["request"] == request,
            "后端、请求参数或会话复用状态不符")
    require(all(len(step["logits"]) == vocab for step in report["steps"]), "未返回完整模型词表")
    ep = backend == EP_BACKEND
    states = report["states" if ep else "graph"]
    require(len(states) == world, "缺失单卡执行证据")
    if ep:
        require(report["dp_rank"] == index % world, "请求没有按轮转落到预期副本")
        require(all(not s["request_active"] and not s["request_kv_bytes"] for s in states), "专家组残留活动请求")
    else:
        require(report["execution"] == ("decode_cuda_graph" if graph else "eager"), "TP 执行路径不符")

    # 两条公开会话入口还会按步校验计数增量、回放模式及收尾状态。
    expected_replays = (index + 1) * (request["max_new_tokens"] - 1) if graph else 0
    for rank, state in enumerate(states):
        cache = state["prefix_cache"]
        require(cache["enabled"] is prefix and cache["page_len"] == PAGE_SIZE and cache["active_pages"] == 0,
                f"rank={rank} 缓存配置不符或残留活动页")
        require(state["enabled"] is graph and state["replays"] == expected_replays,
                f"rank={rank} 图回放次数不符")
    active = [states[report["dp_rank"]]] if ep else states
    reused = 2 * PAGE_SIZE if prefix and index == 2 else 0
    for state in active:
        cache = state["prefix_cache"]
        require(cache["last_reused_tokens"] == reused, f"前缀复用数量不符，预期 {reused}")
    return reused


def generate(build, directory, model, devices, mode, inputs, vocab):
    """/** 各版本独立启动原生进程，原始收发报文和清理证据由正式会话记录。 */"""
    _, binary, world, graph, prefix = mode
    ep = binary == EP
    session_type = QwenMoeProcessSession if ep else Qwen3ProcessSession
    options = dict(routing="round_robin") if ep else {}
    results = []
    with session_type(build / binary, build / WORKER, model, ",".join(map(str, devices)), directory,
                      timeout=180, trace=True, cuda_graph=graph, prefix_cache=prefix,
                      page_size=PAGE_SIZE, cache_tokens=CACHE_TOKENS, **options) as session:
        hardware = machine(session.ready["workers"], devices)
        for index, request in enumerate(inputs):
            report = session.generate(request)
            if ep and directory.name == "candidate":
                require(all(step.get("state_source") == "inline" for step in report["steps"]),
                        "候选版 EP 小模型状态未随轮次回传")
                require(session.ready.get("round_device_sampling") == 1 and
                        len(report["steps"]) == len(report["token_ids"]) > 0 and
                        all(step.get("sampling_backend") == "gpu" and step.get("sample_step") == pos and
                            step.get("input_source") == ("prompt" if pos == 1 else "device_slot")
                            for pos, step in enumerate(report["steps"], 1)),
                        "候选版 EP 未使用请求所属卡的设备采样和续算槽")
            if not ep and directory.name == "candidate" and vocab <= 250000:
                require("gpu_sampling" in session.ready["model_features"]["common"] and
                        report["gpu_sampling_steps"] == len(report["token_ids"]),
                        "候选版普通 TP 未使用完整的设备采样路径")
            reused = check_generation(report, request, EP_BACKEND if ep else TP_BACKEND,
                                      world, graph, prefix, index, vocab)
            # 夹具无文本分词器，使用可逆的十进制 Token 串，原始响应不改写。
            results.append((dict(report, text=" ".join(map(str, report["token_ids"]))), reused))
        if prefix:
            cleared = session.clear_prefix_cache()
            (directory / "cleared.json").write_text(json.dumps(cleared, indent=2))
    require(session.shutdown["shutdown_complete"] is True, "常驻会话未完成卸载")
    return hardware, results


def collect_tensor(actual, expected, metrics, label):
    """/** 按独立数学参考限定张量形状，浮点值留给两版 GPU 输出直接对照。 */"""
    require(isinstance(actual, list) and len(actual) == len(expected) and
            all(type(x) in (float, int) and math.isfinite(x) for x in actual), f"{label} 形状或数值非法")
    require(label not in metrics["outputs"], f"重复输出 {label}")
    metrics["outputs"][label] = actual


def compare_tensors(candidate, baseline):
    """/** 逐元素比较两版专家浮点输出。数值超差单列告警，证据缺失仍为功能失败。 */"""
    require(candidate.keys() == baseline.keys(), "两版张量集合不一致")
    count = failed = 0
    total = maximum = 0.0
    warnings = []
    for label, values in candidate.items():
        reference = baseline[label]
        require(len(values) == len(reference), f"{label} 张量长度不一致")
        before = failed
        for value, old in zip(values, reference):
            error = abs(value - old)
            require(math.isfinite(error), f"{label} 非有限误差")
            count += 1
            total += error
            maximum = max(maximum, error)
            failed += int(error > layer.ATOL + layer.RTOL * abs(old))
        if failed != before:
            warnings.append(dict(tensor=label, failed_elements=failed - before))
    require(count > 0, "无专家层有效输出")
    return dict(status="PASS", numeric_status="WARNING" if failed else "PASS", warnings=warnings,
                compared_elements=count, failed_elements=failed, max_abs_error=maximum, mean_abs_error=total / count)


def expert(build, directory, model, devices, operation, task, config, tensors):
    """/** 调用已有 C++ 专家层检查器，严格核验权重、路由、通信、回收和错误分流。 */"""
    directory.mkdir()
    (directory / "model").symlink_to(model, target_is_directory=True)
    (directory / "tasks.json").write_text(json.dumps([task]))
    args = argparse.Namespace(check=build / LAYER, worker=build / WORKER)
    reject = operation == "reject_dense_api"
    code, report = layer.invoke(args, directory, devices, "dense_api" if reject else "forward")
    (directory / "exit_code").write_text(f"{code}\n")
    hardware = machine(report["workers"], devices)
    if reject:
        require(code == 1 and report["status"] == "FAIL" and report["backend"] == layer.BACKEND and
                "dense layer requires" in report["error"] and report["group_failed"] is True and
                report["workers_reaped"] is True and report["shutdown_complete"] is True and
                not report.get("cleanup_error"), f"稠密接口误用未按预期拒绝或回收，退出码 {code}")
        return hardware, report["error"]

    require(code == 0, f"专家层退出码 {code}，{report.get('error')}")
    metrics = dict(count=0, failed=0, max=0.0, sum=0.0, outputs={})
    layer.verify(report, directory, devices, config, tensors, [task], metrics, compare_numeric=collect_tensor)
    return hardware, metrics["outputs"]


def paired_run(out, builds, rows, run, compare, metadata):
    """/** 两版分别留证。任一侧运行失败时不比较残缺数据，继续收集其他独立场景。 */"""
    out.mkdir()
    values = {}
    hardware = {}
    errors = []
    for side, build in builds.items():
        try:
            hardware[side], values[side] = run(build, out / side)
        except Exception as error:
            errors.append(f"{side}: {type(error).__name__}: {error}")
            (out / f"{side}.error.log").write_text(traceback.format_exc())
    metadata["workers"][out.name] = hardware
    if not errors and hardware["baseline"] != hardware["candidate"]:
        errors.append("两版实际设备或运行环境不一致")

    for i, row in enumerate(rows):
        try:
            require(not errors, " | ".join(errors))
            row.update(compare(values["candidate"], values["baseline"], i))
        except Exception as error:
            row.update(status="FAIL", reason=f"{type(error).__name__}: {error}")
            (out / f"{row['case']}.error.log").write_text(traceback.format_exc())
        print(row["case"], row["status"], row.get("reason", ""), flush=True)


def compare_request(candidate, baseline, index):
    """/** 每个请求独立执行项目三级生成判定，保留首次分歧、候选与单项告警。 */"""
    current, reused = candidate[index]
    reference, old_reused = baseline[index]
    require(reused == old_reused, "两版缓存命中量不一致")
    return dict(compare_generation_all(current, reference), reused_tokens=reused)


def execute(out, builds, devices, rows, metadata):
    """/** 同一夹具运行 15 对生成请求和 4 对专家操作，包含基线共 38 个用例。 */"""
    model = out / "model"
    config, tensors = fixture(model)
    vocab = config["vocab_size"]
    inputs = requests(vocab)
    (out / "requests.json").write_text(json.dumps(inputs, indent=2))
    metadata.update(config=config, fixture_seed=20261113, generation_seed=inputs[0]["seed"],
                    page_size=PAGE_SIZE, cache_tokens=CACHE_TOKENS,
                    ep_routing="round_robin", atol=layer.ATOL, rtol=layer.RTOL,
                    model_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in model.iterdir()})

    for mode in MODES:
        name, binary, world, graph, prefix = mode
        group = [dict(case=f"{name}_{label}", status="SKIP", backend=EP_BACKEND if binary == EP else TP_BACKEND,
                      cuda_graph=graph, cache_state=("hot" if index == 2 else "cold") if prefix else "off",
                      prompt_length=len(inputs[index]["token_ids"]), output_tokens=inputs[index]["max_new_tokens"])
                 for index, label in enumerate(PROMPTS)]
        rows.extend(group)
        paired_run(out / name, builds, group,
                   lambda build, directory: generate(build, directory, model, devices[:world], mode, inputs, vocab),
                   compare_request, metadata)

    tasks = {task["name"]: task for task in layer.tasks_for(len(devices))}
    for operation in OPERATIONS:
        task = tasks["full_mixed" if operation == "reject_dense_api" else operation]
        name = "layer_" + operation
        row = dict(case=name, status="SKIP", backend=layer.BACKEND,
                   input_shapes=[[len(item["hidden"]) // task["hidden"], task["hidden"]] for item in task["inputs"]])
        rows.append(row)

        def compare_operation(candidate, baseline, _):
            if operation == "reject_dense_api":
                return dict(status="PASS", observed_error=candidate, baseline_error=baseline)
            return compare_tensors(candidate, baseline)

        paired_run(out / name, builds, [row],
                   lambda build, directory: expert(build, directory, model, devices, operation, task, config, tensors),
                   compare_operation, metadata)


def main():
    """/** 只接受独立的已编译目录，记录版本声明与程序摘要，初始化或执行失败也输出报告。 */"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-build", type=Path, required=True)
    parser.add_argument("--baseline-revision", default="246d9802", help="旧版构建来源，由运行者注明")
    parser.add_argument("--build", type=Path, required=True)
    parser.add_argument("--devices", default="0,1", help="两个不同的逻辑 GPU 编号")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    out = args.output.resolve()
    require(out.is_dir() and not (out / "summary.json").exists(), "必须使用独立的新结果目录")
    builds = dict(baseline=args.baseline_build.resolve(), candidate=args.build.resolve())
    expected = len(MODES) * len(PROMPTS) + len(OPERATIONS)
    metadata = dict(report_title="Qwen2 MoE 进程兼容性回归", expected_case_count=expected,
                    report_description="每行对照同配置下的两个版本。生成按三级规则判定，专家浮点超差单列 WARNING。",
                    command=shlex.join([sys.executable, *sys.argv]), git=capture(["git", "rev-parse", "HEAD"]),
                    declared_baseline=args.baseline_revision, workers={}, warmup=0, iterations=1, repeats=1,
                    visible_devices=os.getenv("CUDA_VISIBLE_DEVICES"), builds={})
    rows = []
    try:
        devices = [int(item) for item in args.devices.split(",")]
        require(len(devices) == len(set(devices)) == 2 and min(devices) >= 0, "需要两个不同的逻辑 GPU 编号")
        require(2 * expected <= 50, "测试矩阵需要拆分")
        require(builds["baseline"] != builds["candidate"], "基线和待测构建目录相同")
        for side, build in builds.items():
            metadata["builds"][side] = fingerprint(build)
        old, new = metadata["builds"]["baseline"], metadata["builds"]["candidate"]
        require(old["compile_architecture"] == new["compile_architecture"], "两版 CUDA 编译架构不同")
        require(old["sha256"][WORKER] != new["sha256"][WORKER], "两个版本使用了相同的 Worker 产物")
        require(old["sha256"][TP] != new["sha256"][TP], "两个版本使用了相同的 TP 协调器产物")
        execute(out, builds, devices, rows, metadata)
    except Exception as error:
        metadata["execution_complete"] = False
        rows.append(dict(case="runner", status="FAIL", backend="process", reason=str(error)))
        traceback.print_exc()
    return 0 if save_report(out, rows, metadata) == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())

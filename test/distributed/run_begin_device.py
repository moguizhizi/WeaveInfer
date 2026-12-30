#!/usr/bin/env python3
"""实际 TP 组的请求拒绝与上下文保护。可按当前副本卡数选择单卡或双卡。"""

import argparse
from pathlib import Path
import sys

from run_process_tp import run_case, worker_result_lines
from run_qwen35_batch import run_suite
from weaveinfer.qwen3_process_chat import model_output_spec


DEVICE = {"unready_tp1": 1, "badload_tp1": 1, "unregistered_tp1": 1, "busy_tp1": 1,
          "duplicate_tp1": 1, "invalid_tp1": 1, "busy_tp2": 2, "duplicate_tp2": 2, "invalid_tp2": 2}


def registered_model(model, row):
    """/**
     * 从当前模型配置取得执行器注册名，拒绝不在本次检查范围内的架构。
     * @param model 与正式加载命令共用的模型目录。
     * @param row 记录请求的模型类型、词表大小和合成权重标识。
     * @return C++ 进程组使用的注册名。
     */"""
    _, kind, vocab = model_output_spec(model)
    kind = "qwen3_5_moe" if kind == "qwen3_5_moe_text" else kind
    if kind not in ("qwen3", "qwen2_moe", "qwen3_5", "qwen3_5_moe"):
        raise ValueError(f"unsupported executor {kind}")
    row.update(model_type=kind, expected_vocab=vocab, synthetic=kind == "qwen3_5_moe" and vocab == 16)
    return kind


def probe(args, directory, row, *, peer=False):
    """/** 用已有 C++ 检查器建立新的进程组，保留真实拒绝与续算结果。 */"""
    name = row["case"]
    build = args.build.resolve()
    kind = registered_model(args.model, row)
    world = DEVICE[name]
    row.update(world=world, backend=f"process/TP{world}")
    path = args.model.resolve()
    if name == "badload_tp1":
        path = directory.resolve() / "empty"
        path.mkdir()
    command = [str(build / "weaveinfer_begin_rejection_check"), name.split("_tp")[0],
               str(build / "weaveinfer_tp_worker"), str(path), str(world), kind]
    native = row["native"] = run_case(name, command, directory, 600, parse_json=False)
    if native["status"] != "PASS":
        raise ValueError(native.get("reason") or "missing initial rejection")
    output = (directory / f"{name}.stdout.log").read_text()
    return name, "\n".join(worker_result_lines(output.splitlines()))


def verify_device(directory, name, output, row):
    """/** 退出码成功后还须明确核对失败组隔离，或确认既有请求保留及两个实际采样结果。 */"""
    if name in ("unready_tp1", "badload_tp1"):
        code = "NOT_READY" if name == "unready_tp1" else "LOAD_FAILED"
        if output != "ISOLATED " + code:
            raise ValueError(f"wrong startup outcome: {output!r}")
        row.update(isolated=True, error_code=code)
        return
    if name == "unregistered_tp1":
        if output != "ISOLATED unregistered_qwen35_check":
            raise ValueError(f"{name} missing model identity: {output!r}")
        row.update(isolated=True, error_code="MODEL_NOT_REGISTERED")
        return
    if name.startswith("busy_"):
        retry, output = output.splitlines()
        label, token = retry.split()
        if label != "READMITTED":
            raise ValueError(f"missing readmission: {retry}")
        row["readmitted_token"] = int(token)
    state, ranks, first, second, vocab = output.split()
    if int(vocab) != row["expected_vocab"]:
        raise ValueError("wrong model vocabulary")
    row["error_code"] = {"busy": "BUSY", "duplicate": "REQUEST_EXISTS",
                         "invalid": "INVALID_ARGUMENT"}[name.split("_tp")[0]]
    row.update(tokens=[int(first), int(second)], vocab=int(vocab))
    if "readmitted_token" in row and not 0 <= row["readmitted_token"] < int(vocab):
        raise ValueError(f"{name} invalid sample after release")
    if state != "RESUMED" or int(ranks) != DEVICE[name] or not all(0 <= t < int(vocab) for t in row["tokens"]):
        raise ValueError(f"{name} invalid continuation: {output!r}")


def main():
    """/** 保持原入口默认跑完整矩阵，传入 --world 时只运行目标拓扑。 */"""
    selected = any(x == "--world" or x.startswith("--world=") for x in sys.argv[1:])
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--model", type=Path)
    args, _ = parser.parse_known_args()
    cases = dict(DEVICE)
    # 全注意力组先读取权重再注册，缺少目录时无法建立本检查所需的已连接执行器。
    if args.model and model_output_spec(args.model)[1] in ("qwen3", "qwen2_moe"):
        del cases["badload_tp1"]
    return run_suite("首次初始化拒绝与原请求续算", (), (), tuple(cases), None, verify_device,
                     probe=probe, device_worlds=cases if selected else None,
                     device_backend="process/TP1-TP2", device_warmup=0)


if __name__ == "__main__":
    raise SystemExit(main())

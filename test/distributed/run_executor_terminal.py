#!/usr/bin/env python3
"""针对独占的普通 TP 进程组验证异步终止错误。每个用例均另建一组。"""

from run_begin_device import registered_model
from run_process_tp import run_case, worker_result_lines
from run_qwen35_batch import run_suite


EXPECTED = {"begin": (7, 2), "mixed": (7, 3), "ahead": (8, 3), "release": (7, 4), "deferred": (7, 4)}
WORLDS = {f"{mode}_tp{world}": world for world in (1, 2) for mode in EXPECTED}


def probe(args, directory, row, *, peer=False):
    """/**
     * 运行真实进程检查器，保留原始输出。缺少结构化回执时不能由进程退出推断成功。
     * @param args 已编译的设备目标及模型路径。
     * @param directory 单用例证据目录。
     * @param row 汇总行，保留完整命令和检查器状态。
     * @param peer 仅供统一入口兼容，本组不使用模拟对端。
     * @return 模式、卡数和去除启动提示后的真实输出行。
     */"""
    case = row["case"]
    world = WORLDS[case]
    mode = case.split("_")[0]
    build = args.build.resolve()
    cmd = [str(build / "weaveinfer_executor_failure_check"), mode, str(build / "weaveinfer_tp_worker"),
           str(args.model.resolve()), str(world), registered_model(args.model, row)]
    result = row["native"] = run_case(case, cmd, directory, 300, parse_json=False)
    if result["status"] != "PASS":
        raise ValueError(result.get("reason") or "terminal error evidence missing")
    return mode, world, worker_result_lines((directory / f"{case}.stdout.log").read_text().splitlines())


def verify(directory, mode, world, lines, row):
    """/**
     * 按独立指令顺序核对终止来源及整组回收，归还首发号不得与预留的批次号混淆。
     * @param directory 保存 Worker 诊断的本用例目录。
     * @param mode 发生资源代次冲突的指令路径。
     * @param world 实际参与的卡数。
     * @param lines 按序输出的各卡回收记录及唯一错误。
     * @param row 汇总错误来源和回收情况。
     */"""
    pending = lines.pop(0).split() if mode == "deferred" and lines else None
    if len(lines) != world + 1:
        raise ValueError(f"unexpected terminal lines in {directory}: {lines}")
    kind, actual, session, seq, rank, op = lines[-1].split()
    if (kind != "TERMINAL" or actual != mode or int(session) <= 0 or not 0 <= int(rank) < world or
            (int(seq), int(op)) != EXPECTED[mode]):
        raise ValueError(f"wrong terminal response {lines[-1]}")
    if mode == "deferred":
        if pending != ["PENDING", rank, seq]:
            raise ValueError(f"missing first release notification: {pending}")
        row["pending"] = pending
    pids = []
    for expected, line in enumerate(lines[:-1]):
        event, index, pid, identity = line.split()
        if (event != "REAPED" or int(index) != expected or int(pid) <= 0 or int(pid) in pids or
                identity != session):
            raise ValueError(f"unverified stop {line}")
        pids.append(int(pid))
    row.update(session=session, sequence=int(seq), operation=int(op), fault_rank=int(rank),
               workers_reaped=len(pids), pids=pids, failure_phase=mode, error_code="GENERATION_MISMATCH")


if __name__ == "__main__":
    raise SystemExit(run_suite("真实进程终止错误与会话隔离", (), (), tuple(WORLDS), None, verify,
                               probe=probe, device_worlds=WORLDS))

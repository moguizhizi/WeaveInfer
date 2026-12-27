#!/usr/bin/env python3
"""核对真实调度快照的顺序与余量。模拟日志只验收检查工具，调度行为由 C++ 主机用例验证。"""

from run_process_tp import run_case
from run_qwen35_batch import run_suite

TAG = "WEAVEINFER_GENERATION_BUDGET"
HOST = ("budget_shared", "budget_cancel", "budget_slots", "budget_tokens", "budget_pages", "budget_states",
        "budget_growth", "budget_retract", "budget_tail", "budget_last")
FIXTURES = ("same_remaining", "withdraw", "missing_submit", "extra_debit", "extra_slot", "extra_page",
            "extra_state", "stale_candidate", "early_release", "duplicate_row", "id_mismatch", "out_of_range",
            "bad_stage", "empty_log", "missing_plan", "missing_first", "stale_submit", "wrong_withdrawal",
            "frame_tokens", "frame_count", "frame_missing", "frame_mismatch")


def check(condition, reason):
    if not condition:
        raise ValueError(reason)


def audit_budget(log, limits):
    """/**
     * 按提交边界依次复核共享余量。同一候选准入后紧接组批，两次快照必须相等。
     * @param log 协调进程标准错误，保留其他诊断行。
     * @param limits 依次为运行名额、每轮 Token、各池页数、模型状态槽上限。
     * @return 逐轮原始记录。缺失、越界、顺序或余量不符时抛出 ValueError。
     */"""
    rounds, current = [], []
    planned, pending = set(), None
    previous = None
    count = 0
    for line in log.splitlines():
        if not line.startswith(TAG):
            continue
        fields = line.split()
        check(len(fields) == 7 and fields[0] == TAG, "invalid budget fields")
        stage = fields[1]
        request, *free = [int(value) for value in fields[2:]]
        check(all(0 <= value <= maximum for value, maximum in zip(free, limits)), "capacity out of range")
        check(request == 0 if stage == "submit" else request > 0, "invalid identity")
        if pending is not None:
            check(stage == "planned" and pending == request, "missing admitted plan")
        if stage == "candidate":
            check(previous is None or previous == free, "candidate trial changed balance")
        elif stage == "admitted":
            check(current and current[-1][:2] == ["candidate", request], "no candidate for admission")
            check(free[0] + 1 == previous[0] and free[3] + 1 == previous[3]
                  and free[1] < previous[1] and free[2] < previous[2], "incorrect first block charge")
            pending = request
        elif stage == "planned":
            check(request not in planned, "duplicate plan")
            if pending is not None:
                check(previous == free, "second debit at batching")
            elif previous is not None:
                check(previous[0] == free[0] and previous[3] == free[3] and free[1] < previous[1]
                      and free[2] <= previous[2], "incorrect continuation charge")
            planned.add(request)
            pending = None
            count += 1
        elif stage == "withdrawn":
            check(request in planned, "withdrawal without plan")
            check(free[0] == previous[0] and free[3] == previous[3] and free[1] > previous[1]
                  and free[2] >= previous[2], "invalid withdrawal")
            planned.remove(request)
        else:
            check(stage == "submit", "unknown budget event")
            check(previous is None or previous == free, "balance changed before submission")
        current.append([stage, request, *free])
        previous = free
        if stage == "submit":
            rounds.append(current)
            current, previous = [], None
            planned.clear()
    check(count and rounds and not current, "missing or incomplete budget trace")
    return rounds


def check_frames(rounds, frames, tokens):
    """/** 对照协调器收到整批成功回执后输出的多请求帧，核对每轮真实提交的请求数和位置总数。 */"""
    expected = []
    for events in rounds:
        size = sum((stage == "planned") - (stage == "withdrawn") for stage, *_ in events)
        if size > 1:
            expected.append((size, tokens - events[-1][3]))
    check(expected == [(n, positions) for n, _, positions in frames], "confirmed frame mismatch")


def fixture(directory, name, row):
    """/** 注入单个字段或事件差异，检查原始记录及拒绝原因。 */"""
    steps = [["planned", 1, 2, 2047, 31, 2], ["candidate", 2, 2, 2047, 31, 2],
             ["admitted", 2, 1, 1535, 27, 1], ["planned", 2, 1, 1535, 27, 1],
             ["candidate", 3, 1, 1535, 27, 1], ["admitted", 3, 0, 0, 15, 0],
             ["planned", 3, 0, 0, 15, 0], ["submit", 0, 0, 0, 15, 0]]
    reasons = {"missing_submit": "incomplete", "stale_candidate": "trial changed", "duplicate_row": "duplicate",
               "early_release": "invalid withdrawal", "out_of_range": "out of range", "bad_stage": "unknown",
               "empty_log": "incomplete", "missing_plan": "missing admitted", "id_mismatch": "missing admitted",
               "missing_first": "no candidate", "stale_submit": "before submission", "wrong_withdrawal": "without plan"}
    if name in ("withdraw", "early_release", "wrong_withdrawal"):
        steps[-1:] = [["withdrawn", 4 if name == "wrong_withdrawal" else 2, 0, 512, 19, int(name == "early_release")],
                      ["submit", 0, 0, 512, 19, 0]]
    elif name.startswith("extra_"):
        steps[3][dict(extra_slot=2, extra_debit=3, extra_page=4, extra_state=5)[name]] -= 1
        reasons[name] = "second debit"
    elif name == "missing_submit":
        steps.pop()
    elif name == "stale_candidate":
        steps[4][3] = 1023
    elif name == "duplicate_row":
        steps.insert(4, steps[3])
    elif name == "id_mismatch":
        steps[3][1] = 3
    elif name == "out_of_range":
        steps[0][2] = 4
    elif name == "bad_stage":
        steps[1][0] = "bad"
    elif name == "empty_log":
        steps.clear()
    elif name == "missing_plan":
        steps.pop(3)
    elif name == "missing_first":
        steps.pop(1)
    elif name == "stale_submit":
        steps[-1][3] = 1
    log = "\n".join(TAG + " " + " ".join(map(str, step)) for step in steps)
    (directory / "native.stderr.log").write_text(log)
    try:
        row["trace"] = audit_budget(log, (3, 2048, 32, 3))
    except ValueError as error:
        if name not in reasons or reasons[name] not in str(error):
            raise
        row["rejected"] = str(error)
    else:
        check(name not in reasons and row["trace"] == [steps], "accepted invalid record")
        frames = {"frame_tokens": [[3, 2, 2047]], "frame_count": [[2, 1, 2048]], "frame_missing": [],
                  "frame_mismatch": [[3, 2, 2048], [3, 2, 2048]]}
        row["frames"] = frames.get(name, [[2, 1, 1536]] if name == "withdraw" else [[3, 2, 2048]])
        try:
            check_frames(row["trace"], row["frames"], 2048)
        except ValueError as error:
            if name not in frames or "confirmed frame mismatch" not in str(error):
                raise
            row["rejected"] = str(error)
        else:
            check(name not in frames, "accepted inconsistent confirmation")


def probe(args, directory, row, *, peer=False):
    """/** 只调用已构建的主机检查器，不启动 Worker 或 GPU 计算。 */"""
    name = row["case"]
    command = [str(args.build.resolve() / "weaveinfer_tp_check"), "--control-only", "--case", name]
    result = run_case(name, command, directory, 20)
    row["result"] = result
    check(result.get("status") == "PASS" and result.get("case") == name and result.get("reaped") is True and
          result.get("backend") == "process/control-only" and result.get("budget_verified") is True,
          "missing control evidence")
    if name in ("budget_shared", "budget_cancel"):
        expected = [1, 1535] if name == "budget_cancel" else [1, 512, 1535]
        check(result.get("mixed") == expected and result.get("trace"), "wrong mixed submission")


if __name__ == "__main__":
    raise SystemExit(run_suite("单卡准入和组批共享预算", FIXTURES, HOST, (), fixture, None, probe=probe))

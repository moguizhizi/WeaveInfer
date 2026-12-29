#!/usr/bin/env python3
"""核对真实调度快照的顺序与余量。模拟日志只验收检查工具，调度行为由 C++ 主机用例验证。"""

from run_process_tp import run_case
from run_qwen35_batch import run_suite

TAG = "WEAVEINFER_GENERATION_BUDGET"
NEXT = "WEAVEINFER_CONTINUATION"
HOST = ("budget_shared", "budget_cancel", "budget_slots", "budget_tokens", "budget_pages", "budget_states",
        "budget_growth", "budget_retract", "budget_tail", "budget_last",
        "budget_next_rotation", "budget_next_mix", "budget_next_join", "budget_next_cancel", "budget_next_eos",
        "budget_next_bad_position", "budget_next_recompute", "budget_next_trace",
        "budget_next_serial", "budget_next_prepare")
FIXTURES = ("same_remaining", "withdraw", "missing_submit", "extra_debit", "extra_slot", "extra_page",
            "extra_state", "stale_candidate", "early_release", "duplicate_row", "id_mismatch", "out_of_range",
            "bad_stage", "empty_log", "missing_plan", "missing_first", "stale_submit", "wrong_withdrawal",
            "frame_tokens", "frame_count", "frame_missing", "frame_mismatch",
            "draft_only", "draft_reused", "draft_owner", "draft_generation", "draft_step",
            "draft_duplicate", "draft_time", "draft_missing_plan")


def check(condition, reason):
    if not condition:
        raise ValueError(reason)


def audit_continuations(log):
    """/**
     * 按本轮提交、下轮试排、复核采用和计划登记的顺序核对诊断。允许整轮作废。
     * @param log 单个常驻会话的原始标准错误，时间为协调进程的单调时钟纳秒数。
     * @return 候选与采用记录。只反映主机计划时序，无法据此推断 GPU 运行区间。
     */"""
    records, drafts = [], {}
    previous = submitted = 0
    pending = None
    for line in log.splitlines():
        if line.startswith(TAG):
            _, stage, sequence, *_ = line.split()
            if pending is not None:
                check(stage == "planned" and int(sequence) == pending, "missing adopted plan")
                pending = None
            if stage == "submit":
                submitted += 1
                drafts.clear()
            continue
        if not line.startswith(NEXT):
            continue
        fields = line.split()
        check(len(fields) == 9 and fields[0] == NEXT and submitted and pending is None, "candidate framing")
        _, kind, seq, gen, phase, start, count, step, ns = fields
        seq, gen, start, count, step, ns = map(int, (seq, gen, start, count, step, ns))
        check(0 < seq and 0 < gen and 0 <= start and count > 0 and step >= 0 and
              (phase == "prefill" or (phase == "decode" and count == 1 and step > 1)), "invalid candidate")
        check(ns >= previous, "candidate time")
        previous = ns
        identity = (gen, phase, start, count, step)
        if kind == "draft":
            check(seq not in drafts, "duplicate draft")
            drafts[seq] = identity
        else:
            check(kind == "adopt" and drafts.get(seq) == identity, "candidate identity")
            drafts[seq] = None
            pending = seq
        records.append([submitted, kind, seq, *identity, ns])
    check(pending is None, "missing adopted plan")
    return records


def candidate_fixture(directory, name, row):
    """/** 只变更同一份续算记录中的一个字段或事件，检查是否按预期拒绝。 */"""
    lines = [f"{TAG} submit 0 1 1 2 1", f"{NEXT} draft 1 1 decode 128 1 2 100",
             f"{NEXT} adopt 1 1 decode 128 1 2 110", f"{TAG} planned 1 1 1 2 1", f"{TAG} submit 0 1 1 2 1"]
    reason = None
    if name == "draft_only":
        lines = lines[:2]
    elif name == "draft_duplicate":
        lines.insert(2, lines[1])
        reason = "duplicate draft"
    elif name == "draft_missing_plan":
        lines.pop(3)
        reason = "missing adopted plan"
    elif name != "draft_reused":
        fields = lines[2].split()
        fields[{"draft_owner": 2, "draft_generation": 3, "draft_step": 7, "draft_time": 8}[name]] = "3"
        lines[2] = " ".join(fields)
        reason = "candidate time" if name == "draft_time" else "candidate identity"
    log = "\n".join(lines)
    (directory / "native.stderr.log").write_text(log)
    try:
        row["continuations"] = audit_continuations(log)
    except ValueError as error:
        check(reason and str(error) == reason, f"unexpected rejection: {error}")
        row["rejected"] = str(error)
        return
    check(not reason and len(row["continuations"]) == (1 if name == "draft_only" else 2), "bad candidate verdict")


def audit_budget(log, limits):
    """/**
     * 按提交边界依次复核共享余量。同一候选准入后紧接组批，两次快照必须相等。
     * @param log 协调进程标准错误，保留其他诊断行。
     * @param limits 依次为运行名额、每轮 Token、各池页数、模型状态槽上限。
     * @return 逐轮原始记录。缺失、越界、顺序或余量不符时抛出 ValueError。
     */"""
    rounds, current = [], []
    planned, predicted, pending = set(), set(), None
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
        elif stage == "prediction":
            check(request in planned and request not in predicted, "prediction without unique plan")
            check(free[0] == previous[0] and free[3] == previous[3] and free[1] < previous[1]
                  and free[2] <= previous[2], "invalid prediction charge")
            predicted.add(request)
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
            predicted.clear()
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
    if name.startswith("draft_"):
        return candidate_fixture(directory, name, row)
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
    if name.startswith("budget_next_"):
        check(result.get("continuation_verified") is True, "missing candidate verdict")
        drafted, adopted = result.get("drafted", 0), result.get("adopted", 0)
        if name in ("budget_next_serial", "budget_next_prepare"):
            mode = name.removeprefix("budget_next_")
            count = 4 if mode == "prepare" else 0
            check(result.get("continuation_mode") == mode and result.get("drafted") == count and
                  result.get("adopted") == count and result.get("submissions") == result.get("async_receipts") == 3,
                  "incorrect continuation schedule")
        elif name == "budget_next_trace":
            check(not drafted and not adopted, "split batch used a draft")
        elif name == "budget_next_bad_position":
            check(drafted == 2 and not adopted, "broken response used a draft")
        else:
            check(drafted >= adopted > 0, "no confirmed candidate")


if __name__ == "__main__":
    raise SystemExit(run_suite("单卡准入和组批共享预算", FIXTURES, HOST, (), fixture, None, probe=probe))

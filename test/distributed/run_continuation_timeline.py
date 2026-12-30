#!/usr/bin/env python3
"""稠密 TP1 双请求续算时间线。采集和统计只用于检查重叠机制，不给出性能加速比。"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import json
from pathlib import Path
import shlex
import sqlite3
import subprocess
import sys

from run_continuation_perf import (LENGTH, MODES, OUTPUT, REQUESTS, WIDTH, QWEN35_BACKEND, check_ready,
                                   inspect_batch, measure, open_session, require)
from run_process_tp import capture, save_report


def union(spans):
    """/** 合并同一时钟的半开区间，多条流并行时只统计一次。 */"""
    result = []
    for start, end in sorted(spans):
        if result and start <= result[-1][1]:
            result[-1] = (result[-1][0], max(end, result[-1][1]))
        else:
            result.append((start, end))
    return result


def duration(spans, begin, end):
    """/** 返回已合并区间与测量窗口的交集长度，单位为纳秒。 */"""
    return sum(max(0, min(b, end) - max(a, begin)) for a, b in spans)


def batch_events(db):
    """/**
     * 配对同一 Worker 线程的 NVTX 范围和批次标记，保留协调进程独立记录的试排窗口。
     * @param db 单次采集导出的 SQLite，允许 NVTX 消息内联或通过 StringIds 引用。
     * @return Worker 进程标识、带计划的执行区间和按在途计划索引的试排区间。
     */"""
    events = db.execute("""
        SELECT e.start, e.end, e.globalTid, coalesce(e.text, s.value) AS label
        FROM NVTX_EVENTS e LEFT JOIN StringIds s ON s.id = e.textId
        WHERE coalesce(e.text, s.value) GLOB 'wi.*' ORDER BY e.start
    """)
    windows, marks, drafts = [], [], {}
    worker, cpu, cpu_end = None, None, None
    for start, end, tid, label in events:
        require(type(start) is int and type(tid) is int and tid > 0, "invalid event")
        kind, *plans = label.split("|")
        if kind == "wi.prepare":
            require(plans and tuple(plans) not in drafts, "duplicate or empty draft")
            require(type(end) is int and end > start and (cpu_end is None or cpu_end <= start) and
                    cpu in (None, tid), "invalid CPU range")
            cpu, cpu_end = tid, end
            drafts[tuple(plans)] = (start, end)
            continue

        require(worker in (None, tid), "foreign worker")
        worker = tid
        if kind == "wi.worker":
            require(not plans and type(end) is int and end > start and
                    (not windows or windows[-1][1] <= start), "invalid worker range")
            windows.append((start, end))
        else:
            require(kind in ("wi.batch", "wi.ahead") and plans and end is None, "invalid batch marker")
            marks.append((start, kind, tuple(plans)))

    require(windows and len(windows) == len(marks), "missing worker evidence")
    pid = worker & ~0xffffff
    require(cpu is None or cpu & ~0xffffff != pid, "wrong coordinator")
    frames = []
    for (start, end), (mark, kind, plans) in zip(windows, marks, strict=True):
        require(start <= mark < end, "mark outside worker range")
        frames.append(dict(begin=start, mark=mark, end=end, ahead=kind == "wi.ahead", plans=plans))
    return pid, frames, drafts


def verify_rows(frames, drafts, counters, mode):
    """/**
     * 单卡固定输入无抢占，第一步处理完整提示，随后每次只推进一个位置。
     * @param counters 由正式生成回执给出的每个请求的累计计数，键为内部 UUID。
     * @return 无返回值。拒绝错代、重复计算、无父批次的试排及不符合所选模式的执行路径。
     */"""
    require(len(counters) == WIDTH and mode in MODES, "invalid workload")
    seen = {uid: dict(steps=0, drafted=0, ahead=0, shared_decode=0) for uid in counters}
    require(drafts.keys() <= {frame["plans"] for frame in frames}, "unmatched draft")
    previous = None
    for frame in frames:
        plans = frame["plans"]
        span = frame["prepare"] = drafts.pop(plans, None)
        if span:
            require(not frame["ahead"] and mode != "serial", "unexpected draft")
            require(not previous or span[0] >= previous["end"], "draft before parent submission")
        owners = set()
        for plan in plans:
            uid = plan.split(":", 1)[0]
            require(uid in seen and uid not in owners, "unknown or repeated request")
            owners.add(uid)
            entry = seen[uid]
            step = entry["steps"] + 1
            start, count = (0, LENGTH) if step == 1 else (LENGTH + step - 2, 1)
            require(plan == f"{uid}:1:{start}:{count}:{step}", "wrong generation or position")
            entry["steps"] = step
            entry["drafted"] += int(bool(span))
            entry["ahead"] += int(frame["ahead"])
            entry["shared_decode"] += int(len(plans) > 1 and step > 1)
        if previous and previous["prepare"]:
            require(previous["prepare"][1] <= frame["mark"], "draft after next submission")
        if frame["ahead"]:
            require(mode == "submit" and previous and previous["prepare"] and
                    owners == previous["owners"], "orphan advance")
        previous = dict(prepare=span, owners=owners, end=frame["end"])

    for uid, entry in seen.items():
        require(entry.pop("steps") == OUTPUT, "incomplete batch history")
        require(all(total == int(counters[uid][key]) for key, total in entry.items()), "worker counter mismatch")
    require((mode == "serial") == (not any(f["prepare"] for f in frames)) and
            (mode == "submit") == any(f["ahead"] for f in frames), "mode mismatch")


def analyze(db, counters, mode):
    """/**
     * 使用同一份报告中 Worker 的 CUPTI 活动判断实际执行区间，排除加载和退出。
     * 仅核函数参与试排重叠计算，拷贝和清零也参与批间忙碌时间扣除。
     * @return 每帧及全程纳秒统计。没有核函数证据或活动跨越批次边界时拒绝归因。
     */"""
    pid, frames, drafts = batch_events(db)
    verify_rows(frames, drafts, counters, mode)
    tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    device, busy = None, []
    for suffix in ("KERNEL", "MEMCPY", "MEMSET"):
        table = "CUPTI_ACTIVITY_KIND_" + suffix
        if table not in tables:
            continue
        index = 0
        sql = (f"SELECT start, end, deviceId FROM {table} WHERE globalPid = ? AND end > ? AND start < ? "
               "ORDER BY start")
        for a, b, gpu in db.execute(sql, (pid, frames[0]["begin"], frames[-1]["end"])):
            require(type(gpu) is int and gpu >= 0 and device in (None, gpu), "ambiguous device")
            require(type(a) is int and type(b) is int and b > a, "invalid device interval")
            device = gpu
            busy.append((a, b))
            while index < len(frames) and a >= frames[index]["end"]:
                index += 1
            frame = frames[index]
            if b <= frame["begin"]:
                continue
            require(a >= frame["mark"] and b <= frame["end"], "ambiguous batch activity")
            frame.setdefault(suffix, []).append((a, b))

    busy = union(busy)
    totals = dict(batches=len(frames), cpu_prepare_ns=0, kernel_ns=0, kernel_overlap_ns=0,
                  overlapping_batches=0, gpu_gap_ns=0)
    last = None
    for frame in frames:
        kernels = union(frame.pop("KERNEL", ()))
        require(kernels, "missing kernel evidence")
        transfers = union(frame.pop("MEMCPY", []) + frame.pop("MEMSET", []))
        first = min((kernels + transfers))[0]
        finish = max((kernels + transfers), key=lambda t: t[1])[1]
        start, end = frame["prepare"] or (0, 0)
        overlap = duration(kernels, start, end)
        gap = 0 if last is None else first - last - duration(busy, last, first)
        frame.update(first_gpu=first, last_gpu=finish, cpu_prepare_ns=end - start, kernel_overlap_ns=overlap,
                     kernel_ns=duration(kernels, first, finish), gpu_gap_ns=gap)
        for key in ("cpu_prepare_ns", "kernel_overlap_ns", "kernel_ns", "gpu_gap_ns"):
            totals[key] += frame[key]
        totals["overlapping_batches"] += int(overlap > 0)
        last = finish
    return dict(frames=frames, device_id=device, **totals)

def collect(args):
    """/** 仅由独立的 nsys 采集进程调用，复用基准的常驻会话和并发发起方式。 */"""
    session = open_session(args, args.output / "session", args.capture, "timeline")
    with session, ThreadPoolExecutor(max_workers=WIDTH) as pool:
        ready = session.ready
        batch = measure(session, pool)
    require(session.process_group_reaped, "worker leak")
    (args.output / "capture.json").write_text(json.dumps(dict(ready=ready, batch=batch), indent=2))


def record(directory, name, command):
    """/** 保存采集与导出命令、输出和退出状态，工具失败时保留已有的原始报告。 */"""
    (directory / (name + ".command")).write_text(shlex.join(command) + "\n")
    with (directory / (name + ".stdout")).open("wb") as out, (directory / (name + ".stderr")).open("wb") as err:
        result = subprocess.run(command, stdout=out, stderr=err, check=False)
    (directory / (name + ".exit_code")).write_text(str(result.returncode) + "\n")
    result.check_returncode()


def run_device(args, mode, row, baseline, meta):
    """/**
     * 每种策略使用独立的进程树，每次采集恰好一次双请求，跨组验证输出与硬件。
     * @param baseline 仅当串行组输出、计数与设备事件均通过时建立基线。
     * @param row 当前用例，保留逐帧时间线和可回查数据库的路径。
     */"""
    require(mode == "serial" or "tokens" in baseline, "serial group failed")
    path = args.output.resolve() / row["case"]
    path.mkdir()
    report, dbfile = path / "timeline.nsys-rep", path / "timeline.sqlite"
    row.update(evidence=str(path), model=str(args.model.resolve()), prompt_length=LENGTH, output_tokens=OUTPUT,
               cache_state="off", cuda_graph=False, concurrency=WIDTH)
    record(path, "profile", [args.nsys, "profile", "--trace=cuda,nvtx", "--sample=none", "--cpuctxsw=none",
                             "--output=" + str(path / "timeline"), sys.executable, str(Path(__file__).resolve()),
                             "--capture", mode, "--build", str(args.build.resolve()), "--model",
                             str(args.model.resolve()), "--output", str(path)])
    data = row["raw"] = json.loads((path / "capture.json").read_text())
    check_ready(data["ready"], mode, meta)
    batch = data["batch"]
    tokens = [s["result"]["token_ids"] for s in batch]
    counts = inspect_batch(batch, mode, baseline.get("tokens", tokens))
    row.update({k: v for k, v in counts.items() if k in ("drafted", "adopted", "ahead", "shared_decode")})
    counters = {s["result"]["uuid"]: s["result"]["continuation"] for s in batch}
    record(path, "export", [args.nsys, "export", "--type=sqlite", "--output=" + str(dbfile), str(report)])
    with closing(sqlite3.connect(dbfile.as_uri() + "?mode=ro", uri=True)) as db:
        row.update(analyze(db, counters, mode))
    if mode == "serial":
        baseline["tokens"] = tokens


FAULTS = {
    "missing_worker": "missing worker evidence", "missing_mark": "missing worker evidence",
    "misplaced_mark": "mark outside worker", "wrong_thread": "foreign worker",
    "coordinator": "wrong coordinator", "expired": "wrong generation", "position": "wrong generation",
    "unknown": "unknown or repeated", "duplicate": "unknown or repeated", "truncated": "incomplete batch",
    "orphan": "orphan advance", "cpu_range": "invalid CPU range", "cpu_duplicate": "duplicate or empty draft",
    "cpu_wrong": "unmatched draft", "cpu_late": "draft after next submission", "wrong_count": "counter mismatch",
    "cpu_early": "draft before parent submission",
    "device": "ambiguous device", "kernel": "missing kernel", "wrong_pid": "missing kernel",
    "boundary": "ambiguous batch", "clock": "invalid device interval",
}


def fixture(db, mode, fault, row):
    """/**
     * 仅构造最小 SQLite 证据。每帧有交叠核函数、独立拷贝和批间清零，检查区间去重与归因。
     * @param fault 单项故障注入，必须命中指定拒绝原因。
     * @param row 保存解析结论，模拟值不进入设备实测。
     */"""
    db.executescript("""
        CREATE TABLE StringIds(id INTEGER, value TEXT);
        INSERT INTO StringIds VALUES(1, 'wi.worker');
        CREATE TABLE NVTX_EVENTS(start INTEGER, end INTEGER, globalTid INTEGER, text TEXT, textId INTEGER);
        CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(start INTEGER, end INTEGER, globalPid INTEGER, deviceId INTEGER);
        CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY(start INTEGER, end INTEGER, globalPid INTEGER, deviceId INTEGER);
        CREATE TABLE CUPTI_ACTIVITY_KIND_MEMSET(start INTEGER, end INTEGER, globalPid INTEGER, deviceId INTEGER);
    """)
    pid = 4 << 24
    worker, cpu = pid + 5, (2 << 24) + 7
    ids = ["a" * 32, "b" * 32]
    drafts = {"serial": 0, "prepare": 2, "submit": 1}[mode]
    counters = {uid: dict(drafted=drafts, ahead=int(mode == "submit"),
                          shared_decode=OUTPUT - 1) for uid in ids}
    for i in range(OUTPUT - int(fault == "truncated")):
        t = (i + 1) * 100
        plans = "".join(f"|{uid}:1:{LENGTH + i - 1 if i else 0}:{1 if i else LENGTH}:{i + 1}" for uid in ids)
        kind = "wi.ahead" if mode == "submit" and i == 1 else "wi.batch"
        if i != 0 or fault != "missing_worker":
            db.execute("INSERT INTO NVTX_EVENTS VALUES(?,?,?,NULL,1)", (t, t + 80, worker))
        if i != 0 or fault != "missing_mark":
            db.execute("INSERT INTO NVTX_EVENTS VALUES(?,NULL,?,?,NULL)", (t + 1, worker, kind + plans))

        if i == 0 and mode != "serial":
            start = t - 20 if mode == "prepare" else t + 10
            db.execute("INSERT INTO NVTX_EVENTS VALUES(?,?,?,?,NULL)", (start, start + 40, cpu, "wi.prepare" + plans))
        if i == 2 and (mode == "prepare" or fault == "cpu_early"):
            # 前一个 Worker 区间在 t-20 结束。边界相接合法，重叠 1 ns 必须拒绝。
            start = t - 20 - int(fault == "cpu_early")
            db.execute("INSERT INTO NVTX_EVENTS VALUES(?,?,?,?,NULL)", (start, start + 40, cpu, "wi.prepare" + plans))
        for a, b in ((20, 40), (35, 60)):
            db.execute("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES(?,?,?,0)", (t + a, t + b, pid))
        db.execute("INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES(?,?,?,0)", (t + 60, t + 70, pid))
        db.execute("INSERT INTO CUPTI_ACTIVITY_KIND_MEMSET VALUES(?,?,?,0)", (t + 81, t + 91, pid))
    # 其他进程即使在同一块卡上执行，也不能用来证明当前 Worker 发生重叠。
    db.execute("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES(100,170,?,0)", (cpu & ~0xffffff,))
    if fault == "mixed":
        # 将第二个请求错后一帧。原第 2 帧变成第一个请求 Decode 与第二个请求 Prefill 的混批。
        for i in range(OUTPUT + 1):
            entries = []
            for j, uid in enumerate(ids):
                k = i - j
                if 0 <= k < OUTPUT:
                    entries.append(f"{uid}:1:{LENGTH + k - 1 if k else 0}:{1 if k else LENGTH}:{k + 1}")
            label = "wi.batch|" + "|".join(entries)
            t = (i + 1) * 100
            if i == OUTPUT:
                db.execute("INSERT INTO NVTX_EVENTS VALUES(?,?,?,NULL,1)", (t, t + 80, worker))
                db.execute("INSERT INTO NVTX_EVENTS VALUES(?,NULL,?,?,NULL)", (t + 1, worker, label))
                db.execute("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES(?,?,?,0)", (t + 20, t + 60, pid))
            else:
                db.execute("UPDATE NVTX_EVENTS SET text=? WHERE start=?", (label, t + 1))
        counters[ids[1]]["shared_decode"] -= 1
    elif fault == "no_transfer":
        db.executescript("DROP TABLE CUPTI_ACTIVITY_KIND_MEMCPY; DROP TABLE CUPTI_ACTIVITY_KIND_MEMSET;")
    elif fault == "wrong_count":
        counters[ids[0]]["drafted"] += 1
    elif fault in ("unknown", "duplicate", "expired", "position"):
        before, after = {"unknown": (ids[1], "f" * 32), "duplicate": (ids[1], ids[0]),
                         "expired": (":1:0:", ":2:0:"), "position": (":1:0:", ":1:1:")}[fault]
        db.execute("UPDATE NVTX_EVENTS SET text=replace(text,?,?)", (before, after))
    elif fault in ("misplaced_mark", "wrong_thread", "coordinator", "cpu_range", "cpu_duplicate", "cpu_wrong",
                   "cpu_late", "kernel", "wrong_pid", "device", "boundary", "clock", "orphan"):
        db.execute({
            "misplaced_mark": "UPDATE NVTX_EVENTS SET start=99 WHERE start=101",
            "wrong_thread": "UPDATE NVTX_EVENTS SET globalTid=7 WHERE start=101",
            "coordinator": f"UPDATE NVTX_EVENTS SET globalTid={worker} WHERE start=110",
            "cpu_range": "UPDATE NVTX_EVENTS SET end=start WHERE start=110",
            "cpu_duplicate": "INSERT INTO NVTX_EVENTS SELECT * FROM NVTX_EVENTS WHERE start=110",
            "cpu_wrong": "UPDATE NVTX_EVENTS SET text=text||'x' WHERE start=110",
            "cpu_late": "UPDATE NVTX_EVENTS SET end=204 WHERE start=110",
            "orphan": "DELETE FROM NVTX_EVENTS WHERE start=110",
            "kernel": "DELETE FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE start<200",
            "wrong_pid": "UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET globalPid=0",
            "device": "UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET deviceId=1 WHERE start=135",
            "boundary": "UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET end=181 WHERE start=135",
            "clock": "UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET end=134 WHERE start=135",
        }[fault])

    try:
        info = analyze(db, counters, mode)
    except ValueError as error:
        if fault not in FAULTS or FAULTS[fault] not in str(error):
            raise
        row["detected"] = str(error)
        return
    require(fault not in FAULTS, "accepted invalid evidence")
    frames = OUTPUT + int(fault == "mixed")
    gap = 60 if fault == "no_transfer" else 40
    require(info["batches"] == frames and info["kernel_ns"] == 40 * frames and
            info["gpu_gap_ns"] == gap * (frames - 1) and info["cpu_prepare_ns"] == 40 * drafts and
            info["kernel_overlap_ns"] == 30 * (mode == "submit") and
            info["overlapping_batches"] == int(mode == "submit"), "incorrect interval union")
    row["synthetic_ns"] = {k: v for k, v in info.items() if k.endswith("_ns")}


def main():
    parser = argparse.ArgumentParser()
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("--fixtures-only", action="store_true")
    choice.add_argument("--capture", choices=MODES, help=argparse.SUPPRESS)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--build", type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--architecture")
    parser.add_argument("--nsys", default="nsys")
    args = parser.parse_args()
    if not args.fixtures_only and not all((args.build, args.model, args.architecture or args.capture)):
        parser.error("device capture requires --build, --model and --architecture")
    if args.capture:
        collect(args)
        return 0

    cases = [(mode, "") for mode in MODES]
    if args.fixtures_only:
        cases.extend(("submit", fault) for fault in FAULTS)
        cases.extend([("serial", "mixed"), ("prepare", "no_transfer")])
    meta = dict(report_title="TP1 续算时间线核对", expected_case_count=len(cases),
                git=capture(["git", "rev-parse", "HEAD"]), command=shlex.join([sys.executable, *sys.argv]),
                architecture=args.architecture or "无", warmup=0, iterations=1, repeats=1, requests=REQUESTS, seed=0,
                report_description="模拟数据库仅检查判读。" if args.fixtures_only else
                "独立取证，交集为零表示未观察到重叠。批间空隙仅针对采集进程，不能推断整卡空闲。")
    if args.fixtures_only:
        meta.update(gpu="无", cuda="无")
    rows, baseline = [], {}
    for mode, fault in cases:
        name = f"{mode}_prompt{LENGTH}_output{OUTPUT}_eager_cache_off_concurrency{WIDTH}"
        if fault:
            name = "fault_" + fault if fault in FAULTS else fault
        row = dict(case=name, backend="sqlite/fixture" if args.fixtures_only else QWEN35_BACKEND,
                   continuation_mode=mode, status="FAIL")
        try:
            if args.fixtures_only:
                with closing(sqlite3.connect(":memory:")) as db:
                    fixture(db, mode, fault, row)
            else:
                run_device(args, mode, row, baseline, meta)
            row["status"] = "PASS"
        except Exception as error:
            row["reason"] = f"{type(error).__name__}: {error}"
        rows.append(row)
        (args.output / (name + ".json")).write_text(json.dumps(row, ensure_ascii=False, indent=2))
        status = save_report(args.output, rows, meta)
    return int(status != "PASS")


if __name__ == "__main__":
    raise SystemExit(main())

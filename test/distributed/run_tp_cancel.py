#!/usr/bin/env python3
"""普通多卡批次取消一行。分别验证合成记录、主机协议与真实进程组。"""

import json
import os
import struct
from types import SimpleNamespace

from qwen35_batch import SAMPLE

from run_generation_rounds import audit_samples, require
from run_process_tp import run_case
from run_qwen35_batch import run_suite

HOST = ("first", "middle", "last", "four", "missing", "pages")
RACES = ("lost_cancel", "lost_timeout", "lost_both", "cancel_first", "timeout_first", "lost_no_restart")
DEVICE = ("gpu_first", "gpu_middle", "gpu_last", "gpu_four")
SAMPLES = ("samples", "missing_discard", "third_sample", "swapped_peer", "bad_solo")
BAD = ("early", "no_growth", "no_rank", "duplicate_rank", "stale", "wrong_owner", "wrong_step",
       "short_compute", "short_pages", "credited", "late_output", "reschedule", "late_forward", "wrong_counts",
       "short_peer", "wrong_peer", "repeat_done", "no_reuse", "no_partial", "partial_delivery", "no_isolation")
PROGRESS = "WEAVEINFER_GENERATION_PROGRESS"
DISCARD = "WEAVEINFER_TP_DISCARD"
BATCH = "WEAVEINFER_GENERATION_BATCH"


def params(name):
    """/** 确定当前组规模和取消位置。损坏回执放在末行，便于发现提前交付的同伴结果。 */"""
    mode = name.removeprefix("gpu_")
    return (4 if mode in ("four", "lost_both", "cancel_first") else 2), {"first": 1, "last": 3, "missing": 3, "pages": 3}.get(mode, 2)


def identity(i):
    """/** 与检查器使用相同的固定 UUID 和代次。 */"""
    return f"{i}0112233445546778899aabbccddeeff"


def delivery(i, tokens):
    """/** 保存同一输入下的自由生成输出，真实采样分数由根卡证据补充。 */"""
    return dict(uuid=identity(i), token_ids=tokens, status="PASS", finish_reason="length",
                request=dict(token_ids=[i if i <= 3 else i - 3] * 128, max_new_tokens=4,
                             temperature=0, top_k=0, top_p=1, seed=0, eos_token_ids=[]))


def audit(name, stdout, log, row):
    """/**
     * 对齐本次提交、全组证据、逐行输出和终态。取消行设备位置为 129，已确认生成历史仅含第一步。
     * @param name 场景名，指定目标行和预期卡数。
     * @param stdout 检查器从正式调度回调记录的取消、占页和交付事实。
     * @param log 进程诊断日志，包括已核实的逐卡进度。
     * @param row 保存正式输入、原始生成结果和各卡证据。
     */"""
    world, target = params(name)
    fault = name in ("missing", "pages")
    device = name in DEVICE
    row.update(world=world, target=target)
    terminal = [line for line in stdout.splitlines()
                if line.startswith(("CANCEL ", "HELD ", "DONE ", "SOLO ", "ISOLATED ", "CHECKED "))]
    require(terminal.pop(0) == f"CANCEL {target} 2 3" and terminal.pop() == f"CHECKED {name} {world}", "boundary")
    trace = log.splitlines()
    frames = [line for line in trace if line.startswith(BATCH + " ")]
    ranks = row["receipts"] = [line for line in trace if line.startswith(DISCARD + " ")]
    expected = [f"{BATCH} 3 3 384"]
    if not fault:
        expected += [f"{BATCH} 3 0 3", f"{BATCH} 2 0 2", f"{BATCH} 2 0 2"]
    require(frames == expected, "unexpected confirmed batches")
    require(ranks == ([] if fault else [f"{DISCARD} {identity(target)} 1 2 {rank} 129 2 1"
                                       for rank in range(world)]), "invalid per-rank cancelled usage")
    if fault:
        require(terminal == ["ISOLATED 3"], "broken group published")
    else:
        require(terminal.pop(0) == f"HELD {target} 6", "missing physical growth")
    peers = [i for i in range(1, 4) if i != target]
    row.update(batch=[], solo=[])
    for i in range(1, 4):
        records = [line for line in trace if line.startswith(f"{PROGRESS} {identity(i)} ")]
        expected = []
        stopped = i == target
        steps = 1 if fault or stopped else 4
        tokens = []
        if not fault:
            done = [line.split() for line in terminal if line.startswith(f"DONE {i} ")]
            require(len(done) == 1 and done[0][2:4] == ["cancelled" if stopped else "length", str(world - 1)],
                    "wrong terminal status or partial release")
            tokens = list(map(int, done[0][4:]))
            require(len(tokens) == steps, "wrong output length")
            if stopped:
                row["target_stream"] = tokens
            else:
                row["batch"].append(delivery(i, tokens))
        # 允许正式续算在首轮回执前提交第二轮。此时计划位置已前移，
        # 实际计算和生成计数必须仍为零，确认首轮时也不能提前计入第二轮。
        ahead = len(records) > 1 and records[1].startswith(f"{PROGRESS} {identity(i)} 1 submit decode ")
        require(not ahead or device, "unexpected host continuation")
        for step in range(1, steps + 1):
            token = tokens[step - 1] if device else i * 4 + step
            if not device and not fault:
                require(tokens[step - 1] == token, "wrong host token")
            start, count, phase = (126 + step, 1, "decode") if step > 1 else (0, 128, "prefill")
            end = start + count
            common = f"{phase} {start} {count} {step}"
            if not ahead or step != 2:
                expected.append(f"submit {common} {end} {start} {step - 1} -1")
            if ahead and step == 1:
                expected.append("submit decode 128 1 2 129 0 0 -1")
            planned = end + int(ahead and step == 1)
            expected += [f"forward {common} {planned} {end} {step - 1} -1",
                         f"sample {common} {planned} {end} {step} {token}"]
        if fault or stopped:
            if not ahead:
                expected.append("submit decode 128 1 2 129 128 1 -1")
            if not fault:
                expected.append("discard decode 128 1 2 129 128 1 -1")
        require(records == [f"{PROGRESS} {identity(i)} 1 {event}" for event in expected], "invalid row history")
    if not fault:
        require(len(terminal) == (5 if device else 3) and terminal[0].startswith(f"DONE {target} "), "delivery order")
        if device:
            for i, line in zip(peers, terminal[3:], strict=True):
                label, owner, *tokens = line.split()
                require(label == "SOLO" and int(owner) == i and len(tokens) == 4, "missing reference")
                row["solo"].append(delivery(i + 3, list(map(int, tokens))))


def fixture(directory, case, row):
    """/** 生成可复核记录。负例一次篡改一处证据，不启动进程组。 */"""
    name = case if case in HOST else ("missing" if case in ("partial_delivery", "no_isolation") else "middle")
    if case in SAMPLES:
        name = "gpu_middle"
    world, target = params(name)
    fault = name in ("missing", "pages")
    stdout = [f"CANCEL {target} 2 3"]
    log = []
    for step in range(1, 3 if fault else 5):
        members = [i for i in (1, 2, 3) if i != target or step <= 2]
        for i in members:
            start = 0 if step == 1 else 126 + step
            span = "prefill 0 128" if step == 1 else f"decode {start} 1"
            log.append(f"{PROGRESS} {identity(i)} 1 submit {span} {step} {127 + step} {start} {step - 1} -1")
        if fault and step == 2:
            stdout.append("ISOLATED 3")
            break
        log.append(f"{BATCH} 3 3 384" if step == 1 else f"{BATCH} {len(members)} 0 {len(members)}")
        for i in members:
            tag = f"{PROGRESS} {identity(i)} 1"
            if i == target and step == 2:
                stdout += [f"HELD {target} 6", f"DONE {target} cancelled {world - 1} {i * 4 + 1}"]
                log.append(f"{tag} discard decode 128 1 2 129 128 1 -1")
                log.extend(f"{DISCARD} {identity(i)} 1 2 {rank} 129 2 1" for rank in range(world))
                continue
            base = f"{span} {step} {127 + step} {127 + step}"
            log += [f"{tag} forward {base} {step - 1} -1", f"{tag} sample {base} {step} {i * 4 + step}"]
            if step == 4:
                stdout.append(f"DONE {i} length {world - 1} " + " ".join(str(i * 4 + j) for j in range(1, 5)))
    if case in SAMPLES:
        stdout.extend(["SOLO 1 5 6 7 8", "SOLO 3 13 14 15 16"])
        for i in (1, 2, 3, 4, 6):
            for step in range(1, 5):
                if i == target and step > {"missing_discard": 1, "third_sample": 3}.get(case, 2):
                    continue
                token = ((i - 1) % 3 + 1) * 4 + step
                if step == 2 and ((case == "swapped_peer" and i == 1) or (case == "bad_solo" and i == 6)):
                    token = 0
                scores = [float(x == token) for x in range(32)]
                data = SAMPLE.pack(bytes.fromhex(identity(i)), token) + struct.pack("=32f", *scores)
                (directory / f"sample_{i}_1_{step}.bin").write_bytes(data)
    stdout.append(f"CHECKED {name} {world}")
    output = "\n".join(stdout)
    report = "\n".join(log)
    last = f"{DISCARD} {identity(2)} 1 2 1 129 2 1"
    discard = f"{PROGRESS} {identity(2)} 1 discard decode 128 1 2 129 128 1 -1"
    if case in BAD:
        changes = {
            "early": ("CANCEL 2 2 3", "CANCEL 2 1 0"), "no_growth": ("HELD 2 6", "HELD 2 4"),
            "late_output": ("cancelled 1 9", "cancelled 1 9 10"), "short_peer": ("5 6 7 8", "5 6 7"),
            "wrong_peer": ("5 6 7 8", "5 6 7 9"), "repeat_done": ("DONE 1", "DONE 1\nDONE 1"),
            "no_partial": ("cancelled 1", "cancelled 0"), "partial_delivery": ("ISOLATED", "DONE 1\nISOLATED"),
            "no_isolation": ("ISOLATED 3", ""),
        }
        if case in changes:
            output = output.replace(*changes[case])
        else:
            changes = {
                "no_rank": (last, ""), "duplicate_rank": (last, last + "\n" + last),
                "stale": (last, last.replace(" 1 2 1 ", " 2 2 1 ")),
                "wrong_owner": (last, last.replace(identity(2), identity(1))),
                "wrong_step": (last, last.replace(" 1 2 1 ", " 1 3 1 ")),
                "short_compute": (last, last.replace("129", "128")), "short_pages": (last, last[:-3] + "1 1"),
                "credited": (last, last[:-1] + "0"), "reschedule": (discard, discard + "\n" + discard.replace("discard", "submit")),
                "late_forward": (discard, discard.replace("discard", "forward")),
                "wrong_counts": (discard, discard.replace("128 1 -1", "129 2 -1")),
                "no_reuse": (f"{BATCH} 2 0 2", f"{BATCH} 3 0 3"),
            }
            report = report.replace(*changes[case])
    (directory / "events.txt").write_text(output + "\n" + report)
    try:
        audit(name, output, report, row)
        if case in SAMPLES:
            audit_samples(directory, 32, SimpleNamespace(decode=str), row, late={"uuid": identity(target)})
    except AssertionError as exc:
        if case not in BAD and case not in SAMPLES[1:]:
            raise
        row["rejection"] = str(exc)
        return
    require(case not in BAD and case not in SAMPLES[1:], "accepted invalid cancellation evidence")


def probe(args, directory, row, *, peer=False):
    """/** 设备模式调用真实进程组，显式打开根卡采样诊断；主机仅使用已编译的协议检查器。 */"""
    name = row["case"]
    world, target = params(name)
    build = args.build.resolve()
    command = [str(build / "weaveinfer_tp_cancel_check"), name, str(world), str(target),
               "race" if name in RACES else name if name in ("missing", "pages") else "none"]
    env = dict(os.environ, WEAVEINFER_GENERATION_PROGRESS_TRACE="1")
    if args.model:
        command += [str(build / "weaveinfer_tp_worker"), str(args.model.resolve())]
        env["WEAVEINFER_EXECUTOR_SAMPLE_TRACE_DIR"] = str(directory)
    native = row["native"] = run_case(name, command, directory, 900 if args.model else 30,
                                     parse_json=False, environment=env)
    native["backend"] = f"process/tp{world}" if args.model else "process/host"
    require(native["status"] == "PASS", "native cancellation failed")
    stdout = (directory / f"{name}.stdout.log").read_text()
    if name in RACES:
        require(stdout == f"CHECKED {name} {world}\n", "missing stop priority check")
        return
    audit(name, stdout, (directory / f"{name}.stderr.log").read_text(), row)
    if args.model:
        return (args.model.resolve(),)


def device(directory, model, row):
    """/** 按实际采样行核对取消前后两步，再对两条完整同伴序列逐条执行三级比对。 */"""
    from transformers import AutoTokenizer

    cfg = json.loads((model / "config.json").read_text())
    tokenizer = AutoTokenizer.from_pretrained(str(model), trust_remote_code=False, local_files_only=True)
    audit_samples(directory, cfg.get("text_config", cfg)["vocab_size"], tokenizer, row,
                  late={"uuid": identity(row["target"])})


if __name__ == "__main__":
    raise SystemExit(run_suite("多卡在途批次取消与同伴续算", HOST + BAD + SAMPLES, HOST + RACES, DEVICE, fixture, device,
                               probe=probe, device_backend="process/TP2-TP4"))

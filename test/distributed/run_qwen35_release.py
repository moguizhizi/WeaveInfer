#!/usr/bin/env python3
"""独立验证 TP1 请求回收的记录判定和主机页池检查。真实会话由 run_qwen35_process 驱动。"""

import argparse
import json
from pathlib import Path
import shlex
import struct
import sys
import traceback

from qwen35_release import check_initial, check_releases
from run_process_tp import capture, run_case, save_report

HOST = ("active", "returned", "idle", "duplicate_owner", "free_in_use", "duplicate_free", "missing_page",
        "dangling_ref", "missing_ref", "extra_ref", "negative_page", "outside_pool")
FIXTURES = {
    "complete": "", "inflight_cancel": "", "state_warning": "", "kv_warning": "", "conv_warning": "",
    "missing_release": "missing release", "extra_release": "extra release", "early_release": "outside request lifetime",
    "wrong_context": "release identity", "wrong_key": "release identity", "wrong_generation": "release identity",
    "wrong_reason": "release reason", "wrong_progress": "release progress", "wrong_pages": "release accounting",
    "held_slot": "release accounting", "held_page": "release accounting", "duplicate_uuid": "request identity",
    "switched_worker": "worker changed", "not_closed": "worker continuity", "pre_cancel_sample": "before admission",
    "cancel_token": "cancelled output", "false_cancel": "unconfirmed cancellation", "wrong_prompt": "wrong prompt",
    "foreign_state": "initial owner", "old_input": "initial owner", "extra_state": "extra initial",
    "truncated": "short tensor", "wrong_layer": "wrong header", "missing_state": "missing initial state",
    "trailing": "trailing tensor", "nan": "non-finite", "unconfirmed_forward": "expected",
    "live_after_cancel": "coordinator cache", "live_after_generate": "coordinator cache",
    "live_after_unload": "worker continuity", "cancel_extra_output": "unconfirmed cancellation",
}


def fixture(directory, name):
    """按固定 LF 层序构造常驻会话。每个异常用例仅改变一个验收条件。"""
    config = dict(layer_types=["linear_attention", "full_attention"], num_hidden_layers=2,
                  num_key_value_heads=1, head_dim=2, linear_num_key_heads=1, linear_key_head_dim=2,
                  linear_num_value_heads=1, linear_value_head_dim=3, linear_conv_kernel_dim=4)
    workers = [dict(pid=123, rank=0)]
    empty = [dict(active=False, tokens=0, capacity=0, device_bytes=0)]
    rows = dict(startup=dict(ready=dict(workers=workers, model_load_count=1, chunked_prefill_size=128)),
                unload=dict(shutdown=dict(workers=workers, shutdown_complete=name != "not_closed",
                                          cache_after_unload=empty)))
    lines = ["QWEN35_LAYERS plan=LF"]
    short, long = [5, 6, 7, 8], list(range(100, 229))
    # 结束原因依次为长度、运行中取消或 EOS。提交前取消不占用序号。
    plans = (("short_a", short, 3, 5), ("long_b", long, 3, 130), ("short_a_again", short, 3, 5),
             ("stream_cancel", long, 4, 129 + int(name == "inflight_cancel")),
             ("reuse_after_cancel", short, 3, 5), ("eos", short, 1, 4))
    rows["cancel"] = dict(result=dict(uuid="00000000000040008000000000000007", workers=workers, reusable=True,
                                      cache_after_error=empty,
                                      cancelled=True, status="FAIL", steps=[{}] if name == "pre_cancel_sample" else []))
    for ctx, (case, ids, reason, end) in enumerate(plans, 1):
        key = f"0000000000004000800000000000000{ctx}"
        result = dict(uuid=key, workers=workers, reusable=True, request=dict(token_ids=ids, max_new_tokens=256))
        rows[case] = dict(result=result)
        if case == "stream_cancel":
            result.update(status="FAIL", cancelled=name != "false_cancel", steps=[dict(token_id=9)], cache_after_error=empty)
            rows[case]["tokens_received"] = [8 if name == "cancel_token" else 9]
        else:
            result.update(status="PASS", finish_reason="eos" if reason == 1 else "length", cache_after_generate=empty,
                          token_ids=[9] if reason == 1 else [9, 10])
        for start in [*range(0, len(ids), 128), *range(len(ids), end)]:
            phase = "prefill" if start < len(ids) else "decode"
            count = min(128, len(ids) - start) if phase == "prefill" else 1
            lines.append(f"QWEN35_LAYERS context={ctx} generation=1 phase={phase} start={start} count={count} layers=0L,1F")
        receipt = ["QWEN35_RELEASE", key, 1, ctx, reason, end, (end + 127) // 128, 0, 0]
        changes = dict(wrong_key=(1, "f" * 32), wrong_generation=(2, 2), wrong_context=(3, 1), wrong_reason=(4, 3),
                       wrong_progress=(5, 131), wrong_pages=(6, 1), held_slot=(7, 1), held_page=(8, 1))
        if ctx == 4 and name in changes:
            field, value = changes[name]
            receipt[field] = value
        lines.append(" ".join(map(str, receipt)))

        # 首块文件与正式 TraceProgress 的 FP16 二进制记录相同。长短请求的内容不同。
        block = ids[:128]
        length = len(block)
        mutate = case == "reuse_after_cancel"
        if mutate and name == "missing_state":
            continue
        if mutate and name == "old_input":
            block[-1] += 1
        owner = bytes.fromhex("a" * 32 if mutate and name == "foreign_state" else key)
        data = owner + struct.pack(f"=4Q{length}I", ctx, 1, 0, length, *block)
        for part, header, size in (("conv", (0, length, 7, 4), 28), ("state", (0, length, 1, 2, 3, 0), 6),
                                   ("kv", (1, length, 0, 1, 2), 2 * length), ("value", (1, length, 1, 1, 2), 2 * length)):
            if mutate and name == "wrong_layer" and part == "conv":
                header = (1, *header[1:])
            values = [float(block[0])] * size
            if mutate and name == part + "_warning":
                values[-1] += 1.0
            if mutate and name == "nan" and part == "state":
                values[0] = float("nan")
            data += struct.pack(f"={len(header)}Q{size}e", *header, *values)
        if mutate and name == "truncated":
            data = data[:-1]
        if mutate and name == "trailing":
            data += b"x"
        (directory / f"initial_{ctx}_1_0_{length}_prefill.bin").write_bytes(data)

    if name == "missing_release":
        lines.pop()
    elif name == "extra_release":
        lines.append(lines[-1])
    elif name == "early_release":
        lines[-2], lines[-1] = lines[-1], lines[-2]
    elif name == "unconfirmed_forward":
        del lines[2]
    elif name == "duplicate_uuid":
        rows["cancel"]["result"]["uuid"] = rows["short_a"]["result"]["uuid"]
    elif name == "switched_worker":
        rows["long_b"]["result"]["workers"] = [dict(pid=124, rank=0)]
    elif name == "live_after_cancel":
        rows["stream_cancel"]["result"]["cache_after_error"] = [dict(empty[0], active=True)]
    elif name == "live_after_generate":
        rows["short_a_again"]["result"]["cache_after_generate"] = [dict(empty[0], tokens=1)]
    elif name == "live_after_unload":
        rows["unload"]["shutdown"]["cache_after_unload"] = [dict(empty[0], capacity=128)]
    elif name == "cancel_extra_output":
        rows["stream_cancel"]["result"]["token_ids"] = [9, 10]
    elif name == "wrong_prompt":
        rows["reuse_after_cancel"]["result"]["request"]["token_ids"] = long
    elif name == "extra_state":
        (directory / "initial_7.bin").touch()
    log = "\n".join(lines)
    (directory / "native.stderr.log").write_text(log)
    (directory / "session.json").write_text(json.dumps(dict(config=config, rows=rows), indent=2))
    return config, rows, log


def main():
    """检查合成报告或调用已有的主机检查程序。任何用例失败都保留原始结果。"""
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--fixtures-only", action="store_true")
    mode.add_argument("--build", type=Path, help="已有主机检查程序所在目录")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    out = args.output.resolve()
    if not out.is_dir() or (out / "summary.json").exists():
        parser.error("需要独立输出目录")
    cases = FIXTURES if args.fixtures_only else dict.fromkeys(HOST, "")
    backend = "python/fixture" if args.fixtures_only else "C++/host"
    meta = dict(report_title="单卡请求状态隔离与归还检查", expected_case_count=len(cases),
                report_description=backend + "，不执行设备推理。合成张量的数值差异应单独记录告警。",
                command=shlex.join([sys.executable, *sys.argv]), git=capture(["git", "rev-parse", "HEAD"]),
                gpu="未使用", cuda="未使用", architecture="未编译" if args.fixtures_only else "主机",
                seed=0, warmup=0, iterations=1, repeats=1)
    rows = []
    for name, expected in cases.items():
        row = dict(case=name, backend=backend, status="FAIL")
        try:
            if args.fixtures_only:
                directory = out / name
                directory.mkdir(mode=0o700)
                config, reports, log = fixture(directory, name)
                try:
                    row.update(check_releases(config, reports, log))
                    row.update(check_initial(directory, config, reports, row["layer_order"]))
                except ValueError as error:
                    if not expected or expected not in str(error):
                        raise
                    row["reason"] = str(error)
                else:
                    warnings = int(name.endswith("_warning"))
                    if (expected or row["failed_elements"] != warnings or row["max_abs_error"] != warnings or
                            row["numeric_status"] != ("WARNING" if warnings else "PASS")):
                        raise RuntimeError(f"incorrect verdict for {name}")
            else:
                cmd = [str(args.build.resolve() / "weaveinfer_qwen35_index_check"), "--page-ownership", name]
                row.update(run_case(name, cmd, out, 30, parse_json=False), backend=backend)
                if row["status"] != "PASS" or (out / f"{name}.stdout.log").read_text().strip() != f"QWEN35_OWNERSHIP_PASS {name}":
                    raise RuntimeError(row.get("reason", "missing host verdict"))
            row["status"] = "PASS"
        except Exception:
            row.update(status="FAIL", reason=traceback.format_exc())
            traceback.print_exc()
        rows.append(row)
        (out / f"{name}.json").write_text(json.dumps(row, indent=2))
        status = save_report(out, rows, meta)
    return int(status != "PASS")


if __name__ == "__main__":
    sys.exit(main())

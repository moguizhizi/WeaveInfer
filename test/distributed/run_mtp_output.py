#!/usr/bin/env python3
"""检查 MTP 贪心验证、回执交付与错误拒绝。"""

from run_process_tp import run_case
from run_qwen35_batch import run_suite

EXPECTED = dict(all_matched="4 12345", first="0 7", page_room="0 7", middle="2 127", last="3 1237", zero_id="0 0",
                eos_first="1 1", eos_second="2 12", eos_last="4 1234", eos_correction="0 7", eos_bonus="4 12345")
EXPECTED.update(pos_split="128 257", pos_all="132 257")
EXPECTED.update(dict.fromkeys(("pos_zero", "pos_duplicate", "pos_overflow", "pos_incomplete", "pos_confirm",
                               "pos_graph_confirm", "pos_plain", "pos_twice", "pos_resubmit"), "rejected"))
EXPECTED.update(dict.fromkeys(("bad_row", "stale_step", "truncated", "bad_candidate", "few_candidates", "no_restore",
                               "no_result", "bad_token", "restore_error", "stale_pages", "late_failure", "peer_accept",
                               "peer_position", "over_accept", "bad_prefix", "peer_suffix", "lost_tail", "wrong_range",
                               "ahead", "lost_page", "short_map", "old_start", "freeze_tail", "zero_keep", "over_keep",
                               "no_room", "bad_room", "invalid_layout"), "rejected"))


def probe(args, directory, row, *, peer=False):
    """/** 主机检查使用正式 C++ 验证与回执处理，不创建 CUDA 上下文。 */"""
    name = row["case"]
    command = [str(args.build.resolve() / "weaveinfer_mtp_output_check"), name]
    result = row["native"] = run_case(name, command, directory, 30, parse_json=False)
    output = (directory / f"{name}.stdout.log").read_text()
    row.update(trace=output, expected=EXPECTED[name])
    if result["status"] != "PASS" or output != f"OUTPUT {name} {EXPECTED[name]}\n":
        raise AssertionError(f"unexpected output {name}: {output!r}")


if __name__ == "__main__":
    raise SystemExit(run_suite("进程 MTP 验证输出", (), tuple(EXPECTED), (), None, None, probe=probe))

#!/usr/bin/env python3
"""检查协调器加载回滚、MTP 调度预算、基本解码优先和自动恢复。"""

from run_process_tp import run_case
from run_qwen35_batch import run_suite

EXPECTED = dict(
    random_ready="5", single_random="5",
    kv_cross="5 0 0", kv_withdraw="5 6 1", kv_unready="0 5 0", kv_protect="0 4 0",
    kv_disabled="0 5 1", kv_growth="1 4 0", kv_last_page="2 3 0",
    peer_none="0", peer_min="2", peer_zero="rejected",
    single_user_stop="5", user_stop="5", single_repeat_eos="5",
    single="5", single_stop="5", single_switch="5315", resume="5315", short="2", stop="5",
    not_ready="11111", trace="11111", random="11111", bad_limit="rejected",
    basic="/11/11/11/11/11/", share="/31/22/2/", switch="/51/33/11/51/4/", startup_fail="rejected",
    rollback_load="rejected", rollback_kv="rejected", rollback_rank="rejected", rollback_expert="rejected",
    rollback_mtp="rejected", rollback_missing_ack="rejected", rollback_timeout="rejected",
)


def probe(args, directory, row, *, peer=False):
    """/** 主机检查使用正式 C++ 验证与回执处理，不创建 CUDA 上下文。 */"""
    name = row["case"]
    command = [str(args.build.resolve() / "weaveinfer_mtp_budget_check"), name]
    result = row["native"] = run_case(name, command, directory, 30, parse_json=False)
    output = (directory / f"{name}.stdout.log").read_text()
    row.update(trace=output, expected=EXPECTED[name])
    if result["status"] != "PASS" or output != f"BUDGET {name} {EXPECTED[name]}\n":
        raise AssertionError(f"unexpected output {name}: {output!r}")


if __name__ == "__main__":
    raise SystemExit(run_suite("进程 MTP 调度预算", (), tuple(EXPECTED), (), None, None, probe=probe))

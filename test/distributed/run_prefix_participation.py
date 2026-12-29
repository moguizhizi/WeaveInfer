#!/usr/bin/env python3
"""TP 前缀候选求交与部分拒绝后的空槽归还。"""
from run_begin_partial import PREFIX_CASES, PREFIX_DEVICE, fixture, probe, verify_device
from run_http_admission import require
from run_qwen35_batch import run_suite

VOTES = tuple("vote_" + name for name in ("zero", "hit", "duplicate", "width", "corrupt", "missing",
                                          "failure", "bypass"))
FAULTS = tuple("vote_fail_" + name for name in ("resume", "retry", "delayed", "memory", "native", "group",
                                                "initial", "after"))


def verify(directory, name, output, row):
    """/** 检查成功卡原本存在候选、失败申请没有领取快照，下一请求能再次命中同一页。 */"""
    verify_device(directory, name, output, row)
    empty, hit = "0" * 16, "1" + "0" * 15
    row["prefix_votes"] = []
    for rank, rejected in enumerate(PREFIX_DEVICE[name]):
        folder = directory / f"rank_{rank}"
        expected = {1: (4, empty, empty, 0), 4: (3, hit, hit, 128)}
        if not rejected:
            expected[3] = (2, hit, empty, 0)
        require({p.name for p in folder.glob("prefix_*")} == {f"prefix_{i}.txt" for i in expected},
                f"unexpected selection attempts rank={rank}")
        for handle, (key, local, common, tokens) in expected.items():
            record = (folder / f"prefix_{handle}.txt").read_text().split()
            row["prefix_votes"].append(dict(rank=rank, handle=handle, record=record))
            require(record == [f"{key:02x}" + "00" * 15, "1", "128", local, common, str(tokens)],
                    f"incorrect prefix selection rank={rank} handle={handle}")


if __name__ == "__main__":
    raise SystemExit(run_suite("TP 前缀协商中的部分申请失败", PREFIX_CASES, PREFIX_CASES + VOTES + FAULTS,
                               tuple(PREFIX_DEVICE), fixture, verify, probe=probe, device_backend="process/TP2-TP4"))

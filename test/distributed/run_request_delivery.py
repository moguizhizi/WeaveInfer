#!/usr/bin/env python3
"""检查已有 C++ 主机程序对交付、通知及本卡归还的实际计数。"""
from run_process_tp import run_case
from run_qwen35_batch import run_suite

# 普通归还次数、终态回调次数、故障回调次数。直接接口的移交由返回值或异常完成。
COUNTS = {
    "direct": (1, 0, 0), "direct_error": (1, 0, 0), "direct_cancel": (0, 0, 0),
    "length": (1, 1, 0), "eos": (1, 1, 0), "observer": (1, 1, 0),
    "timeout": (0, 1, 0), "cancel": (0, 1, 0), "cancel_plain": (0, 0, 0),
    "cancel_fail": (0, 1, 0), "handoff_fail": (1, 1, 0), "missing_rank": (1, 0, 1),
}


def probe(args, directory, row, *, peer=False):
    """/** 仅运行已有主机产物。实际计数缺失、类型错误或未走指定路径均为失败。 */"""
    name = row["case"]
    program = args.build.resolve() / "weaveinfer_request_delivery_check"
    result = row["native"] = run_case(name, [str(program), name], directory, 10)
    values = tuple(result.get(field) for field in ("releases", "delivered", "cleanup"))
    if (result.get("status") != "PASS" or result.get("backend") != "process/request-delivery" or
            any(type(value) is not int for value in values) or values != COUNTS[name]):
        raise ValueError(f"invalid terminal handoff evidence {values}")


if __name__ == "__main__":
    raise SystemExit(run_suite("公共请求对象销毁与结果交付", (), tuple(COUNTS), (), None, None, probe=probe))
